# Copyright (C) 2023 Miguel Ángel González Santamarta

# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.


import os
from typing import List, Dict

import cv2
from cv_bridge import CvBridge
import numpy as np

import rclpy
from rclpy.qos import QoSProfile
from rclpy.qos import QoSHistoryPolicy
from rclpy.qos import QoSDurabilityPolicy
from rclpy.qos import QoSReliabilityPolicy
from rclpy.lifecycle import LifecycleNode
from rclpy.lifecycle import TransitionCallbackReturn
from rclpy.lifecycle import LifecycleState

import torch
import torch.nn.functional as F
from torchvision.ops import box_iou
from ultralytics import YOLO, YOLOWorld, YOLOE
from ultralytics.utils import ops
from ultralytics.engine.results import Results
from ultralytics.engine.results import Boxes
from ultralytics.engine.results import Masks
from ultralytics.engine.results import Keypoints

from std_srvs.srv import SetBool
from sensor_msgs.msg import Image
from yolo_msgs.msg import Point2D
from yolo_msgs.msg import BoundingBox2D
from yolo_msgs.msg import Mask
from yolo_msgs.msg import KeyPoint2D
from yolo_msgs.msg import KeyPoint2DArray
from yolo_msgs.msg import Detection
from yolo_msgs.msg import DetectionArray
from yolo_msgs.srv import SetClasses
from yolo_msgs.srv import PredictSingle, PredictMultiple

class YoloNode(LifecycleNode):

    def __init__(self) -> None:
        super().__init__("yolo_node")

        # params
        self.declare_parameter("as_server", False)
        self.declare_parameter("model_type", "YOLO")
        self.declare_parameter("model", "yolov8m.pt")
        self.declare_parameter("device", "cuda:0")
        self.declare_parameter("yolo_encoding", "bgr8")
        self.declare_parameter("enable", True)
        self.declare_parameter("image_reliability", QoSReliabilityPolicy.BEST_EFFORT)

        self.declare_parameter("threshold", 0.5)
        self.declare_parameter("iou", 0.5)
        self.declare_parameter("imgsz_height", 640)
        self.declare_parameter("imgsz_width", 640)
        self.declare_parameter("half", False)
        self.declare_parameter("max_det", 300)
        self.declare_parameter("augment", False)
        self.declare_parameter("agnostic_nms", False)
        self.declare_parameter("retina_masks", False)
        self.declare_parameter("rect", True)
        self.declare_parameter("save_results", True)
        self.declare_parameter("split_masks_enabled", True)

        # モデルごとの入力サイズ ("1024,640" や "1024x768,640")。空なら imgsz_height/width
        self.declare_parameter("model_imgsz", "")

        # ensemble params ("model" にカンマ区切りで複数指定したときのみ使用)
        # threshold は統合後のスコアにかけ、各モデルは ensemble_model_threshold で推論する
        self.declare_parameter("ensemble_method", "wbf")
        self.declare_parameter("ensemble_iou", 0.5)
        self.declare_parameter("ensemble_min_votes", 1)
        self.declare_parameter("ensemble_mask_threshold", 0.5)
        self.declare_parameter("ensemble_model_threshold", 0.05)

        # as_server のとき、自分の namespace に加えてここに並べた namespace でも同じ predict サービスを出す
        # ("/yolo_branch_right" や "/a,/b")。1 プロセスを複数の呼び出し元で共用するときに使う
        self.declare_parameter("alias_namespaces", "")

        self.type_to_model = {"YOLO": YOLO, "World": YOLOWorld, "YOLOE": YOLOE}

    def on_configure(self, state: LifecycleState) -> TransitionCallbackReturn:
        self.get_logger().info(f"[{self.get_name()}] Configuring...")
        self.as_server = (
            self.get_parameter("as_server").get_parameter_value().bool_value
        )
        self.get_logger().info(f"Running as server: {self.as_server}")
        # model params
        self.model_type = (
            self.get_parameter("model_type").get_parameter_value().string_value
        )
        self.model = self.get_parameter("model").get_parameter_value().string_value
        # "a.pt,b.pt" のように複数指定するとアンサンブル推論になる
        self.model_paths = [
            os.path.expanduser(m.strip()) for m in self.model.split(",") if m.strip()
        ]
        self.device = self.get_parameter("device").get_parameter_value().string_value
        self.yolo_encoding = (
            self.get_parameter("yolo_encoding").get_parameter_value().string_value
        )

        # inference params
        self.threshold = (
            self.get_parameter("threshold").get_parameter_value().double_value
        )
        self.iou = self.get_parameter("iou").get_parameter_value().double_value
        self.imgsz_height = (
            self.get_parameter("imgsz_height").get_parameter_value().integer_value
        )
        self.imgsz_width = (
            self.get_parameter("imgsz_width").get_parameter_value().integer_value
        )
        self.half = self.get_parameter("half").get_parameter_value().bool_value
        self.max_det = self.get_parameter("max_det").get_parameter_value().integer_value
        self.augment = self.get_parameter("augment").get_parameter_value().bool_value
        self.agnostic_nms = (
            self.get_parameter("agnostic_nms").get_parameter_value().bool_value
        )
        self.retina_masks = (
            self.get_parameter("retina_masks").get_parameter_value().bool_value
        )
        self.rect = self.get_parameter("rect").get_parameter_value().bool_value
        self.save_results = (
            self.get_parameter("save_results").get_parameter_value().bool_value
        )
        self.split_masks_enabled = (
            self.get_parameter("split_masks_enabled").get_parameter_value().bool_value
        )

        model_imgsz = (
            self.get_parameter("model_imgsz").get_parameter_value().string_value
        )
        if model_imgsz.strip():
            try:
                self.model_imgsz = [
                    tuple(int(v) for v in s.split("x")) if "x" in s else (int(s),) * 2
                    for s in (s.strip() for s in model_imgsz.split(","))
                ]
            except ValueError:
                self.model_imgsz = []
            if len(self.model_imgsz) != len(self.model_paths) or any(
                len(s) != 2 for s in self.model_imgsz
            ):
                self.get_logger().error(
                    f"Invalid model_imgsz '{model_imgsz}' for {len(self.model_paths)} model(s)"
                )
                return TransitionCallbackReturn.ERROR
        else:
            self.model_imgsz = [(self.imgsz_height, self.imgsz_width)] * len(
                self.model_paths
            )

        # ensemble params
        self.ensemble_method = (
            self.get_parameter("ensemble_method").get_parameter_value().string_value
        )
        if self.ensemble_method not in ("wbf", "nms"):
            self.get_logger().error(
                f"Unknown ensemble_method '{self.ensemble_method}' (wbf or nms)"
            )
            return TransitionCallbackReturn.ERROR
        self.ensemble_iou = (
            self.get_parameter("ensemble_iou").get_parameter_value().double_value
        )
        self.ensemble_min_votes = (
            self.get_parameter("ensemble_min_votes").get_parameter_value().integer_value
        )
        self.ensemble_mask_threshold = (
            self.get_parameter("ensemble_mask_threshold")
            .get_parameter_value()
            .double_value
        )
        self.ensemble_model_threshold = (
            self.get_parameter("ensemble_model_threshold")
            .get_parameter_value()
            .double_value
        )

        # 別名の namespace は絶対名にそろえる ("yolo_branch_right" -> "/yolo_branch_right")
        alias_namespaces = (
            self.get_parameter("alias_namespaces").get_parameter_value().string_value
        )
        self.alias_namespaces = [
            "/" + ns.strip().strip("/")
            for ns in alias_namespaces.split(",")
            if ns.strip().strip("/")
        ]

        # ros params
        self.enable = self.get_parameter("enable").get_parameter_value().bool_value
        self.reliability = (
            self.get_parameter("image_reliability").get_parameter_value().integer_value
        )

        # detection pub
        self.image_qos_profile = QoSProfile(
            reliability=self.reliability,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1,
        )

        self._pub = self.create_lifecycle_publisher(DetectionArray, "detections", 10)
        self.cv_bridge = CvBridge()

        super().on_configure(state)
        self.get_logger().info(f"[{self.get_name()}] Configured")

        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state: LifecycleState) -> TransitionCallbackReturn:
        self.get_logger().info(f"[{self.get_name()}] Activating...")

        self.models = []
        for model_path in self.model_paths:
            try:
                self.models.append(self.type_to_model[self.model_type](model_path))
            except FileNotFoundError:
                self.get_logger().error(f"Model file '{model_path}' does not exists")
                return TransitionCallbackReturn.ERROR
        self.yolo = self.models[0]

        if len(self.models) > 1:
            if self.yolo.task not in ("detect", "segment"):
                self.get_logger().error(
                    f"Ensemble supports only detect/segment models, got '{self.yolo.task}'"
                )
                return TransitionCallbackReturn.ERROR
            for model_path, model in zip(self.model_paths[1:], self.models[1:]):
                if model.task != self.yolo.task or model.names != self.yolo.names:
                    self.get_logger().error(
                        f"Model '{model_path}' ({model.task}, {model.names}) does not match "
                        f"'{self.model_paths[0]}' ({self.yolo.task}, {self.yolo.names})"
                    )
                    return TransitionCallbackReturn.ERROR
            if self.ensemble_min_votes > len(self.models):
                self.get_logger().warn(
                    f"ensemble_min_votes ({self.ensemble_min_votes}) exceeds the number "
                    f"of models ({len(self.models)}), no detection will be output"
                )
            self.get_logger().info(
                f"Ensemble of {len(self.models)} models "
                f"(method={self.ensemble_method}, iou={self.ensemble_iou}, "
                f"min_votes={self.ensemble_min_votes}, "
                f"model_threshold={self.ensemble_model_threshold}, "
                f"threshold={self.threshold}): "
                f"{list(zip(self.model_paths, self.model_imgsz))}"
            )

        for model in self.models:
            # YOLOE does not support fusing
            if isinstance(model, YOLO) or isinstance(model, YOLOWorld):
                try:
                    self.get_logger().info("Trying to fuse model...")
                    model.fuse()
                except TypeError as e:
                    self.get_logger().warn(f"Error while fuse: {e}")

            # warm up model
            for _ in range(100):
                model.predict(
                    source=torch.zeros(1, 3, 640, 640),
                    device=self.device,
                )
                self.get_logger().info("Warming up model...")

        self._enable_srv = self.create_service(SetBool, "enable", self.enable_cb)

        if isinstance(self.yolo, YOLOWorld):
            self._set_classes_srv = self.create_service(
                SetClasses, "set_classes", self.set_classes_cb
            )

        if self.as_server:
            # PredictSingle service server
            self._predict_single_srv = self.create_service(
                PredictSingle, "yolo/predict_single", self.predict_single_cb
            )

            # PredictMultiple service server
            self._predict_multiple_srv = self.create_service(
                PredictMultiple, "yolo/predict_multiple", self.predict_multiple_cb
            )

            # 別名の namespace でも同じサービスを出す (処理は同じプロセスで 1 つずつ)
            self._alias_srvs = []
            for ns in self.alias_namespaces:
                self._alias_srvs.append(
                    self.create_service(
                        PredictSingle, f"{ns}/yolo/predict_single", self.predict_single_cb
                    )
                )
                self._alias_srvs.append(
                    self.create_service(
                        PredictMultiple,
                        f"{ns}/yolo/predict_multiple",
                        self.predict_multiple_cb,
                    )
                )
            if self.alias_namespaces:
                self.get_logger().info(
                    f"Also serving under namespaces: {self.alias_namespaces}"
                )
            self.get_logger().info("Running as server, services ready")
        else:
            # image subscription
            self._sub = self.create_subscription(
                Image,
                "image",
                self.image_cb,
                self.image_qos_profile,
            )
            self.get_logger().info("Running as client, subscription ready")

        super().on_activate(state)
        self.get_logger().info(f"[{self.get_name()}] Activated")

        return TransitionCallbackReturn.SUCCESS

    def on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn:
        self.get_logger().info(f"[{self.get_name()}] Deactivating...")

        is_world = isinstance(self.yolo, YOLOWorld)
        del self.yolo
        del self.models
        if "cuda" in self.device:
            self.get_logger().info("Clearing CUDA cache")
            torch.cuda.empty_cache()

        self.destroy_service(self._enable_srv)
        self._enable_srv = None

        if is_world:
            self.destroy_service(self._set_classes_srv)
            self._set_classes_srv = None

        if self.as_server:
            self.destroy_service(self._predict_single_srv)
            self._predict_single_srv = None

            self.destroy_service(self._predict_multiple_srv)
            self._predict_multiple_srv = None

            for srv in self._alias_srvs:
                self.destroy_service(srv)
            self._alias_srvs = []
        else:
            self.destroy_subscription(self._sub)
            self._sub = None

        super().on_deactivate(state)
        self.get_logger().info(f"[{self.get_name()}] Deactivated")

        return TransitionCallbackReturn.SUCCESS

    def predict(self, source) -> List[Results]:
        # アンサンブル時は各モデルを低いしきい値で推論し、threshold は統合後にかける
        conf = self.ensemble_model_threshold if len(self.models) > 1 else self.threshold
        results_per_model = [
            model.predict(
                source=source,
                verbose=False,
                stream=False,
                conf=conf,
                iou=self.iou,
                imgsz=imgsz,
                half=self.half,
                max_det=self.max_det,
                augment=self.augment,
                agnostic_nms=self.agnostic_nms,
                retina_masks=self.retina_masks,
                device=self.device,
                rect=self.rect,
            )
            for model, imgsz in zip(self.models, self.model_imgsz)
        ]
        if len(results_per_model) == 1:
            return results_per_model[0]
        # 画像ごとに各モデルの結果を統合する
        return [self.ensemble_results(list(r)) for r in zip(*results_per_model)]

    @staticmethod
    def align_masks(
        masks: List[torch.Tensor], orig_shape: tuple
    ) -> List[torch.Tensor]:
        # レターボックスの余白を除いて拡大縮小し、最も解像度の高いマスクと同じ余白を付け直す
        h, w = max((m.shape[1:] for m in masks), key=lambda s: s[0] * s[1])
        gain = min(h / orig_shape[0], w / orig_shape[1])
        ch, cw = round(orig_shape[0] * gain), round(orig_shape[1] * gain)
        top, left = round((h - ch) / 2 - 0.1), round((w - cw) / 2 - 0.1)
        return [
            F.pad(
                ops.scale_masks(m[None], (ch, cw))[0],
                (left, w - cw - left, top, h - ch - top),
            ).gt_(0.5)
            for m in masks
        ]

    def ensemble_results(self, results_list: List[Results]) -> Results:
        base = results_list[0]

        boxes, masks, model_ids = [], [], []
        for model_id, results in enumerate(results_list):
            if results.boxes is None or len(results.boxes) == 0:
                continue
            boxes.append(results.boxes.data)
            model_ids += [model_id] * len(results.boxes)
            if results.masks is not None:
                masks.append(results.masks.data.float())

        if not boxes:
            return base

        # 入力サイズがモデル間で異なる場合はマスクの解像度を揃える
        if any(m.shape[1:] != masks[0].shape[1:] for m in masks):
            masks = self.align_masks(masks, base.orig_shape)

        boxes = torch.cat(boxes)
        masks = torch.cat(masks) if masks else None

        # セグメンテーションはマスクの IoU、検出は枠の IoU で同じ物体かを判定する
        # (細く斜めの cane は交差する別物体でも枠が大きく重なるため)
        if masks is not None:
            flat = masks.flatten(1)
            inter = flat @ flat.T
            area = flat.sum(1)
            ious = inter / (area[:, None] + area[None, :] - inter).clamp(min=1)
        else:
            ious = box_iou(boxes[:, :4], boxes[:, :4])

        # 信頼度の高い順に、IoU が ensemble_iou を超える他モデルの検出を同じクラスタにまとめる
        # (1クラスタに含まれる検出は各モデル高々1つ = クラスタサイズが得票数)
        ious = ious.tolist()
        classes = boxes[:, 5].tolist()
        clusters: List[List[int]] = []
        for i in boxes[:, 4].argsort(descending=True).tolist():
            best, best_iou = None, self.ensemble_iou
            for cluster in clusters:
                top = cluster[0]
                if not self.agnostic_nms and classes[top] != classes[i]:
                    continue
                if any(model_ids[j] == model_ids[i] for j in cluster):
                    continue
                if ious[top][i] > best_iou:
                    best, best_iou = cluster, ious[top][i]
            if best is None:
                clusters.append([i])
            else:
                best.append(i)

        fused_boxes, fused_masks = [], []
        for cluster in clusters:
            if len(cluster) < self.ensemble_min_votes:
                continue

            top = cluster[0]
            conf = boxes[cluster, 4]
            # nms は最も信頼度の高い検出のスコア、wbf は検出しなかったモデルを 0 とした平均
            if self.ensemble_method == "nms":
                score = conf[0]
            else:
                score = conf.sum() / len(results_list)
            if score < self.threshold:
                continue

            if self.ensemble_method == "nms":
                fused_boxes.append(boxes[top])
                if masks is not None:
                    fused_masks.append(masks[top])
                continue

            # WBF: box は信頼度で重み付け平均、mask は信頼度で重み付けした投票
            weights = conf / conf.sum()
            box = boxes[top].clone()
            box[:4] = (boxes[cluster, :4] * weights[:, None]).sum(0)
            box[4] = score
            if masks is not None:
                mask = (masks[cluster] * weights[:, None, None]).sum(0)
                mask = (mask >= self.ensemble_mask_threshold).float()
                if not mask.any():
                    continue
                fused_masks.append(mask)
            fused_boxes.append(box)

        return Results(
            base.orig_img,
            path=base.path,
            names=base.names,
            boxes=torch.stack(fused_boxes) if fused_boxes else boxes[:0],
            masks=torch.stack(fused_masks) if fused_masks else None,
        )

    def predict_multiple_cb(self, request: PredictMultiple.Request, response: PredictMultiple.Response) -> PredictMultiple.Response:
        # バッチ画像推論
        cv_images = [self.cv_bridge.imgmsg_to_cv2(img, desired_encoding=self.yolo_encoding) for img in request.images]
        if not cv_images:
            return response
        results_list = self.predict(cv_images)

        detections_array = []
        counter = 0
        for img, results in zip(request.images, results_list):
            results = results.cpu()
            detections_msg = DetectionArray()
            masks = self.parse_masks(results) if results.masks else []
            hypothesis = self.parse_hypothesis(results) if (results.boxes or results.obb) else []
            boxes = self.parse_boxes(results) if (results.boxes or results.obb) else []
            keypoints = self.parse_keypoints(results) if results.keypoints else []

            for i in range(len(results)):
                aux_msg = Detection()
                if (results.boxes or results.obb) and hypothesis and boxes:
                    aux_msg.class_id = hypothesis[i]["class_id"]
                    aux_msg.class_name = hypothesis[i]["class_name"]
                    aux_msg.score = hypothesis[i]["score"]
                    aux_msg.bbox = boxes[i]
                if results.masks and masks:
                    aux_msg.mask = masks[i]
                if results.keypoints and keypoints:
                    aux_msg.keypoints = keypoints[i]
                detections_msg.detections.append(aux_msg)
            if self.save_results:
                results.save(filename=f"result_multi_{counter}.jpg")  # save to disk
            counter += 1
            detections_msg.header = img.header
            detections_array.append(detections_msg)

        response.detections = detections_array
        return response

    def predict_single_cb(self, request: PredictSingle.Request, response: PredictSingle.Response) -> PredictSingle.Response:
        # 画像をcv2に変換
        cv_image = self.cv_bridge.imgmsg_to_cv2(request.image, desired_encoding=self.yolo_encoding)
        results = self.predict(cv_image)
        results: Results = results[0].cpu()

        detections_msg = DetectionArray()
        masks = self.parse_masks(results) if results.masks else []
        hypothesis = self.parse_hypothesis(results) if (results.boxes or results.obb) else []
        boxes = self.parse_boxes(results) if (results.boxes or results.obb) else []
        keypoints = self.parse_keypoints(results) if results.keypoints else []
        if self.save_results:
            results.save(filename="result_single.jpg")  # save to disk

        for i in range(len(results)):
            aux_msg = Detection()
            if (results.boxes or results.obb) and hypothesis and boxes:
                aux_msg.class_id = hypothesis[i]["class_id"]
                aux_msg.class_name = hypothesis[i]["class_name"]
                aux_msg.score = hypothesis[i]["score"]
                aux_msg.bbox = boxes[i]
            if results.masks and masks:
                aux_msg.mask = masks[i]
            if results.keypoints and keypoints:
                aux_msg.keypoints = keypoints[i]
            detections_msg.detections.append(aux_msg)

        detections_msg.header = request.image.header
        response.detections = detections_msg
        return response

    def on_cleanup(self, state: LifecycleState) -> TransitionCallbackReturn:
        self.get_logger().info(f"[{self.get_name()}] Cleaning up...")

        self.destroy_publisher(self._pub)

        del self.image_qos_profile

        super().on_cleanup(state)
        self.get_logger().info(f"[{self.get_name()}] Cleaned up")

        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, state: LifecycleState) -> TransitionCallbackReturn:
        self.get_logger().info(f"[{self.get_name()}] Shutting down...")
        super().on_cleanup(state)
        self.get_logger().info(f"[{self.get_name()}] Shutted down")
        return TransitionCallbackReturn.SUCCESS

    def enable_cb(
        self,
        request: SetBool.Request,
        response: SetBool.Response,
    ) -> SetBool.Response:
        self.enable = request.data
        response.success = True
        return response

    def parse_hypothesis(self, results: Results) -> List[Dict]:

        hypothesis_list = []

        if results.boxes:
            box_data: Boxes
            for box_data in results.boxes:
                hypothesis = {
                    "class_id": int(box_data.cls),
                    "class_name": self.yolo.names[int(box_data.cls)],
                    "score": float(box_data.conf),
                }
                hypothesis_list.append(hypothesis)

        elif results.obb:
            for i in range(results.obb.cls.shape[0]):
                hypothesis = {
                    "class_id": int(results.obb.cls[i]),
                    "class_name": self.yolo.names[int(results.obb.cls[i])],
                    "score": float(results.obb.conf[i]),
                }
                hypothesis_list.append(hypothesis)

        return hypothesis_list

    def parse_boxes(self, results: Results) -> List[BoundingBox2D]:

        boxes_list = []

        if results.boxes:
            box_data: Boxes
            for box_data in results.boxes:

                msg = BoundingBox2D()

                # get boxes values
                box = box_data.xywh[0]
                msg.center.position.x = float(box[0])
                msg.center.position.y = float(box[1])
                msg.size.x = float(box[2])
                msg.size.y = float(box[3])

                # append msg
                boxes_list.append(msg)

        elif results.obb:
            for i in range(results.obb.cls.shape[0]):
                msg = BoundingBox2D()

                # get boxes values
                box = results.obb.xywhr[i]
                msg.center.position.x = float(box[0])
                msg.center.position.y = float(box[1])
                msg.center.theta = float(box[4])
                msg.size.x = float(box[2])
                msg.size.y = float(box[3])

                # append msg
                boxes_list.append(msg)

        return boxes_list
    
    

    def split_masks(self, results: Results) -> Results:
        
        if results.masks is None or results.boxes is None:
            return results

        device = results.masks.data.device
        orig_shape = results.masks.orig_shape

        new_masks = []
        new_boxes_data = []

        # boxes.data shape: (N, 6 or 7)
        for i in range(len(results.masks.data)):
            mask = results.masks.data[i]
            binary = (mask.cpu().numpy() > 0.5).astype(np.uint8)

            num_labels, labels = cv2.connectedComponents(binary)

            box_data = results.boxes.data[i]

            for label in range(1, num_labels):
                component = (labels == label).astype(np.uint8)

                if component.sum() == 0:
                    continue

                new_masks.append(component)
                new_boxes_data.append(box_data.clone())

        # no split happened
        if len(new_masks) == len(results.masks.data):
            return results

        if len(new_masks) == 0:
            return results

        # rebuild tensors
        new_masks = torch.from_numpy(
            np.stack(new_masks, axis=0)
        ).to(device).float()

        new_boxes_data = torch.stack(new_boxes_data).to(device)

        # rebuild Results
        results.masks = Masks(new_masks, orig_shape)
        results.boxes = Boxes(new_boxes_data, orig_shape=orig_shape)

        return results
    def parse_masks(self, results: Results) -> List[Mask]:

        masks_list = []

        def create_point2d(x: float, y: float) -> Point2D:
            p = Point2D()
            p.x = x
            p.y = y
            return p
        if self.split_masks_enabled:
            results = self.split_masks(results)
        mask: Masks
        for mask in results.masks:

            msg = Mask()

            msg.data = [
                create_point2d(float(ele[0]), float(ele[1]))
                for ele in mask.xy[0].tolist()
            ]
            msg.height = results.orig_img.shape[0]
            msg.width = results.orig_img.shape[1]

            masks_list.append(msg)

        return masks_list

    def parse_keypoints(self, results: Results) -> List[KeyPoint2DArray]:

        keypoints_list = []

        points: Keypoints
        for points in results.keypoints:

            msg_array = KeyPoint2DArray()

            if points.conf is None:
                continue

            for kp_id, (p, conf) in enumerate(zip(points.xy[0], points.conf[0])):

                if conf >= self.threshold:
                    msg = KeyPoint2D()

                    msg.id = kp_id + 1
                    msg.point.x = float(p[0])
                    msg.point.y = float(p[1])
                    msg.score = float(conf)

                    msg_array.data.append(msg)

            keypoints_list.append(msg_array)

        return keypoints_list

    def image_cb(self, msg: Image) -> None:

        if self.enable:

            # convert image + predict
            cv_image = self.cv_bridge.imgmsg_to_cv2(
                msg, desired_encoding=self.yolo_encoding
            )
            results = self.predict(cv_image)
            results: Results = results[0].cpu()

            if results.boxes or results.obb:
                hypothesis = self.parse_hypothesis(results)
                boxes = self.parse_boxes(results)

            if results.masks:
                masks = self.parse_masks(results)

            if results.keypoints:
                keypoints = self.parse_keypoints(results)

            # create detection msgs
            detections_msg = DetectionArray()

            for i in range(len(results)):

                aux_msg = Detection()

                if (results.boxes or results.obb) and hypothesis and boxes:
                    aux_msg.class_id = hypothesis[i]["class_id"]
                    aux_msg.class_name = hypothesis[i]["class_name"]
                    aux_msg.score = hypothesis[i]["score"]

                    aux_msg.bbox = boxes[i]

                if results.masks and masks:
                    aux_msg.mask = masks[i]

                if results.keypoints and keypoints:
                    aux_msg.keypoints = keypoints[i]

                detections_msg.detections.append(aux_msg)

            # publish detections
            detections_msg.header = msg.header
            self._pub.publish(detections_msg)

            del results
            del cv_image

    def set_classes_cb(
        self,
        req: SetClasses.Request,
        res: SetClasses.Response,
    ) -> SetClasses.Response:
        self.get_logger().info(f"Setting classes: {req.classes}")
        for model in self.models:
            model.set_classes(req.classes)
        self.get_logger().info(f"New classes: {self.yolo.names}")
        return res


def main():
    rclpy.init()
    node = YoloNode()
    node.trigger_configure()
    node.trigger_activate()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
