from __future__ import annotations

from dataclasses import dataclass

from ultralytics import YOLO

from src.utils.config import AppConfig


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int


class YOLODetector:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.allowed_classes = set(config.classes)
        self.model = YOLO(config.model_path)

    def infer(self, frame) -> list[Detection]:
        results = self.model.predict(
            source=frame,
            conf=self.config.confidence_threshold,
            iou=self.config.iou_threshold,
            imgsz=self.config.image_size,
            device=self.config.device,
            verbose=False,
        )

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        detections: list[Detection] = []
        names = result.names

        xyxy = boxes.xyxy.cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        class_ids = boxes.cls.cpu().tolist()

        for coords, confidence, class_id in zip(xyxy, confidences, class_ids):
            class_index = int(class_id)
            class_name = names[class_index]
            if class_name not in self.allowed_classes:
                continue

            x1, y1, x2, y2 = (int(value) for value in coords)
            detections.append(
                Detection(
                    class_id=class_index,
                    class_name=class_name,
                    confidence=float(confidence),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )

        return detections

