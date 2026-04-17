from __future__ import annotations

import cv2

from src.detection.yolo_detector import Detection


class DetectionAnnotator:
    def __init__(self) -> None:
        self.palette = {
            "person": (0, 255, 255),
            "bicycle": (255, 255, 0),
            "car": (0, 255, 0),
            "motorcycle": (255, 0, 0),
            "bus": (0, 165, 255),
            "truck": (255, 0, 255),
        }

    def draw(self, frame, detections: list[Detection]):
        annotated = frame.copy()
        for detection in detections:
            color = self.palette.get(detection.class_name, (255, 255, 255))
            cv2.rectangle(
                annotated,
                (detection.x1, detection.y1),
                (detection.x2, detection.y2),
                color,
                2,
            )

            label = f"{detection.class_name} {detection.confidence:.2f}"
            text_origin = (detection.x1, max(detection.y1 - 10, 20))
            cv2.putText(
                annotated,
                label,
                text_origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

        return annotated

