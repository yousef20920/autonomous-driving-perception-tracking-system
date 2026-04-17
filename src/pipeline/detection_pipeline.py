from __future__ import annotations

import time
from pathlib import Path

import cv2

from src.detection.yolo_detector import YOLODetector
from src.utils.config import AppConfig
from src.visualization.annotator import DetectionAnnotator


class VideoDetectionPipeline:
    def __init__(
        self,
        config: AppConfig,
        detector: YOLODetector,
        annotator: DetectionAnnotator,
    ) -> None:
        self.config = config
        self.detector = detector
        self.annotator = annotator

    def run(self) -> dict[str, float | int | str | None]:
        capture = cv2.VideoCapture(self.config.input_path)
        if not capture.isOpened():
            raise RuntimeError(f"Could not open input video: {self.config.input_path}")

        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer = self._build_writer(fps, frame_width, frame_height)
        frames_processed = 0
        started_at = time.perf_counter()

        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                detections = (
                    self.detector.track(frame)
                    if self.config.tracking_enabled
                    else self.detector.infer(frame)
                )
                annotated_frame = self.annotator.draw(frame, detections)

                if writer is not None:
                    writer.write(annotated_frame)

                if self.config.display:
                    cv2.imshow(self.config.window_name, annotated_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break

                frames_processed += 1
        finally:
            capture.release()
            if writer is not None:
                writer.release()
            if self.config.display:
                cv2.destroyAllWindows()

        elapsed_seconds = time.perf_counter() - started_at
        effective_fps = frames_processed / elapsed_seconds if elapsed_seconds > 0 else 0.0

        return {
            "frames_processed": frames_processed,
            "elapsed_seconds": elapsed_seconds,
            "fps": effective_fps,
            "output_path": self.config.output_path if self.config.save_output else None,
        }

    def _build_writer(
        self,
        fps: float,
        frame_width: int,
        frame_height: int,
    ) -> cv2.VideoWriter | None:
        if not self.config.save_output:
            return None

        if not self.config.output_path:
            raise ValueError("save_output is enabled but no output_path was provided.")

        output_path = Path(self.config.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*self.config.codec),
            fps,
            (frame_width, frame_height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not create output video: {output_path}")
        return writer
