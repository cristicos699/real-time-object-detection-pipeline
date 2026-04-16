"""
Detection module for the first real YOLO-based PC version.

This version uses Ultralytics YOLO directly with a pretrained `yolov8n.pt`
model. The detector class stays separate from the rest of the application so
we can swap it later for an ONNX or Jetson-optimized backend.
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Detection:
    """Represents one detected object in the current frame."""

    class_id: int
    class_name: str
    confidence: float
    box: tuple[int, int, int, int]


class ObjectDetector:
    """
    Run object detection using a pretrained YOLOv8 Nano model.

    First PC version:
    - Uses Ultralytics YOLO directly
    - Defaults to CPU for stable laptop testing

    Future deployment step:
    - Replace this backend with ONNX or Jetson/TensorRT inference later
    """

    def __init__(
        self,
        model_path: Path,
        confidence_threshold: float = 0.4,
        device: str = "cpu",
    ) -> None:
        try:
            from ultralytics import YOLO
        except ModuleNotFoundError as error:
            raise ModuleNotFoundError(
                "Ultralytics is not installed yet. Run 'pip install -r requirements.txt' first."
            ) from error

        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.device = device
        self.detector_name = "YOLOv8n PT (Ultralytics)"
        self.model_name = model_path.name if model_path.name else "yolov8n.pt"

        model_source = self._resolve_model_source()
        try:
            self.model = YOLO(model_source)
        except Exception as error:
            raise RuntimeError(
                "Could not load the YOLO model. If you are using the default model, "
                "place 'yolov8n.pt' in the 'models' folder or allow Ultralytics to "
                "download it on first run."
            ) from error
        self.class_names = self.model.names

    def _resolve_model_source(self) -> str:
        """
        Decide which model path to load.

        If `models/yolov8n.pt` exists, we use it directly.
        If it does not exist and the requested filename is `yolov8n.pt`, we
        fall back to the Ultralytics model name so it can be downloaded
        automatically on first run.
        """
        if self.model_path.exists():
            return str(self.model_path)

        if self.model_path.name == "yolov8n.pt":
            return "yolov8n.pt"

        raise FileNotFoundError(
            f"Model file not found: {self.model_path}\n"
            "Place 'yolov8n.pt' inside the 'models' folder or use a valid model path."
        )

    def detect(self, frame) -> list[Detection]:
        """Run detection on one frame and return parsed detection objects."""
        results = self.model.predict(
            source=frame,
            conf=self.confidence_threshold,
            device=self.device,
            verbose=False,
        )

        if not results:
            return []

        result = results[0]
        detections: list[Detection] = []

        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            class_name = self._get_class_name(class_id)

            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    box=(int(x1), int(y1), int(x2), int(y2)),
                )
            )

        return detections

    def _get_class_name(self, class_id: int) -> str:
        """Translate a class id into a readable class name."""
        if isinstance(self.class_names, dict):
            return self.class_names.get(class_id, f"class_{class_id}")

        if 0 <= class_id < len(self.class_names):
            return self.class_names[class_id]

        return f"class_{class_id}"
