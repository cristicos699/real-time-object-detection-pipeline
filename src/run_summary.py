"""
Run summary helpers.

This module collects run-level statistics and converts them into a clean JSON
summary for portfolio demos and later performance comparisons.
"""

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime

from src.detector import Detection


@dataclass
class RunSummaryTracker:
    """Collect and format run statistics while the app is processing frames."""

    source_type: str
    source_name: str
    model_name: str
    started_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    total_frames_processed: int = 0
    total_detections: int = 0
    detections_by_class: Counter = field(default_factory=Counter)
    fps_sum: float = 0.0
    fps_samples: int = 0

    def update(self, detections: list[Detection], fps: float) -> None:
        """Update the running summary after one processed frame."""
        self.total_frames_processed += 1
        self.total_detections += len(detections)

        for detection in detections:
            self.detections_by_class[detection.class_name] += 1

        if fps > 0:
            self.fps_sum += fps
            self.fps_samples += 1

    def build_summary(self) -> dict:
        """Return the final summary in a JSON-friendly format."""
        average_fps = self.fps_sum / self.fps_samples if self.fps_samples else 0.0

        return {
            "started_at": self.started_at,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "source_used": self.source_name,
            "source_type": self.source_type,
            "model_name": self.model_name,
            "total_frames_processed": self.total_frames_processed,
            "total_detections": self.total_detections,
            "detections_by_class": dict(sorted(self.detections_by_class.items())),
            "average_fps": round(average_fps, 2),
        }
