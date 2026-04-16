"""
CSV logging module for detection events.
"""

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from src.detector import Detection


class EventLogger:
    """Write detection events to CSV and save a JSON run summary."""

    def __init__(self, log_directory: Path, run_id: str) -> None:
        self.log_directory = log_directory
        self.log_directory.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id

        self.csv_log_path = self.log_directory / f"detections_{self.run_id}.csv"
        self.summary_log_path = self.log_directory / f"run_summary_{self.run_id}.json"
        self._csv_file = self.csv_log_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(
            self._csv_file,
            fieldnames=[
                "timestamp",
                "frame_index",
                "class_name",
                "confidence",
                "source_type",
                "source_name",
                "x1",
                "y1",
                "x2",
                "y2",
            ],
        )
        self._writer.writeheader()
        self._csv_file.flush()

    def close(self) -> None:
        """Close the CSV file handle cleanly."""
        if not self._csv_file.closed:
            self._csv_file.close()

    def log_detections(
        self,
        detections: list[Detection],
        frame_index: int,
        source_type: str,
        source_name: str,
    ) -> None:
        """Append one CSV row for each detection in the current frame."""
        if not detections:
            return

        timestamp = datetime.now().isoformat(timespec="milliseconds")

        for detection in detections:
            x1, y1, x2, y2 = detection.box
            self._writer.writerow(
                {
                    "timestamp": timestamp,
                    "frame_index": frame_index,
                    "class_name": detection.class_name,
                    "confidence": f"{detection.confidence:.4f}",
                    "source_type": source_type,
                    "source_name": source_name,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )
        self._csv_file.flush()

    def save_summary(self, summary_data: dict[str, Any]) -> Path:
        """Save the final run summary to a JSON file."""
        with self.summary_log_path.open("w", encoding="utf-8") as summary_file:
            json.dump(summary_data, summary_file, indent=2)
        return self.summary_log_path
