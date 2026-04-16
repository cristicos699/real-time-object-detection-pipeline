"""
Utility helpers for the application.
"""

from pathlib import Path
from time import perf_counter

from src.detector import Detection


def open_video_source(source_value: str) -> int | str:
    """
    Convert the source value into either a webcam index or a file path.

    Examples:
    - "0" becomes webcam index 0
    - "sample_videos/demo.mp4" stays a file path
    """
    if source_value.isdigit():
        return int(source_value)
    return source_value


def get_source_type(source_value: str) -> str:
    """Return a clean source type label for logging."""
    if source_value.isdigit():
        return "webcam"
    return "video"


def validate_video_source(source_value: str) -> None:
    """Validate the source before OpenCV tries to open it."""
    if source_value.isdigit():
        return

    video_path = Path(source_value)
    if not video_path.exists():
        raise FileNotFoundError(
            f"Video file not found: {video_path}\n"
            "Check the path and make sure the file exists before running the app."
        )

    if not video_path.is_file():
        raise FileNotFoundError(
            f"Video source is not a file: {video_path}\n"
            "Provide a valid video file path such as 'sample_videos/example.mp4'."
        )


def format_source_name(source_value: str) -> str:
    """Create a clean source label for the overlay and logs."""
    if source_value.isdigit():
        return f"webcam_{source_value}"
    return source_value


def get_fps(previous_time: float | None) -> tuple[float, float]:
    """Calculate FPS using the current and previous frame times."""
    current_time = perf_counter()

    if previous_time is None:
        return 0.0, current_time

    elapsed_time = current_time - previous_time
    fps = 1.0 / elapsed_time if elapsed_time > 0 else 0.0
    return fps, current_time


def draw_detections(frame, detections: list[Detection]) -> None:
    """Draw detection boxes and labels directly on the frame."""
    import cv2

    for detection in detections:
        x1, y1, x2, y2 = detection.box
        label_text = f"{detection.class_name} {detection.confidence:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            label_text,
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )


def create_info_overlay(
    fps: float,
    source_name: str,
    source_type: str,
    detection_count: int,
    detector_name: str,
    frame_index: int,
) -> list[str]:
    """Create the lines of status text shown on the video frame."""
    return [
        f"FPS: {fps:.2f}",
        f"Source: {source_type} ({source_name})",
        f"Frame: {frame_index}",
        f"Detections: {detection_count}",
        f"Model: {detector_name}",
        "Press 'q' to quit",
    ]


def format_run_summary(summary_data: dict) -> list[str]:
    """Format the final summary for a clean console printout."""
    detections_by_class = summary_data.get("detections_by_class", {})
    class_summary = ", ".join(
        f"{class_name}: {count}" for class_name, count in detections_by_class.items()
    )

    if not class_summary:
        class_summary = "No detections recorded"

    return [
        "Run summary:",
        f"  Source used: {summary_data['source_type']} ({summary_data['source_used']})",
        f"  Total frames processed: {summary_data['total_frames_processed']}",
        f"  Total detections: {summary_data['total_detections']}",
        f"  Detections by class: {class_summary}",
        f"  Average FPS: {summary_data['average_fps']}",
    ]
