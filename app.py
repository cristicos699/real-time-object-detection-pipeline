"""
Main application entry point for real-time object detection.

This version uses a real pretrained YOLOv8 Nano model through Ultralytics
while keeping the project structure simple, modular, and easy to explain in a
portfolio.
"""

from argparse import ArgumentParser, Namespace
from datetime import datetime
from pathlib import Path

from src.detector import ObjectDetector
from src.logger import EventLogger
from src.run_summary import RunSummaryTracker
from src.utils import (
    create_info_overlay,
    draw_detections,
    format_source_name,
    format_run_summary,
    get_fps,
    get_source_type,
    open_video_source,
    validate_video_source,
)


def parse_arguments() -> Namespace:
    """Create and parse command-line arguments."""
    parser = ArgumentParser(
        description="Real-time object detection with YOLOv8, CSV logging, and FPS display."
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Video source. Use 0 for webcam or provide a path to a video file.",
    )
    parser.add_argument(
        "--model",
        default="models/yolov8n.pt",
        help="Path to the YOLO model file. Default: models/yolov8n.pt",
    )
    parser.add_argument(
        "--conf-thres",
        type=float,
        default=0.4,
        help="Confidence threshold used to keep detections. Default: 0.4",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Inference device for Ultralytics YOLO. Default: cpu",
    )
    return parser.parse_args()


def main() -> None:
    """Run the real-time detection loop."""
    args = parse_arguments()

    try:
        import cv2
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "OpenCV is not installed yet. Run 'pip install -r requirements.txt' first."
        ) from error

    validate_video_source(args.source)

    source = open_video_source(args.source)
    source_type = get_source_type(args.source)
    source_name = format_source_name(args.source)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    detector = ObjectDetector(
        model_path=Path(args.model),
        confidence_threshold=args.conf_thres,
        device=args.device,
    )
    capture = cv2.VideoCapture(source)

    if not capture.isOpened():
        if source_type == "webcam":
            raise RuntimeError(
                f"Could not open webcam index {args.source}.\n"
                "Make sure a webcam is connected, not being used by another app, "
                "and that the correct camera index was selected."
            )
        raise RuntimeError(
            f"Could not open video file: {args.source}\n"
            "Check that the file is readable and not locked by another application."
        )

    logger = EventLogger(log_directory=Path("logs"), run_id=run_id)
    summary_tracker = RunSummaryTracker(
        source_type=source_type,
        source_name=source_name,
        model_name=detector.model_name,
    )

    previous_time = None
    frame_index = 0

    try:
        while True:
            success, frame = capture.read()
            if not success:
                print("Video stream ended or the frame could not be read.")
                break

            frame_index += 1
            detections = detector.detect(frame)
            logger.log_detections(
                detections=detections,
                frame_index=frame_index,
                source_type=source_type,
                source_name=source_name,
            )

            fps, previous_time = get_fps(previous_time)
            summary_tracker.update(detections=detections, fps=fps)
            draw_detections(frame, detections)

            info_lines = create_info_overlay(
                fps=fps,
                source_name=source_name,
                source_type=source_type,
                detection_count=len(detections),
                detector_name=detector.detector_name,
                frame_index=frame_index,
            )

            for index, line in enumerate(info_lines):
                y_position = 30 + (index * 25)
                cv2.putText(
                    frame,
                    line,
                    (10, y_position),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                )

            cv2.imshow("Real-Time Object Detection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("Closing application because 'q' was pressed.")
                break

    finally:
        capture.release()
        cv2.destroyAllWindows()
        summary_data = summary_tracker.build_summary()
        summary_path = logger.save_summary(summary_data)
        logger.close()

    for line in format_run_summary(summary_data):
        print(line)

    print(f"CSV log saved to: {logger.csv_log_path}")
    print(f"Run summary saved to: {summary_path}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ModuleNotFoundError, RuntimeError) as error:
        raise SystemExit(f"\nError: {error}")
