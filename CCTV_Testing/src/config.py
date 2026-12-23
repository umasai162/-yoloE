"""Configuration, paths, and default constants for CCTV Detection Testing."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOADS_DIR = BASE_DIR / "uploads"
RESULTS_DIR = BASE_DIR / "results"
YOLOE_RESULTS_DIR = RESULTS_DIR / "yoloe"
YOLO_WORLD_RESULTS_DIR = RESULTS_DIR / "yolo_world"
COMPARISON_RESULTS_DIR = RESULTS_DIR / "comparison"
VIDEO_RESULTS_DIR = RESULTS_DIR / "videos"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"

ALL_DIRS = [
    UPLOADS_DIR,
    RESULTS_DIR,
    YOLOE_RESULTS_DIR,
    YOLO_WORLD_RESULTS_DIR,
    COMPARISON_RESULTS_DIR,
    VIDEO_RESULTS_DIR,
    REPORTS_DIR,
    MODELS_DIR,
]

DEFAULT_PROMPTS: list[str] = [
    "Cargo truck",
    "Truck covered with tarpaulin",
    "Person",
    "Coal stockpile",
    "Cloud of dust",
    "Industrial smoke",
    "Water spray",
    "Person wearing safety helmet",
    "Person without safety helmet",
    "Loaded cargo truck",
]

YOLOE_CHECKPOINTS: dict[str, dict[str, object]] = {
    "yoloe-11s-seg.pt": {
        "label": "YOLOE-11s-seg (Recommended CPU, text prompts + segmentation)",
        "supports_segmentation": True,
    },
    "yoloe-v8s-seg.pt": {
        "label": "YOLOE-v8s-seg (CPU-friendly, text prompts + segmentation)",
        "supports_segmentation": True,
    },
    "yoloe-11m-seg.pt": {
        "label": "YOLOE-11m-seg (Medium, slower on CPU, text prompts + segmentation)",
        "supports_segmentation": True,
    },
}

YOLO_WORLD_CHECKPOINTS: dict[str, dict[str, object]] = {
    "yolov8s-worldv2.pt": {
        "label": "YOLOv8s-Worldv2 (Recommended CPU, bounding boxes)",
        "supports_segmentation": False,
    },
    "yolov8s-world.pt": {
        "label": "YOLOv8s-World (CPU-friendly, bounding boxes)",
        "supports_segmentation": False,
    },
    "yolov8m-worldv2.pt": {
        "label": "YOLOv8m-Worldv2 (Medium, slower on CPU, bounding boxes)",
        "supports_segmentation": False,
    },
}

SUPPORTED_IMAGE_EXTENSIONS = ("jpg", "jpeg", "png")
SUPPORTED_VIDEO_EXTENSIONS = ("mp4", "avi")
IMAGE_SIZES = [320, 416, 512, 640, 800, 1024, 1280]
TRUCK_PROMPTS = ("cargo truck", "lorry", "truck covered with tarpaulin")


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for directory in ALL_DIRS:
        directory.mkdir(parents=True, exist_ok=True)
