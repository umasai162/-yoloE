"""Model loading, verification, and prompt caching for YOLOE and YOLO-World."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config import MODELS_DIR, YOLOE_CHECKPOINTS, YOLO_WORLD_CHECKPOINTS, ensure_directories


class ManagedModel:
    """Wrapper around an Ultralytics open-vocabulary model with prompt caching."""

    def __init__(
        self,
        model_type: str,
        checkpoint_name: str,
        model: Any,
        supports_segmentation: bool,
    ) -> None:
        self.model_type = model_type  # "YOLOE" or "YOLO-World"
        self.checkpoint_name = checkpoint_name
        self.model = model
        self.supports_segmentation = supports_segmentation
        self._active_prompts: tuple[str, ...] | None = None

    def set_prompts(self, prompts: list[str]) -> None:
        """Apply custom text prompts, skipping recomputation if unchanged."""
        cleaned = [p.strip() for p in prompts if p and p.strip()]
        if not cleaned:
            raise ValueError("At least one non-empty text prompt is required.")

        prompt_key = tuple(cleaned)
        if self._active_prompts == prompt_key:
            return

        if self.model_type == "YOLOE":
            text_pe = self.model.get_text_pe(cleaned)
            self.model.set_classes(cleaned, text_pe)
        elif self.model_type == "YOLO-World":
            self.model.set_classes(cleaned)
        else:
            raise ValueError(f"Unsupported model_type: {self.model_type}")

        self._active_prompts = prompt_key


def load_yoloe_model(checkpoint_name: str = "yoloe-11s-seg.pt") -> ManagedModel:
    """Load and verify a compatible Ultralytics YOLOE checkpoint into MODELS_DIR."""
    ensure_directories()
    if checkpoint_name not in YOLOE_CHECKPOINTS:
        raise ValueError(
            f"Unsupported YOLOE checkpoint '{checkpoint_name}'. "
            f"Supported options: {', '.join(YOLOE_CHECKPOINTS.keys())}"
        )

    checkpoint_path = Path(MODELS_DIR) / checkpoint_name
    try:
        from ultralytics import YOLOE

        model = YOLOE(str(checkpoint_path))
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load YOLOE checkpoint '{checkpoint_name}' at '{checkpoint_path}'. "
            "Ensure you have internet access for the first download or place the checkpoint "
            f"manually in '{MODELS_DIR}'. Original error: {exc}"
        ) from exc

    supports_seg = bool(YOLOE_CHECKPOINTS[checkpoint_name]["supports_segmentation"])
    return ManagedModel(
        model_type="YOLOE",
        checkpoint_name=checkpoint_name,
        model=model,
        supports_segmentation=supports_seg,
    )


def load_yolo_world_model(checkpoint_name: str = "yolov8s-worldv2.pt") -> ManagedModel:
    """Load and verify a compatible Ultralytics YOLO-World checkpoint into MODELS_DIR."""
    ensure_directories()
    if checkpoint_name not in YOLO_WORLD_CHECKPOINTS:
        raise ValueError(
            f"Unsupported YOLO-World checkpoint '{checkpoint_name}'. "
            f"Supported options: {', '.join(YOLO_WORLD_CHECKPOINTS.keys())}"
        )

    checkpoint_path = Path(MODELS_DIR) / checkpoint_name
    try:
        from ultralytics import YOLOWorld

        model = YOLOWorld(str(checkpoint_path))
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load YOLO-World checkpoint '{checkpoint_name}' at '{checkpoint_path}'. "
            "Ensure you have internet access for the first download or place the checkpoint "
            f"manually in '{MODELS_DIR}'. Original error: {exc}"
        ) from exc

    return ManagedModel(
        model_type="YOLO-World",
        checkpoint_name=checkpoint_name,
        model=model,
        supports_segmentation=False,
    )
