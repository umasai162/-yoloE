"""Image inference, annotation rendering, and resource telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time

import cv2
import numpy as np
import psutil

from src.config import TRUCK_PROMPTS
from src.model_manager import ManagedModel


@dataclass
class DetectionRecord:
    """Single object detection record for tables and CSV export."""

    filename: str
    model_name: str
    detected_class: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    processing_time_s: float
    frame_index: int | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "filename": self.filename,
            "model_name": self.model_name,
            "detected_class": self.detected_class,
            "confidence": round(self.confidence, 4),
            "bbox_x1": round(self.x1, 1),
            "bbox_y1": round(self.y1, 1),
            "bbox_x2": round(self.x2, 1),
            "bbox_y2": round(self.y2, 1),
            "bbox_coords": f"[{self.x1:.1f}, {self.y1:.1f}, {self.x2:.1f}, {self.y2:.1f}]",
            "processing_time_s": round(self.processing_time_s, 4),
            "frame_index": self.frame_index if self.frame_index is not None else "",
        }


@dataclass
class InferenceResult:
    """Complete inference output for one image or frame."""

    model_name: str
    checkpoint_name: str
    annotated_image_rgb: np.ndarray
    detections: list[DetectionRecord] = field(default_factory=list)
    processing_time_s: float = 0.0
    has_masks: bool = False
    cpu_percent: float = 0.0
    memory_mb: float = 0.0


def run_image_inference(
    managed_model: ManagedModel,
    image_rgb: np.ndarray,
    prompts: list[str],
    conf: float = 0.25,
    imgsz: int = 640,
    enable_segmentation: bool = True,
    filename: str = "image.jpg",
    device: str = "cpu",
    frame_index: int | None = None,
    iou: float = 0.50,
) -> InferenceResult:
    """Run open-vocabulary inference on an RGB numpy image on CPU by default."""
    process = psutil.Process()
    process.cpu_percent(interval=None)

    try:
        managed_model.set_prompts(prompts)
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        start_t = time.perf_counter()
        results = managed_model.model.predict(
            source=image_bgr,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device=device,
            # The truck preset uses alternative labels for the same vehicle.
            agnostic_nms=tuple(prompts) == TRUCK_PROMPTS,
            verbose=False,
        )
        elapsed_s = time.perf_counter() - start_t
    except MemoryError as exc:
        raise RuntimeError(
            "Out of memory during CPU inference. Try reducing the image size (e.g., 416 or 512) "
            "or closing other memory-intensive applications."
        ) from exc
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            raise RuntimeError(
                "Out of memory during CPU inference. Try reducing the image size (e.g., 416 or 512)."
            ) from exc
        raise

    cpu_pct = psutil.cpu_percent(interval=None)
    mem_mb = process.memory_info().rss / (1024 * 1024)

    result = results[0]
    show_masks = bool(enable_segmentation and managed_model.supports_segmentation and result.masks is not None)
    annotated_bgr = result.plot(
        boxes=True,
        masks=show_masks,
        labels=True,
        conf=True,
    )
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    detections: list[DetectionRecord] = []
    names = result.names
    if result.boxes is not None and len(result.boxes) > 0:
        xyxy_arr = result.boxes.xyxy.cpu().numpy()
        conf_arr = result.boxes.conf.cpu().numpy()
        cls_arr = result.boxes.cls.cpu().numpy().astype(int)
        for box, score, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
            class_name = names.get(int(cls_id), str(cls_id)) if isinstance(names, dict) else str(names[int(cls_id)])
            detections.append(
                DetectionRecord(
                    filename=filename,
                    model_name=managed_model.model_type,
                    detected_class=class_name,
                    confidence=float(score),
                    x1=float(box[0]),
                    y1=float(box[1]),
                    x2=float(box[2]),
                    y2=float(box[3]),
                    processing_time_s=elapsed_s,
                    frame_index=frame_index,
                )
            )

    return InferenceResult(
        model_name=managed_model.model_type,
        checkpoint_name=managed_model.checkpoint_name,
        annotated_image_rgb=annotated_rgb,
        detections=detections,
        processing_time_s=elapsed_s,
        has_masks=show_masks,
        cpu_percent=cpu_pct,
        memory_mb=mem_mb,
    )


def save_annotated_image(image_rgb: np.ndarray, output_path: Path) -> Path:
    """Save an RGB numpy image to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), image_bgr)
    return output_path
