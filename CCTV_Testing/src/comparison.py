"""Comparison utilities for YOLOE vs YOLO-World detections."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

from src.inference import InferenceResult


@dataclass
class ComparisonSummary:
    """Structured comparison between YOLOE and YOLO-World on the same input."""

    yoloe_count: int
    yolo_world_count: int
    yoloe_avg_conf: float
    yolo_world_avg_conf: float
    yoloe_time_s: float
    yolo_world_time_s: float
    classes_both: list[str]
    classes_only_yoloe: list[str]
    classes_only_yolo_world: list[str]
    per_class_df: pd.DataFrame


def compare_results(
    yoloe_result: InferenceResult,
    yolo_world_result: InferenceResult,
) -> ComparisonSummary:
    """Compare YOLOE and YOLO-World outputs without claiming ground-truth accuracy."""
    yoloe_classes = [d.detected_class for d in yoloe_result.detections]
    yw_classes = [d.detected_class for d in yolo_world_result.detections]

    yoloe_set = set(yoloe_classes)
    yw_set = set(yw_classes)

    classes_both = sorted(yoloe_set & yw_set)
    classes_only_yoloe = sorted(yoloe_set - yw_set)
    classes_only_yolo_world = sorted(yw_set - yoloe_set)

    yoloe_counts = Counter(yoloe_classes)
    yw_counts = Counter(yw_classes)
    all_detected_classes = sorted(yoloe_set | yw_set)

    rows = []
    for cls_name in all_detected_classes:
        ye_confs = [d.confidence for d in yoloe_result.detections if d.detected_class == cls_name]
        yw_confs = [d.confidence for d in yolo_world_result.detections if d.detected_class == cls_name]
        rows.append(
            {
                "Class": cls_name,
                "YOLOE Count": yoloe_counts.get(cls_name, 0),
                "YOLO-World Count": yw_counts.get(cls_name, 0),
                "YOLOE Avg Conf": round(float(np.mean(ye_confs)), 4) if ye_confs else 0.0,
                "YOLO-World Avg Conf": round(float(np.mean(yw_confs)), 4) if yw_confs else 0.0,
            }
        )

    per_class_df = pd.DataFrame(
        rows,
        columns=["Class", "YOLOE Count", "YOLO-World Count", "YOLOE Avg Conf", "YOLO-World Avg Conf"],
    )

    yoloe_avg_conf = (
        float(np.mean([d.confidence for d in yoloe_result.detections]))
        if yoloe_result.detections
        else 0.0
    )
    yw_avg_conf = (
        float(np.mean([d.confidence for d in yolo_world_result.detections]))
        if yolo_world_result.detections
        else 0.0
    )

    return ComparisonSummary(
        yoloe_count=len(yoloe_result.detections),
        yolo_world_count=len(yolo_world_result.detections),
        yoloe_avg_conf=round(yoloe_avg_conf, 4),
        yolo_world_avg_conf=round(yw_avg_conf, 4),
        yoloe_time_s=round(yoloe_result.processing_time_s, 4),
        yolo_world_time_s=round(yolo_world_result.processing_time_s, 4),
        classes_both=classes_both,
        classes_only_yoloe=classes_only_yoloe,
        classes_only_yolo_world=classes_only_yolo_world,
        per_class_df=per_class_df,
    )


def create_side_by_side_image(
    yoloe_rgb: np.ndarray,
    yolo_world_rgb: np.ndarray,
    label_left: str = "YOLOE",
    label_right: str = "YOLO-World",
) -> np.ndarray:
    """Create a labeled side-by-side RGB comparison image."""
    h1, w1 = yoloe_rgb.shape[:2]
    h2, w2 = yolo_world_rgb.shape[:2]
    target_h = min(h1, h2)

    if h1 != target_h:
        yoloe_rgb = cv2.resize(yoloe_rgb, (int(w1 * target_h / h1), target_h))
    if h2 != target_h:
        yolo_world_rgb = cv2.resize(yolo_world_rgb, (int(w2 * target_h / h2), target_h))

    banner_h = 36
    left_banner = np.full((banner_h, yoloe_rgb.shape[1], 3), 24, dtype=np.uint8)
    right_banner = np.full((banner_h, yolo_world_rgb.shape[1], 3), 24, dtype=np.uint8)

    cv2.putText(
        left_banner,
        label_left,
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        right_banner,
        label_right,
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    left_panel = np.vstack([left_banner, yoloe_rgb])
    right_panel = np.vstack([right_banner, yolo_world_rgb])
    divider = np.full((left_panel.shape[0], 6, 3), 200, dtype=np.uint8)
    return np.hstack([left_panel, divider, right_panel])
