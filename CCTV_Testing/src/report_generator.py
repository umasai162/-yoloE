"""CSV report generation and DataFrame conversion."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config import REPORTS_DIR, ensure_directories
from src.inference import DetectionRecord

REPORT_COLUMNS = [
    "filename",
    "model_name",
    "detected_class",
    "confidence",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "bbox_coords",
    "processing_time_s",
    "frame_index",
]


def records_to_dataframe(records: list[DetectionRecord]) -> pd.DataFrame:
    """Convert detection records to a standardized Pandas DataFrame."""
    if not records:
        return pd.DataFrame(columns=REPORT_COLUMNS)
    return pd.DataFrame([r.to_dict() for r in records], columns=REPORT_COLUMNS)


def save_csv_report(records: list[DetectionRecord], prefix: str = "cctv_detection_report") -> Path:
    """Save detection records to a timestamped CSV file in CCTV_Testing/reports/."""
    ensure_directories()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = REPORTS_DIR / f"{prefix}_{timestamp}.csv"
    df = records_to_dataframe(records)
    df.to_csv(output_path, index=False)
    return output_path
