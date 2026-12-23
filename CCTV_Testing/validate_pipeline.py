"""End-to-end validation script for YOLOE vs YOLO-World CCTV Testing Application."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
from ultralytics.utils import ASSETS

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.comparison import compare_results, create_side_by_side_image
from src.config import (
    COMPARISON_RESULTS_DIR,
    DEFAULT_PROMPTS,
    UPLOADS_DIR,
    VIDEO_RESULTS_DIR,
    YOLO_WORLD_RESULTS_DIR,
    YOLOE_RESULTS_DIR,
    ensure_directories,
)
from src.inference import run_image_inference, save_annotated_image
from src.model_manager import load_yolo_world_model, load_yoloe_model
from src.report_generator import save_csv_report
from src.video_processor import process_video_stream


def main() -> None:
    ensure_directories()

    # Use Ultralytics bundled sample image (bus.jpg has bus + persons)
    sample_img_path = Path(ASSETS) / "bus.jpg"
    if not sample_img_path.exists():
        raise FileNotFoundError(f"Sample image not found at {sample_img_path}")

    img_bgr = cv2.imread(str(sample_img_path))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    print(f"[INFO] Loaded test image: {sample_img_path.name} ({img_rgb.shape})")

    # 1. Test YOLOE independently
    print("\n--- 1. Testing YOLOE (yoloe-11s-seg.pt) on CPU ---")
    yoloe_model = load_yoloe_model("yoloe-11s-seg.pt")
    yoloe_res = run_image_inference(
        managed_model=yoloe_model,
        image_rgb=img_rgb,
        prompts=DEFAULT_PROMPTS,
        conf=0.25,
        imgsz=640,
        enable_segmentation=True,
        filename=sample_img_path.name,
        device="cpu",
    )
    ye_out = save_annotated_image(yoloe_res.annotated_image_rgb, YOLOE_RESULTS_DIR / f"val_yoloe_{sample_img_path.name}")
    print(
        f"[OK] YOLOE: {len(yoloe_res.detections)} detections | masks={yoloe_res.has_masks} | "
        f"time={yoloe_res.processing_time_s:.3f}s | CPU={yoloe_res.cpu_percent:.1f}% | RAM={yoloe_res.memory_mb:.1f} MB"
    )
    print(f"[OK] Saved YOLOE image: {ye_out}")

    # 2. Test YOLO-World independently
    print("\n--- 2. Testing YOLO-World (yolov8s-worldv2.pt) on CPU ---")
    yw_model = load_yolo_world_model("yolov8s-worldv2.pt")
    yw_res = run_image_inference(
        managed_model=yw_model,
        image_rgb=img_rgb,
        prompts=DEFAULT_PROMPTS,
        conf=0.25,
        imgsz=640,
        enable_segmentation=False,
        filename=sample_img_path.name,
        device="cpu",
    )
    yw_out = save_annotated_image(yw_res.annotated_image_rgb, YOLO_WORLD_RESULTS_DIR / f"val_yw_{sample_img_path.name}")
    print(
        f"[OK] YOLO-World: {len(yw_res.detections)} detections | "
        f"time={yw_res.processing_time_s:.3f}s | CPU={yw_res.cpu_percent:.1f}% | RAM={yw_res.memory_mb:.1f} MB"
    )
    print(f"[OK] Saved YOLO-World image: {yw_out}")

    # 3. Compare both models on the same image
    print("\n--- 3. Comparing YOLOE vs YOLO-World ---")
    summary = compare_results(yoloe_res, yw_res)
    comp_img = create_side_by_side_image(yoloe_res.annotated_image_rgb, yw_res.annotated_image_rgb)
    comp_out = save_annotated_image(comp_img, COMPARISON_RESULTS_DIR / f"val_compare_{sample_img_path.name}")
    print(f"[OK] Both detected: {summary.classes_both}")
    print(f"[OK] Only YOLOE: {summary.classes_only_yoloe}")
    print(f"[OK] Only YOLO-World: {summary.classes_only_yolo_world}")
    print(f"[OK] Saved comparison image: {comp_out}")

    # 4. Test custom text prompts
    print("\n--- 4. Testing custom text prompts ---")
    custom_prompts = ["Bus", "Person", "Wheel"]
    ye_custom = run_image_inference(
        managed_model=yoloe_model,
        image_rgb=img_rgb,
        prompts=custom_prompts,
        conf=0.25,
        imgsz=640,
        enable_segmentation=True,
        filename=sample_img_path.name,
        device="cpu",
    )
    yw_custom = run_image_inference(
        managed_model=yw_model,
        image_rgb=img_rgb,
        prompts=custom_prompts,
        conf=0.25,
        imgsz=640,
        enable_segmentation=False,
        filename=sample_img_path.name,
        device="cpu",
    )
    print(
        f"[OK] Custom prompts {custom_prompts} -> "
        f"YOLOE: {len(ye_custom.detections)} detections, YOLO-World: {len(yw_custom.detections)} detections"
    )

    # 5. Test short CCTV video streaming pipeline
    print("\n--- 5. Testing short video pipeline ---")
    test_vid_path = UPLOADS_DIR / "val_short_cctv.mp4"
    h, w = img_bgr.shape[:2]
    writer = cv2.VideoWriter(str(test_vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    for _ in range(10):
        writer.write(img_bgr)
    writer.release()

    out_vid_path = VIDEO_RESULTS_DIR / "val_annotated_cctv.mp4"
    vid_records = []
    sampled = 0
    for update in process_video_stream(
        video_path=test_vid_path,
        output_video_path=out_vid_path,
        prompts=custom_prompts,
        yoloe_model=yoloe_model,
        yolo_world_model=yw_model,
        conf=0.25,
        imgsz=416,
        frame_interval=5,
        enable_segmentation=True,
        device="cpu",
    ):
        sampled = update.sampled_frames_processed
        vid_records.extend(update.detections)

    assert out_vid_path.exists() and out_vid_path.stat().st_size > 0, "Output video not created!"
    print(f"[OK] Processed {sampled} sampled frames -> {out_vid_path} ({out_vid_path.stat().st_size} bytes)")

    # 6. Verify CSV export
    print("\n--- 6. Verifying CSV report export ---")
    all_records = yoloe_res.detections + yw_res.detections + vid_records
    csv_path = save_csv_report(all_records, prefix="validation_report")
    assert csv_path.exists() and csv_path.stat().st_size > 0, "CSV report not created!"
    print(f"[OK] Saved CSV report: {csv_path} ({len(all_records)} rows)")

    print("\n=== ALL VALIDATION CHECKS PASSED ===")


if __name__ == "__main__":
    main()
