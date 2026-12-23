"""Streaming video frame extraction and inference without loading full videos into RAM."""

from __future__ import annotations

from collections.abc import Callable, Generator
from dataclasses import dataclass
import gc
from pathlib import Path

import cv2
import numpy as np

from src.comparison import create_side_by_side_image
from src.inference import DetectionRecord, run_image_inference
from src.model_manager import ManagedModel


@dataclass
class VideoProgressUpdate:
    """Progress payload yielded after each sampled frame."""

    frame_index: int
    total_frames: int
    sampled_frames_processed: int
    preview_rgb: np.ndarray
    detections: list[DetectionRecord]
    stopped_early: bool = False
    output_video_path: Path | None = None


def process_video_stream(
    video_path: Path,
    output_video_path: Path,
    prompts: list[str],
    yoloe_model: ManagedModel | None = None,
    yolo_world_model: ManagedModel | None = None,
    conf: float = 0.25,
    imgsz: int = 640,
    frame_interval: int = 10,
    enable_segmentation: bool = True,
    device: str = "cpu",
    should_stop: Callable[[], bool] | None = None,
    batch_gc_interval: int = 20,
    iou: float = 0.50,
) -> Generator[VideoProgressUpdate, None, None]:
    """Process a CCTV video frame-by-frame using OpenCV, yielding progress updates."""
    if yoloe_model is None and yolo_world_model is None:
        raise ValueError("At least one model must be provided for video processing.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    out_fps = max(1.0, fps / max(1, frame_interval))

    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    writer: cv2.VideoWriter | None = None

    frame_idx = 0
    sampled_count = 0
    stopped_early = False

    try:
        while True:
            if should_stop is not None and should_stop():
                stopped_early = True
                break

            ret, frame_bgr = cap.read()
            if not ret:
                break

            if frame_idx % max(1, frame_interval) == 0:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frame_detections: list[DetectionRecord] = []

                yoloe_res = None
                yw_res = None

                if yoloe_model is not None:
                    yoloe_res = run_image_inference(
                        managed_model=yoloe_model,
                        image_rgb=frame_rgb,
                        prompts=prompts,
                        conf=conf,
                        iou=iou,
                        imgsz=imgsz,
                        enable_segmentation=enable_segmentation,
                        filename=video_path.name,
                        device=device,
                        frame_index=frame_idx,
                    )
                    frame_detections.extend(yoloe_res.detections)

                if yolo_world_model is not None:
                    yw_res = run_image_inference(
                        managed_model=yolo_world_model,
                        image_rgb=frame_rgb,
                        prompts=prompts,
                        conf=conf,
                        iou=iou,
                        imgsz=imgsz,
                        enable_segmentation=False,
                        filename=video_path.name,
                        device=device,
                        frame_index=frame_idx,
                    )
                    frame_detections.extend(yw_res.detections)

                if yoloe_res is not None and yw_res is not None:
                    out_rgb = create_side_by_side_image(
                        yoloe_res.annotated_image_rgb,
                        yw_res.annotated_image_rgb,
                    )
                elif yoloe_res is not None:
                    out_rgb = yoloe_res.annotated_image_rgb
                else:
                    assert yw_res is not None
                    out_rgb = yw_res.annotated_image_rgb

                if writer is None:
                    h, w = out_rgb.shape[:2]
                    # Prefer browser-playable codecs (H.264 MP4, then VP8 WebM, then mp4v fallback)
                    codec_candidates = [
                        ("avc1", output_video_path.with_suffix(".mp4")),
                        ("H264", output_video_path.with_suffix(".mp4")),
                        ("VP80", output_video_path.with_suffix(".webm")),
                        ("mp4v", output_video_path.with_suffix(".mp4")),
                    ]
                    for codec, candidate_path in codec_candidates:
                        fourcc = cv2.VideoWriter_fourcc(*codec)
                        test_writer = cv2.VideoWriter(str(candidate_path), fourcc, out_fps, (w, h))
                        if test_writer.isOpened():
                            writer = test_writer
                            output_video_path = candidate_path
                            break
                        test_writer.release()
                    if writer is None:
                        raise RuntimeError("Could not initialize OpenCV VideoWriter with any supported codec.")

                writer.write(cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR))
                sampled_count += 1

                yield VideoProgressUpdate(
                    frame_index=frame_idx,
                    total_frames=total_frames,
                    sampled_frames_processed=sampled_count,
                    preview_rgb=out_rgb,
                    detections=frame_detections,
                    stopped_early=False,
                    output_video_path=output_video_path,
                )

                if sampled_count % batch_gc_interval == 0:
                    gc.collect()

            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        gc.collect()

    if stopped_early:
        yield VideoProgressUpdate(
            frame_index=frame_idx,
            total_frames=total_frames,
            sampled_frames_processed=sampled_count,
            preview_rgb=np.zeros((10, 10, 3), dtype=np.uint8),
            detections=[],
            stopped_early=True,
            output_video_path=output_video_path if sampled_count > 0 else None,
        )
