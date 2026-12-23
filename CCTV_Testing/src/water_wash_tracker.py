"""Track truck occupancy in one tyre wash area."""

from __future__ import annotations

from collections.abc import Callable, Generator
from dataclasses import dataclass
from datetime import timedelta
import gc
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.model_manager import ManagedModel
from src.plate_reader import plate_for_truck

WATER_WASH_DEFAULT_PROMPTS: list[str] = [
    "Truck",
    "license plate",
    "Water Sprinkling",
]

EVENT_REPORT_COLUMNS: list[str] = [
    "Truck Tracking ID",
    "Number plate (OCR)",
    "Entry Time",
    "Exit Time",
    "Duration in Wash Zone",
    "Water Sprinkling Detected (Yes/No)",
    "Event Status",
]


@dataclass
class TruckWashEvent:
    """Tracked state for a single truck passing through the water-wash zone."""

    track_id: int
    entry_time_s: float | None = None
    exit_time_s: float | None = None
    water_sprinkling_detected: bool = False
    entered: bool = False
    exited: bool = False
    plate: str = "Not detected"
    next_ocr: float = 0
    last_seen: float = 0
    reached_exit: bool = False
    lost: bool = False


    @property
    def duration_s(self) -> float | None:
        if self.entry_time_s is not None and self.exit_time_s is not None:
            return max(0.0, self.exit_time_s - self.entry_time_s)
        return None

    @property
    def event_status(self) -> str:
        if self.lost:
            return "Tracking lost - exit unconfirmed"
        return "Truck exited" if self.exited else ACTIVE

    def to_report_row(self) -> dict[str, object]:
        return {
            "Truck Tracking ID": self.track_id,
            "Number plate (OCR)": self.plate,
            "Entry Time": _format_seconds(self.entry_time_s) if self.entry_time_s is not None else "-",
            "Exit Time": _format_seconds(self.exit_time_s) if self.exit_time_s is not None else "-",
            "Duration in Wash Zone": f"{self.duration_s:.1f} s" if self.duration_s is not None else "-",
            "Water Sprinkling Detected (Yes/No)": "Yes" if self.water_sprinkling_detected else "No",
            "Event Status": self.event_status,
        }


@dataclass
class WaterWashProgressUpdate:
    """Progress payload yielded per sampled video frame."""

    frame_index: int
    total_frames: int
    sampled_frames_processed: int
    preview_rgb: np.ndarray
    events: list[TruckWashEvent]
    washing: bool = False
    stopped_early: bool = False
    output_video_path: Path | None = None


def _format_seconds(seconds: float) -> str:
    """Format video timestamp in HH:MM:SS.s."""
    td = timedelta(seconds=max(0.0, seconds))
    total_s = int(td.total_seconds())
    hrs, rem = divmod(total_s, 3600)
    mins, secs = divmod(rem, 60)
    frac = int((seconds - int(seconds)) * 10)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}.{frac}"


ACTIVE = "Water wash is going on"
IDLE = "No truck inside the water wash"


def polygon_mask(polygon, width, height):
    mask = np.zeros((height, width), np.uint8)
    vertices = np.rint(np.asarray(polygon) * [width - 1, height - 1]).astype(np.int32)
    if len(vertices) == 2:
        return cv2.line(mask, tuple(vertices[0]), tuple(vertices[1]), 1, 1)
    return cv2.fillPoly(mask, [vertices], 1)


def truck_inside(mask, x1, y1, x2, y2):
    """Keep the truck inside until its entire detection clears the polygon."""
    return bool(mask[max(0,int(y1)):max(0,int(np.ceil(y2))),
                     max(0,int(x1)):max(0,int(np.ceil(x2)))].any())


def in_wash(event, at_entry, at_exit):
    """Latch a tracked visit from first entry contact through last exit contact."""
    if event is None:
        return at_entry
    if at_exit:
        event.reached_exit = True
    return at_exit or not event.reached_exit


def with_status(frame, active, visible_polygon=None, visible_exit=None):
    """Append the status panel and optionally outline the wash area on the output."""
    h, w = frame.shape[:2]
    panel = max(160, min(round(h * .45), round(w * .35)))
    panel += (panel + w) % 2
    out = cv2.copyMakeBorder(frame, 0, h % 2, 0, panel, cv2.BORDER_CONSTANT, value=(36, 26, 18))
    for zone, color in ((visible_polygon, (80, 235, 45)), (visible_exit, (85, 70, 255))):
        if zone is None:
            continue
        points = np.rint(np.asarray(zone) * [w - 1, h - 1]).astype(np.int32)
        cv2.polylines(out[:, :w], [points], len(points) > 2, color, 3, cv2.LINE_AA)
    accent = (120, 228, 60) if active else (204, 185, 165)
    scale = min(panel / 325, h / 150)
    x = w + int(panel * .08)
    y = h // 2
    lines = ("Water wash", "is going on") if active else ("No truck inside", "the water wash")
    for label, offset, size, color in [
        ("TYRE WASH", -48, .65, (210, 200, 190)),
        (lines[0], 0, 1, accent), (lines[1], 38, 1, accent),
    ]:
        cv2.putText(out, label, (x, y + round(offset*scale)), cv2.FONT_HERSHEY_SIMPLEX,
                    scale*size, color, max(1, round(2*scale*size)), cv2.LINE_AA)
    return out


def is_truck_class(class_name: str, truck_keywords: tuple[str, ...] = ("truck", "lorry", "tipper", "dumper")) -> bool:
    low = class_name.lower()
    return any(k in low for k in truck_keywords)


def _is_water_class(class_name: str, water_keywords: tuple[str, ...] = ("water", "sprinkl", "spray", "mist", "stream")) -> bool:
    low = class_name.lower()
    return any(k in low for k in water_keywords)


def events_to_dataframe(events: list[TruckWashEvent]) -> pd.DataFrame:
    """Convert recorded TruckWashEvents (entered trucks) to a Pandas DataFrame."""
    entered_events = [e for e in events if e.entered]
    if not entered_events:
        return pd.DataFrame(columns=EVENT_REPORT_COLUMNS)
    return pd.DataFrame([e.to_report_row() for e in entered_events], columns=EVENT_REPORT_COLUMNS)


def process_water_wash_video(
    video_path: Path,
    output_video_path: Path,
    managed_model: ManagedModel,
    prompts: list[str],
    wash_polygon: list[list[float]],
    conf: float = 0.25,
    imgsz: int = 640,
    frame_interval: int = 2,
    device: str = "cpu",
    should_stop: Callable[[], bool] | None = None,
    batch_gc_interval: int = 30,
    hide_roi: bool = True,
    exit_polygon: list[list[float]] | None = None,
    iou: float = 0.50,
) -> Generator[WaterWashProgressUpdate, None, None]:
    """Run bounding-box detection + persistent tracking for tyre wash occupancy."""
    mask = exit_mask = None
    managed_model.set_prompts(prompts)

    # Reset any previous tracker state on the cached model before starting a new video
    if hasattr(managed_model.model, "predictor") and managed_model.model.predictor is not None:
        if hasattr(managed_model.model.predictor, "trackers"):
            for tracker in managed_model.model.predictor.trackers:
                tracker.reset()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    out_fps = max(1.0, fps / max(1, frame_interval))

    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    writer: cv2.VideoWriter | None = None

    events: list[TruckWashEvent] = []
    active: dict[int, TruckWashEvent] = {}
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
                h, w = frame_bgr.shape[:2]
                timestamp_s = frame_idx / fps

                results = managed_model.model.track(
                    source=frame_bgr,
                    conf=conf,
                    iou=iou,
                    imgsz=imgsz,
                    device=device,
                    persist=True,
                    tracker="bytetrack.yaml",
                    verbose=False,
                )
                result = results[0]
                names = result.names

                if mask is None:
                    mask = polygon_mask(wash_polygon, w, h)
                    if exit_polygon is not None:
                        exit_mask = polygon_mask(exit_polygon, w, h)
                plates = []
                water_detected_this_frame = False
                truck_boxes: list[tuple[int, float, float, float, float, float, str]] = []

                if result.boxes is not None and len(result.boxes) > 0:
                    xyxy_arr = result.boxes.xyxy.cpu().numpy()
                    conf_arr = result.boxes.conf.cpu().numpy()
                    cls_arr = result.boxes.cls.cpu().numpy().astype(int)
                    id_arr = (
                        result.boxes.id.cpu().numpy().astype(int)
                        if result.boxes.id is not None
                        else np.arange(1, len(xyxy_arr) + 1)
                    )

                    for box, score, cls_id, track_id in zip(xyxy_arr, conf_arr, cls_arr, id_arr):
                        class_name = (
                            names.get(int(cls_id), str(cls_id))
                            if isinstance(names, dict)
                            else str(names[int(cls_id)])
                        )
                        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])

                        if "plate" in class_name.lower():
                            plates.append((x1, y1, x2, y2))
                        elif _is_water_class(class_name):
                            water_detected_this_frame = True
                        elif is_truck_class(class_name):
                            truck_boxes.append((int(track_id), x1, y1, x2, y2, float(score), class_name))

                inside_ids = set()
                visible_ids = {t[0] for t in truck_boxes}
                trucks = [t[1:5] for t in truck_boxes]
                for track_id, x1, y1, x2, y2, score, class_name in truck_boxes:
                    inside = truck_inside(mask, x1, y1, x2, y2)
                    if exit_mask is not None:
                        at_exit = truck_inside(exit_mask, x1, y1, x2, y2)
                        inside = in_wash(active.get(track_id), inside, at_exit)
                    if inside:
                        inside_ids.add(track_id)
                        if track_id not in active:
                            active[track_id] = TruckWashEvent(track_id, entry_time_s=timestamp_s, entered=True)
                            events.append(active[track_id])
                        event = active[track_id]
                        if exit_mask is not None and at_exit:
                            event.reached_exit = True
                        event.last_seen = timestamp_s
                        event.water_sprinkling_detected |= water_detected_this_frame
                        if plates and timestamp_s >= event.next_ocr and event.plate in ("Not detected", "Unreadable"):
                            plate = plate_for_truck(frame_bgr, (x1,y1,x2,y2), trucks, plates)
                            if plate != "Not detected":
                                event.plate = plate
                                event.next_ocr = timestamp_s + 1
                for track_id in active.keys() - inside_ids:
                    # Bridge brief missed detections, but honour a visible exit immediately.
                    if track_id not in visible_ids and timestamp_s - active[track_id].last_seen < 0.75:
                        continue
                    event = active.pop(track_id)
                    if exit_mask is not None and track_id not in visible_ids:
                        event.lost = True
                        continue
                    event.exit_time_s = timestamp_s
                    event.exited = True
                annotated_bgr = with_status(frame_bgr, bool(active),
                                            None if hide_roi else wash_polygon,
                                            None if hide_roi else exit_polygon)

                if writer is None:
                    codec_candidates = [
                        ("avc1", output_video_path.with_suffix(".mp4")),
                        ("H264", output_video_path.with_suffix(".mp4")),
                        ("VP80", output_video_path.with_suffix(".webm")),
                        ("mp4v", output_video_path.with_suffix(".mp4")),
                    ]
                    for codec, candidate_path in codec_candidates:
                        fourcc = cv2.VideoWriter_fourcc(*codec)
                        test_writer = cv2.VideoWriter(str(candidate_path), fourcc, out_fps, annotated_bgr.shape[1::-1])
                        if test_writer.isOpened():
                            writer = test_writer
                            output_video_path = candidate_path
                            break
                        test_writer.release()
                    if writer is None:
                        raise RuntimeError("Could not initialize OpenCV VideoWriter.")

                writer.write(annotated_bgr)
                sampled_count += 1

                yield WaterWashProgressUpdate(
                    frame_index=frame_idx,
                    total_frames=total_frames,
                    sampled_frames_processed=sampled_count,
                    preview_rgb=cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB),
                    events=events.copy(),
                    washing=bool(active),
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
        yield WaterWashProgressUpdate(
            frame_index=frame_idx,
            total_frames=total_frames,
            sampled_frames_processed=sampled_count,
            preview_rgb=np.zeros((10, 10, 3), dtype=np.uint8),
            events=events.copy(),
            stopped_early=True,
            output_video_path=output_video_path if sampled_count > 0 else None,
        )
