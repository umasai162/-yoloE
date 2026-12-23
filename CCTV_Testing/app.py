"""Port of Visakhapatnam — YOLOE vs YOLO-World CCTV Detection Testing Application."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import streamlit as st

from src.config import (
    COMPARISON_RESULTS_DIR,
    DEFAULT_PROMPTS,
    TRUCK_PROMPTS,
    IMAGE_SIZES,
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
    UPLOADS_DIR,
    VIDEO_RESULTS_DIR,
    YOLO_WORLD_CHECKPOINTS,
    YOLO_WORLD_RESULTS_DIR,
    YOLOE_CHECKPOINTS,
    YOLOE_RESULTS_DIR,
    ensure_directories,
)
from src.model_manager import ManagedModel, load_yolo_world_model, load_yoloe_model

st.set_page_config(
    page_title="Port of Visakhapatnam — YOLOE vs YOLO-World CCTV Testing",
    page_icon=":material/videocam:",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
if "prompts" not in st.session_state:
    st.session_state["prompts"] = list(DEFAULT_PROMPTS)
if "stop_processing" not in st.session_state:
    st.session_state["stop_processing"] = False
if "last_image_records" not in st.session_state:
    st.session_state["last_image_records"] = []
if "last_video_records" not in st.session_state:
    st.session_state["last_video_records"] = []


# ---------------------------------------------------------------------------
# Cached model loaders (avoid unnecessary reloading on CPU)
# ---------------------------------------------------------------------------
@st.cache_resource(max_entries=3, show_spinner="Loading YOLOE model on CPU...")
def get_cached_yoloe(checkpoint_name: str) -> ManagedModel:
    return load_yoloe_model(checkpoint_name)


@st.cache_resource(max_entries=3, show_spinner="Loading YOLO-World model on CPU...")
def get_cached_yolo_world(checkpoint_name: str) -> ManagedModel:
    return load_yolo_world_model(checkpoint_name)


# ---------------------------------------------------------------------------
# Sidebar: Model Selection & Detection Settings
# ---------------------------------------------------------------------------
def apply_truck_preset():
    st.session_state.update(
        model_mode="YOLOE only", yoloe_checkpoint="yoloe-11s-seg.pt",
        imgsz=1280, conf_threshold=0.25, prompts=list(TRUCK_PROMPTS),
    )
    st.session_state.pop("prompt_editor", None)


with st.sidebar:
    st.header("Model & detection settings")
    st.button("Use truck and tarpaulin preset", on_click=apply_truck_preset,
              help="For image and video testing. Sets YOLOE-11s, 1280 px, confidence 0.25 and truck prompts.")

    model_mode = st.segmented_control(
        "Model selection",
        options=["YOLOE only", "YOLO-World only", "Compare both models"],
        default="Compare both models",
        key="model_mode",
    )
    if model_mode is None:
        model_mode = "Compare both models"

    use_yoloe = model_mode in ("YOLOE only", "Compare both models")
    use_yolo_world = model_mode in ("YOLO-World only", "Compare both models")

    yoloe_checkpoint = st.selectbox(
        "YOLOE checkpoint",
        options=list(YOLOE_CHECKPOINTS.keys()),
        format_func=lambda k: str(YOLOE_CHECKPOINTS[k]["label"]),
        disabled=not use_yoloe,
        key="yoloe_checkpoint",
    )

    yolo_world_checkpoint = st.selectbox(
        "YOLO-World checkpoint",
        options=list(YOLO_WORLD_CHECKPOINTS.keys()),
        format_func=lambda k: str(YOLO_WORLD_CHECKPOINTS[k]["label"]),
        disabled=not use_yolo_world,
        key="yolo_world_checkpoint",
    )

    st.divider()
    st.subheader("Detection parameters")

    conf_threshold = st.slider(
        "Confidence", min_value=0.05, max_value=0.95, value=0.25, step=0.05,
        key="conf_threshold", help="Minimum score required to keep a detection.",
    )
    iou_threshold = st.slider(
        "IoU threshold", min_value=0.05, max_value=0.95, value=0.50, step=0.05,
        key="iou_threshold",
        help="Lower values remove more overlapping boxes of the same class.",
    )

    imgsz = st.selectbox(
        "Inference image size (px)",
        options=IMAGE_SIZES,
        index=IMAGE_SIZES.index(640),
        help="Smaller sizes (e.g., 416 or 512) run faster on CPU with lower memory usage.",
        key="imgsz",
    )

    enable_segmentation = st.toggle(
        "Enable YOLOE segmentation masks",
        value=True,
        disabled=not use_yoloe,
        help="Display pixel-level segmentation masks when supported by the YOLOE checkpoint.",
        key="enable_segmentation",
    )

    frame_interval = st.number_input(
        "Video frame sampling interval",
        min_value=1,
        max_value=300,
        value=10,
        step=1,
        help="Process every Nth frame to keep CPU video testing fast.",
        key="frame_interval",
    )

    st.caption("Compute device: **CPU** (default — no NVIDIA CUDA GPU required)")


# ---------------------------------------------------------------------------
# Header & Open-Vocabulary Disclaimer
# ---------------------------------------------------------------------------
st.title("Port of Visakhapatnam — YOLOE vs YOLO-World CCTV testing")
st.caption(
    "Local CPU-friendly evaluation dashboard for comparing open-vocabulary object detection "
    "and segmentation on port CCTV imagery and video."
)

st.info(
    "Open-vocabulary object detection models (YOLOE and YOLO-World) match arbitrary text prompts "
    "against visual features without task-specific training. They do **not** guarantee reliable "
    "event detection (such as dust clouds, industrial smoke, water spray, or PPE compliance) and "
    "cannot measure accuracy or precision without ground-truth annotations.",
    title="Important limitation: open-vocabulary detection",
    icon=":material/info:",
)

# ---------------------------------------------------------------------------
# Editable CCTV Detection Classes (Prompts)
# ---------------------------------------------------------------------------
with st.expander("CCTV detection classes (custom text prompts)", expanded=False):
    st.caption("Add, edit, or remove text prompts below. Changes apply immediately on the next run.")

    ensure_directories()
    import pandas as pd

    prompt_df = pd.DataFrame({"Prompt": st.session_state["prompts"]})
    edited_df = st.data_editor(
        prompt_df,
        num_rows="dynamic",
        width="stretch",
        key="prompt_editor",
        column_config={
            "Prompt": st.column_config.TextColumn(
                "Detection prompt",
                help="Text description of the object or condition to detect.",
                required=True,
            )
        },
    )

    col_apply, col_reset = st.columns([1, 1])
    with col_apply:
        if st.button("Apply prompt changes", icon=":material/check:", width="stretch"):
            updated = [
                str(p).strip()
                for p in edited_df["Prompt"].dropna().tolist()
                if str(p).strip()
            ]
            if updated:
                st.session_state["prompts"] = updated
                st.success(f"Updated {len(updated)} active prompts.")
            else:
                st.warning("At least one prompt is required.")
    with col_reset:
        if st.button("Reset to Port of Visakhapatnam defaults", icon=":material/restart_alt:", width="stretch"):
            st.session_state["prompts"] = list(DEFAULT_PROMPTS)
            st.rerun()

active_prompts: list[str] = st.session_state["prompts"]
if tuple(active_prompts) == TRUCK_PROMPTS:
    st.caption("Truck labels are predictions. A generic truck label does not mean the load is uncovered.")
st.caption(f"Active prompts ({len(active_prompts)}): " + ", ".join(active_prompts))


# ---------------------------------------------------------------------------
# Helper: render comparison charts & breakdown
# ---------------------------------------------------------------------------
def render_comparison_section(summary: ComparisonSummary, key_prefix: str) -> None:
    """Render side-by-side comparison metrics, overlap lists, and Plotly charts."""
    st.subheader("Model comparison")
    st.caption(
        "Comparison is based solely on model outputs (counts, confidence scores, and latency). "
        "No accuracy or precision claims are made without ground-truth annotations."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("YOLOE detections", summary.yoloe_count)
    m2.metric("YOLO-World detections", summary.yolo_world_count)
    m3.metric("YOLOE latency", f"{summary.yoloe_time_s:.2f} s", delta=f"Avg conf {summary.yoloe_avg_conf:.2f}")
    m4.metric("YOLO-World latency", f"{summary.yolo_world_time_s:.2f} s", delta=f"Avg conf {summary.yolo_world_avg_conf:.2f}")

    c_both, c_ye, c_yw = st.columns(3)
    with c_both:
        with st.container(border=True):
            st.markdown("**Detected by both models**")
            st.write(", ".join(summary.classes_both) if summary.classes_both else "None")
    with c_ye:
        with st.container(border=True):
            st.markdown("**Only detected by YOLOE**")
            st.write(", ".join(summary.classes_only_yoloe) if summary.classes_only_yoloe else "None")
    with c_yw:
        with st.container(border=True):
            st.markdown("**Only detected by YOLO-World**")
            st.write(", ".join(summary.classes_only_yolo_world) if summary.classes_only_yolo_world else "None")

    if not summary.per_class_df.empty:
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            fig_counts = go.Figure(
                data=[
                    go.Bar(name="YOLOE", x=summary.per_class_df["Class"], y=summary.per_class_df["YOLOE Count"]),
                    go.Bar(name="YOLO-World", x=summary.per_class_df["Class"], y=summary.per_class_df["YOLO-World Count"]),
                ]
            )
            fig_counts.update_layout(
                title="Detections per class",
                barmode="group",
                xaxis_title="Class",
                yaxis_title="Count",
                height=360,
            )
            st.plotly_chart(
                fig_counts,
                width="stretch",
                key=f"{key_prefix}_counts",
                alt="Grouped bar chart comparing YOLOE and YOLO-World detection counts per class",
            )

        with chart_col2:
            fig_conf = go.Figure(
                data=[
                    go.Bar(name="YOLOE", x=summary.per_class_df["Class"], y=summary.per_class_df["YOLOE Avg Conf"]),
                    go.Bar(name="YOLO-World", x=summary.per_class_df["Class"], y=summary.per_class_df["YOLO-World Avg Conf"]),
                ]
            )
            fig_conf.update_layout(
                title="Average confidence per class",
                barmode="group",
                xaxis_title="Class",
                yaxis_title="Mean confidence",
                yaxis_range=[0, 1],
                height=360,
            )
            st.plotly_chart(
                fig_conf,
                width="stretch",
                key=f"{key_prefix}_conf",
                alt="Grouped bar chart comparing YOLOE and YOLO-World average confidence scores per class",
            )


# ---------------------------------------------------------------------------
# Workspace Mode Selector (Image Testing vs Video Testing)
# ---------------------------------------------------------------------------
workspace_mode = st.segmented_control(
    "Testing mode",
    options=["Image testing", "Video testing", "Truck water-wash ROI"],
    default="Image testing",
    key="workspace_mode",
)
if workspace_mode is None:
    workspace_mode = "Image testing"


# ---------------------------------------------------------------------------
# MODE 1: IMAGE TESTING
# ---------------------------------------------------------------------------
if workspace_mode == "Image testing":
    uploaded_images = st.file_uploader(
        "Upload one or more CCTV images (JPG, JPEG, PNG)",
        type=list(SUPPORTED_IMAGE_EXTENSIONS),
        accept_multiple_files=True,
        key="image_uploader",
    )

    run_images_btn = st.button(
        "Run image detection",
        type="primary",
        icon=":material/play_arrow:",
        disabled=not uploaded_images,
        key="run_images_btn",
    )

    if run_images_btn and uploaded_images:
        import numpy as np
        from PIL import Image
        import plotly.graph_objects as go
        from src.comparison import ComparisonSummary, compare_results, create_side_by_side_image
        from src.inference import DetectionRecord, InferenceResult, run_image_inference, save_annotated_image
        from src.report_generator import records_to_dataframe, save_csv_report

        all_records: list[DetectionRecord] = []
        yoloe_model: ManagedModel | None = None
        yw_model: ManagedModel | None = None

        try:
            if use_yoloe:
                yoloe_model = get_cached_yoloe(yoloe_checkpoint)
            if use_yolo_world:
                yw_model = get_cached_yolo_world(yolo_world_checkpoint)
        except Exception as exc:
            st.error(str(exc), title="Model loading error")
            st.stop()

        progress_bar = st.progress(0, text="Starting image inference on CPU...")

        for idx, uploaded_file in enumerate(uploaded_images):
            progress_bar.progress(
                idx / len(uploaded_images),
                text=f"Processing {uploaded_file.name} ({idx + 1}/{len(uploaded_images)})...",
            )

            upload_path = UPLOADS_DIR / uploaded_file.name
            upload_path.write_bytes(uploaded_file.getvalue())

            pil_img = Image.open(upload_path).convert("RGB")
            image_rgb = np.array(pil_img)

            yoloe_res: InferenceResult | None = None
            yw_res: InferenceResult | None = None

            try:
                if yoloe_model is not None:
                    yoloe_res = run_image_inference(
                        managed_model=yoloe_model,
                        image_rgb=image_rgb,
                        prompts=active_prompts,
                        conf=conf_threshold,
                        iou=iou_threshold,
                        imgsz=imgsz,
                        enable_segmentation=enable_segmentation,
                        filename=uploaded_file.name,
                        device="cpu",
                    )
                    save_annotated_image(
                        yoloe_res.annotated_image_rgb,
                        YOLOE_RESULTS_DIR / f"yoloe_{uploaded_file.name}",
                    )
                    all_records.extend(yoloe_res.detections)

                if yw_model is not None:
                    yw_res = run_image_inference(
                        managed_model=yw_model,
                        image_rgb=image_rgb,
                        prompts=active_prompts,
                        conf=conf_threshold,
                        iou=iou_threshold,
                        imgsz=imgsz,
                        enable_segmentation=False,
                        filename=uploaded_file.name,
                        device="cpu",
                    )
                    save_annotated_image(
                        yw_res.annotated_image_rgb,
                        YOLO_WORLD_RESULTS_DIR / f"yolo_world_{uploaded_file.name}",
                    )
                    all_records.extend(yw_res.detections)

                if yoloe_res is not None and yw_res is not None:
                    side_by_side = create_side_by_side_image(
                        yoloe_res.annotated_image_rgb,
                        yw_res.annotated_image_rgb,
                    )
                    save_annotated_image(
                        side_by_side,
                        COMPARISON_RESULTS_DIR / f"compare_{uploaded_file.name}",
                    )
            except Exception as exc:
                st.error(f"Error processing {uploaded_file.name}: {exc}", title="Inference error")
                continue

            with st.container(border=True):
                st.subheader(f"Results: {uploaded_file.name}")

                if yoloe_res is not None and yw_res is not None:
                    col_orig, col_ye, col_yw = st.columns(3)
                    with col_orig:
                        st.image(image_rgb, caption="Original CCTV image", alt=f"Original image {uploaded_file.name}", width="stretch")
                    with col_ye:
                        seg_note = "with masks" if yoloe_res.has_masks else "boxes only"
                        st.image(
                            yoloe_res.annotated_image_rgb,
                            caption=f"YOLOE ({seg_note}) — {yoloe_res.processing_time_s:.2f} s",
                            alt=f"YOLOE annotated output for {uploaded_file.name}",
                            width="stretch",
                        )
                    with col_yw:
                        st.image(
                            yw_res.annotated_image_rgb,
                            caption=f"YOLO-World — {yw_res.processing_time_s:.2f} s",
                            alt=f"YOLO-World annotated output for {uploaded_file.name}",
                            width="stretch",
                        )

                    summary = compare_results(yoloe_res, yw_res)
                    render_comparison_section(summary, key_prefix=f"img_{idx}")

                elif yoloe_res is not None:
                    col_orig, col_ye = st.columns(2)
                    with col_orig:
                        st.image(image_rgb, caption="Original CCTV image", alt=f"Original image {uploaded_file.name}", width="stretch")
                    with col_ye:
                        st.image(
                            yoloe_res.annotated_image_rgb,
                            caption=f"YOLOE — {yoloe_res.processing_time_s:.2f} s | RAM: {yoloe_res.memory_mb:.0f} MB",
                            alt=f"YOLOE annotated output for {uploaded_file.name}",
                            width="stretch",
                        )

                elif yw_res is not None:
                    col_orig, col_yw = st.columns(2)
                    with col_orig:
                        st.image(image_rgb, caption="Original CCTV image", alt=f"Original image {uploaded_file.name}", width="stretch")
                    with col_yw:
                        st.image(
                            yw_res.annotated_image_rgb,
                            caption=f"YOLO-World — {yw_res.processing_time_s:.2f} s | RAM: {yw_res.memory_mb:.0f} MB",
                            alt=f"YOLO-World annotated output for {uploaded_file.name}",
                            width="stretch",
                        )

                img_records = (yoloe_res.detections if yoloe_res else []) + (yw_res.detections if yw_res else [])
                img_df = records_to_dataframe(img_records)
                if not img_df.empty:
                    st.dataframe(
                        img_df[["model_name", "detected_class", "confidence", "bbox_coords", "processing_time_s"]],
                        width="stretch",
                        hide_index=True,
                        alt=f"Detection table for {uploaded_file.name}",
                    )
                else:
                    st.info("No objects detected above the current confidence threshold.")

        progress_bar.progress(1.0, text="Image processing complete.")
        st.session_state["last_image_records"] = all_records

        report_path = save_csv_report(all_records, prefix="image_report")
        st.success(f"Saved annotated images and CSV report to `{report_path.name}`.")

        report_df = records_to_dataframe(all_records)
        st.download_button(
            "Download image detection CSV report",
            data=report_df.to_csv(index=False).encode("utf-8"),
            file_name=report_path.name,
            mime="text/csv",
            icon=":material/download:",
        )


# ---------------------------------------------------------------------------
# MODE 2: VIDEO TESTING
# ---------------------------------------------------------------------------
elif workspace_mode == "Video testing":
    uploaded_video = st.file_uploader(
        "Upload a CCTV video (MP4, AVI)",
        type=list(SUPPORTED_VIDEO_EXTENSIONS),
        accept_multiple_files=False,
        key="video_uploader",
    )

    btn_col1, btn_col2 = st.columns([1, 1])
    with btn_col1:
        run_video_btn = st.button(
            "Start video processing",
            type="primary",
            icon=":material/play_arrow:",
            disabled=uploaded_video is None,
            width="stretch",
            key="run_video_btn",
        )
    with btn_col2:
        if st.button(
            "Stop processing safely",
            icon=":material/stop:",
            width="stretch",
            key="stop_video_btn",
        ):
            st.session_state["stop_processing"] = True

    if run_video_btn and uploaded_video is not None:
        import plotly.express as px
        from src.report_generator import records_to_dataframe, save_csv_report
        from src.video_processor import process_video_stream

        st.session_state["stop_processing"] = False
        video_upload_path = UPLOADS_DIR / uploaded_video.name
        video_upload_path.write_bytes(uploaded_video.getvalue())

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_video_path = VIDEO_RESULTS_DIR / f"annotated_{timestamp}_{Path(uploaded_video.name).stem}.mp4"

        yoloe_model = None
        yw_model = None
        try:
            if use_yoloe:
                yoloe_model = get_cached_yoloe(yoloe_checkpoint)
            if use_yolo_world:
                yw_model = get_cached_yolo_world(yolo_world_checkpoint)
        except Exception as exc:
            st.error(str(exc), title="Model loading error")
            st.stop()

        progress_bar = st.progress(0, text="Initializing video stream...")
        status_placeholder = st.empty()
        preview_placeholder = st.empty()

        video_records: list[DetectionRecord] = []
        final_output_path: Path | None = None

        try:
            for update in process_video_stream(
                video_path=video_upload_path,
                output_video_path=out_video_path,
                prompts=active_prompts,
                yoloe_model=yoloe_model,
                yolo_world_model=yw_model,
                conf=conf_threshold,
                iou=iou_threshold,
                imgsz=imgsz,
                frame_interval=int(frame_interval),
                enable_segmentation=enable_segmentation,
                device="cpu",
                should_stop=lambda: bool(st.session_state.get("stop_processing", False)),
            ):
                if update.stopped_early:
                    status_placeholder.warning(
                        f"Video processing stopped safely after {update.sampled_frames_processed} sampled frames."
                    )
                    final_output_path = update.output_video_path
                    break

                pct = min(1.0, (update.frame_index + 1) / max(1, update.total_frames))
                progress_bar.progress(
                    pct,
                    text=(
                        f"Frame {update.frame_index + 1}/{update.total_frames} "
                        f"({update.sampled_frames_processed} sampled frames processed)"
                    ),
                )
                preview_placeholder.image(
                    update.preview_rgb,
                    caption=f"Sampled frame #{update.frame_index}",
                    alt=f"Annotated video frame {update.frame_index}",
                    width="stretch",
                )
                video_records.extend(update.detections)
                final_output_path = update.output_video_path
        except Exception as exc:
            st.error(f"Video processing failed: {exc}", title="Video error")

        progress_bar.progress(1.0, text="Video processing finished.")
        st.session_state["last_video_records"] = video_records

        report_path = save_csv_report(video_records, prefix="video_report")
        video_df = records_to_dataframe(video_records)

        if final_output_path is not None and final_output_path.exists():
            st.session_state["last_video_path"] = str(final_output_path)
            st.session_state["last_video_report_path"] = str(report_path)
            st.success(f"Saved processed video to `{final_output_path.name}` and report to `{report_path.name}`.")

            video_bytes = final_output_path.read_bytes()
            video_mime = "video/webm" if final_output_path.suffix.lower() == ".webm" else "video/mp4"
            st.subheader("Processed CCTV video playback")
            st.video(video_bytes, format=video_mime)
            st.download_button(
                f"Download processed video ({final_output_path.suffix.lstrip('.').upper()})",
                data=video_bytes,
                file_name=final_output_path.name,
                mime=video_mime,
                icon=":material/download:",
            )

        if not video_df.empty:
            st.subheader("Video detection summary")
            fig_vid = px.histogram(
                video_df,
                x="detected_class",
                color="model_name",
                barmode="group",
                title="Detections across sampled video frames",
            )
            st.plotly_chart(
                fig_vid,
                width="stretch",
                key="video_summary_chart",
                alt="Grouped bar chart of detections across sampled video frames by model",
            )
            st.dataframe(
                video_df[["frame_index", "model_name", "detected_class", "confidence", "bbox_coords", "processing_time_s"]],
                width="stretch",
                hide_index=True,
                alt="Video detection records table",
            )

        st.download_button(
            "Download video detection CSV report",
            data=video_df.to_csv(index=False).encode("utf-8"),
            file_name=report_path.name,
            mime="text/csv",
            icon=":material/download:",
        )


# ---------------------------------------------------------------------------
# MODE 3: TRUCK TYRE WASH MONITORING
# ---------------------------------------------------------------------------
elif workspace_mode == "Truck water-wash ROI":
    import cv2
    import numpy as np
    from PIL import Image
    import pandas as pd

    from src.config import REPORTS_DIR
    from src.roi_editor import render_roi_editor
    from src.water_wash_tracker import (
        WATER_WASH_DEFAULT_PROMPTS,
        truck_inside, with_status, is_truck_class, polygon_mask, plate_for_truck,
        events_to_dataframe,
        process_water_wash_video,
    )

    st.subheader("Truck tyre wash monitoring")
    st.caption("YOLOE estimates wash activity from truck position. This does not confirm water flow.")

    ww_file = st.file_uploader(
        "Upload CCTV video (MP4, AVI) or image (JPG, JPEG, PNG)",
        type=list(SUPPORTED_VIDEO_EXTENSIONS) + list(SUPPORTED_IMAGE_EXTENSIONS),
        accept_multiple_files=False,
        key="ww_uploader",
    )

    ww_prompts = WATER_WASH_DEFAULT_PROMPTS
    st.caption(f"YOLOE | {yoloe_checkpoint} | Truck and number plate detection")
    if ww_file is not None:
        ensure_directories()
        ww_upload_path = UPLOADS_DIR / ww_file.name
        ww_upload_path.write_bytes(ww_file.getvalue())
        is_video = ww_upload_path.suffix.lower().lstrip(".") in SUPPORTED_VIDEO_EXTENSIONS

        preview_rgb: np.ndarray | None = None
        if is_video:
            cap = cv2.VideoCapture(str(ww_upload_path))
            ret, first_bgr = cap.read()
            cap.release()
            if ret:
                preview_rgb = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2RGB)
            else:
                st.error("Could not read the first frame of the uploaded video.")
        else:
            preview_rgb = np.array(Image.open(ww_upload_path).convert("RGB"))

        if preview_rgb is not None:
            gates = is_video and st.radio(
                "Wash tracking mode", ["Entry and Exit", "Single wash area"],
                horizontal=True, key="wash_mode",
            ) == "Entry and Exit"
            exit_polygon = None
            editor = st.empty()
            with editor.container():
                st.caption("Click two endpoints for a straight line. Add a third point only for a polygon.")
                if gates:
                    st.markdown("#### 1. Draw Entry and Exit lines across the truck path")
                    st.caption("The wash starts at Entry, stays active between zones and ends when "
                               "the truck fully clears Exit. Place both zones in view of the camera.")
                    left, right = st.columns(2)
                    with left:
                        st.write("**Entry (green)**")
                        wash_polygon = render_roi_editor(preview_rgb, key=f"entry_{ww_file.file_id}")
                        st.caption(f"{len(wash_polygon)} points")
                    with right:
                        st.write("**Exit (red)**")
                        exit_polygon = render_roi_editor(preview_rgb, key=f"exit_{ww_file.file_id}", color="#ff4655")
                        st.caption(f"{len(exit_polygon)} points")
                else:
                    st.markdown("#### 1. Click around the wash area")
                    wash_polygon = render_roi_editor(preview_rgb, key=f"wash_polygon_{ww_file.file_id}")
                    st.caption(f"{len(wash_polygon)} points. Two points form a line.")
                polygon = np.asarray(wash_polygon, dtype=np.float32)
                zones = [wash_polygon, exit_polygon] if gates else [wash_polygon]
                rois_ready = all(
                    (len(z) == 2 and not np.array_equal(z[0], z[1]))
                    or (len(z) >= 3 and cv2.contourArea(np.asarray(z, np.float32)) > 0)
                    for z in zones
                )
                if gates and rois_ready and np.any(polygon_mask(wash_polygon, 960, 540) &
                                                   polygon_mask(exit_polygon, 960, 540)):
                    st.warning("Keep Entry and Exit separate so they do not intersect.")
                    rois_ready = False

            st.markdown("#### 2. Run Detection & Tracking")
            hide_roi = st.toggle("Hide ROI", value=True, key="ww_hide_roi",
                                 help="Turn off before running to show the selected zones on the preview and saved output.")
            b1, b2 = st.columns(2)
            with b1:
                run_ww_btn = st.button(
                    "Run water-wash ROI detection",
                    type="primary",
                    icon=":material/play_arrow:",
                    disabled=not rois_ready,
                    width="stretch",
                    key="run_ww_btn",
                )
            with b2:
                if st.button("Stop processing safely", icon=":material/stop:", width="stretch", key="stop_ww_btn"):
                    st.session_state["stop_processing"] = True

            if not rois_ready:
                st.info("Click two different endpoints for each line. Keep Entry and Exit separate.")

            if run_ww_btn and rois_ready:
                editor.empty()
                st.session_state["stop_processing"] = False
                try:
                    selected_model = get_cached_yoloe(yoloe_checkpoint)
                except Exception as exc:
                    st.error(str(exc), title="Model loading error")
                    st.stop()

                if is_video:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    out_vid_path = VIDEO_RESULTS_DIR / f"water_wash_{timestamp}_{ww_upload_path.stem}.mp4"
                    progress_bar = st.progress(0, text="Preparing prompts and processing the first frame on CPU. This can take a minute.")
                    status_box = st.empty()
                    preview_box = st.empty()
                    st.subheader("Trucks that entered the wash area")
                    st.caption("One row per tracked visit. Verify OCR readings against the footage. "
                               "A tracking ID can change if the camera loses sight of a truck.")
                    log_table = st.empty()
                    previous_log = None

                    final_events = []
                    final_video_path: Path | None = None

                    try:
                        for update in process_water_wash_video(
                            video_path=ww_upload_path,
                            output_video_path=out_vid_path,
                            managed_model=selected_model,
                            prompts=ww_prompts,
                            wash_polygon=wash_polygon,
                            exit_polygon=exit_polygon,
                            hide_roi=hide_roi,
                            conf=conf_threshold,
                            iou=iou_threshold,
                            imgsz=imgsz,
                            frame_interval=int(frame_interval),
                            device="cpu",
                            should_stop=lambda: bool(st.session_state.get("stop_processing", False)),
                        ):
                            if update.stopped_early:
                                status_box.warning(
                                    f"Stopped safely after {update.sampled_frames_processed} sampled frames."
                                )
                                final_events = update.events
                                final_video_path = update.output_video_path
                                break

                            pct = min(1.0, (update.frame_index + 1) / max(1, update.total_frames))
                            progress_bar.progress(
                                pct,
                                text=(
                                    f"Frame {update.frame_index + 1}/{update.total_frames} "
                                    f"({update.sampled_frames_processed} sampled frames)"
                                ),
                            )
                            preview_box.image(
                                update.preview_rgb,
                                caption=f"Frame #{update.frame_index}",
                                alt=f"Water-wash ROI tracking frame {update.frame_index}",
                                width="stretch",
                            )
                            log = [e.to_report_row() for e in update.events]
                            if log and log != previous_log:
                                log_table.dataframe(pd.DataFrame(log), width="stretch", hide_index=True)
                                previous_log = log
                            final_events = update.events
                            final_video_path = update.output_video_path
                    except Exception as exc:
                        progress_bar.empty()
                        st.error(f"Water-wash tracking failed: {exc}", title="Tracking error")
                        st.stop()

                    if final_video_path is None:
                        progress_bar.empty()
                        st.warning("No frames were processed.")
                        st.stop()
                    if not update.stopped_early:
                        progress_bar.progress(1.0, text="Water-wash ROI processing complete.")

                    report_df = events_to_dataframe(final_events)
                    report_csv_path = REPORTS_DIR / f"water_wash_events_{timestamp}.csv"
                    report_df.to_csv(report_csv_path, index=False)

                    if report_df.empty:
                        log_table.info("No trucks were detected inside the wash area.")
                    else:
                        log_table.dataframe(report_df, width="stretch", hide_index=True)
                    st.download_button(
                        "Download event report (CSV)",
                        data=report_df.to_csv(index=False).encode("utf-8"),
                        file_name=report_csv_path.name,
                        mime="text/csv",
                        icon=":material/download:",
                        key="ww_download_csv",
                    )

                    if final_video_path is not None and final_video_path.exists():
                        vid_bytes = final_video_path.read_bytes()
                        vid_mime = "video/webm" if final_video_path.suffix.lower() == ".webm" else "video/mp4"
                        st.subheader("Processed video playback")
                        st.video(vid_bytes, format=vid_mime)
                        st.download_button(
                            f"Download processed video ({final_video_path.suffix.lstrip('.').upper()})",
                            data=vid_bytes,
                            file_name=final_video_path.name,
                            mime=vid_mime,
                            icon=":material/download:",
                            key="ww_download_video",
                        )
                else:
                    # Single-image ROI check (bounding boxes only)
                    from src.inference import run_image_inference

                    res = run_image_inference(
                        managed_model=selected_model,
                        image_rgb=preview_rgb,
                        prompts=ww_prompts,
                        conf=conf_threshold,
                        iou=iou_threshold,
                        imgsz=imgsz,
                        enable_segmentation=False,
                        filename=ww_file.name,
                        device="cpu",
                    )
                    h, w = preview_rgb.shape[:2]
                    mask = polygon_mask(polygon, w, h)
                    frame = cv2.cvtColor(preview_rgb, cv2.COLOR_RGB2BGR)
                    trucks, plates = [], []
                    for d in res.detections:
                        box = (d.x1, d.y1, d.x2, d.y2)
                        if "plate" in d.detected_class.lower():
                            plates.append(box)
                        elif is_truck_class(d.detected_class):
                            trucks.append(box)
                    rows = [{"Truck": i, "Number plate (OCR)": plate_for_truck(frame, t, trucks, plates)}
                            for i, t in enumerate(trucks, 1) if truck_inside(mask, *t)]
                    output = with_status(frame, bool(rows), None if hide_roi else polygon)
                    st.image(cv2.cvtColor(output, cv2.COLOR_BGR2RGB),
                             alt="Camera image with tyre wash status", width="stretch")
                    if rows:
                        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
