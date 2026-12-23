# Port of Visakhapatnam — YOLOE vs YOLO-World CCTV Detection Testing Application

A local Windows Streamlit application for testing and comparing **YOLOE** (with optional segmentation masks) and **YOLO-World** on CCTV images and videos using custom open-vocabulary text prompts, optimized for **CPU-only** laptops (e.g., Intel Core i5-1235U with Intel Iris Xe).

## Important Disclaimer

Open-vocabulary object detection models (YOLOE and YOLO-World) match arbitrary text prompts against visual embeddings without task-specific training. They **do not guarantee reliable event detection** (such as coal dust clouds, industrial smoke, water spray, or helmet compliance), and **no accuracy or precision claims** can be made without ground-truth annotations.

---

## Project Structure

```text
CCTV_Testing/
├── app.py                   # Streamlit dashboard entry point
├── requirements.txt         # Python dependencies
├── validate_pipeline.py     # End-to-end CPU validation script
├── README.md                # Setup, usage, and troubleshooting guide
├── src/
│   ├── config.py            # Paths, checkpoints, and default prompts
│   ├── model_manager.py     # YOLOE & YOLO-World loading and prompt caching
│   ├── inference.py         # CPU inference, annotation rendering, telemetry
│   ├── comparison.py        # Side-by-side comparison & overlap analysis
│   ├── video_processor.py   # Streaming OpenCV video frame sampling
│   └── report_generator.py  # CSV report export
├── uploads/                 # Saved uploaded CCTV images and videos
├── results/
│   ├── yoloe/               # Annotated YOLOE image outputs
│   ├── yolo_world/          # Annotated YOLO-World image outputs
│   ├── comparison/          # Side-by-side comparison images
│   └── videos/              # Processed MP4 videos
├── reports/                 # Exported CSV detection reports
└── models/                  # Downloaded YOLOE & YOLO-World checkpoints
```

---

## Windows Installation Instructions

1. **Install Python 3.10–3.12** from [python.org](https://www.python.org/downloads/windows/) (check *"Add Python to PATH"*).
2. Open **PowerShell** or **Command Prompt** and navigate to `CCTV_Testing`:
   ```powershell
   cd "d:\yolo E , Yoolo World\CCTV_Testing"
   ```
3. *(Optional but recommended)* Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
4. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

---

## Run Instructions

Start the Streamlit dashboard from inside `CCTV_Testing/`:

```powershell
cd "d:\yolo E , Yoolo World\CCTV_Testing"
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`.

---

## Model Download Instructions

Models are downloaded automatically by Ultralytics into `CCTV_Testing/models/` on first run:

- **YOLOE (default):** `yoloe-11s-seg.pt` (Small, CPU-friendly, supports text prompts + segmentation masks). Ultralytics also downloads the MobileCLIP text encoder (`mobileclip_blt.ts`) automatically on first use.
- **YOLO-World (default):** `yolov8s-worldv2.pt` (Small v2, CPU-friendly, bounding boxes). Ultralytics uses OpenAI CLIP for text prompts.

**Offline / Manual Download:**
If your Windows machine is behind a restricted network, download the `.pt` files from the [Ultralytics Assets Releases](https://github.com/ultralytics/assets/releases) and place them directly in `CCTV_Testing/models/`.

---

## Troubleshooting Guide

| Issue | Likely Cause | Fix |
| :--- | :--- | :--- |
| **Slow inference on CPU** | Large image size or medium checkpoint | Set **Inference image size** to `416` or `512`, use `yoloe-11s-seg.pt` / `yolov8s-worldv2.pt`, and increase **Video frame sampling interval** (e.g., `15`–`30`). |
| **Out-of-memory (OOM) error** | High-resolution images or multiple apps open | Reduce image size to `416`, close other memory-heavy apps, and process fewer images per batch. |
| **Model download fails** | No internet / corporate proxy / SSL block | Manually download `yoloe-11s-seg.pt` and `yolov8s-worldv2.pt` into `CCTV_Testing/models/`. |
| **CLIP / MobileCLIP error** | First-time text encoder download blocked | Ensure `git` is installed or run once on an internet-connected network so Ultralytics caches the text encoder weights. |
| **Video won't play in browser** | OpenCV `mp4v` codec compatibility | Download the `.mp4` file and open it in VLC or Windows Media Player. |
| **`streamlit` not recognized** | Python Scripts folder not in PATH | Run with `python -m streamlit run app.py`. |
