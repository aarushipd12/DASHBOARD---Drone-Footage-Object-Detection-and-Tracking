# Drone Footage Object Detection & Tracking — Interactive Dashboard

A Streamlit-based web application for real-time object detection and multi-object tracking on drone/aerial footage, built on top of a custom-trained YOLOv8 model with open-vocabulary (text-prompt) detection support.

This dashboard is the deployment layer for the [core detection pipeline](https://github.com/aarushipd12/YOLO-based-Object-Detection-and-Tracking), turning a trained model into an interactive tool for image and video inference.

**🔗 Live demo:** [(https://dashboard---drone-footage-object-detection-and-tracking-zv6wiv.streamlit.app/)]

**🔗 Model training repo:** [YOLO-based-Object-Detection-and-Tracking](https://github.com/aarushipd12/YOLO-based-Object-Detection-and-Tracking)

---

## Features

- **Two detection modes**
  - **Default Detection** — fixed-class inference using a custom-trained YOLOv8 model (`last.pt`), fine-tuned on aerial/drone footage (VisDrone-based).
  - **Text-Prompt Detection** — open-vocabulary detection powered by YOLO-World (`yolov8l-worldv2.pt`), allowing users to specify arbitrary target classes at inference time via a comma-separated text input (e.g. `car, person, bicycle`) instead of being limited to a fixed label set.
- **Image pipeline** uses **SAHI (Slicing Aided Hyper Inference)** — tiles the uploaded image into overlapping patches (512×512 for default detection, 256×256 for text-prompt) before running detection, improving recall on small/distant objects that a single full-frame pass tends to miss. Runs on GPU if available, otherwise CPU.
- **Video pipeline** runs frame-wise detection (no tiling) at a fixed 640px inference size, intentionally forced to CPU for stability on shared/limited-memory deployments, combined with:
  - **Frame-skip control** — only every Nth frame is run through the detector; skipped frames reuse the most recent tracked boxes, trading tracking freshness for throughput.
  - **Deep SORT tracking** to maintain consistent object IDs across frames rather than re-detecting from scratch each frame, with a class-to-track-ID map so labels persist correctly between detection frames.
  - Per-class colored bounding boxes and a live progress bar during processing.
- **Detection summaries** — per-class object counts (via `Counter`) and one-click download of the annotated image/video for both pipelines.
- **Memory-aware design** — a `memory_cleanup` context manager runs `gc.collect()` and clears CUDA cache after each inference call, with periodic garbage collection every 100 video frames and a live sidebar readout of system/GPU memory usage — relevant given the resource constraints of free-tier deployment environments.
- **Dark-themed UI** configured via Streamlit's native theming system plus custom CSS (responsive title sizing, gradient sidebar/main backgrounds, styled tabs) for a more polished look than Streamlit's defaults.

## Tech Stack

| Layer | Technology |
|---|---|
| Detection model | YOLOv8 (Ultralytics), YOLO-World (`yolov8l-worldv2.pt`) |
| Sliced inference | SAHI |
| Tracking | Deep SORT (`deep-sort-realtime`) |
| Frontend/App framework | Streamlit |
| Core ML/CV | PyTorch, OpenCV |
| Deployment | Streamlit Community Cloud |

## Architecture

```
                        Streamlit UI
              (mode selection, confidence slider,
                 class prompts, frame-skip slider)
                            │
              ┌─────────────┴─────────────┐
              ▼                           ▼
        Image tab                    Video tab
              │                           │
              ▼                           ▼
  Detection Mode Router          Detection Mode Router
   ├─ Default → last.pt          ├─ Default → last.pt
   └─ Prompt  → YOLO-World       └─ Prompt  → YOLO-World
              │                           │
              ▼                           ▼
   SAHI sliced inference          Frame-wise inference
   (512px/256px tiles,            (single pass, 640px,
    GPU if available)              CPU-forced) every
              │                    Nth frame (skip_frames)
              │                           │
              │                           ▼
              │                   Deep SORT tracker
              │                (persists IDs across
              │                 skipped frames too)
              ▼                           ▼
      Annotated image            Annotated video
      + per-class counts         + per-class counts
              │                           │
              └─────────────┬─────────────┘
                             ▼
                  Displayed + downloadable
                       in Streamlit UI
```

## Setup & Local Installation

```bash
# Clone the repo
git clone https://github.com/aarushipd12/<your-dashboard-repo-name>.git
cd <your-dashboard-repo-name>

# Create and activate a virtual environment
python -m venv venv
venv\Scripts\Activate.ps1      # Windows PowerShell
# source venv/bin/activate     # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

The app will open locally at `http://localhost:8501`.

## Usage

1. Choose **Image** or **Video** from the top tabs.
2. Select a detection mode:
   - **Default Detection** for the fixed set of trained classes.
   - **Text-Prompt Detection** to specify custom classes as a comma-separated list.
3. Upload a file and adjust the confidence threshold / frame-skip as needed.
4. View the annotated output with bounding boxes and (for video) tracked object IDs.

## Known Limitations

- **Video inference is intentionally CPU-only**, even when a GPU is available, to keep memory usage predictable on shared/free-tier hosting — this is a deliberate stability tradeoff, not an oversight, but it does mean video processing is noticeably slower than the GPU-accelerated image pipeline.
- **SAHI's sliced inference is used for images only.** Video frames run through a single 640px pass per processed frame rather than tiled inference, so small/distant object recall is lower on video than on still images.
- On skipped frames, the last known tracked boxes are redrawn rather than re-detected — at higher frame-skip values, boxes can visibly lag behind fast-moving objects between actual detection passes.
- Text-prompt detection via YOLO-World trades some accuracy for flexibility compared to the fixed-class model — expect more false positives at lower confidence thresholds.

## Acknowledgements

Built on the [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) and [YOLO-World](https://github.com/AILab-CVC/YOLO-World) models, [SAHI](https://github.com/obss/sahi) for sliced inference, and [Deep SORT](https://github.com/levan92/deep_sort_realtime) for tracking. Built in colaboration with @Shriya1807 as part of IITI Summer Of Code 2025.
