# Low-SWaP Drone & Swarm Detection

A lightweight, CPU-ready **Drone & Swarm Detection** web application engineered for **Low-SWaP (Size, Weight, and Power)** edge deployment — combining an INT8-quantized **YOLO11n** ONNX model (`drone_swarm_nano.onnx`), **ByteTrack** multi-object tracking, real-time threat classification, and visual edge telemetry.

**Live App:** https://drone-swarm-detect-7sqzygqgn3kyfpj8nmjxyj.streamlit.app/

---

## Key Features

- **Edge CPU ONNX Inference (`onnxruntime`):** Runs quantized `drone_swarm_nano.onnx` on standard CPU (`CPUExecutionProvider`) with zero PyTorch runtime overhead.
- **Swarm Multi-Object Tracking (`ByteTrack`):** Assigns persistent UAV IDs (`#01`, `#02`, `#03`, ...) across frames and draws trajectory trails using `trackers` / `supervision`.
- **Optional Small-Drone Tiled Scan (2×2 High Recall):** Splits frames into overlapping 2×2 tiles plus a full-frame pass merged via NMS to catch small or distant UAVs.
- **3-Tier Swarm Threat Classification:**
  | Active Drones | Threat Status | Alert Level |
  |---|---|---|
  | `0` | `SECTOR CLEAR — PASSIVE MONITORING` | Green |
  | `1–2` | `SINGLE/PAIR UAV DETECTED` | Amber |
  | `3+` | `CRITICAL: DRONE SWARM DETECTED` | Red Alert |
- **Three Input Modes (No Hardware/Webcam Required):**
  1. **Built-in Demo Mode:** 1-click multi-UAV swarm video clip or real test UAV photo so visitors can test immediately.
  2. **Video Upload (`.mp4`, `.mov`, `.avi`):** Processes video with an adjustable frame-skip slider, live annotated preview, H.264 playback, and downloadable `.mp4`.
  3. **Image Upload (`.jpg`, `.png`, `.webp`):** Instant detection with bounding boxes, HUD overlay, and downloadable `.png`.
- **Low-SWaP Edge Telemetry Panel:**
  - Live CPU latency (`ms/frame`) and effective FPS
  - Model footprint (`MB`) and Peak Swarm Count
  - Visual **Swarm Activity Timeline** (`Active Drones` vs. `Video Time`) and **Peak Swarm Snapshot**
  - Collapsible **Stealth Burst Alert Log** with CSV export

---

## Model & Edge Optimization Pipeline

1. **Dataset:** Trained on 4,000 training and 600 validation samples streamed from [`pathikg/drone-detection-dataset`](https://huggingface.co/datasets/pathikg/drone-detection-dataset) on Hugging Face.
2. **Base Architecture:** Ultralytics **YOLO11n** trained at `640×640` for 20 epochs on Tesla T4 GPU.
3. **Edge Export & Quantization:** Exported to static-shape ONNX (`opset=17`, simplified) and compressed via `onnxruntime.quantization` (`quant_pre_process` + `QUInt8` dynamic quantization), yielding a ~2 MB edge-ready `drone_swarm_nano.onnx`.

---

## Repository Structure

```text
drone-swarm-detector/
├── app.py                   # Streamlit web app (ONNX inference, ByteTrack, telemetry UI)
├── drone_swarm_nano.onnx    # Quantized YOLO11n ONNX drone detector
├── requirements.txt         # Lightweight CPU-only Python dependencies
├── packages.txt             # System libraries for OpenCV & H.264 video (libgl1, libglib2.0-0, ffmpeg)
└── README.md
```

---

## Run Locally

1. Clone your repository and make sure `drone_swarm_nano.onnx` is in the project root:
   ```bash
   git clone https://github.com/kaiidiraizel-stack/drone-swarm-detect.git
   cd drone-swarm-detector
   ```
2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *(Optional on Linux/macOS for H.264 video re-encoding: ensure `ffmpeg` is installed.)*
3. Launch Streamlit:
   ```bash
   streamlit run app.py
   ```

---

## Deploy on Streamlit Community Cloud

1. Push `app.py`, `drone_swarm_nano.onnx`, `requirements.txt`, `packages.txt`, and `README.md` to a public GitHub repository.
2. Open [share.streamlit.io](https://share.streamlit.io/), click **Create app**, select your repository (`main` branch, `app.py`), and click **Deploy**.
