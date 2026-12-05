import io
import os
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
import requests
import streamlit as st
import supervision as sv
from PIL import Image

try:
    from trackers import ByteTrackTracker

    HAS_TRACKERS_LIB = True
except ImportError:
    HAS_TRACKERS_LIB = False

MODEL_PATH = Path("drone_swarm_nano.onnx")
HF_TEST_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=pathikg/drone-detection-dataset&config=default&split=test&offset=0&length=10"
)

st.set_page_config(
    page_title="Low-SWaP Drone & Swarm Detector",
    page_icon="🛸",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Threat Classification & HUD Helpers
# ---------------------------------------------------------------------------
def classify_swarm_threat(drone_count: int) -> tuple[str, str, tuple[int, int, int]]:
    """Return (status_label, hex_color, bgr_color) for active drone count."""
    if drone_count == 0:
        return "SECTOR CLEAR — PASSIVE MONITORING", "#16a34a", (40, 163, 22)
    if drone_count <= 2:
        return "SINGLE/PAIR UAV DETECTED", "#d97706", (6, 119, 217)
    return "CRITICAL: DRONE SWARM DETECTED", "#dc2626", (38, 38, 220)


def render_threat_banner(placeholder, drone_count: int) -> None:
    label, color, _ = classify_swarm_threat(drone_count)
    placeholder.markdown(
        f"""
        <div style="
            background-color: {color};
            color: #ffffff;
            padding: 0.75rem 1rem;
            border-radius: 0.5rem;
            font-weight: 700;
            font-size: 1.05rem;
            letter-spacing: 0.04em;
            text-align: center;
            margin-bottom: 0.75rem;
        ">
            {label} &nbsp;|&nbsp; ACTIVE DRONES: {drone_count}
        </div>
        """,
        unsafe_allow_html=True,
    )


def draw_hud_overlay(
    frame_bgr: np.ndarray,
    drone_count: int,
    latency_ms: float,
    eff_fps: float,
) -> np.ndarray:
    """Draw a compact Low-SWaP tactical HUD bar onto the top of the frame."""
    annotated = frame_bgr.copy()
    label, _, bgr_color = classify_swarm_threat(drone_count)
    h, w = annotated.shape[:2]
    bar_h = max(34, min(48, int(h * 0.07)))

    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.72, annotated, 0.28, 0, annotated)
    cv2.rectangle(annotated, (0, 0), (8, bar_h), bgr_color, -1)

    font_scale = max(0.42, min(0.7, w / 1400.0))
    thickness = 2 if w >= 720 else 1
    hud_left = f"{label}  |  UAVs: {drone_count}"
    hud_right = f"{latency_ms:.1f} ms | {eff_fps:.1f} FPS"

    cv2.putText(
        annotated,
        hud_left,
        (16, int(bar_h * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )
    (rw, _), _ = cv2.getTextSize(hud_right, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    cv2.putText(
        annotated,
        hud_right,
        (max(16, w - rw - 14), int(bar_h * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (203, 213, 225),
        thickness,
        cv2.LINE_AA,
    )
    return annotated


# ---------------------------------------------------------------------------
# ONNX Model Loading & Inference
# ---------------------------------------------------------------------------
@st.cache_resource
def load_onnx_engine(model_path_str: str):
    """Load ONNX Runtime CPU session and inspect input shape."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        model_path_str,
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    shape = input_meta.shape
    img_size = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 640
    model_mb = Path(model_path_str).stat().st_size / (1024 * 1024)
    return session, input_name, img_size, model_mb


def letterbox(
    image_bgr: np.ndarray,
    new_size: int,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize with unchanged aspect ratio using padding for YOLO inference."""
    h, w = image_bgr.shape[:2]
    ratio = min(new_size / w, new_size / h)
    new_unpad = (int(round(w * ratio)), int(round(h * ratio)))
    dw = (new_size - new_unpad[0]) / 2.0
    dh = (new_size - new_unpad[1]) / 2.0

    if (w, h) != new_unpad:
        resized = cv2.resize(image_bgr, new_unpad, interpolation=cv2.INTER_LINEAR)
    else:
        resized = image_bgr

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, ratio, (dw, dh)


def detect_drones(
    session: ort.InferenceSession,
    input_name: str,
    img_size: int,
    frame_bgr: np.ndarray,
    conf_thresh: float,
    iou_thresh: float,
) -> tuple[sv.Detections, float]:
    """Run ONNX inference + NMS on a single BGR frame and return (Detections, latency_ms)."""
    orig_h, orig_w = frame_bgr.shape[:2]
    padded, ratio, (pad_w, pad_h) = letterbox(frame_bgr, img_size)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    blob = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]

    t0 = time.perf_counter()
    outputs = session.run(None, {input_name: blob})
    latency_ms = (time.perf_counter() - t0) * 1000.0

    preds = np.squeeze(outputs[0])
    if preds.ndim != 2:
        return sv.Detections.empty(), latency_ms

    # Handle [4+nc, N] vs [N, 4+nc]
    if preds.shape[0] < preds.shape[1]:
        preds = preds.T

    if preds.shape[1] < 5:
        return sv.Detections.empty(), latency_ms

    scores = np.max(preds[:, 4:], axis=1)
    mask = scores >= conf_thresh
    if not np.any(mask):
        return sv.Detections.empty(), latency_ms

    preds = preds[mask]
    scores = scores[mask]

    cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    x1 = np.clip((cx - bw / 2.0 - pad_w) / ratio, 0.0, float(orig_w))
    y1 = np.clip((cy - bh / 2.0 - pad_h) / ratio, 0.0, float(orig_h))
    x2 = np.clip((cx + bw / 2.0 - pad_w) / ratio, 0.0, float(orig_w))
    y2 = np.clip((cy + bh / 2.0 - pad_h) / ratio, 0.0, float(orig_h))

    nms_boxes = np.column_stack([x1, y1, np.maximum(1.0, x2 - x1), np.maximum(1.0, y2 - y1)]).tolist()
    indices = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), conf_thresh, iou_thresh)
    if len(indices) == 0:
        return sv.Detections.empty(), latency_ms

    keep = np.array(indices).flatten().tolist()
    xyxy = np.column_stack([x1[keep], y1[keep], x2[keep], y2[keep]]).astype(np.float32)
    confs = scores[keep].astype(np.float32)
    class_ids = np.zeros(len(keep), dtype=int)
    return sv.Detections(xyxy=xyxy, confidence=confs, class_id=class_ids), latency_ms


# ---------------------------------------------------------------------------
# Tracking & Annotation Helpers
# ---------------------------------------------------------------------------
def create_bytetrack(frame_rate: int = 30):
    """Create a ByteTrack instance compatible with installed trackers/supervision."""
    if HAS_TRACKERS_LIB:
        for kwargs in (
            {"frame_rate": frame_rate, "minimum_consecutive_frames": 1},
            {"frame_rate": frame_rate},
            {},
        ):
            try:
                return ("trackers", ByteTrackTracker(**kwargs))
            except TypeError:
                continue

    for kwargs in (
        {"frame_rate": frame_rate, "minimum_consecutive_frames": 1},
        {"frame_rate": frame_rate},
        {},
    ):
        try:
            return ("sv", sv.ByteTrack(**kwargs))
        except TypeError:
            continue

    raise RuntimeError("ByteTrack tracker unavailable. Ensure 'trackers' or 'supervision' is installed.")


def update_bytetrack(tracker_pair, detections: sv.Detections) -> sv.Detections:
    kind, tracker = tracker_pair
    if kind == "trackers":
        return tracker.update(detections=detections)
    return tracker.update_with_detections(detections)


def build_annotators():
    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_thickness=1, text_scale=0.5, text_padding=4)
    trace_annotator = sv.TraceAnnotator(thickness=2, trace_length=35)
    return box_annotator, label_annotator, trace_annotator


def annotate_tracked_frame(
    frame_bgr: np.ndarray,
    detections: sv.Detections,
    box_annotator: sv.BoxAnnotator,
    label_annotator: sv.LabelAnnotator,
    trace_annotator: sv.TraceAnnotator | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Annotate frame with traces, bounding boxes, and '#01' style persistent IDs."""
    annotated = frame_bgr.copy()
    if len(detections) == 0:
        return annotated, []

    if detections.tracker_id is None or len(detections.tracker_id) == 0:
        track_ids = np.arange(1, len(detections) + 1, dtype=int)
        detections.tracker_id = track_ids
    else:
        track_ids = detections.tracker_id

    id_strings = [f"#{int(tid):02d}" for tid in track_ids]
    confs = detections.confidence if detections.confidence is not None else [1.0] * len(track_ids)
    labels = [f"{tid_str} UAV {float(c):.0%}" for tid_str, c in zip(id_strings, confs)]

    if trace_annotator is not None:
        annotated = trace_annotator.annotate(scene=annotated, detections=detections)
    annotated = box_annotator.annotate(scene=annotated, detections=detections)
    annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)
    return annotated, id_strings


def transcode_to_h264(raw_mp4: Path, final_mp4: Path) -> Path:
    """Re-encode OpenCV mp4v output to browser-playable H.264 when ffmpeg exists."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return raw_mp4

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(raw_mp4),
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(final_mp4),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if proc.returncode == 0 and final_mp4.exists() and final_mp4.stat().st_size > 0:
        return final_mp4
    return raw_mp4


# ---------------------------------------------------------------------------
# Built-in Demo Sample Generator (Real HF Test UAVs -> Photo & Swarm Clip)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def fetch_demo_uav_assets() -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """
    Fetch real public test drone images from Hugging Face Dataset Server and
    extract clean UAV patches for the 1-click Swarm Video & Image demo.
    Falls back gracefully if offline.
    """
    patches: list[np.ndarray] = []
    full_frames: list[np.ndarray] = []

    try:
        resp = requests.get(HF_TEST_ROWS_URL, timeout=12)
        resp.raise_for_status()
        rows = resp.json().get("rows", [])
        for entry in rows:
            row = entry.get("row", {})
            img_info = row.get("image", {})
            img_url = img_info.get("src")
            bboxes = row.get("objects", {}).get("bbox", [])
            if not img_url:
                continue

            img_resp = requests.get(img_url, timeout=12)
            img_resp.raise_for_status()
            pil_img = Image.open(io.BytesIO(img_resp.content)).convert("RGB")
            bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            full_frames.append(bgr)

            h, w = bgr.shape[:2]
            for box in bboxes:
                x, y, bw, bh = map(float, box)
                if bw < 18 or bh < 14:
                    continue
                pad_x = max(8, int(bw * 0.25))
                pad_y = max(8, int(bh * 0.25))
                x1 = max(0, int(x) - pad_x)
                y1 = max(0, int(y) - pad_y)
                x2 = min(w, int(x + bw) + pad_x)
                y2 = min(h, int(y + bh) + pad_y)
                crop = bgr[y1:y2, x1:x2]
                if crop.size > 0:
                    patches.append(crop)
    except Exception:
        pass

    if not full_frames:
        # Offline fallback: clean synthetic aerial sky backdrop
        sky = np.zeros((540, 960, 3), dtype=np.uint8)
        for row_idx in range(540):
            alpha = row_idx / 540.0
            sky[row_idx, :] = (
                int(215 - 45 * alpha),
                int(170 - 35 * alpha),
                int(115 - 20 * alpha),
            )
        full_frames.append(sky)

    base_bg = cv2.resize(full_frames[0], (960, 540), interpolation=cv2.INTER_LINEAR)
    demo_photo = full_frames[0]
    return demo_photo, [(base_bg, p) for p in patches[:4]]


def build_demo_swarm_video(output_path: Path) -> Path:
    """Create a 5-second 960x540 multi-UAV swarm clip for instant 1-click testing."""
    _, bg_and_patches = fetch_demo_uav_assets()
    bg = bg_and_patches[0][0] if bg_and_patches else np.full((540, 960, 3), 180, dtype=np.uint8)
    patches = [p for _, p in bg_and_patches]

    # Ensure 4 swarm members
    if not patches:
        synthetic = np.full((36, 54, 3), 35, dtype=np.uint8)
        cv2.line(synthetic, (6, 18), (48, 18), (20, 20, 20), 3)
        cv2.circle(synthetic, (27, 18), 7, (50, 50, 50), -1)
        patches = [synthetic] * 4
    while len(patches) < 4:
        patches.append(patches[len(patches) % len(patches)])

    fps = 18
    num_frames = 90
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (960, 540),
    )

    trajectories = [
        (80, 120, 820, 180),
        (140, 260, 860, 140),
        (60, 360, 780, 300),
        (200, 430, 880, 370),
    ]

    for f_idx in range(num_frames):
        t = f_idx / max(1, num_frames - 1)
        frame = bg.copy()
        for drone_idx, (sx, sy, ex, ey) in enumerate(trajectories):
            patch = patches[drone_idx]
            ph, pw = patch.shape[:2]
            scale = min(1.0, max(0.55, 72.0 / max(pw, ph)))
            rw, rh = max(24, int(pw * scale)), max(18, int(ph * scale))
            sprite = cv2.resize(patch, (rw, rh), interpolation=cv2.INTER_LINEAR)

            wave = int(18 * np.sin(t * 2.0 * np.pi + drone_idx))
            cx = int(sx + (ex - sx) * t)
            cy = int(sy + (ey - sy) * t + wave)
            x1 = max(0, min(960 - rw, cx - rw // 2))
            y1 = max(0, min(540 - rh, cy - rh // 2))

            # Feathered blend at edges so patch blends naturally into sky
            roi = frame[y1 : y1 + rh, x1 : x1 + rw]
            mask = np.ones((rh, rw, 1), dtype=np.float32)
            border = max(2, min(rw, rh) // 6)
            mask[:border, :, :] *= 0.65
            mask[-border:, :, :] *= 0.65
            mask[:, :border, :] *= 0.65
            mask[:, -border:, :] *= 0.65
            blended = (sprite.astype(np.float32) * mask + roi.astype(np.float32) * (1.0 - mask)).astype(np.uint8)
            frame[y1 : y1 + rh, x1 : x1 + rw] = blended

        writer.write(frame)

    writer.release()
    return output_path


# ---------------------------------------------------------------------------
# Video Processing Pipeline
# ---------------------------------------------------------------------------
def process_video_stream(
    video_path: Path,
    session: ort.InferenceSession,
    input_name: str,
    img_size: int,
    conf_thresh: float,
    iou_thresh: float,
    frame_skip: int,
    banner_ph,
    frame_ph,
    telemetry_phs: dict,
    model_mb: float,
) -> tuple[Path, int, float, float, list[dict]]:
    """Process an uploaded/demo video with ByteTrack and return output path + metrics."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Could not open video file.")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    if src_fps <= 1 or src_fps > 120:
        src_fps = 24.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    out_fps = max(1.0, src_fps / frame_skip)

    tmp_dir = Path(tempfile.mkdtemp(prefix="swarm_out_"))
    raw_mp4 = tmp_dir / "annotated_raw.mp4"
    final_mp4 = tmp_dir / "annotated_h264.mp4"
    writer = cv2.VideoWriter(
        str(raw_mp4),
        cv2.VideoWriter_fourcc(*"mp4v"),
        out_fps,
        (width, height),
    )

    tracker_pair = create_bytetrack(frame_rate=max(1, int(round(out_fps))))
    box_ann, lbl_ann, trace_ann = build_annotators()

    latencies: list[float] = []
    peak_swarm = 0
    alert_log: list[dict] = []
    last_logged_tier = None
    progress_bar = st.progress(0, text="Processing video frames on CPU...")

    frame_idx = 0
    processed_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_skip != 0:
                frame_idx += 1
                continue

            detections, lat_ms = detect_drones(
                session, input_name, img_size, frame, conf_thresh, iou_thresh
            )
            tracked = update_bytetrack(tracker_pair, detections)
            annotated, id_strings = annotate_tracked_frame(
                frame, tracked, box_ann, lbl_ann, trace_ann
            )

            drone_count = len(tracked)
            peak_swarm = max(peak_swarm, drone_count)
            latencies.append(lat_ms)
            avg_lat = float(np.mean(latencies))
            eff_fps = 1000.0 / avg_lat if avg_lat > 0 else 0.0

            annotated = draw_hud_overlay(annotated, drone_count, lat_ms, eff_fps)
            writer.write(annotated)

            # Log Stealth Burst Alert entries when UAVs are detected or threat level shifts
            threat_label, _, _ = classify_swarm_threat(drone_count)
            video_sec = frame_idx / src_fps
            if drone_count > 0 or (last_logged_tier is not None and last_logged_tier != threat_label):
                if drone_count >= 3 or last_logged_tier != threat_label or processed_count % 5 == 0:
                    alert_log.append(
                        {
                            "UTC_Timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                            "Video_Time_s": round(video_sec, 2),
                            "Frame": frame_idx,
                            "Active_Drones": drone_count,
                            "Track_IDs": ", ".join(id_strings) if id_strings else "—",
                            "Threat_Status": threat_label,
                            "Latency_ms": round(lat_ms, 1),
                        }
                    )
            last_logged_tier = threat_label

            # Update UI telemetry & live preview
            render_threat_banner(banner_ph, drone_count)
            frame_ph.image(
                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                channels="RGB",
                use_container_width=True,
            )
            telemetry_phs["latency"].metric("CPU Latency", f"{lat_ms:.1f} ms")
            telemetry_phs["fps"].metric("Effective FPS", f"{eff_fps:.1f}")
            telemetry_phs["size"].metric("Model Size", f"{model_mb:.2f} MB")
            telemetry_phs["peak"].metric("Peak Swarm Count", f"{peak_swarm}")

            processed_count += 1
            if total_frames > 0:
                progress_bar.progress(
                    min(1.0, (frame_idx + 1) / total_frames),
                    text=f"Processed frame {frame_idx + 1}/{total_frames} (skip={frame_skip})",
                )
            frame_idx += 1
    finally:
        cap.release()
        writer.release()
        progress_bar.empty()

    playable_mp4 = transcode_to_h264(raw_mp4, final_mp4)
    avg_lat_final = float(np.mean(latencies)) if latencies else 0.0
    eff_fps_final = 1000.0 / avg_lat_final if avg_lat_final > 0 else 0.0
    return playable_mp4, peak_swarm, avg_lat_final, eff_fps_final, alert_log


# ---------------------------------------------------------------------------
# Main Streamlit UI
# ---------------------------------------------------------------------------
def main() -> None:
    st.title("Low-SWaP Drone & Swarm Detection")
    st.caption("Edge CPU ONNX Inference + ByteTrack Multi-Object Swarm Telemetry")

    if not MODEL_PATH.exists():
        st.error(
            f"Model file `{MODEL_PATH}` not found in repository root (`{Path.cwd()}`). "
            "Upload `drone_swarm_nano.onnx` alongside `app.py` and refresh."
        )
        st.stop()

    session, input_name, img_size, model_mb = load_onnx_engine(str(MODEL_PATH))

    # --- Sidebar Controls ---
    with st.sidebar:
        st.header("Edge Sensor Controls")
        input_mode = st.radio(
            "Input Mode",
            ["Built-in Demo Mode", "Video Upload", "Image Upload"],
            index=0,
        )
        conf_thresh = st.slider("Confidence Threshold", 0.10, 0.90, 0.30, 0.05)
        iou_thresh = st.slider("NMS IoU Threshold", 0.20, 0.85, 0.45, 0.05)
        frame_skip = st.slider(
            "Video Frame-Skip (CPU Speedup)",
            min_value=1,
            max_value=10,
            value=2,
            help="Process every Nth frame for faster CPU throughput.",
        )
        st.divider()
        st.markdown(f"**ONNX Input:** `{img_size}×{img_size}` FP32/INT8")
        st.markdown("**Execution Provider:** `CPUExecutionProvider`")
        if st.button("Clear Stealth Alert Log"):
            st.session_state["alert_log"] = []
            st.session_state["peak_swarm"] = 0

    if "alert_log" not in st.session_state:
        st.session_state["alert_log"] = []
    if "peak_swarm" not in st.session_state:
        st.session_state["peak_swarm"] = 0

    # --- Layout: Threat Banner + Feed (Left) | Telemetry Panel (Right) ---
    banner_ph = st.empty()
    render_threat_banner(banner_ph, 0)

    col_feed, col_telem = st.columns([2.2, 1.0], gap="large")

    with col_telem:
        st.subheader("Low-SWaP Edge Telemetry")
        m1, m2 = st.columns(2)
        m3, m4 = st.columns(2)
        telemetry_phs = {
            "latency": m1.empty(),
            "fps": m2.empty(),
            "size": m3.empty(),
            "peak": m4.empty(),
        }
        telemetry_phs["latency"].metric("CPU Latency", "— ms")
        telemetry_phs["fps"].metric("Effective FPS", "—")
        telemetry_phs["size"].metric("Model Size", f"{model_mb:.2f} MB")
        telemetry_phs["peak"].metric("Peak Swarm Count", f"{st.session_state['peak_swarm']}")

        st.markdown("**Stealth Burst Alert Log**")
        log_ph = st.empty()
        csv_ph = st.empty()

    def refresh_alert_log_ui() -> None:
        records = st.session_state["alert_log"]
        if records:
            df = pd.DataFrame(records)
            log_ph.dataframe(df.tail(12), use_container_width=True, hide_index=True)
            csv_ph.download_button(
                "Download Alert Log (CSV)",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="stealth_burst_alert_log.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            log_ph.info("No detections logged yet. Run a test below.")

    with col_feed:
        frame_ph = st.empty()

        # ---------------- MODE 1: BUILT-IN DEMO ----------------
        if input_mode == "Built-in Demo Mode":
            st.subheader("1-Click Built-In Swarm Demo")
            demo_type = st.radio(
                "Choose Demo Sample",
                ["Swarm Video Clip (4 UAVs)", "Single/Multi UAV Photo"],
                horizontal=True,
            )
            if st.button("Run Built-in Demo", type="primary"):
                if demo_type == "Swarm Video Clip (4 UAVs)":
                    with st.spinner("Preparing demo swarm clip..."):
                        tmp_demo = Path(tempfile.gettempdir()) / "builtin_drone_swarm_demo.mp4"
                        build_demo_swarm_video(tmp_demo)

                    out_mp4, peak, avg_lat, eff_fps, new_logs = process_video_stream(
                        tmp_demo,
                        session,
                        input_name,
                        img_size,
                        conf_thresh,
                        iou_thresh,
                        frame_skip=1,
                        banner_ph=banner_ph,
                        frame_ph=frame_ph,
                        telemetry_phs=telemetry_phs,
                        model_mb=model_mb,
                    )
                    st.session_state["peak_swarm"] = max(st.session_state["peak_swarm"], peak)
                    st.session_state["alert_log"].extend(new_logs)
                    st.success(f"Demo complete — Avg CPU: {avg_lat:.1f} ms/frame ({eff_fps:.1f} FPS)")
                    st.video(str(out_mp4))
                    st.download_button(
                        "Download Annotated Demo Video (.mp4)",
                        data=out_mp4.read_bytes(),
                        file_name="demo_swarm_annotated.mp4",
                        mime="video/mp4",
                    )
                else:
                    with st.spinner("Loading demo UAV image..."):
                        demo_bgr, _ = fetch_demo_uav_assets()
                    detections, lat_ms = detect_drones(
                        session, input_name, img_size, demo_bgr, conf_thresh, iou_thresh
                    )
                    box_ann, lbl_ann, _ = build_annotators()
                    annotated, id_strings = annotate_tracked_frame(
                        demo_bgr, detections, box_ann, lbl_ann
                    )
                    drone_count = len(detections)
                    eff_fps = 1000.0 / lat_ms if lat_ms > 0 else 0.0
                    annotated = draw_hud_overlay(annotated, drone_count, lat_ms, eff_fps)

                    st.session_state["peak_swarm"] = max(st.session_state["peak_swarm"], drone_count)
                    threat_label, _, _ = classify_swarm_threat(drone_count)
                    st.session_state["alert_log"].append(
                        {
                            "UTC_Timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                            "Video_Time_s": 0.0,
                            "Frame": 0,
                            "Active_Drones": drone_count,
                            "Track_IDs": ", ".join(id_strings) if id_strings else "—",
                            "Threat_Status": threat_label,
                            "Latency_ms": round(lat_ms, 1),
                        }
                    )
                    render_threat_banner(banner_ph, drone_count)
                    frame_ph.image(
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        channels="RGB",
                        use_container_width=True,
                    )
                    telemetry_phs["latency"].metric("CPU Latency", f"{lat_ms:.1f} ms")
                    telemetry_phs["fps"].metric("Effective FPS", f"{eff_fps:.1f}")
                    telemetry_phs["peak"].metric("Peak Swarm Count", f"{st.session_state['peak_swarm']}")

        # ---------------- MODE 2: VIDEO UPLOAD ----------------
        elif input_mode == "Video Upload":
            st.subheader("Upload Drone / Swarm Video")
            uploaded_vid = st.file_uploader(
                "Choose a video file",
                type=["mp4", "mov", "avi"],
            )
            if uploaded_vid is not None:
                suffix = Path(uploaded_vid.name).suffix or ".mp4"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
                    tmp_in.write(uploaded_vid.read())
                    input_vid_path = Path(tmp_in.name)

                if st.button("Analyze Video & Track Swarm", type="primary"):
                    out_mp4, peak, avg_lat, eff_fps, new_logs = process_video_stream(
                        input_vid_path,
                        session,
                        input_name,
                        img_size,
                        conf_thresh,
                        iou_thresh,
                        frame_skip=frame_skip,
                        banner_ph=banner_ph,
                        frame_ph=frame_ph,
                        telemetry_phs=telemetry_phs,
                        model_mb=model_mb,
                    )
                    st.session_state["peak_swarm"] = max(st.session_state["peak_swarm"], peak)
                    st.session_state["alert_log"].extend(new_logs)
                    st.success(f"Video processed — Avg CPU: {avg_lat:.1f} ms/frame ({eff_fps:.1f} FPS)")
                    st.video(str(out_mp4))
                    st.download_button(
                        "Download Annotated Video (.mp4)",
                        data=out_mp4.read_bytes(),
                        file_name=f"annotated_{Path(uploaded_vid.name).stem}.mp4",
                        mime="video/mp4",
                    )

        # ---------------- MODE 3: IMAGE UPLOAD ----------------
        else:
            st.subheader("Upload Drone / Swarm Image")
            uploaded_img = st.file_uploader(
                "Choose an image file",
                type=["jpg", "jpeg", "png", "webp"],
            )
            if uploaded_img is not None:
                pil_img = Image.open(uploaded_img).convert("RGB")
                frame_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

                detections, lat_ms = detect_drones(
                    session, input_name, img_size, frame_bgr, conf_thresh, iou_thresh
                )
                box_ann, lbl_ann, _ = build_annotators()
                annotated, id_strings = annotate_tracked_frame(
                    frame_bgr, detections, box_ann, lbl_ann
                )
                drone_count = len(detections)
                eff_fps = 1000.0 / lat_ms if lat_ms > 0 else 0.0
                annotated = draw_hud_overlay(annotated, drone_count, lat_ms, eff_fps)

                st.session_state["peak_swarm"] = max(st.session_state["peak_swarm"], drone_count)
                threat_label, _, _ = classify_swarm_threat(drone_count)
                st.session_state["alert_log"].append(
                    {
                        "UTC_Timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                        "Video_Time_s": 0.0,
                        "Frame": 0,
                        "Active_Drones": drone_count,
                        "Track_IDs": ", ".join(id_strings) if id_strings else "—",
                        "Threat_Status": threat_label,
                        "Latency_ms": round(lat_ms, 1),
                    }
                )

                render_threat_banner(banner_ph, drone_count)
                annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                frame_ph.image(annotated_rgb, channels="RGB", use_container_width=True)

                telemetry_phs["latency"].metric("CPU Latency", f"{lat_ms:.1f} ms")
                telemetry_phs["fps"].metric("Effective FPS", f"{eff_fps:.1f}")
                telemetry_phs["peak"].metric("Peak Swarm Count", f"{st.session_state['peak_swarm']}")

                ok, buf = cv2.imencode(".png", annotated)
                if ok:
                    st.download_button(
                        "Download Annotated Image (.png)",
                        data=buf.tobytes(),
                        file_name=f"annotated_{Path(uploaded_img.name).stem}.png",
                        mime="image/png",
                    )

    refresh_alert_log_ui()


if __name__ == "__main__":
    main()
