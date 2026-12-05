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

    font_scale = max(0.32, min(0.7, w / 1400.0))
    thickness = 2 if w >= 720 else 1
    hud_left = f"{label} | UAVs: {drone_count}"
    hud_right = f"{latency_ms:.1f}ms | {eff_fps:.1f}FPS"

    # Shrink font cleanly if frame is narrow/portrait so HUD never clips
    while font_scale > 0.28:
        (lw, _), _ = cv2.getTextSize(hud_left, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        (rw, _), _ = cv2.getTextSize(hud_right, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        if lw + rw + 42 <= w:
            break
        font_scale -= 0.04
        if font_scale < 0.45:
            thickness = 1

    cv2.putText(
        annotated,
        hud_left,
        (14, int(bar_h * 0.68)),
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
        (max(14, w - rw - 12), int(bar_h * 0.68)),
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


def _infer_single_crop(
    session: ort.InferenceSession,
    input_name: str,
    img_size: int,
    crop_bgr: np.ndarray,
    conf_thresh: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run raw ONNX inference on one BGR image/crop and return (xyxy, scores, latency_ms)."""
    orig_h, orig_w = crop_bgr.shape[:2]
    padded, ratio, (pad_w, pad_h) = letterbox(crop_bgr, img_size)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    blob = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]

    t0 = time.perf_counter()
    outputs = session.run(None, {input_name: blob})
    latency_ms = (time.perf_counter() - t0) * 1000.0

    preds = np.squeeze(outputs[0])
    if preds.ndim != 2:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), latency_ms

    if preds.shape[0] < preds.shape[1]:
        preds = preds.T
    if preds.shape[1] < 5:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), latency_ms

    scores = np.max(preds[:, 4:], axis=1)
    mask = scores >= conf_thresh
    if not np.any(mask):
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), latency_ms

    preds = preds[mask]
    scores = scores[mask].astype(np.float32)

    cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    x1 = np.clip((cx - bw / 2.0 - pad_w) / ratio, 0.0, float(orig_w))
    y1 = np.clip((cy - bh / 2.0 - pad_h) / ratio, 0.0, float(orig_h))
    x2 = np.clip((cx + bw / 2.0 - pad_w) / ratio, 0.0, float(orig_w))
    y2 = np.clip((cy + bh / 2.0 - pad_h) / ratio, 0.0, float(orig_h))
    xyxy = np.column_stack([x1, y1, x2, y2]).astype(np.float32)
    return xyxy, scores, latency_ms


def detect_drones(
    session: ort.InferenceSession,
    input_name: str,
    img_size: int,
    frame_bgr: np.ndarray,
    conf_thresh: float,
    iou_thresh: float,
    tiled_scan: bool = False,
) -> tuple[sv.Detections, float]:
    """Run ONNX inference (+ optional 2x2 tiled high-recall scan) and NMS."""
    all_boxes, all_scores, total_lat_ms = [], [], 0.0

    boxes, scores, lat_ms = _infer_single_crop(
        session, input_name, img_size, frame_bgr, conf_thresh
    )
    total_lat_ms += lat_ms
    if len(boxes) > 0:
        all_boxes.append(boxes)
        all_scores.append(scores)

    if tiled_scan:
        h, w = frame_bgr.shape[:2]
        overlap = 0.15
        mid_x, mid_y = w // 2, h // 2
        pad_x, pad_y = int(w * overlap), int(h * overlap)
        tile_coords = [
            (0, 0, min(w, mid_x + pad_x), min(h, mid_y + pad_y)),
            (max(0, mid_x - pad_x), 0, w, min(h, mid_y + pad_y)),
            (0, max(0, mid_y - pad_y), min(w, mid_x + pad_x), h),
            (max(0, mid_x - pad_x), max(0, mid_y - pad_y), w, h),
        ]
        for tx1, ty1, tx2, ty2 in tile_coords:
            crop = frame_bgr[ty1:ty2, tx1:tx2]
            if crop.size == 0:
                continue
            t_boxes, t_scores, t_lat = _infer_single_crop(
                session, input_name, img_size, crop, conf_thresh
            )
            total_lat_ms += t_lat
            if len(t_boxes) > 0:
                t_boxes[:, [0, 2]] += float(tx1)
                t_boxes[:, [1, 3]] += float(ty1)
                all_boxes.append(t_boxes)
                all_scores.append(t_scores)

    if not all_boxes:
        return sv.Detections.empty(), total_lat_ms

    merged_xyxy = np.vstack(all_boxes)
    merged_scores = np.concatenate(all_scores)
    nms_boxes = np.column_stack([
        merged_xyxy[:, 0],
        merged_xyxy[:, 1],
        np.maximum(1.0, merged_xyxy[:, 2] - merged_xyxy[:, 0]),
        np.maximum(1.0, merged_xyxy[:, 3] - merged_xyxy[:, 1]),
    ]).tolist()

    indices = cv2.dnn.NMSBoxes(nms_boxes, merged_scores.tolist(), conf_thresh, iou_thresh)
    if len(indices) == 0:
        return sv.Detections.empty(), total_lat_ms

    keep = np.array(indices).flatten().tolist()
    return (
        sv.Detections(
            xyxy=merged_xyxy[keep].astype(np.float32),
            confidence=merged_scores[keep].astype(np.float32),
            class_id=np.zeros(len(keep), dtype=int),
        ),
        total_lat_ms,
    )


# ---------------------------------------------------------------------------
# Tracking & Annotation Helpers
# ---------------------------------------------------------------------------
def create_bytetrack(frame_rate: int = 30, conf_thresh: float = 0.25):
    """Create a ByteTrack instance whose activation threshold tracks the UI slider."""
    act_thresh = max(0.10, float(conf_thresh))
    if HAS_TRACKERS_LIB:
        for kwargs in (
            {
                "track_activation_threshold": act_thresh,
                "high_conf_det_threshold": act_thresh,
                "minimum_iou_threshold": 0.1,
                "lost_track_buffer": 30,
                "minimum_consecutive_frames": 1,
                "frame_rate": frame_rate,
            },
            {
                "track_activation_threshold": act_thresh,
                "high_conf_det_threshold": act_thresh,
                "minimum_iou_threshold": 0.1,
                "lost_track_buffer": 30,
                "frame_rate": frame_rate,
            },
            {
                "track_activation_threshold": act_thresh,
                "lost_track_buffer": 30,
            },
            {},
        ):
            try:
                return ("trackers", ByteTrackTracker(**kwargs))
            except TypeError:
                continue

    for kwargs in (
        {
            "track_activation_threshold": act_thresh,
            "lost_track_buffer": 30,
            "minimum_matching_threshold": 0.7,
            "minimum_consecutive_frames": 1,
            "frame_rate": frame_rate,
        },
        {"track_activation_threshold": act_thresh, "frame_rate": frame_rate},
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
    tracked = (
        tracker.update(detections=detections)
        if kind == "trackers"
        else tracker.update_with_detections(detections)
    )
    if len(tracked) > 0 and tracked.tracker_id is not None:
        valid_mask = tracked.tracker_id >= 0
        tracked = tracked[valid_mask]
    return tracked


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
    tiled_scan: bool = False,
) -> tuple[bytes, int, float, float, list[dict], np.ndarray | None, list[dict]]:
    """Process an uploaded/demo video with ByteTrack and return video bytes + visual telemetry."""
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

    tracker_pair = create_bytetrack(
        frame_rate=max(1, int(round(out_fps))),
        conf_thresh=conf_thresh,
    )
    det_floor = max(0.10, conf_thresh * 0.6)
    box_ann, lbl_ann, trace_ann = build_annotators()

    latencies: list[float] = []
    peak_swarm = 0
    alert_log: list[dict] = []
    last_logged_tier = None
    progress_bar = st.progress(0, text="Processing video frames on CPU...")

    frame_idx = 0
    processed_count = 0
    peak_frame_rgb = None
    timeline_rows: list[dict] = []

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_skip != 0:
                frame_idx += 1
                continue

            detections, lat_ms = detect_drones(
                session,
                input_name,
                img_size,
                frame,
                det_floor,
                iou_thresh,
                tiled_scan=tiled_scan,
            )
            tracked = update_bytetrack(tracker_pair, detections)
            annotated, id_strings = annotate_tracked_frame(
                frame, tracked, box_ann, lbl_ann, trace_ann
            )

            drone_count = len(tracked)
            latencies.append(lat_ms)
            avg_lat = float(np.mean(latencies))
            eff_fps = 1000.0 / avg_lat if avg_lat > 0 else 0.0

            annotated = draw_hud_overlay(annotated, drone_count, lat_ms, eff_fps)
            writer.write(annotated)

            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            if peak_frame_rgb is None or drone_count > peak_swarm:
                peak_frame_rgb = annotated_rgb.copy()
            peak_swarm = max(peak_swarm, drone_count)

            video_sec = round(frame_idx / src_fps, 2)
            timeline_rows.append(
                {
                    "Video_Time_s": video_sec,
                    "Active_Drones": drone_count,
                    "Latency_ms": round(lat_ms, 1),
                }
            )

            # Log Stealth Burst Alert entries when UAVs are detected or threat level shifts
            threat_label, _, _ = classify_swarm_threat(drone_count)
            if drone_count > 0 or (last_logged_tier is not None and last_logged_tier != threat_label):
                if drone_count >= 3 or last_logged_tier != threat_label or processed_count % 5 == 0:
                    alert_log.append(
                        {
                            "UTC_Timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                            "Video_Time_s": video_sec,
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
                annotated_rgb,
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
    video_bytes = playable_mp4.read_bytes()
    avg_lat_final = float(np.mean(latencies)) if latencies else 0.0
    eff_fps_final = 1000.0 / avg_lat_final if avg_lat_final > 0 else 0.0
    return video_bytes, peak_swarm, avg_lat_final, eff_fps_final, alert_log, peak_frame_rgb, timeline_rows


def run_single_image_inference(
    frame_bgr: np.ndarray,
    session: ort.InferenceSession,
    input_name: str,
    img_size: int,
    conf_thresh: float,
    iou_thresh: float,
    tiled_scan: bool = False,
) -> tuple[np.ndarray, int, float, float, dict]:
    """Run detection on one image and return annotated RGB, count, latency, fps, and log entry."""
    detections, lat_ms = detect_drones(
        session, input_name, img_size, frame_bgr, conf_thresh, iou_thresh, tiled_scan=tiled_scan
    )
    box_ann, lbl_ann, _ = build_annotators()
    annotated_bgr, id_strings = annotate_tracked_frame(
        frame_bgr, detections, box_ann, lbl_ann
    )
    drone_count = len(detections)
    eff_fps = 1000.0 / lat_ms if lat_ms > 0 else 0.0
    annotated_bgr = draw_hud_overlay(annotated_bgr, drone_count, lat_ms, eff_fps)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    threat_label, _, _ = classify_swarm_threat(drone_count)
    log_entry = {
        "UTC_Timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
        "Video_Time_s": 0.0,
        "Frame": 0,
        "Active_Drones": drone_count,
        "Track_IDs": ", ".join(id_strings) if id_strings else "—",
        "Threat_Status": threat_label,
        "Latency_ms": round(lat_ms, 1),
    }
    return annotated_rgb, drone_count, lat_ms, eff_fps, log_entry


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
        conf_thresh = st.slider("Confidence Threshold", 0.10, 0.90, 0.25, 0.05)
        iou_thresh = st.slider("NMS IoU Threshold", 0.20, 0.85, 0.45, 0.05)
        frame_skip = st.slider(
            "Video Frame-Skip (CPU Speedup)",
            min_value=1,
            max_value=10,
            value=2,
            help="Process every Nth frame for faster CPU throughput.",
        )
        tiled_scan = st.checkbox(
            "Small-Drone Tiled Scan (High Recall)",
            value=False,
            help="Splits each frame into 2x2 overlapping tiles to catch distant/small drones (~4x slower on CPU).",
        )
        st.divider()
        st.markdown(f"**ONNX Input:** `{img_size}×{img_size}` FP32/INT8")
        st.markdown("**Execution Provider:** `CPUExecutionProvider`")
        if st.button("Clear Telemetry & Logs"):
            st.session_state["alert_log"] = []
            st.session_state["peak_swarm"] = 0
            st.session_state["last_video_bytes"] = None
            st.session_state["last_video_name"] = None
            st.session_state["last_timeline"] = []
            st.session_state["peak_frame_rgb"] = None

    for key, default in (
        ("alert_log", []),
        ("peak_swarm", 0),
        ("last_video_bytes", None),
        ("last_video_name", None),
        ("last_timeline", []),
        ("peak_frame_rgb", None),
    ):
        if key not in st.session_state:
            st.session_state[key] = default

    # --- Layout: Threat Banner + Feed (Left) | Visual Telemetry Panel (Right) ---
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

        st.markdown("**Swarm Activity Timeline**")
        chart_ph = st.empty()
        snapshot_ph = st.empty()
        raw_log_ph = st.empty()

    def refresh_visual_telemetry() -> None:
        timeline = st.session_state["last_timeline"]
        if timeline:
            t_df = pd.DataFrame(timeline).set_index("Video_Time_s")
            chart_ph.area_chart(t_df[["Active_Drones"]], height=170, use_container_width=True)
        else:
            chart_ph.caption("Run a video or demo clip to plot live drone counts over time.")

        peak_img = st.session_state["peak_frame_rgb"]
        if peak_img is not None:
            snapshot_ph.image(
                peak_img,
                caption=f"Peak Swarm Frame ({st.session_state['peak_swarm']} UAVs)",
                use_container_width=True,
            )

        records = st.session_state["alert_log"]
        with raw_log_ph.expander("Raw Stealth Burst Log & CSV Export", expanded=False):
            if records:
                df = pd.DataFrame(records)
                st.dataframe(df.tail(20), use_container_width=True, hide_index=True)
                st.download_button(
                    "Download Alert Log (CSV)",
                    data=df.to_csv(index=False).encode("utf-8"),
                    file_name="stealth_burst_alert_log.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            else:
                st.info("No detections logged yet.")

    with col_feed:
        frame_ph = st.empty()

        def handle_video_run(video_source: Path, download_name: str, skip_n: int) -> None:
            video_bytes, peak, avg_lat, eff_fps, new_logs, peak_rgb, timeline = process_video_stream(
                video_source,
                session,
                input_name,
                img_size,
                conf_thresh,
                iou_thresh,
                frame_skip=skip_n,
                banner_ph=banner_ph,
                frame_ph=frame_ph,
                telemetry_phs=telemetry_phs,
                model_mb=model_mb,
                tiled_scan=tiled_scan,
            )
            frame_ph.empty()
            st.session_state["peak_swarm"] = max(st.session_state["peak_swarm"], peak)
            st.session_state["alert_log"].extend(new_logs)
            st.session_state["last_video_bytes"] = video_bytes
            st.session_state["last_video_name"] = download_name
            st.session_state["last_timeline"] = timeline
            if peak_rgb is not None:
                st.session_state["peak_frame_rgb"] = peak_rgb
            render_threat_banner(banner_ph, peak)
            st.success(
                f"Annotated playback ready — Peak Swarm: {peak} UAVs | "
                f"Avg CPU: {avg_lat:.1f} ms/frame ({eff_fps:.1f} FPS)"
            )

        def handle_image_run(frame_bgr: np.ndarray, download_name: str) -> None:
            annotated_rgb, drone_count, lat_ms, eff_fps, log_entry = run_single_image_inference(
                frame_bgr, session, input_name, img_size, conf_thresh, iou_thresh, tiled_scan=tiled_scan
            )
            st.session_state["peak_swarm"] = max(st.session_state["peak_swarm"], drone_count)
            st.session_state["alert_log"].append(log_entry)
            st.session_state["peak_frame_rgb"] = annotated_rgb

            render_threat_banner(banner_ph, drone_count)
            frame_ph.image(annotated_rgb, channels="RGB", use_container_width=True)
            telemetry_phs["latency"].metric("CPU Latency", f"{lat_ms:.1f} ms")
            telemetry_phs["fps"].metric("Effective FPS", f"{eff_fps:.1f}")
            telemetry_phs["peak"].metric("Peak Swarm Count", f"{st.session_state['peak_swarm']}")

            annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".png", annotated_bgr)
            if ok:
                st.download_button(
                    "Download Annotated Image (.png)",
                    data=buf.tobytes(),
                    file_name=download_name,
                    mime="image/png",
                )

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
                    handle_video_run(tmp_demo, "demo_swarm_annotated.mp4", skip_n=1)
                else:
                    with st.spinner("Loading demo UAV image..."):
                        demo_bgr, _ = fetch_demo_uav_assets()
                    handle_image_run(demo_bgr, "demo_uav_annotated.png")

            if demo_type == "Swarm Video Clip (4 UAVs)" and st.session_state["last_video_bytes"]:
                st.video(st.session_state["last_video_bytes"], format="video/mp4")
                st.download_button(
                    "Download Annotated Video (.mp4)",
                    data=st.session_state["last_video_bytes"],
                    file_name=st.session_state["last_video_name"] or "demo_swarm_annotated.mp4",
                    mime="video/mp4",
                )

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
                    handle_video_run(
                        input_vid_path,
                        f"annotated_{Path(uploaded_vid.name).stem}.mp4",
                        skip_n=frame_skip,
                    )

            if st.session_state["last_video_bytes"]:
                st.video(st.session_state["last_video_bytes"], format="video/mp4")
                st.download_button(
                    "Download Annotated Video (.mp4)",
                    data=st.session_state["last_video_bytes"],
                    file_name=st.session_state["last_video_name"] or "annotated_swarm.mp4",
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
                handle_image_run(frame_bgr, f"annotated_{Path(uploaded_img.name).stem}.png")

    refresh_visual_telemetry()


if __name__ == "__main__":
    main()
