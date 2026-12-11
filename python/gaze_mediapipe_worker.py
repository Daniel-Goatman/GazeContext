#!/usr/bin/env python3
"""MediaPipe Face Landmarker 3D Nose-Arrow + Blendshape Eye-Assist Gaze Worker.

Emits newline-delimited JSON (`GazeSample` schema) to stdout for `ExternalGazeWorkerClient`:
    {"timestamp": 1.23, "point": {"x": 0.52, "y": 0.44}, "confidence": 0.95,
     "source": "noseFallback", "isBlinking": false,
     "ray": {"x": 1.4, "y": -14.2}, "eyeOffset": {"x": 0.02, "y": -0.01},
     "blinkLeft": 0.03, "blinkRight": 0.04}

How the 3D Nose-Arrow works:
  1. MediaPipe FaceLandmarker (`face_landmarker.task`) outputs a metric 4x4
     `facial_transformation_matrix` (3x3 rotation R, 3D head center T in cm).
  2. Casts a 3D ray straight out of the face along `fwd = R @ [0, 0, 1]` from
     origin `T` and intersects it with the monitor plane `z = 0`:
         t = -T[2] / fwd[2]
         hit_x = T[0] + t * fwd[0]   (cm on monitor plane)
         hit_y = T[1] + t * fwd[1]   (cm on monitor plane)
  3. Maps `(hit_x, hit_y)` -> normalized screen `(x, y)` using either:
     - Saved 5-point linear calibration (`nose_calibration.json`, 3 params/axis:
       impossible to overfit!), or
     - Sensible physical MacBook/monitor defaults right out of the box.
  4. In `--mode hybrid`, adds a bounded, smoothed eye-look assist from MediaPipe's
     `eyeLookIn/Out/Up/Down` blendshapes so corners require less head turn.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Optional


class OneEuro1D:
    def __init__(self, min_cutoff: float = 0.8, beta: float = 0.03, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev: Optional[float] = None
        self.dx_prev: float = 0.0
        self.t_prev: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def filter(self, x: float, t: float) -> float:
        if self.x_prev is None or self.t_prev is None:
            self.x_prev = x
            self.t_prev = t
            self.dx_prev = 0.0
            return x
        dt = max(t - self.t_prev, 1.0 / 240.0)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        return x_hat


def clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


# MediaPipe 478-landmark 6-point eye contours for Geometric Eye Aspect Ratio (EAR).
# Order: (p1=outer/inner corner, p2=upper-1, p3=upper-2, p4=opposite corner, p5=lower-2, p6=lower-1)
LEFT_EYE_EAR_INDICES = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_EAR_INDICES = (362, 385, 387, 263, 373, 380)


def compute_eye_aspect_ratio(
    landmarks,
    indices: tuple[int, int, int, int, int, int],
    frame_w: float,
    frame_h: float,
) -> Optional[float]:
    """Compute aspect-ratio-corrected 6-point Geometric Eye Aspect Ratio (EAR).

    EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
    using pixel coordinates (x * frame_w, y * frame_h) so frame aspect ratio does not distort EAR.
    """
    if len(landmarks) <= max(indices):
        return None
    p1 = (landmarks[indices[0]].x * frame_w, landmarks[indices[0]].y * frame_h)
    p2 = (landmarks[indices[1]].x * frame_w, landmarks[indices[1]].y * frame_h)
    p3 = (landmarks[indices[2]].x * frame_w, landmarks[indices[2]].y * frame_h)
    p4 = (landmarks[indices[3]].x * frame_w, landmarks[indices[3]].y * frame_h)
    p5 = (landmarks[indices[4]].x * frame_w, landmarks[indices[4]].y * frame_h)
    p6 = (landmarks[indices[5]].x * frame_w, landmarks[indices[5]].y * frame_h)

    horiz = math.hypot(p1[0] - p4[0], p1[1] - p4[1])
    if horiz < 1e-6:
        return None
    v1 = math.hypot(p2[0] - p6[0], p2[1] - p6[1])
    v2 = math.hypot(p3[0] - p5[0], p3[1] - p5[1])
    return (v1 + v2) / (2.0 * horiz)


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def load_calibration(path: Optional[Path]) -> Optional[dict]:
    if not path or not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if "wx" in data and "wy" in data and len(data["wx"]) == 3 and len(data["wy"]) == 3:
            return data
    except Exception:
        return None
    return None


def map_ray_to_screen(hit_x: float, hit_y: float, cal: Optional[dict]) -> tuple[float, float]:
    """Maps metric 3D ray intersection (cm on z=0 monitor plane) to normalized screen (0..1)."""
    if cal is not None:
        wx = cal["wx"]
        wy = cal["wy"]
        sx = wx[0] + wx[1] * hit_x + wx[2] * hit_y
        sy = wy[0] + wy[1] * hit_x + wy[2] * hit_y
        return sx, sy

    # Zero-calibration physical MacBook/monitor default:
    # Camera sits at top-center of display (x=0, y=0, z=0).
    # In MediaPipe's camera space (unmirrored input), turning your nose to your LEFT
    # points toward +X in camera space, so screen_x = 0.5 - hit_x / screen_width_cm.
    # Looking DOWN below the top-bezel webcam gives negative hit_y (typically -2 cm to -28 cm).
    screen_width_cm = 38.0
    top_y_cm = -2.0
    bottom_y_cm = -28.0

    sx = 0.5 - (hit_x / screen_width_cm)
    sy = (top_y_cm - hit_y) / (top_y_cm - bottom_y_cm)
    return sx, sy


def run_simulated(frames: int, fps: float) -> int:
    dt = 1.0 / max(fps, 1.0)
    t = 0.0
    count = 0
    while frames <= 0 or count < frames:
        phase = t * 0.6
        x = clamp01(0.5 + 0.30 * math.sin(phase))
        y = clamp01(0.5 + 0.22 * math.cos(phase * 0.7))
        emit(
            {
                "timestamp": round(t, 4),
                "point": {"x": round(x, 5), "y": round(y, 5)},
                "confidence": 0.95,
                "source": "externalWorker",
                "isBlinking": False,
                "ray": {"x": round((0.5 - x) * 38.0, 3), "y": round(-2.0 - y * 26.0, 3)},
                "eyeOffset": {"x": 0.0, "y": 0.0},
                "blinkLeft": 0.02,
                "blinkRight": 0.02,
                "earLeft": 0.3,
                "earRight": 0.3,
            }
        )
        t += dt
        count += 1
        if frames <= 0 or count < frames:
            time.sleep(min(dt, 0.05))
    return 0


def _read_exact(stream, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def run_live(
    model_path: Path,
    calibration_path: Optional[Path],
    mode: str,
    camera_index: int,
    fps: float,
    frames: int,
    eye_assist_gain: float,
    stdin_jpeg: bool = False,
) -> int:
    import struct
    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    if not model_path.exists():
        sys.stderr.write(f"[gaze_mediapipe_worker] Model not found: {model_path}\n")
        return 2

    cal = load_calibration(calibration_path)
    cal_mtime = calibration_path.stat().st_mtime if (calibration_path and calibration_path.exists()) else 0.0

    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    cap = None
    if not stdin_jpeg:
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            sys.stderr.write(f"[gaze_mediapipe_worker] Failed to open camera index {camera_index}\n")
            return 3

    # Crisp One-Euro smoothing: higher min_cutoff & beta keep head turns responsive
    # (no syrupy/floaty lag) while still damping micro-tremor during stillness.
    filter_x = OneEuro1D(min_cutoff=1.35, beta=0.18, d_cutoff=1.0)
    filter_y = OneEuro1D(min_cutoff=1.35, beta=0.18, d_cutoff=1.0)
    eye_filter_x = OneEuro1D(min_cutoff=0.8, beta=0.05, d_cutoff=1.0)
    eye_filter_y = OneEuro1D(min_cutoff=0.8, beta=0.05, d_cutoff=1.0)

    # Micro-tremor deadzone (normalized screen units, ~0.6% = ~11px on 1080p).
    # Keeps the pointer rock-still during steady reading while moving immediately once
    # head motion exceeds the deadzone radius (with soft pull to avoid any step jump).
    deadzone_radius = 0.006
    anchor_x: Optional[float] = None
    anchor_y: Optional[float] = None

    t0 = time.monotonic()
    last_ts_ms = -1
    emitted = 0
    last_cal_check = t0
    stdin_buf = sys.stdin.buffer if stdin_jpeg else None

    try:
        while frames <= 0 or emitted < frames:
            if stdin_jpeg:
                header = _read_exact(stdin_buf, 4)
                if header is None:
                    break
                (length,) = struct.unpack(">I", header)
                if length == 0 or length > 20_000_000:
                    continue
                jpeg_bytes = _read_exact(stdin_buf, length)
                if jpeg_bytes is None:
                    break
                bgr = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
            else:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    time.sleep(0.01)
                    continue

            now = time.monotonic()
            elapsed = now - t0
            ts_ms = int(elapsed * 1000.0)
            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms

            # Hot-reload calibration file if updated on disk
            if calibration_path and (now - last_cal_check) > 1.0:
                last_cal_check = now
                if calibration_path.exists():
                    mtime = calibration_path.stat().st_mtime
                    if mtime != cal_mtime:
                        cal = load_calibration(calibration_path)
                        cal_mtime = mtime

            frame_h, frame_w = bgr.shape[:2]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_image, ts_ms)

            if not result.facial_transformation_matrixes:
                continue

            ear_l: Optional[float] = None
            ear_r: Optional[float] = None
            if result.face_landmarks:
                lms = result.face_landmarks[0]
                ear_l = compute_eye_aspect_ratio(lms, LEFT_EYE_EAR_INDICES, float(frame_w), float(frame_h))
                ear_r = compute_eye_aspect_ratio(lms, RIGHT_EYE_EAR_INDICES, float(frame_w), float(frame_h))

            mat = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64).reshape(4, 4)
            rot = mat[:3, :3]
            trans = mat[:3, 3]  # Head center in cm in camera space (z < 0 in front of camera)

            # Local +Z points straight out of the canonical face (along the nose arrow)
            fwd = rot @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
            norm = float(np.linalg.norm(fwd))
            if norm < 1e-6:
                continue
            fwd /= norm

            # Ensure ray points toward the screen plane z = 0
            if abs(fwd[2]) < 0.15:
                continue
            ray_t = -trans[2] / fwd[2]
            if ray_t <= 0.0:
                ray_t = abs(trans[2]) / abs(fwd[2])

            hit_x = float(trans[0] + ray_t * fwd[0])
            hit_y = float(trans[1] + ray_t * fwd[1])

            # Parse MediaPipe blendshapes for blinks and optional subtle eye-look assist
            blink_l = 0.0
            blink_r = 0.0
            eye_dx = 0.0
            eye_dy = 0.0
            if result.face_blendshapes:
                bs = {cat.category_name: float(cat.score) for cat in result.face_blendshapes[0]}
                blink_l = bs.get("eyeBlinkLeft", 0.0)
                blink_r = bs.get("eyeBlinkRight", 0.0)
                # Horizontal eye look: positive = user looking to their right on screen
                look_right = 0.5 * (bs.get("eyeLookOutRight", 0.0) + bs.get("eyeLookInLeft", 0.0))
                look_left = 0.5 * (bs.get("eyeLookOutLeft", 0.0) + bs.get("eyeLookInRight", 0.0))
                look_down = 0.5 * (bs.get("eyeLookDownLeft", 0.0) + bs.get("eyeLookDownRight", 0.0))
                look_up = 0.5 * (bs.get("eyeLookUpLeft", 0.0) + bs.get("eyeLookUpRight", 0.0))
                eye_dx = eye_filter_x.filter(look_right - look_left, elapsed)
                eye_dy = eye_filter_y.filter(look_down - look_up, elapsed)

            is_blinking = (blink_l > 0.55 and blink_r > 0.55)

            raw_x, raw_y = map_ray_to_screen(hit_x, hit_y, cal)
            if mode == "hybrid" and not is_blinking:
                raw_x += max(-0.14, min(0.14, eye_dx * eye_assist_gain))
                raw_y += max(-0.12, min(0.12, eye_dy * eye_assist_gain * 0.85))
                source = "hybridBlended"
            else:
                source = "noseFallback"

            smooth_x = clamp01(filter_x.filter(raw_x, elapsed))
            smooth_y = clamp01(filter_y.filter(raw_y, elapsed))
            # Check unclamped 3D nose-ray intersection against screen bounds + 12% edge padding
            # so turning your head away from the screen disables wink triggers cleanly.
            on_screen = (-0.12 <= raw_x <= 1.12) and (-0.12 <= raw_y <= 1.12)

            if anchor_x is None or anchor_y is None:
                anchor_x, anchor_y = smooth_x, smooth_y
            else:
                dist = math.hypot(smooth_x - anchor_x, smooth_y - anchor_y)
                if dist > deadzone_radius:
                    # Pull anchor smoothly along the displacement beyond the deadzone radius
                    # so exiting the deadzone has zero step/snap artifact.
                    excess = dist - deadzone_radius
                    ratio = excess / dist
                    anchor_x = clamp01(anchor_x + (smooth_x - anchor_x) * ratio)
                    anchor_y = clamp01(anchor_y + (smooth_y - anchor_y) * ratio)

            out_x, out_y = anchor_x, anchor_y

            emit(
                {
                    "timestamp": round(elapsed, 4),
                    "point": {"x": round(out_x, 5), "y": round(out_y, 5)},
                    "rawPoint": {"x": round(raw_x, 4), "y": round(raw_y, 4)},
                    "onScreen": on_screen,
                    "confidence": 0.96 if not is_blinking else 0.25,
                    "source": source,
                    "isBlinking": is_blinking,
                    "ray": {"x": round(hit_x, 3), "y": round(hit_y, 3)},
                    "eyeOffset": {"x": round(eye_dx, 4), "y": round(eye_dy, 4)},
                    "blinkLeft": round(blink_l, 3),
                    "blinkRight": round(blink_r, 3),
                    "earLeft": round(ear_l, 4) if ear_l is not None else None,
                    "earRight": round(ear_r, 4) if ear_r is not None else None,
                }
            )
            emitted += 1
    finally:
        if cap is not None:
            cap.release()
        landmarker.close()

    return 0


def main() -> int:
    default_model = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"
    default_cal = Path(__file__).resolve().parent.parent / "nose_calibration.json"

    parser = argparse.ArgumentParser(description="MediaPipe 3D Nose-Arrow Gaze Worker")
    parser.add_argument("--simulate", action="store_true", help="Emit simulated JSONL gaze samples")
    parser.add_argument("--stdin-jpeg", action="store_true", help="Read length-prefixed JPEG frames from stdin (shared macOS AVCaptureSession mode)")
    parser.add_argument("--frames", type=int, default=0, help="Stop after N frames (0 = run forever)")
    parser.add_argument("--fps", type=float, default=30.0, help="Target FPS")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--mode", choices=["nose", "hybrid"], default="nose", help="3D nose arrow only, or nose + blendshape eye assist")
    parser.add_argument("--eye-assist-gain", type=float, default=0.22, help="Scale for blendshape eye assist in hybrid mode")
    parser.add_argument("--model", type=str, default=str(default_model), help="Path to face_landmarker.task")
    parser.add_argument("--calibration", type=str, default=str(default_cal), help="Path to nose_calibration.json")
    args = parser.parse_args()

    if args.simulate:
        return run_simulated(args.frames, args.fps)

    return run_live(
        model_path=Path(args.model),
        calibration_path=Path(args.calibration) if args.calibration else None,
        mode=args.mode,
        camera_index=args.camera,
        fps=args.fps,
        frames=args.frames,
        eye_assist_gain=args.eye_assist_gain,
        stdin_jpeg=args.stdin_jpeg,
    )


if __name__ == "__main__":
    raise SystemExit(main())
