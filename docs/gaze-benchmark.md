# GazeEstimator Benchmark Report

Quantitative comparison of all **3 gaze estimation strategies × 3 temporal smoothing filters** implemented in `GazeEstimator` (zero external Swift dependencies, native macOS `Vision` + `AVFoundation` + pure-Swift Ridge regression).

## Benchmark Setup

- **Reference Display**: 1920 × 1080 px (normalized `(0, 0)` top-left to `(1, 1)` bottom-right).
- **Sample Rate**: 30 Hz synthetic landmark stream (`GazeSimulator(seed: 42)`).
- **Calibration**: 9-point 3×3 grid (`CalibrationGrid.ninePoint()`, 12 samples/point = 108 calibration frames) with natural posture variation and sensor noise.
- **Evaluation Scenario (22 s / 660 frames)**:
  - Steady reading fixations across all 4 screen quadrants + center with subtle reading micro-saccades.
  - 5 rapid step saccades between quadrants (used to measure **90% settling latency**).
  - 3 periodic **150 ms blinks** (`eyeOpenness < 0.25` with downward eyelid-occlusion spikes).
  - 2 sustained **2.0 s glasses-glare pupil dropouts** (`pupilConfidence = 0.0`, corrupted pupil coordinates while eyes remain open).
  - Continuous slow head posture drift (`yaw`, `pitch`, `roll`, `faceCenter`, `faceScale`) and realistic webcam landmark noise.

## 3 × 3 Quantitative Results (1920 × 1080, 30 Hz)

| Model | Filter | Overall RMSE (norm) | Overall RMSE (px) | Fixation Jitter (px) | Saccade 90% Latency (ms) | Dropout RMSE (px) | Blink RMSE (px) | Dropout+Blink RMSE (px) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| EyeAndPose | EMA | 0.3058 | 406.2 | 65.0 | 240.0 | 920.5 | 28.8 | 867.9 |
| EyeAndPose | OneEuro | 0.3095 | 408.6 | 30.7 | 93.3 | 950.0 | 30.0 | 895.7 |
| EyeAndPose | Kalman | 0.3028 | 405.0 | 35.8 | 206.7 | 937.3 | 36.8 | 883.8 |
| NoseFallback | EMA | 0.1220 | 187.0 | 79.7 | 300.0 | 167.1 | 154.8 | 165.8 |
| NoseFallback | OneEuro | 0.1144 | 175.9 | 80.2 | 180.0 | 168.5 | 155.3 | 167.1 |
| NoseFallback | Kalman | 0.1156 | 180.3 | 85.8 | 266.7 | 171.0 | 146.6 | 168.4 |
| HybridBlended | EMA | 0.0772 | 113.8 | 29.0 | 240.0 | 163.4 | 28.8 | 154.3 |
| **HybridBlended** | **OneEuro** | **0.0636** | **88.5** | **27.0** | **93.3** | **166.9** | **30.0** | **157.7** |
| HybridBlended | Kalman | 0.0677 | 97.2 | 31.8 | 206.7 | 171.4 | 36.8 | 162.0 |

*Reproducible via:*
```bash
swift test --filter GazeEstimatorTests/testFullBenchmarkMatrixAndReport
```

## Key Trade-Offs

### 1. Estimation Strategies
- **Option A — `EyeAndPoseGazeModel`**:
  - Highest precision during clean, unoccluded fixations (cancels head posture drift using eye-in-head offsets).
  - **Failure mode**: Completely breaks during glasses glare / pupil dropout (**920–950 px** dropout RMSE), dragging overall RMSE to **~406 px**.
- **Option B — `NoseFallbackGazeModel`**:
  - Uses only nose tip + head pose + face geometry — completely immune to glasses glare and pupil dropout (**167 px** dropout RMSE, easily distinguishing screen quadrants/regions).
  - **Limitation**: Cannot separate eye-only glances from head posture drift, resulting in higher fixation jitter (**~80 px**) and slower saccade response.
- **Option C — `HybridBlendedGazeModel`**:
  - Smoothstep-blends `EyeAndPoseGazeModel` and `NoseFallbackGazeModel` by `pupilConfidence`, holds the last valid gaze point smoothly during short blinks (`eyeOpenness < 0.25`), and automatically switches to `.noseFallback` when `pupilConfidence` drops.
  - Achieves the **best of both worlds**: **27.0 px** fixation jitter, **30.0 px** blink RMSE, **166.9 px** dropout RMSE (**5.7× better** than `EyeAndPose` under glare), and **88.5 px** overall RMSE.

### 2. Temporal Smoothing Filters
- **`ExponentialMovingAverageFilter` (EMA, `alpha = 0.25`)**:
  - Simple baseline with low fixation jitter (**29.0 px** on Hybrid), but suffers heavy saccade lag (**240.0 ms** 90% settling latency).
- **`OneEuroGazeFilter` (`minCutoff = 1.0`, `beta = 2.5`, `dCutoff = 1.0`)**:
  - Velocity-adaptive cutoff achieves **both** the lowest fixation jitter (**27.0 px**) and the fastest saccade settling (**93.3 ms**, ~2.8 frames at 30 Hz — **2.6× faster** than EMA and **2.2× faster** than Kalman).
- **`KalmanGazeFilter` (2D constant-velocity, `q = 35.0`, `r = 0.0012`)**:
  - Good middle ground (**97.2 px** overall RMSE, **31.8 px** jitter), useful when smooth velocity estimates are desired, though slower to settle after abrupt step saccades (**206.7 ms**) than OneEuro.

## Recommended Default Pipeline

**Default**: `HybridBlendedGazeModel` + `OneEuroGazeFilter` (available directly via `DefaultGazePipeline.makeRecommended()`).

- Best overall accuracy (**0.0636 norm / 88.5 px** on 1920×1080 across fixations, saccades, blinks, and glare dropouts).
- Tightest fixation stability (**27.0 px** jitter) for downstream text-box dwell locking.
- Snappiest quadrant switching (**93.3 ms** 90% saccade settling latency).
- Automatic, graceful degradation to `.noseFallback` under glasses glare or low light, and freeze-on-blink protection.

### Optional External Python Backend
For experiments with MediaPipe FaceMesh iris landmarks, `ExternalGazeWorkerClient` can spawn `python/gaze_mediapipe_worker.py` (which supports both `--simulate` and live OpenCV+MediaPipe webcam capture) and stream `GazeSample` JSONL directly into the same downstream pipeline.
