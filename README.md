# GazeContext

A native macOS menu-bar utility for coding agents that combines:

1. **Gaze Prediction (`GazeEstimator`)**: Apple Vision face/pupil/nose tracking with 5/9-point Ridge polynomial calibration, automatic nose/head-pose fallback under glasses glare or pupil dropout, blink freeze, and velocity-adaptive One-Euro temporal smoothing — plus a drop-in Python OpenCV/MediaPipe JSONL worker (`python/gaze_mediapipe_worker.py`).
2. **Text Box Detection, Dwell Stabilization & Smooth Overlay (`TextBoxTracker`)**: Global `ScreenCaptureKit` capture + hybrid `AXUIElement` / Gaze-ROI Apple Vision OCR + line-to-block clustering + velocity-gated dwell stabilizer (ignores brief saccades/glances) + transparent click-through `NSPanel` rendering smooth spring-animated curved corner brackets.
3. **Local Dictation & Context Indexing (`DictationRunner` + `GazeContextCore`)**: Uses on-device `parakeet-mlx` (`animaslabs/parakeet-tdt-0.6b-v3-mlx-4bit`), deduplicates revisited text sections into a canonical context index (`[ctx-1]`, `[ctx-2]`, ...), copies Markdown directly to the clipboard (with automatic `⌘V` insertion into focused text fields), and saves session folders (`transcript.md`, `session.json`, and cropped PNGs) under `~/Documents/GazeContext/sessions/`.

## Quick Start

```bash
cd ~/Documents/GazeContext

# Run the full test suite (unit + real Apple Vision OCR + real Parakeet MLX system test)
swift test

# Run the headless end-to-end system demo (outputs to sessions/demo-system-test/)
swift run GazeContextApp --demo-system-test

# Launch the menu bar app (includes "Preview Smooth Corner Overlay (Demo)" and live Session toggle)
swift run GazeContextApp
```

## Benchmarks

- Gaze prediction 3×3 model/filter comparison: [`docs/gaze-benchmark.md`](docs/gaze-benchmark.md)
- Text box OCR & 30-second dwell stabilizer comparison: [`docs/textbox-benchmark.md`](docs/textbox-benchmark.md)

## Permissions Needed for Live Use

When running a live session (not needed for headless tests or the overlay demo):
- **Screen Recording** (for global `ScreenCaptureKit` capture across apps)
- **Camera** (for live Apple Vision face/eye/nose tracking)
- **Microphone** (for dictation)
- **Accessibility** (optional; improves text-box accuracy in native/IDE views, falls back to Vision OCR everywhere)
