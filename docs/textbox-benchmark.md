# Text Box Detection & Dwell Stabilization Benchmark

This report documents empirical benchmarks for `TextBoxTracker` on macOS (Apple Silicon) using native `Vision`, `ScreenCaptureKit`, `ApplicationServices` (`AXUIElement`), `AppKit`, and `QuartzCore` with zero external dependencies.

All numbers below were measured directly by `swift test --scratch-path /tmp/gazecontext-build-task2 --filter TextBoxTrackerTests`.

---

## 1. Real Apple Vision OCR + Block Clustering Benchmark

### Test Fixture
- **Synthetic 1920×1080 4-pane coding workspace** (`SyntheticWorkspaceRenderer.render()`), rendered programmatically via CoreGraphics + CoreText:
  1. **Code Editor** (top-left, dark theme, Menlo 20pt, 7 lines of Swift)
  2. **Browser Docs** (top-right, light theme, Helvetica Neue 22pt, 6 lines of prose)
  3. **Terminal Error Log** (bottom-left, dark theme, Menlo 20pt, 6 lines of compiler errors)
  4. **PR Review Comment** (bottom-right, light theme, Helvetica Neue 22pt, 6 lines of review text)
- Each detector was timed over 3 iterations on the 1920×1080 `CGImage`.

### Measured Results

| Detector | Avg Latency | Min / Max | Blocks Detected | Token Recall | Tight-Text vs Pane Mean IoU |
|---|---:|---:|---:|---:|---:|
| `FullFrameVision(.fast)` | **31.0 ms** | 27.8 / 37.2 ms | 4 / 4 | 91.9% | 0.42 |
| `FullFrameVision(.accurate)` | **146.2 ms** | 144.9 / 148.9 ms | 4 / 4 | **100.0%** | 0.43 |
| `GazeROIVision(.accurate, 45×45%)` | **74.8 ms** | 74.4 / 75.8 ms | 1 / 1 (target) | **100.0%** | 0.48 |
| `AccessibilityTextProvider` (`AXUIElement`) | < 2 ms (when trusted) | — | App-dependent | 100% (native controls) | Exact UI frame |

> **Note on Mean IoU**: Ground-truth pane rectangles include empty bottom/right pane padding, whereas `TextBlockClusterer` tightly wraps the rendered text lines (desired for sleek corner-bracket framing). All 4 panes were cleanly separated across both horizontal column gutters and vertical pane gaps without cross-pane merging.

### Key Takeaways
- **`GazeROIVision(.accurate, 45×45%)`** cuts `.accurate` OCR latency nearly in half (**74.8 ms vs 146.2 ms**, ~2.0× speedup) while preserving **100.0% token recall** on code and prose, easily fitting inside the 4 FPS (250 ms budget) screen capture loop with plenty of headroom.
- **`FullFrameVision(.fast)`** is fastest (**31.0 ms**) and finds all 4 blocks cleanly, making it ideal as a fallback when no gaze hint is available, though punctuation/identifier recall drops slightly on dense code (`91.9%` vs `100.0%`).
- **`HybridTextDetector`** (`AccessibilityTextProvider` + `GazeROIVision` fallback) gets near-instant native text when Accessibility permission is granted and seamlessly falls back to `GazeROIVision(.accurate)` when AX is unavailable or the app renders custom/canvas/WebView text.

---

## 2. 30-Second Noisy Gaze Replay Benchmark (Dwell Stabilizers)

### Test Trace (`GazeReplayBenchmarkRunner.generateTrace`)
- **Duration**: 30.0 seconds at 30 Hz (900 gaze samples, deterministic seed `42`).
- **Schedule**:
  - `0–6s`: Reading Code Editor (with **2 brief 0.40s glances** to Browser Docs at `2.0–2.4s` and `4.2–4.6s`)
  - `6–12s`: Genuinely switches to Browser Docs (with **1 brief 0.35s glance** to Terminal at `9.0–9.35s`)
  - `12–18s`: Genuinely switches to Terminal Error Log (with **1 brief 0.40s glance** to PR Comment at `15.0–15.4s`)
  - `18–24s`: Genuinely switches to PR Review Comment
  - `24–30s`: Returns to Code Editor
- **Noise & Realism**:
  - Gaussian fixation jitter (`σ = 0.012` normalized screen units) + natural reading sweep inside each pane.
  - Periodic 100 ms blink dropouts (`isBlinking = true`, `confidence = 0.1`).
  - Per-frame OCR bounding-box jitter (`σ = 0.003`) and randomized raw block IDs to stress `BlockIdentityMatcher`.

### Measured Results

| Stabilizer | False Switches (Brief Glances) | True Switches Caught | Avg Switch Latency | Max Switch Latency | Lock Stability (% Fixation Time) | Total Transitions (Ideal = 5) |
|---|---:|---:|---:|---:|---:|---:|
| `SlidingWindowMajority` (3.5s, 55%) | **0** | 4 / 4 | 1.83 s | 1.93 s | 71.9% | 5 |
| `ExponentialDecayHysteresis` (τ=1.8s) | **0** | 4 / 4 | 1.65 s | 1.73 s | 74.1% | 5 |
| **`VelocityGatedDwell` (Winner)** | **0** | **4 / 4** | **1.40 s** | **1.47 s** | **78.2%** | **5** |

### Key Takeaways
- All three stabilizers achieved **0 false switches** across all 4 brief glances and preserved block identity across per-frame OCR jitter via `BlockIdentityMatcher` (spatial IoU + token Jaccard similarity).
- **`VelocityGatedDwellStabilizer`** is the clear winner:
  - **Fastest true-switch latency**: `1.40s` average (`0.43s` faster than `SlidingWindowMajority` and `0.25s` faster than `ExponentialDecayHysteresis`).
  - **Highest lock stability**: `78.2%` of all fixation frames locked to the ground-truth region (including initial acquisition and 4 full switches).
  - **Zero false switches**: Saccade velocity gating ignores rapid transit frames and the `0.65s` consecutive fixation gate cleanly rejects `0.35–0.40s` glances.

---

## 3. Recommended Defaults (`TextBoxTrackerDefaults`)

- **Default Detector**: `HybridTextDetector(accessibilityProvider: AccessibilityTextProvider(), visionFallback: GazeROIVisionTextDetector(roiWidthFraction: 0.45, roiHeightFraction: 0.45, mode: .accurate))`
  - Combines zero-latency Accessibility extraction (when permitted) with `74.8 ms` / `100%` recall gaze-ROI Vision OCR, falling back to full-frame Vision OCR whenever `gazeHint` is `nil`.
- **Default Stabilizer**: `VelocityGatedDwellStabilizer()`
  - Zero false switches on brief glances, `1.40s` average true-switch latency, `78.2%` lock stability, and full cross-frame identity tracking.
- **Overlay Animation**: `CornerBracketOverlayController` powered by `OverlaySpringAnimator` (critically-damped 60fps spring convergence in `< 0.75s` with fade-in/out and no abrupt snapping).
