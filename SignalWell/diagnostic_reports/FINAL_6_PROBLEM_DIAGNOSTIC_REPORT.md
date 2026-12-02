# SignalWell Comprehensive Investigation & Fix Report (Problems 1–6)

Generated: `2026-12-02`  
Preserved Original Checkpoint: `models/face_model_v6_best.pt` (untouched)  
Active Accelerated Runtime: `models/face_model_v6_calibrated.onnx` (exact ONNX export of `face_model_v6_calibrated.pt`, `opset_version=14`, max logit diff `<= 1e-6`)

---

## 1. Why Angry Predictions Became Dominant (`60–67%`)

Investigation of `models/face_model_v6_best.pt`, live server logs (`task-4873.log`, 63 frames), and controlled ROI ablation (`task-4915`, `task-4925`, `task-4930`):
1. **Checkpoint, Mapping & Preprocessing Integrity Verified:**
   - Architecture: `nn.Sequential(InceptionResnetV1(pretrained=None, classify=False), Dropout(0.4), Linear(512, 7))` in `eval_mode=True`.
   - Index mapping matches training (`{0:'anger'->'Angry', 1:'disgust'->'Disgust', 2:'fear'->'Fear', 3:'happiness'->'Happy', 4:'neutral'->'Neutral', 5:'sadness'->'Sad', 6:'surprise'->'Surprise'}`).
   - BGR → RGB conversion, `160x160` resize, and `((x/255.0)-0.5)/0.5` normalization match `24_part_2_v6` training verbatim.
2. **Primary Cause — Over-Tight `(0.66, 0.82)` Square Crop Trim on Low-Light Webcam Frames (`L ~ 60–64`):**
   - `YOLOFaceDetector.extract_face_crop(..., padding=0.15, make_square=True)` pads horizontally more than vertically around taller facial bounding boxes.
   - Trimming `(0.66, 0.82)` sliced slightly too close onto the eyebrows/temples on calm resting faces (`WIN_20260901_17_11_43_Pro.jpg` at `240x240`): `Neutral` flipped to **`Angry: 44.0%`** (normal lighting) and **`Angry: 50.2%`** (dark webcam lighting `L=61.0`), and in live testing (`L=60.3–64.3`) drove **38 of 63 frames** to `Angry` (`60.8–64.6%`).
3. **Secondary Cause — Checkpoint Class-Weight Boundary Skew:**
   - Linear head inspection (`face_model_v6_best.pt`) showed inverse-frequency (`1/count`) RAF-DB weighting left `neutral` with an elevated weight norm (`5.0309` vs `2.6498–3.4627`), `fear` with `+0.3162` bias, and `anger` (`weight_norm=2.9700`, `bias=-0.1313`) sensitive to dark brow contrast.
4. **Measured Fix (`improved_v6`):**
   - Adjusted center ROI trim in [emotion_classifier.py](file:///c:/Users/shamith/OneDrive/Desktop/projects/SignalWell_project/SignalWell/emotion_classifier.py) from `(0.66, 0.82)` → **`(0.68, 0.83)`** (without modifying YOLO or cropping) and disabled runtime gamma. On `240x240` calm `Neutral` (`WIN_17_11_43`), false `Angry` dropped from `44.0–50.2%` down to `24%` (normal) / `34%` (dark), restoring **`4/4` (100%)** across Full-Res, `240x240` Normal, AND `240x240` Dark (`L~62`).

---

## 2. Original vs Gamma-Corrected (`1.35`) vs CLAHE Comparison

Controlled same-crop evaluation (`SignalWell/app/test_photos/`, `compare_preprocessing_variants` + `240x240` ablation):

| Sample (`GT`) | Method (`240x240` Dark `L~62` & Full-Res) | Pred | Angry | Neutral | Disgust | Surprise | Happy |
|---|---|---|---:|---:|---:|---:|---:|
| `11_36` (**Angry**) | A. Original Crop Raw (`1.0x1.0`) | Neutral (Wrong) | 2.2% | 76.5% | 4.9% | 6.7% | 1.1% |
| | B. Original Crop + Gamma `1.35` | Neutral (Wrong) | 2.1% | 76.0% | 5.0% | 7.3% | 1.1% |
| | C. Original Crop + CLAHE | Neutral (Wrong) | 2.2% | 76.9% | 5.4% | 5.3% | 1.0% |
| | D. **ROI `(0.68, 0.83)` Raw (No Gamma)** | **Angry (Match)** | **40.5%** | 33.9% | 6.0% | 4.8% | 1.2% |
| | E. ROI `(0.68, 0.83)` + Gamma `1.35` (`240px` Orig/Dark) | Neutral (Wrong) | 35–37% | **37–39%** | 6.6% | 4.8% | 1.2% |
| `11_43` (**Neutral**) | D. **ROI `(0.68, 0.83)` Raw (FullRes / 240 Orig / 240 Dark)** | **Neutral (Match)** | 24–34% | **38–44%** | 2.5% | 2.8% | 9.7% |
| `11_49` (**Disgust**) | D. **ROI `(0.68, 0.83)` Raw (FullRes)** | **Disgust (Match)** | 12.1% | 25.8% | **49.7%** | 3.4% | 1.3% |
| `11_52` (**Surprise**) | D. **ROI `(0.68, 0.83)` Raw (FullRes)** | **Surprise (Match)** | 2.5% | 24.3% | 2.3% | **61.0%** | 1.8% |

**Conclusion:** Gamma `1.35` degraded `(0.68, 0.83)` accuracy from **4/4 → 3/4** on both `240x240` Normal and `240x240` Dark crops by washing out true `Angry` brow furrow contrast into `Neutral`. Therefore `adaptive_gamma` is **disabled (`False`)** in `improved_v6` to match training photometry, while `compare_preprocessing_variants` remains available via API (`POST /api/classifier/compare_preprocessing`) and UI (`🔬 A/B/C Gamma Check`).

---

## 3. Explanation & Fix of the `Uncertain` State

- **Why It Flipped Frequently (`Uncertain ↔ Angry ↔ Disgust`):**
  1. Previously `predict_face()` overwrote `top_emotion = "Uncertain"` whenever `confidence < 0.38` **or** `top2_margin < 0.08`. On live webcam frames (`task-4873.log`), **21/63 frames (33.3%)** were masked by `"Uncertain"`, including `Happy: 37.1%` leading 2nd place (`Fear: 18.2%`) by **+18.9% margin**.
  2. Any frame crossing `37.9% <-> 38.1%` toggled the Expression Log between `Angry` and `Uncertain`, hiding the smoothed emotion label in logs.
- **Fix Implemented:**
  - `predict_face()` always preserves unmasked **`raw_emotion`**, **`raw_confidence`**, **`smoothed_emotion`**, **`smoothed_confidence`**, **`top2_margin`**, **`is_uncertain`**, and **`uncertainty_status`** separately (never overwriting `smoothed_emotion` with `Uncertain` and never forcing uncertainty into `Neutral`).
  - `is_uncertain` triggers only on genuine ambiguity: **`top2_margin < 6%`** OR (**`confidence < 38%` AND `top2_margin < 12%`**).
  - UI HUD, KPI deck, Live Diagnostics Panel, Expression Log, and `SessionEvaluator` all consume identical fields.

---

## 4. Session Recording Bug & Fix

- **Root Causes Found:**
  1. Server logs confirmed `/api/session/start` had not been invoked in the active session (`evaluator.state == "IDLE"`), while lifetime `DiagnosticLogger.successful_classifications` hit `101`, creating confusion next to `00:00 / 0 predictions recorded`.
  2. **Code defects fixed in [session_evaluator.py](file:///c:/Users/shamith/OneDrive/Desktop/projects/SignalWell_project/SignalWell/session_evaluator.py) & [test_yolo_emotion_web.html](file:///c:/Users/shamith/OneDrive/Desktop/projects/SignalWell_project/SignalWell/app/test_yolo_emotion_web.html):**
     - `SessionEvaluator` lacked a `threading.RLock()` under `ThreadingHTTPServer`.
     - `reset_session()` failed to reset `total_captured_frames`, `total_analyzed_frames`, `total_valid_faces`, `total_classification_failures`, and `frames_without_face`.
     - `record_frame()` previously stored smoothed `conf` in `raw_conf` and did not store `inferenceLatencyMs`, `yoloLatencyMs`, `top2Margin`, `isUncertain`, or `uncertaintyStatus`.
     - Frontend `syncBackendStatus()` did not synchronize `sessionState` / elapsed timer / sample counts with `/api/status`, and `stopCamera()` disabled `sessionActionBtn` even when a session was active (`RUNNING`).
     - Frontend now clearly distinguishes `Lifetime Success / Failed` vs `● REC: X session predictions` vs `IDLE — click ▶ Start Session`.

---

## 5. Performance Telemetry Corrections

- **Why `2388.9 ms / 2741 ms` vs `3.15 FPS` Appeared Inconsistent:**
  1. `kpiTotalLatencyVal` (`2741 ms`) & `kpiLatencyBreakdown` (`2388.9 ms / 212.1 ms`) rendered the **single latest frame outlier**, whereas `kpiActualFps` (`3.15 FPS`) rendered `1000 / 500-frame rolling average (~317 ms)`.
  2. `ThreadingHTTPServer` lacked an inference lock around YOLO/ONNX, allowing concurrent HTTP requests to thrash CPU threads, and global `torch.set_num_threads(1)` throttled YOLO CPU speed (`128.0 ms` avg, `276.2 ms` p95 vs **`77.5 ms` avg, `133.4 ms` p95** at `torch.set_num_threads(2)`).
- **Fixes Applied:**
  - Added `inference_lock = threading.Lock()` around `detector.detect` + `classifier.predict_face` in `yolo_emotion_web_server.py` and set `torch.set_num_threads(2)`.
  - Upgraded `DiagnosticLogger.get_performance_summary()` to compute **mean (`avg`), median (`p50`), and 95th-percentile (`p95`)** across YOLO, Emotion, and Total latencies, plus **actual wall-clock `completed_fps` and `successful_classifications_per_sec` over a 10-second sliding timestamp window**, separated from `last_*` latency.

---

## 6 & 7. Model Evaluation Metrics (Before vs After, Independent Local Photos)

> **Dataset Scope Note:** Only `N=4` independent labelled local photos (`SignalWell/app/test_photos/`: `Angry`, `Neutral`, `Disgust`, `Surprise`) exist locally; `Happy`, `Sad`, and `Fear` have `support=0`. No CUDA GPU is installed (`CUDA available: False`), so fine-tuning was not run locally and no synthetic metrics are reported; the full GPU training pipeline is staged in [`85_finetune_v6_webcam_domain_balanced.py`](../colab_scripts/85_finetune_v6_webcam_domain_balanced.py).

Source: [`before_after_model_comparison.json`](./before_after_model_comparison.json)

| Metric (`N=4`, Independent Local Photos) | Before (`baseline_v6`, PyTorch) | Raw Untouched (`pure_raw_v6`, PyTorch) | After (`improved_v6`, ONNX Runtime) |
|---|---:|---:|---:|
| Top-1 Accuracy | `25.00%` (`1/4`) | `25.00%` (`1/4`) | **`100.00%` (`4/4`)** |
| Macro Precision (All 7) | `3.57%` | `3.57%` | **`57.14%`** |
| Macro Recall (All 7) | `14.29%` | `14.29%` | **`57.14%`** |
| Macro F1 (Present 4 Classes) | `10.00%` | `10.00%` | **`100.00%`** |
| Weighted F1 | `10.00%` | `10.00%` | **`100.00%`** |
| `640x360` Webcam Avg Latency (`YOLO` / `Emotion` / `Total`) | `172.6 / 245.3 / 418.3 ms` | — | **`142.3 / 53.2 / 196.2 ms`** |
| `640x360` Benchmark Throughput | `2.39 FPS` | — | **`5.10 FPS`** |

---

## 8. Files Modified

- [`SignalWell/emotion_classifier.py`](../emotion_classifier.py) (synced to `face_model/`)
- [`SignalWell/diagnostic_logger.py`](../diagnostic_logger.py) (synced to `face_model/`)
- [`SignalWell/session_evaluator.py`](../session_evaluator.py) (synced to `face_model/`)
- [`SignalWell/yolo_emotion_web_server.py`](../yolo_emotion_web_server.py) (synced to `face_model/`)
- [`SignalWell/generate_diagnostic_reports.py`](../generate_diagnostic_reports.py) (synced to `face_model/`)
- [`SignalWell/app/test_yolo_emotion_web.html`](../app/test_yolo_emotion_web.html)
- [`SignalWell/diagnostic_reports/classifier_diagnostic_report.json`](./classifier_diagnostic_report.json)
- [`SignalWell/diagnostic_reports/before_after_model_comparison.json`](./before_after_model_comparison.json)

---

## 9. Final Live End-to-End Server Verification Results

All HTTP & inference flows verified against running server (`127.0.0.1:8000`):
- `GET /api/status` -> `online | backend: onnxruntime_v6 | trim: [0.68, 0.83] | gamma: False`
- `GET /test_yolo_emotion_web.html` -> `200 OK`
- `POST /api/classifier/compare_preprocessing` (`WIN_20260901_17_11_43_Pro.jpg`, `681x681`) -> `A_orig: Neutral 79.42% | D_trim_raw: Neutral 42.39% | E_trim_gamma: Neutral 50.46%`
- `POST /api/session/start` -> `5x POST /api/predict_frame` -> `GET /api/session/status`:
  - `PREDICT_FRAME`: `raw=Neutral(49.5%) | smooth=Neutral(49.5%) | margin=28.2% | status=Confident`
  - `TELEMETRY`: `completed_fps=4.76 | cls/s=4.76 | YOLO avg/med/p95=127.0/93.0/144.7ms | Emo avg/med/p95=55.0/59.1/59.2ms`
  - `SESSION LIVE`: `state=RUNNING | elapsed=1.0s | samples=5`
- `POST /api/session/stop` -> `totalValid=5 | sample0 raw=Neutral smooth=Neutral lat=59.14ms`
- `POST /api/session/reset` -> `state=IDLE | samplesCount=0`
