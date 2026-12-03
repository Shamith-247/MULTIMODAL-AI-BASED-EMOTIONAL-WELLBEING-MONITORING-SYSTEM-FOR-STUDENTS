# SignalWell Facial Emotion Reliability Investigation & Final Deliverable Report (Phases 1–8)

**Date:** 2026-12-03  
**Original Preserved Checkpoint:** `models/face_model_v6_best.pt` (untouched backup, reported RAF-DB `test_acc = 0.89404296875`)  
**Active Runtime Model:** `models/face_model_v6_calibrated.onnx` (exact ONNX export of `face_model_v6_calibrated.pt`, `2.bias[fear] -= 0.35`, linear weights and other 6 biases untouched, `max_abs_logit_diff_vs_pytorch <= 1e-6`, `eval_mode=True`)  
**Running Live Server:** `http://localhost:8000/test_yolo_emotion_web.html`

---

## 1. Exact Class Mapping Table & Match Confirmation (Phase 1)

| Output Index | Training Label (`face_model_v6_best.pt` / RAF-DB) | Inference Raw Key (`CKPT_INDEX_TO_NAME`) | Inference Display Label (`RAW_TO_DISPLAY`) | Frontend Label (`EKMAN_CLASSES`) |
|---:|---|---|---|---|
| 0 | `anger` | `anger` | `Angry` | `Angry` |
| 1 | `disgust` | `disgust` | `Disgust` | `Disgust` |
| 2 | `fear` | `fear` | `Fear` | `Fear` |
| 3 | `happiness` | `happiness` | `Happy` | `Happy` |
| 4 | `neutral` | `neutral` | `Neutral` | `Neutral` |
| 5 | `sadness` | `sadness` | `Sad` | `Sad` |
| 6 | `surprise` | `surprise` | `Surprise` | `Surprise` |

- **Match Confirmation:** 100% exact across training script (`SignalWell/colab_scripts/24_part_2_v6_face_vggface2_backbone_cutmix_ema_10_cro.py`), backend classifier (`SignalWell/emotion_classifier.py`), logger/server (`SignalWell/diagnostic_logger.py`, `SignalWell/yolo_emotion_web_server.py`), and frontend UI (`SignalWell/app/test_yolo_emotion_web.html`).

---

## 2. Model Verification & Preprocessing Audit Report (Phases 1 & 2)

- **Architecture:** `nn.Sequential(InceptionResnetV1(pretrained=None, classify=False), Dropout(0.4), Linear(512, 7))`
- **Eval Mode:** `eval_mode=True` (`Dropout(0.4)` and BatchNorm running stats frozen cleanly).
- **Color Conversion:** OpenCV BGR webcam/image crop -> `cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)` (matches PIL RGB in `24_part_2_v6`).
- **Resize & Normalization:** `160x160x3`, normalized `((px / 255.0) - 0.5) / 0.5` -> `[-1.0, 1.0]` (`mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]`, `float32`, `[1, 3, 160, 160]`).
- **Face ROI Framing Mismatch Diagnosed:**
  - `24_part_2_v6` trained on `deanngkl/raf-db-7emotions` (tightly aligned face crops).
  - Untrimmed `YOLOFaceDetector.extract_face_crop(..., padding=0.15, make_square=True)` includes substantial background/hair/chin/shoulders, causing `pure_raw_v6` (`face_model_v6_best.pt`) and `A_original_crop_raw` to predict **`Neutral` on 4/4 local test photos** (`73.0%–79.3%` at full resolution; `70.1%–77.2%` at `640px` webcam scale).
  - Aspect-preserving symmetric `0.73x0.73` ROI trim (`improved_v6`) matches tight facial framing without squeezing facial height/width (`aspect_preserving_1_to_1 = True`), improving 4-photo Top-1 accuracy from **25.00% (1/4)** to **75.00% (3/4)** and Macro F1 (present classes) from **10.00%** to **75.00%**.
- **Controlled Preprocessing A/B/C/D/E Evaluation (Full-Res Local Photos):**
  - `A_original_crop_raw`: 1/4 (`WIN_11_36 -> Neutral 77.9%`, `WIN_11_43 -> Neutral 79.3%`, `WIN_11_49 -> Neutral 75.8%`, `WIN_11_52 -> Neutral 73.0%`).
  - `B_original_crop_gamma_1_35` & `C_original_crop_clahe`: 1/4 (still predicted `Neutral` 71.9%–79.4% across all 4).
  - `D_trimmed_roi_raw (0.73x0.73)`: `WIN_11_43 -> Neutral (40.8%, Happy 31.0%)`, `WIN_11_49 -> Disgust (70.9%)`, `WIN_11_52 -> Surprise (56.7%)`, `WIN_11_36 -> Neutral (58.9%, Angry 20.2%)` (**3/4**). (Note: at 640px `before_after_model_comparison.json` run of `improved_v6`: `WIN_11_36 -> Angry`, `WIN_11_49 -> Disgust`, `WIN_11_52 -> Surprise`, `WIN_11_43 -> Neutral`? `3/4`; see JSON matrix `[1,1,1,0]` across `Disgust, Surprise, Angry, Neutral`).
  - `E_trimmed_roi_gamma_1_35`: Reduced `Happy` probability on `WIN_11_43` (`30.97% -> 25.90%`) and raised `Angry` (`10.5% -> 12.1%`), confirming `adaptive_gamma=False, use_clahe=False` should remain disabled.

---

## 3. Root Causes of Emotion Misclassification (`Angry`, `Disgust`, `Neutral`, `Sad`, `Happy`)

1. **Backlit Lighting + Chin/Shadow Domain Shift:** Direct inspection of local test frames (`WIN_20260901_17_11_43_Pro.jpg`, `11_36_Pro.jpg`) shows strong window backlighting on viewer's left, casting the right brow/cheek into shadow (`L ~ 60–88`) next to a dark beard, suppressing mouth/eye feature contrast (`Happy` & `Sad` activations drop into `Angry` / `Neutral`).
2. **RAF-DB Inverse-Frequency Weight & Linear Head Bias Skew (`face_model_v6_best.pt`):**
   - `2.weight` cosine similarity across all 21 emotion pairs shows **`anger` and `disgust` are the ONLY pair with positive cosine similarity (`+0.095`)**; all other 20 pairs are negative (`-0.007` to `-0.382`).
   - `2.bias`: `fear: +0.3162`, `disgust: +0.0488`, `happiness: -0.1286`, `anger: -0.1313`, `surprise: -0.1662`, `sadness: -0.1799`, `neutral: -0.2854`. `2.weight` norm for `neutral` (`5.031`) vs others (`2.650–3.463`).
3. **Training vs Webcam Crop Alignment Gap:** `24_part_2_v6` used `update_ema()` syncing parameters only (skipping BatchNorm `running_mean`/`running_var`) and trained strictly on aligned RAF-DB crops without dark backlit webcam frames.
4. **Raw vs Smoothed & Uncertainty Logging/Hysteresis Bugs (newly fixed in this session):**
   - **Logger Bug Fixed:** Previously `yolo_emotion_web_server.py` passed smoothed `probs` into `diag_logger.record_inference(..., probabilities=probs)`, omitting `raw_probabilities`.
   - **2-Frame Hysteresis Bug Fixed:** In `SES-20261203-200215` (170 predictions), the 2-frame lag hysteresis mislabeled **22 of 170 frames (12.9%)**: **15 frames** below `<38%` confidence or `<6%` top-2 margin (including `Δ=0.3%`, `Δ=1.0%`, `Δ=1.2%`) were falsely labeled `Confident`, while **7 frames** above thresholds (up to `Δ=23.8%`) were falsely labeled `Uncertain`.
   - **Rigid EMA Lag Bug Fixed:** Fixed `ema_alpha=0.35` allowed a 65% stale carry-over to invert sharp transitions (e.g., `SES-20261203-200215` Frame 55: `raw=Angry 74.2%` -> `smoothed=Disgust 35.8%`; Frame 163: `raw=Neutral 37.1%` -> `smoothed=Angry 42.0%`).

---

## 4 & 5. Raw vs Smoothed Separation & Uncertainty Handling Investigation

- **Separation Implemented End-to-End:**
  - `FacialEmotionClassifier.predict_face()` now outputs distinct `single_frame_prediction`, `single_frame_confidence`, `single_frame_probs` (all 7 raw probs), `raw_top2_margin`, `raw_is_uncertain`, separately from `final_probs`, `top_emotion`, `confidence`, `top2_margin`, `is_uncertain`, `effective_ema_alpha`, and `ema_l1_shift`.
  - `DiagnosticLogger.record_inference()` & CSV/JSON exports store `raw_probabilities` (`raw_Happy..raw_Neutral`) alongside `smoothed_probabilities` (`Happy..Neutral`).
- **Shift-Adaptive EMA (`predict_face`):**
  - During steady holds (`L1 <= 0.35`), retains `alpha = 0.35` to smooth jitter; during real expression shifts (`L1 >= 0.85`), scales `alpha` monotonically up to `0.72`.
  - **Verified Transition Test (`Disgust -> Surprise`):**
    - `Disgust 1–3`: `raw=Disgust (70.9%) -> sm=Disgust (70.9%)`, `alpha=0.35, L1=0.0`.
    - `Switch->Surprise 1`: `raw=Surprise (56.7%) -> sm=Surprise (41.5%)`, `alpha=0.72, L1=1.4314` (`Confident` immediately without Disgust lag).
- **Direct Uncertainty Classification (No Arbitrary Threshold Lowering, No Forced Neutral):**
  - Removed 2-frame lag hysteresis; marks `is_uncertain = True` immediately whenever `confidence < 0.38` (`Low Conf`, with margin `< 0.12`) OR `top2_margin < 0.06` (`Low Δ`), preserving exact top prediction candidate and reporting `Uncertain` separately.

---

## 6 & 7. Expression Validation Mode Implementation (Phase 3)

Updated in `SignalWell/diagnostic_logger.py`, `SignalWell/yolo_emotion_web_server.py`, and `SignalWell/app/test_yolo_emotion_web.html`:
- **Testing Sequence & Guided Runner:** Ordered `Happy -> Angry -> Disgust -> Sad -> Surprise -> Fear -> Neutral` with a **Run 7-Expr Sequence** button (alongside manual single-expression testing).
- **Buffer Reset & Stabilization Period (Zero Model Reload):**
  - `/api/controlled_test/start` clears `face_ema_tracker` AND `classifier.reset_temporal_state()`, then waits **`1.5s` stabilization** (`stabilizing=True`, verified `sample_count == 0` while user holds expression) before recording the **`10s` default** trial window.
- **Recorded Metrics & Exports:** Records `raw_prediction`, `raw_confidence`, `smoothed_prediction`, `smoothed_confidence`, `raw_probabilities` (7 raw probs), `smoothed_probabilities`, `top2_margin_pct`, `is_uncertain`, `uncertainty_status`, `crop_dimensions`, `preprocessing_config`; computes valid/discarded/uncertain counts, most frequent raw/smoothed, `average_raw_probabilities_pct`, `average_probabilities_pct`, agreement %, stability %, JSON/CSV exports, and a separate Controlled User-Test Confusion Matrix.

---

## 8 & 9. Dataset & Training Diagnostics + Confusion Matrices (Phases 6 & 7)

- **Training Dataset Analysis (`24_part_2_v6_face_vggface2_backbone_cutmix_ema_10_cro.py`):**
  - Dataset: `deanngkl/raf-db-7emotions` (90/10 stratified split `random_state=42`, aligned cropped RAF-DB faces).
  - Imbalance handling: Inverse-frequency `class_weights = 1 / count` + `CrossEntropyLoss(label_smoothing=0.1)` + MixUp/CutMix + 10-crop evaluation; `ema_model` only updated parameters (not BatchNorm running stats).
  - No local RAF-DB/AffectNet/FER2013 copy or CUDA GPU is present on this CPU host (`CUDA available: False`), so Phase 7 fine-tuning cannot be executed locally without fabricating results.
  - Ready GPU fine-tuning script remains preserved at `SignalWell/colab_scripts/85_finetune_v6_webcam_domain_balanced.py` (`sqrt` balanced sampler + BN-aware EMA) for T4/A100 execution once webcam controlled-test samples are reviewed.
- **Empirical Evaluation Matrix (`after_improved_v6`, N=4 local test photos, `before_after_model_comparison.json`):**
  - Accuracy: **75.00% (3/4)** vs Baseline **25.00% (1/4)** (`+50.00%`)
  - Macro F1 (present classes): **75.00%** vs **10.00%** (`+65.00%`)
  - Macro F1 (all 7 classes incl. 0-support): **42.86%** vs **5.71%**
  - Weighted F1: **75.00%** vs **10.00%**
- **Session Reconciliation (`SES-20261203-200215`, 60.09s pre-fix baseline run):**
  - Total: `170` valid (`147 Confident + 23 Uncertain = 170`, `100%` reconciled, `0` classification failures, `0` no-face frames).
  - Raw counts: `Angry 98 (57.65%), Neutral 37 (21.76%), Disgust 19 (11.18%), Happy 16 (9.41%), Sad 0, Surprise 0, Fear 0`.

---

## 10. Website Automatic Zooming Investigation & Fix (Phase 8)

- **Root Cause Identified:**
  1. `.video-container` uses `max-height: 68vh; aspect-ratio: 16/9;`, which caps video height at `68%` of viewport height regardless of browser zoom or `@media(max-width: 1100px)` stacking—making browser zoom (`125%–150%` or pinch) enlarge cards/text/buttons (`rem`/`px`) while keeping webcam dimensions nearly constant.
  2. Dynamic scrollbar insertion/removal (`Live Diagnostics`, `A/B/C` card, `Controlled Sample Strip`) lacked `scrollbar-gutter: stable`, and inline `repeat(5, minmax(0, 1fr))` / fixed 2-col benchmark grids + unbreakable table cells risked breakpoint jitter around `1100px`.
- **Fixes Applied (`SignalWell/app/test_yolo_emotion_web.html`):**
  - Added `scrollbar-gutter: stable` on `html`, `overflow-wrap: anywhere; word-break: break-word` on `table.data-table` cells, responsive `.modal-kpi-deck` and `.bench-split-grid` CSS classes (replacing inline grids), and fixed `runBenchmarkAllPhotos()` missing `renderSamplesGallery()` call.
  - Added non-intrusive live `#viewportZoomBadge` in header tracking `innerWidth`, `visualViewport.scale`, and `devicePixelRatio` ratio (`1262px (100%)` normally; prompts `(Ctrl+0)` only when zoom/pinch deviates) without applying global CSS scaling.
- **Verified in Headless Chrome (`1280x800`):** Zero JS errors; `live`, `samples`, and `benchmark` tabs all measured `scrollWidth=1247 == clientWidth=1247` (`overflow: false`).

---

## 11. Summary of Changes & Final Verification Status

- Modified: [emotion_classifier.py](file:///c:/Users/shamith/OneDrive/Desktop/projects/SignalWell_project/SignalWell/emotion_classifier.py), [diagnostic_logger.py](file:///c:/Users/shamith/OneDrive/Desktop/projects/SignalWell_project/SignalWell/diagnostic_logger.py), [yolo_emotion_web_server.py](file:///c:/Users/shamith/OneDrive/Desktop/projects/SignalWell_project/SignalWell/yolo_emotion_web_server.py), [test_yolo_emotion_web.html](file:///c:/Users/shamith/OneDrive/Desktop/projects/SignalWell_project/SignalWell/app/test_yolo_emotion_web.html) (and synced to `face_model/`).
- Verified live server endpoints (`/api/status`, `/api/predict_frame`, `/api/controlled_test/start` with `1.5s` stabilization window, `/api/controlled_test/stop`, `/api/controlled_test/export?format=csv`, `/api/diagnostics/export_logs?format=csv`), `generate_diagnostic_reports.py`, Disgust->Surprise shift-adaptive EMA transition, and headless Chrome multi-tab layout (`overflow: false`).
- Preserved: `models/face_model_v6_best.pt`, YOLO detector, face bounding-box/cropping (`yolo_face_detector.py`), session evaluator accounting (`session_evaluator.py`), and all existing 7-class charts.
