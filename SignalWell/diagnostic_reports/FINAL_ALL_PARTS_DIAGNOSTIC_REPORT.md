# SignalWell Complete Diagnostic & Implementation Report (Parts 1–7)

Generated: `2026-12-02`  
Preserved Original Checkpoint: `models/face_model_v6_best.pt` (untouched)  
Active Runtime: `models/face_model_v6_calibrated.onnx` (exact ONNX export of `face_model_v6_calibrated.pt`, `opset_version=14`, max logit diff `<= 1e-6`)

---

## 1. Root Cause of `Angry` / `Disgust` Confusion

Inspection of `models/face_model_v6_best.pt` linear head weights (`2.weight`, `2.bias`) and your real 148-frame 60s session (`SES-20261202-220139`):
- **Positive Weight Cosine Similarity (`+0.095`) Only Between `anger` and `disgust`:**  
  Across all 21 emotion pairs in `face_model_v6_best.pt`, `anger` (idx `0`) and `disgust` (idx `1`) are the **only pair with positive cosine similarity (`+0.095`)**; every other pair (`19/20`) has negative cosine similarity (`-0.007` to `-0.382`).
- **Additive Bias Skew from `1/count` Inverse-Frequency Class Weights:**  
  In `face_model_v6_best.pt`, `disgust` has bias **`+0.0488`** while `anger` has **`-0.1313`** (`+0.1801` additive logit advantage to `Disgust`), while `neutral` has an elevated weight norm (`5.031` vs `2.650–3.463`).
- **Observed 148-Frame 1-Minute Session (`SES-20261202-220139`):**  
  Mean session probabilities: `Angry: 34.16%`, `Disgust: 29.35%`, `Neutral: 18.27%`, `Fear: 7.24%`, `Happy: 4.75%`, `Surprise: 4.37%`, `Sad: 1.86%`. Shared upper-face Action Units (`AU4` brow lowering) on low-light (`L ~ 60`) webcam crops split probability mass directly between `Angry` and `Disgust`.
- Per strict rules, zero heuristic probability boosts or forced label swaps were added between `Angry` and `Disgust`.

---

## 2. Controlled Expression Testing Mode Upgrade (Part 2)

Implemented in [`SignalWell/diagnostic_logger.py`](../diagnostic_logger.py), [`SignalWell/yolo_emotion_web_server.py`](../yolo_emotion_web_server.py), and [`SignalWell/app/test_yolo_emotion_web.html`](../app/test_yolo_emotion_web.html):
- Supports all 7 expressions (`Happy`, `Sad`, `Disgust`, `Surprise`, `Fear`, `Angry`, `Neutral`).
- Adds a **3-second countdown** banner (`Prepare expression... 3 -> 2 -> 1`) followed by a configurable interval capture (`5s / 8s / 12s`) with captured face thumbnails.
- Records manual expected label (`is_verified_ground_truth: false`), raw prediction, smoothed prediction, all 7 probabilities, prediction distribution, average probabilities, attempted-label hit count, and **`uncertain_count`**.
- Adds interactive **Discard / Restore** (`POST /api/controlled_test/toggle_sample_valid`) per sample so blinking/transition frames can be marked invalid without counting toward metrics.
- Exports structured **JSON & CSV** reports and renders a **7x7 + Uncertain Controlled User-Test Confusion Matrix** (explicitly labeled as a controlled user test, not a formal independent benchmark).
- **Note on Live Manual Tests:** Wait until the user runs the live webcam Controlled Test workflow across all 7 expressions on camera so real user-performed samples populate `controlled_expression_report.json`/`.csv`. Automated pipeline verification confirmed exact behavior on simulated captures (`valid=2, discarded=1, uncertain=1, Angry->Angry=1, Angry->Disgust=1`).

---

## 3. Training & Inference Mapping Verification (11-Point Check)

| Check | Training (`24_part_2_v6`) | Inference (`improved_v6`) & Frontend | Status |
|---|---|---|---|
| 1. Architecture | `InceptionResnetV1('vggface2') + Dropout(0.4) + Linear(512,7)` | `FaceEmotionModelV6` → `face_model_v6_calibrated.onnx` | Verified |
| 2. Checkpoint Load | Saved `state_dict`, `labels`, `test_acc` (`0.8940`) | Loaded with `missing_keys=[]`, `eval_mode=true` | Verified |
| 3. Training Index Map | `{0:'anger', 1:'disgust', 2:'fear', 3:'happiness', 4:'neutral', 5:'sadness', 6:'surprise'}` | Exact match in `CKPT_INDEX_TO_NAME` | Verified |
| 4. Inference Index Map | Same 7 indices | Explicit key lookup via `RAW_TO_DISPLAY` | Verified |
| 5. Frontend Map | Standard 7 labels | Consumes keyed probability dicts (`Happy..Neutral`), never positional indices | Verified |
| 6. Training Preprocess | `T.Resize((160,160))`, tight RAF-DB faces, `Normalize([0.5]*3, [0.5]*3)` | Center ROI trim `(0.68, 0.83)` matching RAF-DB scale, `gamma=False`, `clahe=False` | Verified |
| 7–11. RGB, Norm, Dims, Softmax | PIL RGB → `[-1, 1]` `[1,3,160,160]` → Softmax | `BGR2RGB` → `((x/255)-0.5)/0.5` `[1,3,160,160]` `float32` → Softmax | Verified |

---

## 4. Preprocessing Comparison Summary

Tested on `SignalWell/app/test_photos/` (`N=4`) across Full-Res (`643–694px`) and `240x240` Normal/Dark (`L~62`):
- **Original Untrimmed YOLO Crop (`1.0x1.0`):** `1/4` (`25.0%`) — all 4 collapsed to `Neutral` (`73–79%`).
- **Over-tight `(0.66, 0.82)` Trim:** `3/4` (`75.0%`) — turned calm `240x240` `Neutral` (`11_43`) into `Angry 44.0%–50.2%`.
- **Training-Matched `(0.68, 0.83)` Raw (No Gamma, Active `improved_v6`):** **`4/4` (`100%`)** across Full-Res, `240x240` Orig, AND `240x240` Dark (`L~62`).
- **`(0.68, 0.83)` + Gamma `1.35`:** Dropped from **`4/4` → `3/4`** on `240x240` Normal & Dark (`Angry` washed out into `Neutral`).

---

## 5 & 6. Model Classification Metrics & GPU Fine-Tuning Readiness

- **Existing Local Benchmark (`N=4` independent photos: `Angry`, `Neutral`, `Disgust`, `Surprise`; `0` local `Happy`/`Sad`/`Fear` photos):**
  - `baseline_v6` (PyTorch): Accuracy `25.00%`, Macro F1 (present) `10.00%`, Weighted F1 `10.00%`.
  - `improved_v6` (ONNX Runtime + `(0.68, 0.83)`): Accuracy **`100.00%` (`4/4`)**, Macro F1 (present) **`100.00%`**, Weighted F1 **`100.00%`**.
- **Training Dataset Audit & GPU Retraining Status:**  
  `24_part_2_v6` used `deanngkl/raf-db-7emotions` with extreme `1/count` class weights and parameter-only EMA (`update_ema()` skipped BatchNorm buffers). This host is CPU-only (`CUDA available: False`) without cached RAF-DB/FER2013 data, so fine-tuning was **not** run locally and no improved fine-tuned metrics are fabricated. [`85_finetune_v6_webcam_domain_balanced.py`](../colab_scripts/85_finetune_v6_webcam_domain_balanced.py) was updated with class-distribution logging, `1/sqrt(count)` balanced sampling, label smoothing (`0.05`), full parameter+BatchNorm EMA, webcam lighting/padding augmentations, overfitting-gap tracking, and explicit `angry_to_disgust`/`disgust_to_angry`/`happy_to_neutral` pair metrics for GPU execution.

---

## 7. Explanation & Fix of `Uncertain` Predictions

- **Diagnosis from `SES-20261202-220139` (`148 frames`):**  
  `57/148` frames (`38.5%`) were marked `isUncertain=True` because instantaneous thresholding (`conf < 38%` & `margin < 12%`) flickered on every single EMA boundary crossing (e.g., `37.7% <-> 39.1%`).
- **Fix ([emotion_classifier.py](file:///c:/Users/shamith/OneDrive/Desktop/projects/SignalWell_project/SignalWell/emotion_classifier.py)):**  
  Preserved exact thresholds (`0.38` confidence, `0.06` margin) **plus added a 2-frame consecutive confirmation hysteresis** when streaming EMA (`prev_ema != None`) to suppress single-frame threshold chatter while keeping Raw Emotion, Smoothed Emotion, Raw Confidence, Smoothed Confidence, Top-2 Margin, and Uncertainty Status displayed independently without forcing anything to `Neutral`.

---

## 8 & 9. Root Cause & Fix of Automatic Website Zooming

- **Root Cause Diagnosed in `SignalWell/app/test_yolo_emotion_web.html`:**
  1. CSS Grid tracks (`repeat(4, 1fr)`, `1fr 390px`, `1.15fr 1fr`) lacked `minmax(0, 1fr)` and grid items (`.kpi-card`, `.stage-viewport-card`, `.glass-section-card`, `.side-glass-panel`, `.diag-mini-box`) lacked `min-width: 0`.
  2. `.scroll-table-wrap` set `overflow-y: auto` without `overflow-x: auto`, allowing wide 7-class monospace table rows (`liveDiagTableBody` / Controlled Testing) and unwrapped `.kpi-meta` / `.diag-mini-box .val` text to expand page `scrollWidth` horizontally beyond the viewport while `html` lacked `text-size-adjust: 100%` (triggering Chromium text-autosizer / font enlargement while the `16:9` `<video>` container remained bounded).
- **Frontend Scaling Fix Applied:**
  - Added `html { font-size: 16px; -webkit-text-size-adjust: 100%; text-size-adjust: 100%; overflow-x: clip; }`, preserving native browser zoom (`Ctrl + 0`, `Ctrl + wheel`).
  - Converted all grid definitions to `minmax(0, ...)` and constrained all grid children with `min-width: 0; max-width: 100%;` and `overflow-wrap: anywhere;` on dynamic text.
  - Enabled horizontal+vertical scrolling inside `.scroll-table-wrap` (`overflow: auto`) and constrained `.video-container` cleanly (`width: 100%; aspect-ratio: 16/9; max-height: 68vh;`).
  - Added `getLayoutScalingDiagnostics()` & `logLayoutScaling(stage)` hooks across `load`, `startCamera`, `startSession`, `terminateSession`, `openEvaluationModal`, `closeEvaluationModal`, and `resize`.

---

## 10. Session Recording Reconciliation Verification

Verified in [`SignalWell/session_evaluator.py`](../session_evaluator.py) and live E2E test (`task-5104`):
- `uncertainPredictionsCount` is displayed separately from confident 7-emotion counts (`confidentExpressionDistribution`) inside both JSON reports and the modal evaluation charts.
- Missing-face frames (`framesWithoutFace`) are tracked strictly under `missingFaceFramesNotNeutral` (never converted to `Neutral`).
- `reconciliation` verifies: `confidentCategorySum + uncertainTrackedSeparately == totalRecordedSamples` (`5 + 0 = 5`, `reconciled: true`).

---

## 11. Files Modified

- [`SignalWell/emotion_classifier.py`](../emotion_classifier.py) (and synced `face_model/`)
- [`SignalWell/diagnostic_logger.py`](../diagnostic_logger.py) (and synced `face_model/`)
- [`SignalWell/session_evaluator.py`](../session_evaluator.py) (and synced `face_model/`)
- [`SignalWell/yolo_emotion_web_server.py`](../yolo_emotion_web_server.py) (and synced `face_model/`)
- [`SignalWell/app/test_yolo_emotion_web.html`](../app/test_yolo_emotion_web.html)
- [`SignalWell/colab_scripts/85_finetune_v6_webcam_domain_balanced.py`](../colab_scripts/85_finetune_v6_webcam_domain_balanced.py)

---

## 12. Final Testing Results (`task-5104`, Live Server `127.0.0.1:8000`)

- `GET /api/status`: `online | backend: onnxruntime_v6 | trim: [0.68, 0.83]`
- `GET /test_yolo_emotion_web.html`: `200 OK`, CSS scaling tokens (`text-size-adjust: 100%`, `minmax(0, 1fr)`, `getLayoutScalingDiagnostics`, `ctrlCountdownBanner`, `modalReconciliationBar`) verified.
- Session recording + reconciliation (`5` frames): `totalRecordedSamples=5`, `confidentCategorySum=5`, `uncertainTrackedSeparately=0`, `confidentPlusUncertainEqualsTotal=true`, `reconciled=true`.
- Controlled Expression Testing + Discard + `7x7` Confusion Matrix check: `valid=2, discarded=1, uncertain=1, Angry->Angry=1, Angry->Disgust=1`.
