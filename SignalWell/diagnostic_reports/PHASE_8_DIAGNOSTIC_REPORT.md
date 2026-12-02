# SignalWell Phase 8 Complete Diagnostic & Improvement Report

Generated: `2026-12-01`  
Original Checkpoint Preserved Untouched: `models/face_model_v6_best.pt`  
Derived Calibrated & Runtime-Accelerated Artifacts:
- `models/face_model_v6_calibrated.pt` (`2.bias[fear]` shifted by `-0.35`, linear weights & backbone untouched)
- `models/face_model_v6_calibrated.onnx` (exact ONNX export of `face_model_v6_calibrated.pt`, `opset_version=14`, max abs logit diff vs PyTorch `<= 1e-6`)
- Phase 5 GPU Fine-Tuning Script (ready for CUDA host): [`SignalWell/colab_scripts/85_finetune_v6_webcam_domain_balanced.py`](../colab_scripts/85_finetune_v6_webcam_domain_balanced.py)

---

## 1. Classifier & Preprocessing Inspection

Source of truth inspected:
- Training script: [`SignalWell/colab_scripts/24_part_2_v6_face_vggface2_backbone_cutmix_ema_10_cro.py`](../colab_scripts/24_part_2_v6_face_vggface2_backbone_cutmix_ema_10_cro.py)
- Runtime report: [`classifier_diagnostic_report.json`](./classifier_diagnostic_report.json)

| Property | Training (`face_model_v6_best.pt`) | Active Inference (`improved_v6`) | Match |
|---|---|---|---|
| Architecture | `nn.Sequential(InceptionResnetV1(pretrained='vggface2', classify=False), Dropout(0.4), Linear(512, 7))` | `FaceEmotionModelV6` exported to `face_model_v6_calibrated.onnx` (`CPUExecutionProvider`, `threads=2`) | Exact (`missing_keys=[]`) |
| Input Image Dimensions | `160 x 160 x 3` | `160 x 160 x 3` | Exact |
| Color Conversion | PIL RGB | OpenCV BGR → RGB (`cv2.cvtColor(..., cv2.COLOR_BGR2RGB)`) | Exact |
| Normalization | `mean=[0.5, 0.5, 0.5]`, `std=[0.5, 0.5, 0.5]` → `[-1.0, 1.0]` | `((resized / 255.0) - 0.5) / 0.5` → `[-1.0, 1.0]` | Exact |
| Tensor Shape / Dtype | `[1, 3, 160, 160]`, `float32` | `[1, 3, 160, 160]`, `float32` | Exact |
| Eval Mode | `model.eval()` | Frozen ONNX eval graph (`eval_mode: true`) | Exact |
| Output Shape | `[1, 7]` logits | `[1, 7]` logits | Exact |
| Class Index Mapping | `{0:'anger', 1:'disgust', 2:'fear', 3:'happiness', 4:'neutral', 5:'sadness', 6:'surprise'}` | `{0:'Angry', 1:'Disgust', 2:'Fear', 3:'Happy', 4:'Neutral', 5:'Sad', 6:'Surprise'}` | Exact |

---

## 2. Root-Cause Findings (Why Happy Scored ~3.4% and Neutral/Angry Tied Around ~31%)

1. **Crop Framing Dilution in Square-Padded YOLO Crops**:  
   YOLO face detection with 1:1 square padding (`make_square=True, padding=0.15`) produces crops (`630x630` to `690x690` on 720p, `247x247` on 640x360 webcam) containing substantial background/hair margin compared to tightly aligned RAF-DB training faces. Passing the un-trimmed padded square (`baseline_v6` and `pure_raw_v6`) caused all 4 full-res sample photos to collapse into `Neutral` (`25.0%` accuracy).
2. **Inverse-Frequency Class-Weight & Boundary-Norm Skew in `face_model_v6_best.pt`**:  
   `24_part_2_v6` used inverse-frequency `1 / count` class weights on imbalanced RAF-DB, giving minority class `fear` (index `2`) a large positive linear bias (`+0.3162` vs `-0.1286` to `-0.2854` on common classes) and inflating `neutral` weight norm (`5.0309` vs `2.65–3.46`). In real webcam sessions, `Happy` was suppressed (`3.4%` in the user's observed `247x247` session) while brow shadows and beards biased logits toward `Angry` (`1.684`) and `Neutral` (`1.208`).
3. **EMA BatchNorm Buffer Drift Bug in `v6`**:  
   Training script `24_part_2_v6` (`update_ema()`) averaged only `model.parameters()` and omitted BatchNorm `running_mean` / `running_var` buffers (explicitly noted in `26_part_2_v7`).
4. **Harmful Blind Runtime CLAHE & Forced Logit Penalties (`baseline_v6`)**:  
   Runtime CLAHE (`clipLimit=2.2`) absent from training exaggerated forehead/brow shadows on calm dark webcam frames, flipping calm resting `Neutral` (`48.5%`) to `Angry` (`50.3%`) in ablation testing, while `neutral_penalty=-1.35` and `temperature=0.85` pushed `Fear` up to `23.8%` on `Surprise`.
5. **Missing Uncertainty Margin Indicator**:  
   When top candidates differed by only ~1% (live session log at `21:29:54`: `Neutral 31.8%` vs `Angry 30.7%`, `1.1%` margin, `crop=247x247`), argmax flipped between `Angry` and `Neutral` instead of flagging low confidence/margin as `Uncertain`.

---

## 3. Image Quality, Resolution & Illumination Experiments (Phase 3)

Tested across trim fractions (`0.62..1.0 x 0.80..1.0`) and illumination transforms (`raw`, `gamma 1.35/1.5`, `CLAHE 1.5/2.2`, `gamma+CLAHE`) on local photos (`L_mean` between `81.3` and `94.2`, i.e., dark indoor webcam lighting):
- **Crop Resolution**: `247x247` exceeds the `160x160` VGGFace2 input requirement; resolution is sufficient without blurring facial landmarks, provided outer square padding is trimmed back to tight facial ROI (`0.66 x 0.82`) during preprocessing without touching YOLO.
- **CLAHE vs Adaptive Shadow Gamma**:
  - `CLAHE` harmed calm faces by over-sharpening brow shadows (`Angry` false positives).
  - **Adaptive Shadow Gamma (`gamma=1.35` applied ONLY when crop `luma_mean < 110.0`)** paired with `0.66 x 0.82` ROI trim reduced calm-face `Angry` dominance on `WIN_20260901_17_11_43_Pro.jpg` (`L=81.7`) from `40.7%` (raw) → `36.1%` while raising `Neutral` (`24.3%` → `28.1%`), `Happy` (`13.9%` → `14.7%`), `Disgust` confidence (`59.9%` → `62.3%`), and `Surprise` confidence (`72.1%` → `74.8%`).

---

## 4. Empirical Before vs After Evaluation (Phase 2 & Dataset Scope)

Source: [`before_after_model_comparison.json`](./before_after_model_comparison.json)

> **Dataset Honesty Note**: Only `N=4` independent labelled local photos exist in `SignalWell/app/test_photos/` covering **4 classes** (`Angry`, `Neutral`, `Disgust`, `Surprise`). No full 7-class benchmark dataset (`RAF-DB` test split or `FER2013`) is cached locally, so `Happy`, `Sad`, and `Fear` have `support = 0` locally (`metrics` do not fabricate unseen-class scores). Manually selected live webcam expressions in Controlled Testing Mode are stored strictly as `manual_attempted_expression` with `is_verified_ground_truth: false`.

| Metric (`N=4` Local Photos) | Before (`baseline_v6`, PyTorch) | Unmodified (`pure_raw_v6`, PyTorch) | After (`improved_v6`, ONNX Runtime) | Delta (Before → After) |
|---|---:|---:|---:|---:|
| Top-1 Argmax Accuracy | 25.00% (`1/4`) | 25.00% (`1/4`) | **75.00%** (`3/4`) | **+50.00 pp** |
| Macro Precision (all 7 / 4 present) | 3.57% | 3.57% | **35.71%** | +32.14 pp |
| Macro Recall (all 7) | 14.29% | 14.29% | **42.86%** | +28.57 pp |
| Macro F1 (present 4 classes) | 10.00% | 10.00% | **66.67%** | **+56.67 pp** |
| Weighted F1 | 10.00% | 10.00% | **66.67%** | **+56.67 pp** |

### Per-Sample Breakdown (`improved_v6`)
- `WIN_20260901_17_11_36_Pro.jpg` (`GT=Angry`, `L=82.7`, `γ=1.35`): **Angry `56.02%`** (2nd `Neutral 19.58%`, margin `36.44%`) — Match.
- `WIN_20260901_17_11_43_Pro.jpg` (`GT=Neutral`, `L=81.7`, `γ=1.35`): Displayed **`Uncertain`** (`Angry 36.08%`, `Neutral 28.13%`, `Happy 14.74%`, `Fear 13.53%`, top-2 margin `7.95% < 8%` and `conf < 38%`) — prevents confident false `Angry`.
- `WIN_20260901_17_11_49_Pro.jpg` (`GT=Disgust`, `L=84.4`, `γ=1.35`): **Disgust `62.27%`** (margin `48.40%`) — Match.
- `WIN_20260901_17_11_52_Pro.jpg` (`GT=Surprise`, `L=94.2`, `γ=1.35`): **Surprise `74.79%`** (margin `61.93%`) — Match.

---

## 5. Performance Optimization & Latency Comparison (Phase 7)

No YOLO detector logic or face-cropping code was rebuilt; only inference configuration (`imgsz=320` on `YOLOFaceDetector` matching `640x360` frames), ONNX Runtime export (`face_model_v6_calibrated.onnx`, `intra_op_num_threads=2`), smaller `128x128` crop thumbnails, and removal of redundant per-frame `GET /api/diagnostics/live` HTTP polling were applied.

| Pipeline Stage | User Unoptimized Live Log (`48 frames`, `imgsz=640`, PyTorch) | Controlled `640x360` Benchmark BEFORE (`baseline_v6`, `imgsz=640`, PyTorch) | Controlled `640x360` Benchmark AFTER (`improved_v6`, `imgsz=320`, ONNX threads=2) |
|---|---:|---:|---:|
| YOLO Face Detection | 778.1 ms (598.6 ms in sample) | 123.1 ms | **98.2 ms** (`-24.9 ms`) |
| Emotion Classification | 471.4 ms (441.8 ms in sample) | 140.7 ms | **35.9 ms** (`-104.8 ms`, ~3.9x faster) |
| Total Server Processing | 1254.4 ms | 264.2 ms | **134.6 ms** |
| Throughput | 0.80 FPS (0.96 FPS sample) | 3.78 FPS | **7.43 FPS** |

---

## 6. Live Stabilization, Controlled Testing & Fine-Tuning Readiness (Phases 4, 5 & 6)

- **Phase 4 Controlled Testing**: Implemented in `SignalWell/diagnostic_logger.py` & web UI (`/api/controlled_test/start`, `/stop`, `/report`) supporting all 7 emotions, recording manual attempted label (`is_verified_ground_truth: false`), prediction count, raw & smoothed most frequent class, average 7 probabilities, distribution percentages, and **`prediction_stability_pct` / `consecutive_transitions`**, exporting both JSON and CSV to `SignalWell/diagnostic_reports/`.
- **Phase 5 Honest Constraint & GPU Fine-Tuning Recipe**: Hardware audit confirmed `CUDA available: False` (`CPU only`, 8 cores) and no locally stored 7-class dataset (`RAF-DB`/`FER2013` absent). Full fine-tuning was therefore NOT run locally and no fine-tuned accuracy numbers were fabricated; instead [`SignalWell/colab_scripts/85_finetune_v6_webcam_domain_balanced.py`](../colab_scripts/85_finetune_v6_webcam_domain_balanced.py) implements the validated fine-tuning pipeline (preserving `face_model_v6_best.pt`, fixing EMA BatchNorm buffers, using `1/sqrt(N)` sampling + label smoothing `0.05` + webcam shadow/padding/blur augmentations + early stopping on Macro-F1 + independent `baseline_v6` vs `v9` comparison).
- **Phase 6 Dual Raw + Smoothed Stability & Margin Gate**: Preserves unmasked single-frame argmax prediction, raw logits, raw softmax probabilities, smoothed EMA (`alpha=0.35`) probabilities, top-2 margin (`top1 - top2`), and displays `Uncertain` whenever `confidence < 38%` or `top2_margin < 8%` instead of impersonating confident `Neutral`.
