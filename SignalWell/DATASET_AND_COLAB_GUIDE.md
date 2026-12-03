# SignalWell Dataset Collection, Validation & Google Colab Fine-Tuning Guide

> [!IMPORTANT]
> Local machine runs CPU-only without a full copy of RAF-DB (`deanngkl/raf-db-7emotions`). Training **has not been executed locally** and must be executed on a Google Colab T4/A100 GPU using [`SignalWell_Webcam_Domain_Finetuning.ipynb`](file:///c:/Users/shamith/OneDrive/Desktop/projects/SignalWell_project/SignalWell_Webcam_Domain_Finetuning.ipynb).

---

## 1. Dataset Organisation & Structure (Part A & B)

All webcam facial ROI crops collected in the app are stored **as tight `0.73x0.73` YOLO facial ROI PNG crops only** (never full frames):

```text
SignalWell_Dataset/
  Angry/        (target: 200-300+ varied valid crops)
  Disgust/      (target: 200-300+ varied valid crops)
  Fear/         (target: 200-300+ varied valid crops)
  Happy/        (target: 200-300+ varied valid crops)
  Neutral/      (target: 200-300+ varied valid crops)
  Sad/          (target: 200-300+ varied valid crops)
  Surprise/     (target: 200-300+ varied valid crops)
  _excluded/    (quarantined blurry, duplicate, or unclear crops)
  dataset_metadata.json
```

### Best Practices While Collecting
1. Start webcam on **Tab 1 (`Live Webcam & Diagnostics`)**, then open **Tab 4 (`Dataset Collection & Validation`)**.
2. Target **200–300 crops per class** across **3–5 separate sessions** (`Start Capture` → `Pause` / `Stop` across slight head turns, distance shifts, and indoor lighting angles) rather than one continuous burst. Separate `session_id`s allow strict session-wise splitting in Colab without frame leakage.
3. The collector enforces a minimum time interval and skips near-identical consecutive frames (`32x32` MAD + 64-bit `dHash`).
4. Always review captured thumbnails in Tab 4 and click **Exclude** (unclear expression) or **Delete** (incorrect label), then run **Validate & Quarantine Invalid/Dupes** (or CLI `python SignalWell/dataset_validator.py --apply-exclusions`).

---

## 2. Uploading the Dataset & Checkpoint to Google Drive

1. Create a folder in your Google Drive root named **`SignalWell_Colab/`** with a subfolder **`models/`**:
   ```text
   MyDrive/SignalWell_Colab/
     models/
       face_model_v6_best.pt
     SignalWell_Dataset.zip   (or unzipped SignalWell_Dataset/ folder)
   ```
2. Copy your untouched original `models/face_model_v6_best.pt` into `MyDrive/SignalWell_Colab/models/`.
3. Zip your validated `SignalWell_Dataset/` directory cleanly:
   - Right-click `SignalWell_Dataset` → Compress to ZIP (or PowerShell `Compress-Archive -Path SignalWell_Dataset -DestinationPath SignalWell_Dataset.zip`) and upload to `MyDrive/SignalWell_Colab/SignalWell_Dataset.zip`.

---

## 3. Running `SignalWell_Webcam_Domain_Finetuning.ipynb` on Google Colab

1. Open Google Colab (`https://colab.research.google.com/`), upload [`SignalWell_Webcam_Domain_Finetuning.ipynb`](file:///c:/Users/shamith/OneDrive/Desktop/projects/SignalWell_project/SignalWell_Webcam_Domain_Finetuning.ipynb).
2. Set **Runtime → Change runtime type → Hardware accelerator: T4 GPU** (or better).
3. Run cells top-to-bottom (`1` through `8`):
   - **Cells 1–2:** Verifies GPU, installs dependencies, mounts Google Drive, extracts `SignalWell_Dataset.zip`.
   - **Cells 3–4:** Validates images/metadata, tags single-subject runs as `personally_webcam_adapted`, builds `24_part_2_v6` RAF-DB split + strict **session-wise** webcam Train/Val/Independent-Test split.
   - **Cell 5:** Loads untouched `face_model_v6_best.pt` (`strict=True`), verifies 7-class mapping (`0=Angry..6=Surprise`) and RGB `160x160` `[-1,1]` preprocessing.
   - **Cell 6:** Runs **Experiment A** (Original Baseline), **Experiment B** (Staged RAF-DB fine-tune), and **Experiment C** (Staged RAF-DB + Webcam fine-tune) with frozen-backbone warmup → differential LR unfreeze + BatchNorm-aware EMA (`update_ema_full`) + early stopping on validation Macro-F1.
   - **Cell 7:** Evaluates all 3 experiments on untouched independent test splits (`Accuracy`, `Macro F1`, `Weighted F1`, Per-Class F1, Confusion Matrices, Priority Pairs `Angry<->Disgust`, `Angry<->Neutral`, `Sad<->Angry`, `Happy<->Neutral`, `Fear<->Surprise`) and plots training/validation curves.
   - **Cell 8:** Saves selected candidate to `models_output/face_model_v7_webcam_finetuned.pt`, exports `face_model_v7_webcam_finetuned.onnx`, verifies PyTorch vs ONNX output equivalence (`max_logit_diff < 1e-4`), and saves `v6_vs_v7_colab_evaluation_report.json`.

---

## 4. Returning Fine-Tuned Weights for Local A/B/C Comparison (Part H)

1. Download `face_model_v7_webcam_finetuned.pt` and `face_model_v7_webcam_finetuned.onnx` from `MyDrive/SignalWell_Colab/models_output/`.
2. Place them in your local `models/` folder alongside `models/face_model_v6_best.pt` (do **NOT** overwrite `face_model_v6_best.pt`).
3. Open **Tab 5 (`Model A/B/C Comparison`)** in `http://localhost:8000/test_yolo_emotion_web.html` to compare **A. Original `v6_best.pt`**, **B. Current Calibrated**, and **C. Fine-Tuned `v7`** on identical webcam crops with zero temporal smoothing before deciding whether to promote `v7`.
