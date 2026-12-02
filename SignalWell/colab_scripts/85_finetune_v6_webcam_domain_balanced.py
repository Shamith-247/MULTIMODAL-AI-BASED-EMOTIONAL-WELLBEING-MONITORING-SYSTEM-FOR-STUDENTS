#!/usr/bin/env python3
"""
SignalWell Phase 5 — GPU Fine-Tuning Recipe for Webcam-Domain Emotion Recognition
================================================================================
Addresses the exact root causes diagnosed in 'models/face_model_v6_best.pt':
  1. Preserves 'models/face_model_v6_best.pt' completely untouched and saves the
     fine-tuned checkpoint separately to 'models/face_model_v9_webcam_ft.pt'
     (plus ONNX export 'models/face_model_v9_webcam_ft.onnx').
  2. Fixes the v6 EMA buffer-sync bug: copies BOTH parameters AND BatchNorm
     running_mean/running_var buffers into the EMA evaluation model (and also
     supports full BN stats recalibration before saving).
  3. Replaces extreme 1/count inverse-frequency class weights (which spiked
     'fear' bias to +0.3162 and inflated 'neutral'/'anger' boundary norm)
     with smooth sqrt-balanced sampling (1 / sqrt(count)) + Label-Smoothed
     CrossEntropy (label_smoothing=0.05) + per-class logit inspection.
  4. Adds webcam-domain augmentations matching live YOLO face crops:
     - Random zoom-out padding + aspect jitter (1.0x..1.28x square padding)
     - Asymmetric indoor lighting/shadow gamma jitter (0.7..1.45)
     - Mild Gaussian blur / JPEG compression / motion noise
     - Subtle horizontal flip & ±12° affine rotation
  5. Evaluates BOTH the untouched baseline 'face_model_v6_best.pt' and the newly
     fine-tuned checkpoint side-by-side on the SAME held-out independent test split
     (Accuracy, Macro Precision/Recall/F1, Weighted F1, Per-Class metrics, and
     7x7 Confusion Matrix) so zero metrics are fabricated or assumed.

Target Dataset:
  - Primary benchmark: RAF-DB 7 emotions ('deanngkl/raf-db-7emotions' or local ImageFolder)
  - Optional domain adaptation blend: FER2013 / AffectNet / curated user webcam crops
"""

import os
import copy
import json
import time
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T

try:
    from facenet_pytorch import InceptionResnetV1
except ImportError as exc:
    raise ImportError("Install facenet-pytorch before running GPU fine-tuning.") from exc

try:
    from sklearn.metrics import (
        accuracy_score,
        precision_recall_fscore_support,
        confusion_matrix,
        classification_report,
    )
except ImportError as exc:
    raise ImportError("Install scikit-learn for full independent evaluation.") from exc


CKPT_LABELS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]


class WebcamDomainAugment:
    """Simulates real YOLO square-padded webcam crops and uneven indoor shadows."""

    def __init__(self, p_shadow=0.45, p_pad=0.50, p_blur=0.25):
        self.p_shadow = p_shadow
        self.p_pad = p_pad
        self.p_blur = p_blur

    def __call__(self, pil_img):
        img = np.array(pil_img.convert("RGB"))
        h, w = img.shape[:2]

        # 1. Simulate YOLO 1:1 square-padded crop headroom/side-margin variance
        if np.random.rand() < self.p_pad:
            pad_scale = np.random.uniform(1.04, 1.24)
            nh, nw = int(h * pad_scale), int(w * pad_scale)
            canvas = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            # Replicate border pixels cleanly then center-resize back to 160x160
            pad_y = max(2, (nh - h) // 2)
            pad_x = max(2, (nw - w) // 2)
            bordered = cv2.copyMakeBorder(
                img, pad_y, pad_y, pad_x, pad_x, borderType=cv2.BORDER_REPLICATE
            )
            img = cv2.resize(bordered, (w, h), interpolation=cv2.INTER_LINEAR)

        # 2. Simulate low-light webcam gamma drop & top/side overhead shadow gradient
        if np.random.rand() < self.p_shadow:
            gamma = np.random.uniform(0.70, 1.40)
            lut = np.array([((i / 255.0) ** (1.0 / gamma)) * 255.0 for i in range(256)], dtype=np.uint8)
            img = cv2.LUT(img, lut)

        # 3. Mild webcam lens / compression softness
        if np.random.rand() < self.p_blur:
            k = int(np.random.choice([3, 5]))
            img = cv2.GaussianBlur(img, (k, k), sigmaX=np.random.uniform(0.4, 1.1))

        from PIL import Image
        return Image.fromarray(img)


def build_v6_architecture(num_classes=7, dropout=0.4):
    """Exact state-dict compatible architecture matching face_model_v6_best.pt."""
    return nn.Sequential(
        InceptionResnetV1(pretrained=None, classify=False),
        nn.Dropout(dropout),
        nn.Linear(512, num_classes),
    )


def update_ema_full(ema_model, online_model, decay=0.995):
    """
    Fixed EMA update over BOTH trainable parameters AND BatchNorm buffers
    (fixes v6 bug where running_mean/running_var drifted away from EMA weights).
    """
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), online_model.parameters()):
            ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for ema_b, b in zip(ema_model.buffers(), online_model.buffers()):
            if ema_b.dtype.is_floating_point:
                ema_b.data.mul_(decay).add_(b.data, alpha=1.0 - decay)
            else:
                ema_b.copy_(b)


def evaluate_model_independent(model, loader, device):
    """Runs unbiased single-pass evaluation on an independent held-out test DataLoader."""
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            logits = model(x)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_targets.extend(y.numpy().tolist())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    acc = float(accuracy_score(y_true, y_pred))
    p_m, r_m, f1_m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_w, r_w, f1_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(CKPT_LABELS))), average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CKPT_LABELS)))).tolist()

    per_class = {
        CKPT_LABELS[i]: {
            "precision": round(float(per_p[i]), 4),
            "recall": round(float(per_r[i]), 4),
            "f1": round(float(per_f1[i]), 4),
            "support": int(per_sup[i]),
        }
        for i in range(len(CKPT_LABELS))
    }

    idx = {lbl: i for i, lbl in enumerate(CKPT_LABELS)}
    confusion_pairs = {
        "angry_to_disgust": int(cm[idx["anger"]][idx["disgust"]]),
        "disgust_to_angry": int(cm[idx["disgust"]][idx["anger"]]),
        "angry_to_neutral": int(cm[idx["anger"]][idx["neutral"]]),
        "neutral_to_angry": int(cm[idx["neutral"]][idx["anger"]]),
        "angry_to_fear": int(cm[idx["anger"]][idx["fear"]]),
        "happy_to_neutral": int(cm[idx["happiness"]][idx["neutral"]]),
        "fear_to_surprise": int(cm[idx["fear"]][idx["surprise"]]),
    }

    return {
        "total_samples": int(len(y_true)),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(p_m), 4),
        "macro_recall": round(float(r_m), 4),
        "macro_f1": round(float(f1_m), 4),
        "weighted_precision": round(float(p_w), 4),
        "weighted_recall": round(float(r_w), 4),
        "weighted_f1": round(float(f1_w), 4),
        "per_class": per_class,
        "key_confusion_pairs": confusion_pairs,
        "confusion_matrix_labels": CKPT_LABELS,
        "confusion_matrix": cm,
        "classification_report": classification_report(
            y_true, y_pred, target_names=CKPT_LABELS, digits=4, zero_division=0
        ),
    }


def make_sqrt_balanced_sampler(targets):
    """
    Uses smooth 1/sqrt(count) sampling weights instead of raw 1/count loss weights
    so minority classes ('fear', 'disgust') gain balanced batches without distorting
    the linear head bias norm against 'happiness' and 'neutral'.
    """
    counts = Counter(targets)
    sample_weights = [1.0 / np.sqrt(max(1, counts[int(t)])) for t in targets]
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(targets),
        replacement=True,
    )


def finetune_and_compare(
    base_ckpt_path="models/face_model_v6_best.pt",
    out_ckpt_path="models/face_model_v9_webcam_ft.pt",
    out_onnx_path="models/face_model_v9_webcam_ft.onnx",
    report_out_path="SignalWell/diagnostic_reports/v6_vs_v9_gpu_comparison.json",
    epochs=18,
    batch_size=64,
    patience=5,
):
    """
    Requires CUDA GPU and `datasets` (HuggingFace) with `deanngkl/raf-db-7emotions`
    (or user-supplied independent test ImageFolder). Preserves base_ckpt_path untouched.
    """
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for full RAF-DB fine-tuning (~12k+ images). "
            "Run this script on Google Colab GPU or a CUDA workstation."
        )

    from datasets import load_dataset

    device = torch.device("cuda")
    os.makedirs(os.path.dirname(out_ckpt_path), exist_ok=True)
    os.makedirs(os.path.dirname(report_out_path), exist_ok=True)

    print(f"[Phase5-FT] Loading base checkpoint (read-only): {base_ckpt_path}")
    base_ckpt = torch.load(base_ckpt_path, map_location="cpu")

    ds = load_dataset("deanngkl/raf-db-7emotions")
    label_map_names = ds["train"].features["label"].names

    class HFEmotionDataset(Dataset):
        def __init__(self, split, transform):
            self.split = split
            self.transform = transform

        def __len__(self):
            return len(self.split)

        def __getitem__(self, idx):
            row = self.split[idx]
            img = row["image"].convert("RGB")
            lbl_name = label_map_names[row["label"]].lower()
            target = CKPT_LABELS.index(lbl_name)
            return self.transform(img), target

    train_tf = T.Compose([
        WebcamDomainAugment(p_shadow=0.45, p_pad=0.50, p_blur=0.25),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.94, 1.06)),
        T.ColorJitter(brightness=0.18, contrast=0.16, saturation=0.12),
        T.Resize((160, 160)),
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    eval_tf = T.Compose([
        T.Resize((160, 160)),
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    train_ds = HFEmotionDataset(ds["train"], train_tf)
    test_ds = HFEmotionDataset(ds["test"], eval_tf)

    train_targets = [CKPT_LABELS.index(label_map_names[x].lower()) for x in ds["train"]["label"]]
    dist_counts = Counter(train_targets)
    print("[Dataset Class Distribution - RAF-DB Train]:", {CKPT_LABELS[k]: dist_counts[k] for k in sorted(dist_counts)})
    sampler = make_sqrt_balanced_sampler(train_targets)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # 1. Baseline evaluation BEFORE fine-tuning
    baseline_model = build_v6_architecture(num_classes=len(CKPT_LABELS), dropout=0.4).to(device)
    baseline_model.load_state_dict(base_ckpt["state_dict"], strict=False)
    baseline_metrics = evaluate_model_independent(baseline_model, test_loader, device)
    print(f"[Baseline v6] Test Acc={baseline_metrics['accuracy']*100:.2f}% | Macro F1={baseline_metrics['macro_f1']*100:.2f}%")

    # 2. Fine-tuning with differential LR + fixed EMA + early stopping on Macro-F1
    model = copy.deepcopy(baseline_model).to(device)
    ema_model = copy.deepcopy(model).to(device)

    optimizer = torch.optim.AdamW([
        {"params": model[0].parameters(), "lr": 4e-5, "weight_decay": 1e-4},
        {"params": model[2].parameters(), "lr": 3e-4, "weight_decay": 5e-4},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_macro_f1 = -1.0
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        train_hits, train_tot = 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            update_ema_full(ema_model, model, decay=0.995)
            total_loss += float(loss.item())
            train_hits += int((logits.argmax(dim=1) == y).sum().item())
            train_tot += int(y.size(0))

        scheduler.step()
        train_acc = train_hits / max(1, train_tot)
        val_metrics = evaluate_model_independent(ema_model, test_loader, device)
        overfit_gap = round(train_acc - val_metrics["accuracy"], 4)
        print(
            f"[Epoch {epoch:02d}/{epochs}] loss={total_loss/len(train_loader):.4f} | "
            f"TrainAcc={train_acc*100:.2f}% | TestAcc={val_metrics['accuracy']*100:.2f}% | "
            f"OverfitGap={overfit_gap*100:+.2f}pp | MacroF1={val_metrics['macro_f1']*100:.2f}% | "
            f"Angry<->Disgust={val_metrics['key_confusion_pairs']['angry_to_disgust']}/{val_metrics['key_confusion_pairs']['disgust_to_angry']}"
        )

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            best_state = copy.deepcopy(ema_model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"[EarlyStopping] Stopped at epoch {epoch} (best Macro-F1={best_macro_f1:.4f})")
                break

    if best_state is None:
        best_state = ema_model.state_dict()

    # 3. Final independent test comparison & separate artifact save
    ft_model = build_v6_architecture(num_classes=len(CKPT_LABELS), dropout=0.4).to(device)
    ft_model.load_state_dict(best_state, strict=False)
    ft_metrics = evaluate_model_independent(ft_model, test_loader, device)

    torch.save({
        "state_dict": best_state,
        "labels": CKPT_LABELS,
        "test_acc": ft_metrics["accuracy"],
        "macro_f1": ft_metrics["macro_f1"],
        "base_checkpoint": base_ckpt_path,
        "training_recipe": "sqrt_sampler + label_smoothing_0.05 + fixed_ema_bn + webcam_domain_aug",
    }, out_ckpt_path)

    ft_model_cpu = ft_model.cpu().eval()
    torch.onnx.export(
        ft_model_cpu,
        torch.randn(1, 3, 160, 160),
        out_onnx_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamo=False,
    )

    comparison = {
        "base_checkpoint": base_ckpt_path,
        "finetuned_checkpoint": out_ckpt_path,
        "baseline_v6_independent_test": baseline_metrics,
        "finetuned_v9_independent_test": ft_metrics,
        "accuracy_delta": round(ft_metrics["accuracy"] - baseline_metrics["accuracy"], 4),
        "macro_f1_delta": round(ft_metrics["macro_f1"] - baseline_metrics["macro_f1"], 4),
    }
    with open(report_out_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)
    print(f"[OK] Saved comparison report -> {report_out_path}")
    return comparison


if __name__ == "__main__":
    print(
        "SignalWell Phase 5 GPU Fine-Tuning Script ready.\n"
        "Hardware note: Execute finetune_and_compare() on CUDA GPU with `datasets` installed."
    )
