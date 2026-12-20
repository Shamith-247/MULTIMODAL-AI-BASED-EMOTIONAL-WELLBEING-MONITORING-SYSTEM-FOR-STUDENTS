#!/usr/bin/env python3
"""
SignalWell — Context-Aware Text Emotion Fine-Tuning & Calibration Pipeline
===========================================================================
Complete multi-label Transformer fine-tuning pipeline supporting:
  - Backbones: SamLowe/roberta-base-go_emotions (default), roberta-base,
    microsoft/deberta-v3-base
  - Datasets: Prepared leak-free GoEmotions (28-label) + EmpatheticDialogues
    speaker-only turns + optional contextual minimal-pair augmentation split
  - Class-balanced BCEWithLogitsLoss (clipped pos_weight)
  - Cosine LR schedule with warmup + validation Macro-F1 early stopping
  - Validation-only scalar Temperature Scaling (never fits on test data)
  - Final evaluation on untouched independent test split + ONNX/tokenizer export
"""

import argparse
import json
import os
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from emotion_taxonomy import EKMAN_7, GOEMOTIONS_28, project_goemotions_to_ekman

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DEFAULT_DATA_DIR = os.path.join(SCRIPT_DIR, "prepared_data")
DEFAULT_OUT_DIR = os.path.join(PROJECT_ROOT, "models", "text_context_v1")


class MultiLabelEmotionDataset(Dataset):
    """Tokenizes and serves prepared JSONL records for 28-label Transformer training."""

    def __init__(self, jsonl_path: str, tokenizer, max_length: int = 256, max_rows: int = 0):
        self.rows = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.rows.append(json.loads(line))
                    if max_rows > 0 and len(self.rows) >= max_rows:
                        break
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        enc = self.tokenizer(
            row["text"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        item = {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(row["multi_hot_28"], dtype=torch.float32),
            "ekman_primary": row.get("ekman_primary") or "",
        }
        if "token_type_ids" in enc:
            item["token_type_ids"] = enc["token_type_ids"].squeeze(0)
        return item


def compute_pos_weights(jsonl_path: str, max_weight: float = 8.0) -> torch.Tensor:
    counts = np.zeros(len(GOEMOTIONS_28), dtype=np.float64)
    total = 0
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            counts += np.array(row["multi_hot_28"], dtype=np.float64)
            total += 1
    pos_weights = []
    for c in counts:
        neg = max(1.0, total - c)
        pos = max(1.0, c)
        w = min(max_weight, np.sqrt(neg / pos))
        pos_weights.append(float(w))
    return torch.tensor(pos_weights, dtype=torch.float32)


def project_batch_logits_to_ekman(logits: np.ndarray, temp: float = 1.0) -> List[str]:
    probs_28 = 1.0 / (1.0 + np.exp(-logits / max(1e-3, temp)))
    preds = []
    for row in probs_28:
        d = {GOEMOTIONS_28[i]: float(row[i]) for i in range(len(GOEMOTIONS_28))}
        ek_raw, _ = project_goemotions_to_ekman(d)
        preds.append(max(ek_raw.items(), key=lambda kv: kv[1])[0])
    return preds


def compute_ece(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(confidences))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


@torch.no_grad()
def evaluate_split(model, loader, device, temp: float = 1.0):
    model.eval()
    all_logits = []
    all_labels = []
    all_ekman_true = []
    for batch in loader:
        inputs = {
            "input_ids": batch["input_ids"].to(device),
            "attention_mask": batch["attention_mask"].to(device),
        }
        if "token_type_ids" in batch:
            inputs["token_type_ids"] = batch["token_type_ids"].to(device)
        out = model(**inputs)
        all_logits.append(out.logits.detach().cpu().numpy())
        all_labels.append(batch["labels"].numpy())
        all_ekman_true.extend(batch["ekman_primary"])

    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    probs = 1.0 / (1.0 + np.exp(-logits / max(1e-3, temp)))
    preds_bin = (probs >= 0.5).astype(int)
    macro_f1_28 = float(f1_score(labels, preds_bin, average="macro", zero_division=0))

    # Ekman-7 projection metrics (strictly on rows that have mapped Ekman ground truth)
    ek_idx = [i for i, e in enumerate(all_ekman_true) if e in EKMAN_7]
    ek_true = [all_ekman_true[i] for i in ek_idx]
    ek_pred = project_batch_logits_to_ekman(logits[ek_idx], temp=temp) if ek_idx else []

    ek_acc = float(accuracy_score(ek_true, ek_pred)) if ek_idx else 0.0
    ek_f1 = float(f1_score(ek_true, ek_pred, labels=EKMAN_7, average="macro", zero_division=0)) if ek_idx else 0.0
    ek_report = (
        classification_report(ek_true, ek_pred, labels=EKMAN_7, output_dict=True, zero_division=0)
        if ek_idx
        else {}
    )

    if ek_idx:
        # Compute calibrated confidence ECE on Ekman projection
        sub_probs = probs[ek_idx]
        max_conf = []
        correct_flags = []
        for idx_local, row in enumerate(sub_probs):
            d = {GOEMOTIONS_28[j]: float(row[j]) for j in range(len(GOEMOTIONS_28))}
            ek_raw, _ = project_goemotions_to_ekman(d)
            best_cls = max(ek_raw.items(), key=lambda kv: kv[1])[0]
            max_conf.append(float(ek_raw[best_cls]))
            correct_flags.append(1.0 if best_cls == ek_true[idx_local] else 0.0)
        ece = compute_ece(np.array(max_conf), np.array(correct_flags))
    else:
        ece = 0.0

    return {
        "logits": logits,
        "labels": labels,
        "macro_f1_28": round(macro_f1_28, 4),
        "ekman_accuracy": round(ek_acc, 4),
        "ekman_macro_f1": round(ek_f1, 4),
        "ekman_ece": round(ece, 4),
        "ekman_per_class": {k: ek_report.get(k, {}) for k in EKMAN_7},
    }


def fit_temperature_validation(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Validation-only BCE NLL scalar temperature fitting."""
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.float32)
    bce = nn.BCEWithLogitsLoss()

    def obj(t_val: float) -> float:
        return float(bce(logits_t / t_val, labels_t).item())

    res = minimize_scalar(obj, bounds=(0.5, 3.0), method="bounded")
    return round(float(res.x), 4)


def export_to_onnx(model, tokenizer, out_dir: str, max_length: int = 256):
    onnx_dir = os.path.join(out_dir, "onnx")
    os.makedirs(onnx_dir, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    dummy = tokenizer(
        "SignalWell contextual ONNX export verification.",
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    onnx_path = os.path.join(onnx_dir, "model.onnx")
    input_names = ["input_ids", "attention_mask"]
    dynamic_axes = {
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "logits": {0: "batch"},
    }
    args_tuple = (dummy["input_ids"], dummy["attention_mask"])
    if "token_type_ids" in dummy:
        input_names.append("token_type_ids")
        dynamic_axes["token_type_ids"] = {0: "batch", 1: "seq"}
        args_tuple = (dummy["input_ids"], dummy["attention_mask"], dummy["token_type_ids"])

    torch.onnx.export(
        model_cpu,
        args_tuple,
        onnx_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=input_names,
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )
    tokenizer.save_pretrained(onnx_dir)
    model_cpu.config.save_pretrained(onnx_dir)
    return onnx_path


def main():
    parser = argparse.ArgumentParser(description="SignalWell Text Contextual Fine-Tuning")
    parser.add_argument("--base_model", type=str, default="SamLowe/roberta-base-go_emotions")
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--max_train_rows", type=int, default=0)
    parser.add_argument("--max_eval_rows", type=int, default=0)
    args = parser.parse_args()

    train_path = os.path.join(args.data_dir, "train.jsonl")
    val_path = os.path.join(args.data_dir, "validation.jsonl")
    test_path = os.path.join(args.data_dir, "test.jsonl")
    if not (os.path.exists(train_path) and os.path.exists(val_path) and os.path.exists(test_path)):
        raise FileNotFoundError(
            f"Prepared JSONL splits missing in {args.data_dir}. Run prepare_text_datasets.py first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"[Train] Device={device} | Backbone={args.base_model} | Output={args.output_dir}")

    id2label = {i: name for i, name in enumerate(GOEMOTIONS_28)}
    label2id = {name: i for i, name in enumerate(GOEMOTIONS_28)}
    config = AutoConfig.from_pretrained(
        args.base_model,
        num_labels=len(GOEMOTIONS_28),
        id2label=id2label,
        label2id=label2id,
        problem_type="multi_label_classification",
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        config=config,
        ignore_mismatched_sizes=True,
    ).to(device)

    train_ds = MultiLabelEmotionDataset(train_path, tokenizer, args.max_length, args.max_train_rows)
    val_ds = MultiLabelEmotionDataset(val_path, tokenizer, args.max_length, args.max_eval_rows)
    test_ds = MultiLabelEmotionDataset(test_path, tokenizer, args.max_length, args.max_eval_rows)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size * 2, shuffle=False)

    pos_weight = compute_pos_weights(train_path).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, len(train_loader) * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    best_val_score = -1.0
    no_improve = 0
    history = []
    best_dir = os.path.join(args.output_dir, "best_hf_checkpoint")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        t0 = time.perf_counter()
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad()
            inputs = {
                "input_ids": batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
            }
            if "token_type_ids" in batch:
                inputs["token_type_ids"] = batch["token_type_ids"].to(device)
            logits = model(**inputs).logits
            loss = criterion(logits, batch["labels"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        val_res = evaluate_split(model, val_loader, device, temp=1.0)
        avg_loss = running_loss / max(1, len(train_loader))
        combined_score = 0.5 * val_res["macro_f1_28"] + 0.5 * val_res["ekman_macro_f1"]
        dt = time.perf_counter() - t0
        epoch_log = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 4),
            "val_macro_f1_28": val_res["macro_f1_28"],
            "val_ekman_macro_f1": val_res["ekman_macro_f1"],
            "val_ekman_acc": val_res["ekman_accuracy"],
            "elapsed_sec": round(dt, 1),
        }
        history.append(epoch_log)
        print(f"[Epoch {epoch}/{args.epochs}]", epoch_log)

        if combined_score > best_val_score:
            best_val_score = combined_score
            no_improve = 0
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"[EarlyStop] No improvement for {args.patience} epochs.")
                break

    # Load best checkpoint & calibrate temperature strictly on validation logits
    best_model = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)
    val_final = evaluate_split(best_model, val_loader, device, temp=1.0)
    opt_temp = fit_temperature_validation(val_final["logits"], val_final["labels"])
    print(f"[Calibration] Validation-only optimal Temperature T = {opt_temp}")

    # Final independent test evaluation
    test_uncalib = evaluate_split(best_model, test_loader, device, temp=1.0)
    test_calib = evaluate_split(best_model, test_loader, device, temp=opt_temp)

    onnx_path = export_to_onnx(best_model, tokenizer, args.output_dir, max_length=args.max_length)
    print(f"[Export] Exported ONNX checkpoint: {onnx_path}")

    meta = {
        "model_version": "signalwell_text_context_v1",
        "base_backbone": args.base_model,
        "custom_signalwell_finetuned": True,
        "device_trained": str(device),
        "calibration_temperature": opt_temp,
        "calibration_split": "validation_only",
        "ekman_classes": EKMAN_7,
        "goemotions_classes": GOEMOTIONS_28,
        "training_history": history,
        "independent_test_uncalibrated": {
            k: v for k, v in test_uncalib.items() if k not in ("logits", "labels")
        },
        "independent_test_calibrated": {
            k: v for k, v in test_calib.items() if k not in ("logits", "labels")
        },
    }
    with open(os.path.join(args.output_dir, "calibration.json"), "w", encoding="utf-8") as f:
        json.dump({"temperature": opt_temp, "calibration_split": "validation_only"}, f, indent=2)
    with open(os.path.join(args.output_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("[Done] Final Independent Test Ekman Macro-F1:", meta["independent_test_calibrated"]["ekman_macro_f1"])


if __name__ == "__main__":
    main()
