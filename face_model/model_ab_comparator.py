#!/usr/bin/env python3
"""
SignalWell Part H — Controlled Multi-Model A/B/C Comparison Engine
===================================================================
Compares up to three candidate checkpoints on the EXACT SAME face crop,
SAME tight ROI trim (0.73x0.73), and SAME 160x160 RGB [-1, 1] preprocessing
with temporal smoothing strictly disabled (stateless single-frame logits):

  A. Original checkpoint: models/face_model_v6_best.pt (untouched)
  B. Current calibrated model: models/face_model_v6_calibrated.onnx (or .pt)
  C. New Colab fine-tuned candidate: models/face_model_v7_webcam_finetuned.onnx (or .pt)

Never overwrites or activates the production classifier automatically.
"""

import os
import csv
import json
import time
import base64
import threading
from datetime import datetime
from collections import Counter

import cv2
import numpy as np
import torch

from emotion_classifier import (
    FaceEmotionModelV6,
    CKPT_INDEX_TO_NAME,
    RAW_TO_DISPLAY,
    DISPLAY_CLASSES,
)
from dataset_manager import extract_tight_roi
from model_config import (
    MODELS_DIR,
    V6_BEST_PT_NAME,
    V6_CALIB_ONNX_NAME,
    V6_CALIB_PT_NAME,
    V7_ONNX_NAME,
    V7_PT_NAME,
    V8_ONNX_NAME,
    V8_PT_NAME,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
REPORTS_DIR = os.path.join(SCRIPT_DIR, "diagnostic_reports")


class ModelABComparator:
    """Stateless identical-crop A/B/C/D/E comparator across v6_best, calibrated_v6, v7, and v8_disgust_recovery."""

    MODEL_SPECS = [
        {
            "key": "A_original_v6_best",
            "title": "A. Original v6_best.pt",
            "onnx": None,
            "pt": os.path.join(MODELS_DIR, V6_BEST_PT_NAME),
        },
        {
            "key": "B_calibrated_v6",
            "title": "B. Current Calibrated v6",
            "onnx": os.path.join(MODELS_DIR, V6_CALIB_ONNX_NAME),
            "pt": os.path.join(MODELS_DIR, V6_CALIB_PT_NAME),
        },
        {
            "key": "C_v7_webcam_finetuned",
            "title": "C. Existing v7 Cross-Domain",
            "candidates": [
                ("face_model_v7_crossdomain_benchmark.onnx", "face_model_v7_crossdomain_benchmark.pt", "C. Existing v7 Cross-Domain"),
                ("face_model_v7_webcam_finetuned.onnx", "face_model_v7_webcam_finetuned.pt", "C. Fine-Tuned v7 (Webcam)"),
            ],
        },
        {
            "key": "D_v7_crossdomain_finetuned",
            "title": "D. Current v7 Cross-Domain FT",
            "candidates": [
                (V7_ONNX_NAME, V7_PT_NAME, "D. Current v7 Cross-Domain FT"),
                ("face_model_v7_webcam_finetuned.onnx", "face_model_v7_webcam_finetuned.pt", "D. New v7 Webcam FT"),
            ],
        },
        {
            "key": "E_v8_disgust_recovery",
            "title": "E. V8 Disgust Recovery",
            "onnx": os.path.join(MODELS_DIR, V8_ONNX_NAME),
            "pt": os.path.join(MODELS_DIR, V8_PT_NAME),
        },
    ]

    def __init__(self, trim_w_frac=0.73, trim_h_frac=0.73):
        self.trim_w_frac = float(trim_w_frac)
        self.trim_h_frac = float(trim_h_frac)
        self._lock = threading.Lock()
        self._runners = {}
        self.trials = []
        self.reload_inventory()

    def reload_inventory(self):
        """Inspects disk for Model A, B, and C without mutating active server classifier."""
        with self._lock:
            self._runners = {}
            downloads_dir = os.path.join(os.path.expanduser("~"), "Downloads")
            for spec in self.MODEL_SPECS:
                key = spec["key"]
                if "candidates" in spec:
                    resolved = None
                    for onnx_name, pt_name, cand_title in spec["candidates"]:
                        for base_dir in (MODELS_DIR, downloads_dir):
                            op = os.path.join(base_dir, onnx_name)
                            pp = os.path.join(base_dir, pt_name)
                            if os.path.exists(op) and os.path.getsize(op) > 1024 * 100:
                                resolved = ("onnx", op, cand_title, f"Loaded from {base_dir}")
                                break
                            if os.path.exists(pp) and os.path.getsize(pp) > 1024 * 100:
                                resolved = ("pytorch", pp, cand_title, f"Loaded from {base_dir}")
                                break
                        if resolved:
                            break
                    if resolved:
                        btype, rpath, rtitle, rnote = resolved
                        entry = {
                            "available": True,
                            "backend": btype,
                            "path": rpath,
                            "title": rtitle,
                            "note": rnote,
                            "labels": [CKPT_INDEX_TO_NAME[i] for i in range(7)],
                        }
                        entry["session" if btype == "onnx" else "model"] = None
                        self._runners[key] = entry
                    else:
                        self._runners[key] = {
                            "available": False,
                            "backend": "unavailable",
                            "path": os.path.join(MODELS_DIR, spec["candidates"][0][0]),
                            "title": spec["title"],
                            "note": "Place face_model_v7_*.onnx/.pt in models/ or Downloads/ to compare live.",
                        }
                    continue

                onnx_p = spec["onnx"]
                pt_p = spec["pt"]
                if onnx_p and os.path.exists(onnx_p) and os.path.getsize(onnx_p) > 1024 * 100:
                    self._runners[key] = {
                        "available": True,
                        "backend": "onnx",
                        "path": onnx_p,
                        "title": spec["title"],
                        "session": None,
                        "labels": [CKPT_INDEX_TO_NAME[i] for i in range(7)],
                    }
                elif pt_p and os.path.exists(pt_p) and os.path.getsize(pt_p) > 1024 * 100:
                    self._runners[key] = {
                        "available": True,
                        "backend": "pytorch",
                        "path": pt_p,
                        "title": spec["title"],
                        "model": None,
                        "labels": [CKPT_INDEX_TO_NAME[i] for i in range(7)],
                    }
                else:
                    self._runners[key] = {
                        "available": False,
                        "backend": "unavailable",
                        "path": onnx_p or pt_p,
                        "title": spec["title"],
                        "note": "Model file not present yet (train/export in Google Colab first)." if key.startswith("C_") else "Checkpoint missing",
                    }

    def _ensure_loaded_locked(self, key: str):
        info = self._runners.get(key)
        if not info or not info.get("available"):
            return info

        if info["backend"] == "onnx" and info.get("session") is None:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = 2
            so.inter_op_num_threads = 1
            sess = ort.InferenceSession(info["path"], sess_options=so, providers=["CPUExecutionProvider"])
            info["session"] = sess
            info["input_name"] = sess.get_inputs()[0].name
        elif info["backend"] == "pytorch" and info.get("model") is None:
            try:
                ckpt = torch.load(info["path"], map_location="cpu", weights_only=False)
            except TypeError:
                ckpt = torch.load(info["path"], map_location="cpu")
            labels = ckpt.get("labels", info["labels"]) if isinstance(ckpt, dict) else info["labels"]
            model = FaceEmotionModelV6(num_classes=len(labels), dropout=0.4)
            state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            model.load_state_dict(state_dict, strict=False)
            model = model.to("cpu").eval()
            info["model"] = model
            info["labels"] = list(labels)
        return info

    def _preprocess_shared_tensor(self, padded_face_crop_bgr):
        """Produces ONE shared ROI crop and ONE [1, 3, 160, 160] float32 RGB [-1, 1] tensor."""
        roi = extract_tight_roi(padded_face_crop_bgr, self.trim_w_frac, self.trim_h_frac)
        if roi is None or roi.size == 0:
            return None, None
        rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (160, 160), interpolation=cv2.INTER_LINEAR)
        norm_img = ((resized.astype(np.float32) / 255.0) - 0.5) / 0.5
        tensor = torch.from_numpy(norm_img).permute(2, 0, 1).unsqueeze(0).contiguous().float()
        return roi, tensor

    @staticmethod
    def _softmax_np(logits_np):
        shifted = logits_np - np.max(logits_np)
        exps = np.exp(shifted)
        return exps / (np.sum(exps) or 1.0)

    def _run_one_model_locked(self, key: str, tensor_torch, tensor_np):
        info = self._ensure_loaded_locked(key)
        if not info or not info.get("available"):
            return {
                "available": False,
                "title": info["title"] if info else key,
                "model_file": os.path.basename(info["path"]) if info and info.get("path") else "missing",
                "note": info.get("note", "Unavailable") if info else "Unavailable",
            }

        t0 = time.perf_counter()
        if info["backend"] == "onnx":
            logits_np = info["session"].run(None, {info["input_name"]: tensor_np})[0][0].astype(np.float32)
        else:
            with torch.no_grad():
                logits_np = info["model"](tensor_torch)[0].detach().cpu().numpy().astype(np.float32)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        probs_np = self._softmax_np(logits_np)
        labels = info["labels"]
        raw_probs_pct = {}
        for i, raw_lbl in enumerate(labels):
            disp = RAW_TO_DISPLAY.get(raw_lbl, raw_lbl.capitalize())
            raw_probs_pct[disp] = round(float(probs_np[i]) * 100.0, 2)
        for c in DISPLAY_CLASSES:
            raw_probs_pct.setdefault(c, 0.0)

        ranked = sorted(raw_probs_pct.items(), key=lambda kv: kv[1], reverse=True)
        top_em, top_conf = ranked[0]
        top2_em, top2_conf = ranked[1]
        margin = round(top_conf - top2_conf, 2)

        return {
            "available": True,
            "title": info["title"],
            "backend": info["backend"],
            "model_file": os.path.basename(info["path"]),
            "predicted_emotion": top_em,
            "confidence_pct": top_conf,
            "top2_emotion": top2_em,
            "top2_confidence_pct": top2_conf,
            "top2_margin_pct": margin,
            "raw_probabilities_pct": raw_probs_pct,
            "latency_ms": lat_ms,
        }

    def compare_crop(self, padded_face_crop_bgr, manual_label: str = "Unlabeled", source: str = "webcam"):
        """
        Runs Models A, B, and C on the IDENTICAL tight ROI tensor with ZERO temporal smoothing.
        """
        if padded_face_crop_bgr is None or padded_face_crop_bgr.size == 0:
            return None

        roi, tensor_torch = self._preprocess_shared_tensor(padded_face_crop_bgr)
        if roi is None or tensor_torch is None:
            return None
        tensor_np = tensor_torch.cpu().numpy().astype(np.float32, copy=False)

        thumb = cv2.resize(roi, (112, 112), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 78])
        thumb_b64 = ("data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")) if ok else ""

        norm_manual = manual_label if manual_label in DISPLAY_CLASSES else "Unlabeled"

        with self._lock:
            model_outputs = {}
            for spec in self.MODEL_SPECS:
                model_outputs[spec["key"]] = self._run_one_model_locked(spec["key"], tensor_torch, tensor_np)

            trial_id = f"CMP-{len(self.trials) + 1:04d}"
            trial = {
                "trial_id": trial_id,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "source": source,
                "manual_attempted_label": norm_manual,
                "is_verified_ground_truth": False,
                "raw_crop_dims": f"{padded_face_crop_bgr.shape[1]}x{padded_face_crop_bgr.shape[0]}",
                "roi_crop_dims": f"{roi.shape[1]}x{roi.shape[0]}",
                "preprocessing_identical": {
                    "roi_trim_fractions": [self.trim_w_frac, self.trim_h_frac],
                    "input_size": [160, 160],
                    "color_conversion": "BGR->RGB",
                    "normalization": "((px/255)-0.5)/0.5 -> [-1, 1]",
                    "temporal_smoothing_reset": True,
                },
                "crop_thumb": thumb_b64,
                "models": model_outputs,
            }
            self.trials.append(trial)
            self._save_report_locked()
            return trial

    def reset_trials(self):
        with self._lock:
            self.trials = []
            self._save_report_locked()

    def get_summary_and_report(self):
        with self._lock:
            inventory = {
                k: {
                    "available": v.get("available", False),
                    "title": v.get("title", k),
                    "backend": v.get("backend", "unavailable"),
                    "model_file": os.path.basename(v["path"]) if v.get("path") else "missing",
                    "note": v.get("note", ""),
                }
                for k, v in self._runners.items()
            }

            summary = {}
            labeled_trials = [t for t in self.trials if t.get("manual_attempted_label") in DISPLAY_CLASSES]
            for spec in self.MODEL_SPECS:
                key = spec["key"]
                avail_trials = [t for t in self.trials if t["models"].get(key, {}).get("available")]
                n = len(avail_trials)
                if n == 0:
                    summary[key] = {"available": inventory[key]["available"], "trial_count": 0}
                    continue
                confs = [t["models"][key]["confidence_pct"] for t in avail_trials]
                margins = [t["models"][key]["top2_margin_pct"] for t in avail_trials]
                lats = [t["models"][key]["latency_ms"] for t in avail_trials]
                preds = Counter(t["models"][key]["predicted_emotion"] for t in avail_trials)

                labeled_avail = [t for t in labeled_trials if t["models"].get(key, {}).get("available")]
                agree_cnt = sum(
                    1 for t in labeled_avail
                    if t["models"][key]["predicted_emotion"] == t["manual_attempted_label"]
                )
                agree_pct = round((agree_cnt / len(labeled_avail)) * 100.0, 2) if labeled_avail else None

                summary[key] = {
                    "available": True,
                    "title": inventory[key]["title"],
                    "model_file": inventory[key]["model_file"],
                    "trial_count": n,
                    "mean_confidence_pct": round(float(np.mean(confs)), 2),
                    "mean_top2_margin_pct": round(float(np.mean(margins)), 2),
                    "mean_latency_ms": round(float(np.mean(lats)), 2),
                    "predicted_distribution": dict(preds),
                    "labeled_trials_count": len(labeled_avail),
                    "manual_label_agreement_pct": agree_pct,
                }

            return {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "disclaimer": (
                    "Models A, B, and C were evaluated on identical ROI-trimmed crops with identical "
                    "preprocessing and zero temporal smoothing. Live webcam labels are manual attempted targets."
                ),
                "inventory": inventory,
                "summary": summary,
                "total_trials": len(self.trials),
                "trials": list(reversed(self.trials[-30:])),
            }

    def _save_report_locked(self):
        os.makedirs(REPORTS_DIR, exist_ok=True)
        json_path = os.path.join(REPORTS_DIR, "model_abc_comparison_report.json")
        csv_path = os.path.join(REPORTS_DIR, "model_abc_comparison_report.csv")

        compact_trials = [
            {k: v for k, v in t.items() if k != "crop_thumb"}
            for t in self.trials
        ]
        payload = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "total_trials": len(compact_trials),
            "trials": compact_trials,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        headers = [
            "trial_id", "timestamp", "source", "manual_attempted_label", "roi_crop_dims",
            "A_pred", "A_conf", "A_margin", "B_pred", "B_conf", "B_margin",
            "C_pred", "C_conf", "C_margin", "D_pred", "D_conf", "D_margin",
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(headers)
            for t in compact_trials:
                ma = t["models"].get("A_original_v6_best", {})
                mb = t["models"].get("B_calibrated_v6", {})
                mc = t["models"].get("C_v7_webcam_finetuned", {})
                md = t["models"].get("D_v7_crossdomain_finetuned", {})
                w.writerow([
                    t["trial_id"], t["timestamp"], t["source"], t["manual_attempted_label"], t["roi_crop_dims"],
                    ma.get("predicted_emotion", "N/A"), ma.get("confidence_pct", 0.0), ma.get("top2_margin_pct", 0.0),
                    mb.get("predicted_emotion", "N/A"), mb.get("confidence_pct", 0.0), mb.get("top2_margin_pct", 0.0),
                    mc.get("predicted_emotion", "N/A"), mc.get("confidence_pct", 0.0), mc.get("top2_margin_pct", 0.0),
                    md.get("predicted_emotion", "N/A"), md.get("confidence_pct", 0.0), md.get("top2_margin_pct", 0.0),
                ])
        return json_path, csv_path
