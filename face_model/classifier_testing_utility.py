#!/usr/bin/env python3
"""
SignalWell — Emotion Classifier Diagnostic & Testing Utility
=============================================================
Standalone utility for saving YOLO-generated face crops, recording manual
ground-truth expected expressions, running face_model_v6_best.pt directly
on those crops, and calculating empirical classification metrics & confusion
matrices across all 7 Ekman classes.

Does NOT modify YOLO, webcam capture, or the active model weights.
"""

import os
import sys
import json
import time
import base64
import argparse
from datetime import datetime

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
CROPS_DIR = os.path.join(SCRIPT_DIR, "saved_face_crops")
MANIFEST_PATH = os.path.join(CROPS_DIR, "manifest.json")

if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from emotion_classifier import (
    FacialEmotionClassifier,
    DISPLAY_CLASSES,
    CKPT_INDEX_TO_NAME,
    RAW_TO_DISPLAY,
    EMOTION_EMOJIS
)


def ensure_crops_dir():
    os.makedirs(CROPS_DIR, exist_ok=True)
    if not os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
            json.dump({"crops": []}, f, indent=2)


def load_manifest():
    ensure_crops_dir()
    try:
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("crops"), list):
            return data
    except Exception:
        pass
    return {"crops": []}


def save_manifest(data):
    ensure_crops_dir()
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def normalize_expected_label(label_str):
    if not label_str:
        return "Unlabeled"
    cleaned = str(label_str).strip().lower()
    aliases = {
        "happy": "Happy",
        "happiness": "Happy",
        "sad": "Sad",
        "sadness": "Sad",
        "disgust": "Disgust",
        "disgusted": "Disgust",
        "surprise": "Surprise",
        "surprised": "Surprise",
        "fear": "Fear",
        "fearful": "Fear",
        "angry": "Angry",
        "anger": "Angry",
        "neutral": "Neutral",
        "unlabeled": "Unlabeled"
    }
    return aliases.get(cleaned, label_str.strip())


def save_yolo_crop_from_frame(frame_bgr, detector, expected_emotion, source_name="webcam",
                              padding=0.15, make_square=True, note=""):
    """
    Runs existing YOLO detector + extract_face_crop on frame_bgr without modifying them,
    saves the extracted crop PNG to saved_face_crops/, and records metadata.
    """
    ensure_crops_dir()
    if frame_bgr is None or frame_bgr.size == 0:
        return None, "Empty frame"

    faces, det_ms = detector.detect(frame_bgr)
    if not faces:
        return None, "YOLO detected no face in the provided frame"

    # Primary (highest-area or first) face
    primary = max(faces, key=lambda f: f["bbox"][2] * f["bbox"][3])
    xyxy = primary["xyxy"]
    crop_bgr, crop_coords = detector.extract_face_crop(
        frame_bgr, xyxy, padding=padding, make_square=make_square
    )
    if crop_bgr is None:
        return None, "Face crop extraction returned None"

    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
    norm_label = normalize_expected_label(expected_emotion)
    safe_src = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in source_name)[:32]
    crop_filename = f"crop_{ts_tag}_{norm_label.lower()}_{safe_src}.png"
    crop_path = os.path.join(CROPS_DIR, crop_filename)
    cv2.imwrite(crop_path, crop_bgr)

    entry = {
        "id": ts_tag,
        "filename": crop_filename,
        "expected_emotion": norm_label,
        "source": source_name,
        "note": note,
        "created_at": datetime.now().isoformat(),
        "yolo_conf": round(float(primary["conf"]), 4),
        "yolo_box": [int(v) for v in xyxy],
        "crop_padding": padding,
        "crop_make_square": make_square,
        "crop_shape": [int(crop_bgr.shape[1]), int(crop_bgr.shape[0])],
        "det_latency_ms": round(float(det_ms), 2)
    }

    manifest = load_manifest()
    manifest["crops"].append(entry)
    save_manifest(manifest)
    return entry, None


def compute_empirical_metrics(y_true, y_pred, classes=DISPLAY_CLASSES):
    """
    Computes genuine empirical Accuracy, Precision, Recall, Macro F1, Weighted F1,
    per-class performance, and Confusion Matrix. Zero fabricated metrics.
    """
    n = len(classes)
    c2i = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((n, n), dtype=int)

    valid_pairs = [(yt, yp) for yt, yp in zip(y_true, y_pred) if yt in c2i and yp in c2i]
    for yt, yp in valid_pairs:
        cm[c2i[yt], c2i[yp]] += 1

    total = len(valid_pairs)
    correct = int(sum(cm[i, i] for i in range(n)))
    accuracy = (correct / total) if total > 0 else 0.0

    per_class = {}
    precs, recs, f1s, supports = [], [], [], []
    active_f1s = []
    active_precs = []
    active_recs = []

    for i, c in enumerate(classes):
        tp = int(cm[i, i])
        fp = int(sum(cm[j, i] for j in range(n) if j != i))
        fn = int(sum(cm[i, j] for j in range(n) if j != i))
        supp = int(sum(cm[i, :]))

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)
        supports.append(supp)
        if supp > 0:
            active_f1s.append(f1)
            active_precs.append(prec)
            active_recs.append(rec)

        per_class[c] = {
            "support": supp,
            "correct": tp,
            "precision": round(prec * 100.0, 2),
            "recall": round(rec * 100.0, 2),
            "f1": round(f1 * 100.0, 2),
            "accuracy": round(rec * 100.0, 2) if supp > 0 else None
        }

    macro_f1_all7 = float(np.mean(f1s)) if total > 0 else 0.0
    macro_prec_all7 = float(np.mean(precs)) if total > 0 else 0.0
    macro_rec_all7 = float(np.mean(recs)) if total > 0 else 0.0

    macro_f1_present = float(np.mean(active_f1s)) if active_f1s else 0.0
    weighted_f1 = float(sum(f * s for f, s in zip(f1s, supports)) / total) if total > 0 else 0.0

    # Identify weakest classes among those with support > 0
    present_classes = [(c, per_class[c]["f1"], per_class[c]["support"]) for c in classes if per_class[c]["support"] > 0]
    present_classes.sort(key=lambda x: x[1])
    weakest = [
        {"emotion": c, "f1": f1, "support": s}
        for c, f1, s in present_classes if f1 < 100.0
    ]

    return {
        "total_labeled_samples": total,
        "correct_samples": correct,
        "accuracy_pct": round(accuracy * 100.0, 2),
        "macro_precision_pct": round(macro_prec_all7 * 100.0, 2),
        "macro_recall_pct": round(macro_rec_all7 * 100.0, 2),
        "macro_f1_pct": round(macro_f1_all7 * 100.0, 2),
        "macro_f1_present_classes_pct": round(macro_f1_present * 100.0, 2),
        "weighted_f1_pct": round(weighted_f1 * 100.0, 2),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "weakest_classes": weakest,
        "classes_with_zero_support": [c for c in classes if per_class[c]["support"] == 0]
    }


def evaluate_saved_crops(classifier, include_thumbs=False):
    """
    Runs face_model_v6_best.pt directly on every saved crop in saved_face_crops/.
    Evaluates both:
      1. pure_v6: Exact v6 training preprocessing (no CLAHE, no logit offsets)
      2. calibrated_v6: Current active classifier config (with CLAHE & calibration)
    """
    manifest = load_manifest()
    items = []
    y_true = []
    y_pred_pure = []
    y_pred_cal = []

    prev_debug = classifier.debug_log
    classifier.debug_log = False  # Keep batch evaluation output tidy

    try:
        for entry in manifest.get("crops", []):
            crop_path = os.path.join(CROPS_DIR, entry["filename"])
            if not os.path.exists(crop_path):
                continue
            crop_bgr = cv2.imread(crop_path)
            if crop_bgr is None:
                continue

            diag = classifier.inspect_crop_direct(crop_bgr)
            if diag is None:
                continue

            expected = normalize_expected_label(entry.get("expected_emotion", "Unlabeled"))
            pure_pred = diag["pure_v6"]["emotion"]
            cal_pred = diag["calibrated_v6"]["emotion"]

            is_labeled = expected in DISPLAY_CLASSES
            if is_labeled:
                y_true.append(expected)
                y_pred_pure.append(pure_pred)
                # Note: if calibrated returns 'Uncertain', still keep raw top candidate or count as miss
                y_pred_cal.append(cal_pred if cal_pred in DISPLAY_CLASSES else max(diag["calibrated_v6"]["probabilities"], key=diag["calibrated_v6"]["probabilities"].get))

            thumb_b64 = ""
            if include_thumbs:
                _, buf = cv2.imencode(".jpg", crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
                thumb_b64 = "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")

            items.append({
                **entry,
                "expected_emotion": expected,
                "is_labeled": is_labeled,
                "pure_v6": diag["pure_v6"],
                "calibrated_v6": diag["calibrated_v6"],
                "pure_match": (pure_pred == expected) if is_labeled else None,
                "calibrated_match": (cal_pred == expected) if is_labeled else None,
                "thumb_b64": thumb_b64
            })
    finally:
        classifier.debug_log = prev_debug

    metrics_pure = compute_empirical_metrics(y_true, y_pred_pure)
    metrics_cal = compute_empirical_metrics(y_true, y_pred_cal)

    return {
        "total_crops": len(items),
        "crops": items,
        "metrics_pure_v6": metrics_pure,
        "metrics_calibrated_v6": metrics_cal
    }


def seed_default_sample_crops(detector, padding=0.15, make_square=True):
    """
    Seeds YOLO-generated crops from the 4 authentic sample photos in SignalWell/app/test_photos/
    if manifest is currently empty.
    """
    manifest = load_manifest()
    if manifest.get("crops"):
        return 0

    samples = [
        ("WIN_20260901_17_11_36_Pro.jpg", "Angry", "Sample #1: Furrowed brow"),
        ("WIN_20260901_17_11_43_Pro.jpg", "Neutral", "Sample #2: Calm resting baseline"),
        ("WIN_20260901_17_11_49_Pro.jpg", "Disgust", "Sample #3: Nose wrinkler grimace"),
        ("WIN_20260901_17_11_52_Pro.jpg", "Surprise", "Sample #4: Wide eyes alert")
    ]
    photo_dir = os.path.join(SCRIPT_DIR, "app", "test_photos")
    saved = 0
    for fname, gt, note in samples:
        fpath = os.path.join(photo_dir, fname)
        if not os.path.exists(fpath):
            continue
        frame = cv2.imread(fpath)
        if frame is None:
            continue
        entry, err = save_yolo_crop_from_frame(
            frame, detector, expected_emotion=gt, source_name=fname,
            padding=padding, make_square=make_square, note=note
        )
        if entry:
            saved += 1
    return saved


def print_cli_report(results):
    print("\n" + "=" * 86)
    print(" SIGNALWELL — SAVED YOLO CROP CLASSIFIER TESTING REPORT")
    print("=" * 86)
    if results["total_crops"] == 0:
        print("No saved face crops found in SignalWell/saved_face_crops/.")
        return

    for idx, item in enumerate(results["crops"], 1):
        exp = item["expected_emotion"]
        p = item["pure_v6"]
        c = item["calibrated_v6"]
        pm = "PASS" if item["pure_match"] else ("FAIL" if item["pure_match"] is False else "-")
        cm = "PASS" if item["calibrated_match"] else ("FAIL" if item["calibrated_match"] is False else "-")
        print(f"\n[{idx}] {item['filename']} (shape={item['crop_shape'][0]}x{item['crop_shape'][1]}, source={item['source']})")
        print(f"    Expected (Manual) : {exp}")
        print(f"    Pure v6 Raw       : idx={p['pred_index']} ({p['ckpt_label']} -> {p['emotion']}) | {p['confidence']*100:5.1f}% [{pm}]")
        print(f"      Logits          : {p['logits_list']}")
        print(f"      All 7 Probs     : " + ", ".join([f"{k}:{v*100:.1f}%" for k, v in p["probabilities"].items()]))
        print(f"    Active Calibrated : {c['emotion']} | {c['confidence']*100:5.1f}% [{cm}]")
        print(f"      All 7 Probs     : " + ", ".join([f"{k}:{v*100:.1f}%" for k, v in c["probabilities"].items()]))

    mp = results["metrics_pure_v6"]
    mc = results["metrics_calibrated_v6"]
    print("\n" + "-" * 86)
    print(f"EMPIRICAL SUMMARY ({mp['total_labeled_samples']} manually labeled saved crops)")
    print("-" * 86)
    print(f"  Pure v6 Raw Accuracy       : {mp['accuracy_pct']:.2f}% ({mp['correct_samples']}/{mp['total_labeled_samples']}) | Macro F1 (7cls): {mp['macro_f1_pct']:.2f}% | Weighted F1: {mp['weighted_f1_pct']:.2f}%")
    print(f"  Active Calibrated Accuracy : {mc['accuracy_pct']:.2f}% ({mc['correct_samples']}/{mc['total_labeled_samples']}) | Macro F1 (7cls): {mc['macro_f1_pct']:.2f}% | Weighted F1: {mc['weighted_f1_pct']:.2f}%")
    if mp["classes_with_zero_support"]:
        print(f"  Classes with 0 test crops  : {', '.join(mp['classes_with_zero_support'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SignalWell Classifier Testing Utility")
    parser.add_argument("--seed-samples", action="store_true", help="Seed crops from test_photos if empty")
    parser.add_argument("--add-image", type=str, default=None, help="Extract & save YOLO crop from image path")
    parser.add_argument("--expected", type=str, default="Unlabeled", help="Manual expected emotion for --add-image")
    args = parser.parse_args()

    from yolo_face_detector import YOLOFaceDetector
    det = YOLOFaceDetector(conf_thresh=0.35)
    clf = FacialEmotionClassifier(debug_log=False)

    if args.seed_samples:
        n = seed_default_sample_crops(det)
        print(f"[Utility] Seeded {n} sample YOLO crops.")

    if args.add_image and os.path.exists(args.add_image):
        frame = cv2.imread(args.add_image)
        entry, err = save_yolo_crop_from_frame(frame, det, args.expected, source_name=os.path.basename(args.add_image))
        if err:
            print(f"[Utility] Error saving crop: {err}")
        else:
            print(f"[Utility] Saved crop: {entry['filename']} (Expected: {entry['expected_emotion']})")

    res = evaluate_saved_crops(clf, include_thumbs=False)
    print_cli_report(res)
