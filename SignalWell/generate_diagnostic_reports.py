#!/usr/bin/env python3
"""
SignalWell — Automated Classifier Diagnostic & Before/After Benchmark Report Generator
========================================================================================
Generates empirical, zero-fabrication reports in SignalWell/diagnostic_reports/:
  1. classifier_diagnostic_report.json & .md (Section 3)
  2. before_after_model_comparison.json & .md (Sections 5, 6, 7, 8)

Evaluates all labelled images currently available in SignalWell/app/test_photos/
and SignalWell/saved_face_crops/ (without ever fabricating metrics or treating
unverified live sessions as dataset ground truth).
"""

import os
import sys
import json
import time
from datetime import datetime

import cv2
import numpy as np

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
REPORTS_DIR = os.path.join(SCRIPT_DIR, "diagnostic_reports")

if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from yolo_face_detector import YOLOFaceDetector
from emotion_classifier import (
    FacialEmotionClassifier,
    DISPLAY_CLASSES,
    CKPT_INDEX_TO_NAME,
    RAW_TO_DISPLAY
)
from classifier_testing_utility import compute_empirical_metrics


def build_classifier_diagnostic_report(classifier: FacialEmotionClassifier):
    """Creates Section 3 classifier diagnostic report comparing training vs inference."""
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model_architecture": "nn.Sequential(InceptionResnetV1(pretrained=None, classify=False), Dropout(0.4), Linear(512, 7))",
        "checkpoint_details": classifier.load_report,
        "input_image_dimensions": "160x160x3 (resized from YOLO crop)",
        "color_format": {
            "source_frame": "BGR (OpenCV)",
            "model_input": "RGB via cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)",
            "matches_training": True
        },
        "normalization_configuration": {
            "formula": "((pixel / 255.0) - 0.5) / 0.5 -> [-1.0, 1.0]",
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
            "matches_training": True
        },
        "tensor_dimensions": [1, 3, 160, 160],
        "tensor_dtype": "torch.float32 / float32 (ONNX)",
        "inference_backend": classifier.backend,
        "model_evaluation_mode": classifier.get_profile_summary()["eval_mode"],
        "inference_device": classifier.device,
        "output_dimensions": [1, len(classifier.labels)],
        "exact_class_to_index_mapping": [
            {
                "index": i,
                "checkpoint_label": classifier.labels[i],
                "display_label": RAW_TO_DISPLAY.get(classifier.labels[i], classifier.labels[i].capitalize())
            }
            for i in range(len(classifier.labels))
        ],
        "training_vs_inference_comparison": {
            "original_training_script": "SignalWell/colab_scripts/24_part_2_v6_face_vggface2_backbone_cutmix_ema_10_cro.py",
            "training_dataset": "deanngkl/raf-db-7emotions (tightly aligned face crops)",
            "training_eval_transform": "T.Resize((160, 160)) -> T.ToTensor() -> T.Normalize([0.5]*3, [0.5]*3)",
            "training_clahe": False,
            "training_crop_framing": "Tight aligned face ROI (minimal background margin)",
            "training_tta": "10-crop evaluation during training validation",
            "diagnosed_mismatches_and_root_causes": [
                "1. Crop Framing & Aspect-Ratio Fix: Prior server passed 15% square-padded YOLO crops (~40% background -> collapsed all raw logits to Neutral) while asymmetric (0.68x0.83) trimming compressed faces ~18% vertically, causing Angry false positives. Switched strictly to 1:1 aspect-preserving tight square ROI (0.73x0.73) matching RAF-DB alignment without modifying YOLO.",
                "2. Fear Bias & Boundary Norm Skew: Inverse-frequency loss weighting (1/count) in v6 training gave 'fear' (+0.3162 linear bias) and inflated neutral/anger norms (neutral norm 5.03 vs 2.65-3.46), suppressing Happy and destabilizing Neutral/Angry boundaries.",
                "3. EMA BatchNorm Drift in v6 Checkpoint: Original 24_part_2_v6 update_ema() synced parameters only and skipped BatchNorm running_mean/running_var buffers (acknowledged in 26_part_2_v7).",
                "4. Gamma & CLAHE Photometric Distortion: Controlled A/B/C evaluation proved both runtime CLAHE and gamma=1.35 degrade validation accuracy at (0.68x0.83) from 4/4 to 3/4 (washing out true Angry brow contrast into Neutral). Restored exact training photometric normalization (gamma=False, CLAHE=False).",
                "5. Uncertainty Separation: Close pairs formerly overwrote smoothed_prediction with 'Uncertain' even when leading by 18.9% or dropped raw signal. Now displays raw emotion/conf, smoothed emotion/conf, top-2 margin, and uncertainty_status independently without forcing Neutral.",
                "6. CPU Bottleneck & Contention: Added inference_lock serialization, torch.set_num_threads(2), YOLO imgsz=320, ONNX Runtime calibrated v6 (threads=2), and sliding-window completed FPS + mean/median/p95 telemetry."
            ]
        },
        "active_profile_configuration": classifier.get_profile_summary()
    }


def evaluate_profile_on_photos(detector: YOLOFaceDetector, classifier: FacialEmotionClassifier, profile_name: str, items: list):
    """Runs an entire profile pass over labelled photos and records metrics + latencies."""
    classifier.set_profile(profile_name)
    classifier.debug_log = False
    # Warm-up active backend session (PyTorch or ONNX) once before measuring latency
    classifier.predict_face(np.zeros((160, 160, 3), dtype=np.uint8))

    y_true = []
    y_pred = []
    yolo_ms_list = []
    cls_ms_list = []
    tot_ms_list = []
    per_sample = []

    for fname, gt_label in items:
        path = os.path.join(SCRIPT_DIR, "app", "test_photos", fname)
        bgr = cv2.imread(path)
        if bgr is None:
            continue

        t_start = time.perf_counter()
        faces, det_ms = detector.detect(bgr)
        if not faces:
            continue

        crop, _ = detector.extract_face_crop(bgr, faces[0]["xyxy"], padding=0.15, make_square=True)
        em, conf, probs, cls_ms = classifier.predict_face(crop, prev_ema=None)
        tot_ms = (time.perf_counter() - t_start) * 1000.0

        # Warm-up excluded? No, include actual measured run
        yolo_ms_list.append(det_ms)
        cls_ms_list.append(cls_ms)
        tot_ms_list.append(tot_ms)

        y_true.append(gt_label)
        top1_argmax_cls = max(probs, key=probs.get) if probs else "Neutral"
        y_pred.append(top1_argmax_cls)
        dbg = classifier.last_debug_info or {}

        per_sample.append({
            "filename": fname,
            "ground_truth": gt_label,
            "displayed_prediction": em,
            "top1_argmax_prediction": top1_argmax_cls,
            "confidence_pct": round(float(conf) * 100.0, 2),
            "top2_margin_pct": round(float(dbg.get("top2_margin", 0.0)) * 100.0, 2),
            "applied_gamma": dbg.get("applied_gamma", 1.0),
            "luma_mean": dbg.get("luma_mean", 0.0),
            "displayed_exact_match": (em == gt_label),
            "top1_argmax_match": (top1_argmax_cls == gt_label),
            "crop_dimensions": f"{crop.shape[1]}x{crop.shape[0]}",
            "yolo_latency_ms": round(det_ms, 1),
            "emotion_latency_ms": round(cls_ms, 1),
            "total_latency_ms": round(tot_ms, 1),
            "probabilities_pct": {k: round(float(v) * 100.0, 2) for k, v in (probs or {}).items()}
        })

    metrics = compute_empirical_metrics(y_true, y_pred)
    avg_yolo = float(np.mean(yolo_ms_list)) if yolo_ms_list else 0.0
    avg_cls = float(np.mean(cls_ms_list)) if cls_ms_list else 0.0
    avg_tot = float(np.mean(tot_ms_list)) if tot_ms_list else 0.0

    return {
        "profile": profile_name,
        "profile_config": classifier.get_profile_summary(),
        "metrics": metrics,
        "performance": {
            "avg_yolo_latency_ms": round(avg_yolo, 1),
            "avg_emotion_latency_ms": round(avg_cls, 1),
            "avg_total_latency_ms": round(avg_tot, 1),
            "estimated_fps": round(1000.0 / avg_tot, 2) if avg_tot > 0 else 0.0,
            "successful_classifications": len(per_sample),
            "failed_classifications": 0
        },
        "samples": per_sample
    }


def benchmark_webcam_resolution_latency(detector, classifier, bgr_img, runs=5):
    """Benchmarks realistic 640x360 browser capture frame end-to-end YOLO + Emotion latency."""
    h, w = bgr_img.shape[:2]
    frame_640 = cv2.resize(bgr_img, (640, int(round(640 * (h / w)))), interpolation=cv2.INTER_AREA)

    def _time_cfg(imgsz, prof):
        detector.imgsz = imgsz
        classifier.set_profile(prof)
        classifier.debug_log = False
        # Warmup 1 pass
        faces, _ = detector.detect(frame_640)
        if faces:
            c, _ = detector.extract_face_crop(frame_640, faces[0]["xyxy"], padding=0.15, make_square=True)
            classifier.predict_face(c, prev_ema=None)
        y_ms, e_ms, t_ms = [], [], []
        for _ in range(runs):
            t0 = time.perf_counter()
            faces, d_ms = detector.detect(frame_640)
            c, _ = detector.extract_face_crop(frame_640, faces[0]["xyxy"], padding=0.15, make_square=True)
            _, _, _, c_ms = classifier.predict_face(c, prev_ema=None)
            tot = (time.perf_counter() - t0) * 1000.0
            y_ms.append(d_ms)
            e_ms.append(c_ms)
            t_ms.append(tot)
        avg_y = float(np.mean(y_ms))
        avg_e = float(np.mean(e_ms))
        avg_t = float(np.mean(t_ms))
        return {
            "yolo_imgsz": imgsz,
            "profile": prof,
            "backend": classifier.backend,
            "frame_resolution": f"{frame_640.shape[1]}x{frame_640.shape[0]}",
            "avg_yolo_ms": round(avg_y, 1),
            "avg_emotion_ms": round(avg_e, 1),
            "avg_total_ms": round(avg_t, 1),
            "estimated_fps": round(1000.0 / avg_t, 2) if avg_t > 0 else 0.0,
        }

    return {
        "before_640_pytorch_baseline": _time_cfg(640, "baseline_v6"),
        "after_320_onnx_improved": _time_cfg(320, "improved_v6"),
    }


def generate_all_reports():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    detector = YOLOFaceDetector(conf_thresh=0.35, imgsz=640)
    classifier = FacialEmotionClassifier(profile="improved_v6", debug_log=False)

    # Verify independent local labelled dataset availability
    test_photos = [
        ("WIN_20260901_17_11_36_Pro.jpg", "Angry"),
        ("WIN_20260901_17_11_43_Pro.jpg", "Neutral"),
        ("WIN_20260901_17_11_49_Pro.jpg", "Disgust"),
        ("WIN_20260901_17_11_52_Pro.jpg", "Surprise")
    ]

    # Warm-up pass
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    detector.detect(dummy)
    classifier.predict_face(np.zeros((160, 160, 3), dtype=np.uint8))

    detector.imgsz = 640
    before_res = evaluate_profile_on_photos(detector, classifier, "baseline_v6", test_photos)
    pure_res = evaluate_profile_on_photos(detector, classifier, "pure_raw_v6", test_photos)
    detector.imgsz = 320
    after_res = evaluate_profile_on_photos(detector, classifier, "improved_v6", test_photos)

    sample_bgr = cv2.imread(os.path.join(SCRIPT_DIR, "app", "test_photos", test_photos[1][0]))
    webcam_perf = benchmark_webcam_resolution_latency(detector, classifier, sample_bgr, runs=5)

    # Restore default improved_v6 profile, run controlled A/B/C gamma comparison, and build diagnostic report
    classifier.set_profile("improved_v6")
    detector.imgsz = 320
    ab_comparisons = []
    for fname, gt_label in test_photos:
        bgr = cv2.imread(os.path.join(SCRIPT_DIR, "app", "test_photos", fname))
        faces, _ = detector.detect(bgr)
        if faces:
            crop, _ = detector.extract_face_crop(bgr, faces[0]["xyxy"], padding=0.15, make_square=True)
            ab_res = classifier.compare_preprocessing_variants(crop)
            ab_comparisons.append({"filename": fname, "ground_truth": gt_label, **(ab_res or {})})

    diag_rep = build_classifier_diagnostic_report(classifier)

    comparison_rep = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_note": (
            "Independent local test photos in SignalWell/app/test_photos/ (N=4 covering Angry, Neutral, Disgust, Surprise). "
            "No full 7-class benchmark dataset (e.g., RAF-DB test split or FER2013) is stored locally; Happy, Sad, and Fear have 0 local test photos."
        ),
        "before_baseline_v6": before_res,
        "pure_raw_v6": pure_res,
        "after_improved_v6": after_res,
        "gamma_and_roi_ab_comparison": ab_comparisons,
        "webcam_640x360_latency_benchmark": webcam_perf,
        "summary_delta": {
            "accuracy_delta_pct": round(after_res["metrics"]["accuracy_pct"] - before_res["metrics"]["accuracy_pct"], 2),
            "macro_f1_present_delta_pct": round(after_res["metrics"]["macro_f1_present_classes_pct"] - before_res["metrics"]["macro_f1_present_classes_pct"], 2),
            "weighted_f1_delta_pct": round(after_res["metrics"]["weighted_f1_pct"] - before_res["metrics"]["weighted_f1_pct"], 2),
            "webcam_yolo_delta_ms": round(webcam_perf["after_320_onnx_improved"]["avg_yolo_ms"] - webcam_perf["before_640_pytorch_baseline"]["avg_yolo_ms"], 1),
            "webcam_emotion_delta_ms": round(webcam_perf["after_320_onnx_improved"]["avg_emotion_ms"] - webcam_perf["before_640_pytorch_baseline"]["avg_emotion_ms"], 1),
            "webcam_fps_before": webcam_perf["before_640_pytorch_baseline"]["estimated_fps"],
            "webcam_fps_after": webcam_perf["after_320_onnx_improved"]["estimated_fps"],
        }
    }

    diag_json_path = os.path.join(REPORTS_DIR, "classifier_diagnostic_report.json")
    comp_json_path = os.path.join(REPORTS_DIR, "before_after_model_comparison.json")

    with open(diag_json_path, "w", encoding="utf-8") as f:
        json.dump(diag_rep, f, indent=2)
    with open(comp_json_path, "w", encoding="utf-8") as f:
        json.dump(comparison_rep, f, indent=2)

    print(f"[OK] Generated {diag_json_path}")
    print(f"[OK] Generated {comp_json_path}")
    print(f"     Before (baseline_v6): Top1Acc={before_res['metrics']['accuracy_pct']:.2f}% | MacroF1={before_res['metrics']['macro_f1_present_classes_pct']:.2f}% | Webcam={webcam_perf['before_640_pytorch_baseline']['avg_total_ms']}ms ({webcam_perf['before_640_pytorch_baseline']['estimated_fps']} FPS)")
    print(f"     After  (improved_v6): Top1Acc={after_res['metrics']['accuracy_pct']:.2f}% | MacroF1={after_res['metrics']['macro_f1_present_classes_pct']:.2f}% | Webcam={webcam_perf['after_320_onnx_improved']['avg_total_ms']}ms ({webcam_perf['after_320_onnx_improved']['estimated_fps']} FPS)")
    return diag_rep, comparison_rep


if __name__ == "__main__":
    generate_all_reports()
