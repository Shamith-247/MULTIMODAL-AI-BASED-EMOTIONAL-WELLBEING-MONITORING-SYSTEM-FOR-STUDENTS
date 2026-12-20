#!/usr/bin/env python3
"""
SignalWell — Integrated YOLO Face Detection & Emotion Recognition Web Server
=============================================================================
Serves the web client and provides HTTP API endpoints for:
  - Real-time webcam frame inference (YOLO face detection + emotion classification)
  - Live prediction diagnostics, JSON/CSV structured logs, and performance telemetry
  - Controlled expression testing mode (manual attempted-expression recording)
  - Classifier diagnostic report & Before/After comparison
  - Sample photos benchmarking and session evaluation (1m/2m)
"""

import os
import sys
import json
import base64
import time
import threading
from datetime import datetime
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

import cv2
import numpy as np

# Ensure root paths resolve cleanly
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
APP_DIR = os.path.join(SCRIPT_DIR, "app")

if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from yolo_face_detector import YOLOFaceDetector
from emotion_classifier import (
    FacialEmotionClassifier,
    DISPLAY_CLASSES,
    EMOTION_EMOJIS,
    RAW_TO_DISPLAY,
    PROFILES
)
from session_evaluator import SessionEvaluator
from diagnostic_logger import DiagnosticLogger, REPORTS_DIR
from dataset_manager import DatasetCollector, DATASET_CLASSES
from dataset_validator import DatasetValidator
from model_ab_comparator import ModelABComparator
from classifier_testing_utility import (
    CROPS_DIR,
    load_manifest,
    save_manifest,
    normalize_expected_label,
    save_yolo_crop_from_frame,
    evaluate_saved_crops,
    seed_default_sample_crops
)

from model_config import (
    DEFAULT_FACE_PROFILE,
    FACE_DETECTOR_MODEL,
    FACE_PROFILE_DEFS,
    get_platform_registry,
    get_profile_display_label,
    resolve_model_file,
)
from text_analyzer import TextEmotionAnalyzer

# Lazy Singletons (each model initializes only when its route/endpoint is used)
_init_lock = threading.Lock()
_detector = None
_classifier = None
_ab_comparator = None
_text_analyzer = None


def get_detector():
    global _detector
    with _init_lock:
        if _detector is None:
            print(f"[Server] Lazy-loading YOLO Face Detector ({FACE_DETECTOR_MODEL}, imgsz=320)...")
            det = YOLOFaceDetector(conf_thresh=0.35, imgsz=320)
            det.detect(np.zeros((360, 640, 3), dtype=np.uint8))
            _detector = det
            print("[Server] YOLO Face Detector loaded and warmed up.")
    return _detector


def get_classifier():
    global _classifier
    with _init_lock:
        if _classifier is None:
            print(f"[Server] Lazy-loading Emotion Classifier (profile={DEFAULT_FACE_PROFILE})...")
            clf = FacialEmotionClassifier(ema_alpha=0.35, profile=DEFAULT_FACE_PROFILE, debug_log=True)
            _prev_dbg = clf.debug_log
            clf.debug_log = False
            clf.predict_face(np.zeros((160, 160, 3), dtype=np.uint8))
            clf.debug_log = _prev_dbg
            _classifier = clf
            print(f"[Server] Emotion Classifier loaded: {clf.get_profile_summary()['checkpoint']}")
    return _classifier


def get_ab_comparator():
    global _ab_comparator
    with _init_lock:
        if _ab_comparator is None:
            _ab_comparator = ModelABComparator()
    return _ab_comparator


def get_text_analyzer():
    global _text_analyzer
    with _init_lock:
        if _text_analyzer is None:
            ta = TextEmotionAnalyzer()
            ta.warm_load()
            _text_analyzer = ta
    return _text_analyzer


def _lightweight_face_status():
    """Returns active face model configuration without forcing ONNX/PyTorch initialization."""
    if _classifier is not None:
        prof = _classifier.get_profile_summary()
        det_name = _detector.model_name if _detector is not None else FACE_DETECTOR_MODEL
        return prof, det_name, True
    cfg = FACE_PROFILE_DEFS[DEFAULT_FACE_PROFILE]
    target_file = cfg.get("onnx_model") or cfg.get("checkpoint")
    ckpt_path = resolve_model_file(os.environ.get("SIGNALWELL_FACE_MODEL_PATH") or target_file)
    prof = {
        "profile": DEFAULT_FACE_PROFILE,
        "display_label": get_profile_display_label(DEFAULT_FACE_PROFILE),
        "backend": "onnxruntime_v7" if "v7" in str(target_file).lower() else "onnxruntime_v6",
        "checkpoint": os.path.basename(ckpt_path) if ckpt_path else target_file,
        "checkpoint_path": ckpt_path,
        "trim_padded_square": cfg["trim_padded_square"],
        "trim_fractions": [cfg["trim_w_frac"], cfg["trim_h_frac"]],
        "use_clahe": cfg["use_clahe"],
        "adaptive_gamma": cfg["adaptive_gamma"],
        "adaptive_gamma_value": cfg["adaptive_gamma_value"],
        "adaptive_gamma_luma_thresh": cfg["adaptive_gamma_luma_thresh"],
        "temperature": cfg["temperature"],
        "neutral_penalty": cfg["neutral_penalty"],
        "disgust_boost": cfg["disgust_boost"],
        "uncertainty_threshold": cfg["uncertainty_threshold"],
        "uncertainty_margin": cfg["uncertainty_margin"],
        "eval_mode": True,
        "device": "cpu",
    }
    return prof, FACE_DETECTOR_MODEL, False


evaluator = SessionEvaluator(selected_duration_sec=60)
diag_logger = DiagnosticLogger()
dataset_collector = DatasetCollector()
dataset_validator = DatasetValidator()
face_ema_tracker = {}
inference_lock = threading.Lock()

print("\n[Server] SignalWell Multi-Model Platform ready (lazy model loading enabled).\n")


class IntegratedWebHandler(SimpleHTTPRequestHandler):
    """
    Serves static frontend assets from SignalWell/app/ and handles API endpoints.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=APP_DIR, **kwargs)

    def do_GET(self):
        url = urlparse(self.path)
        qs = parse_qs(url.query)

        if url.path in ("/", "", "/index.html", "/dashboard"):
            self._send_file(os.path.join(APP_DIR, "dashboard.html"), content_type="text/html; charset=utf-8")
            return

        if url.path in ("/console", "/console/"):
            self._send_file(os.path.join(APP_DIR, "index.html"), content_type="text/html; charset=utf-8")
            return

        if url.path in ("/models/face-cam", "/models/face-cam/"):
            self._send_file(os.path.join(APP_DIR, "test_yolo_emotion_web.html"), content_type="text/html; charset=utf-8")
            return

        if url.path in ("/models/text-analysis", "/models/text-analysis/"):
            self._send_file(os.path.join(APP_DIR, "text_analysis.html"), content_type="text/html; charset=utf-8")
            return

        if url.path in ("/models/voice-analysis", "/models/voice-analysis/"):
            self._send_file(os.path.join(APP_DIR, "voice_status.html"), content_type="text/html; charset=utf-8")
            return

        if url.path == "/text_model/situational_discourse_engine.js":
            self._send_file(
                os.path.join(PROJECT_ROOT, "text_model", "situational_discourse_engine.js"),
                content_type="application/javascript; charset=utf-8",
            )
            return

        if url.path == "/text_model/configs/text_config.json":
            self._send_file(
                os.path.join(PROJECT_ROOT, "text_model", "configs", "text_config.json"),
                content_type="application/json; charset=utf-8",
            )
            return

        if url.path == "/api/registry":
            face_summary = _classifier.get_profile_summary() if _classifier is not None else None
            self._send_json(get_platform_registry(face_runtime_summary=face_summary))
            return

        if url.path == "/api/text/history":
            ta = get_text_analyzer()
            st = ta.get_status()
            meta = st.get("runtime_meta", {})
            self._send_json({
                "engine": meta.get("name", "SignalWell Contextual Text Engine"),
                "backend": meta.get("backend"),
                "model_version": meta.get("model_version"),
                "transformer_loaded": meta.get("transformer_loaded", False),
                "transformer_weights_local": st.get("transformer_weights_local", False),
                "custom_signalwell_finetuned": meta.get("custom_signalwell_finetuned", False),
                "calibration_temperature": meta.get("calibration_temperature"),
                "history": ta.get_history(),
            })
            return

        if url.path == "/api/status":
            if qs.get("init_face", ["0"])[0] == "1":
                get_detector()
                get_classifier()
            prof, det_name, model_loaded = _lightweight_face_status()
            sess_snap = evaluator.get_status_snapshot()
            data = {
                "status": "online",
                "face_detector": det_name,
                "emotion_classifier": prof["checkpoint"],
                "active_model_label": prof.get("display_label", get_profile_display_label(prof["profile"])),
                "checkpoint_path": prof["checkpoint_path"],
                "active_profile": prof["profile"],
                "backend": prof["backend"],
                "model_loaded": model_loaded,
                "eval_mode": prof["eval_mode"],
                "device": prof["device"],
                "classes": DISPLAY_CLASSES,
                "session_state": sess_snap["state"],
                "session_id": sess_snap["sessionId"],
                "session_duration": sess_snap["selectedDuration"],
                "session_elapsed": sess_snap["elapsedSeconds"],
                "session_remaining": sess_snap["remainingSeconds"],
                "session_samples": sess_snap["samplesCount"],
                "calibration": {
                    "trim_padded_square": prof["trim_padded_square"],
                    "trim_fractions": prof["trim_fractions"],
                    "clahe": prof["use_clahe"],
                    "adaptive_gamma": prof["adaptive_gamma"],
                    "temperature": prof["temperature"],
                    "neutral_penalty": prof["neutral_penalty"],
                    "disgust_boost": prof["disgust_boost"],
                    "uncertainty_threshold": prof["uncertainty_threshold"],
                    "uncertainty_margin": prof["uncertainty_margin"]
                }
            }
            self._send_json(data)
            return

        # Section 1 & 7: Live Diagnostics & Performance Telemetry
        if url.path == "/api/diagnostics/live":
            limit = int(qs.get("limit", ["25"])[0])
            clf = get_classifier()
            snapshot = diag_logger.get_live_snapshot(limit=limit, active_profile=clf.profile_name)
            snapshot["profile_summary"] = clf.get_profile_summary()
            self._send_json(snapshot)
            return

        # Section 2: Structured Prediction Logs (JSON / CSV download)
        if url.path == "/api/diagnostics/export_logs":
            fmt = qs.get("format", ["json"])[0].lower()
            out_path = diag_logger.export_prediction_logs(fmt="csv" if fmt == "csv" else "json")
            self._send_file(
                out_path,
                content_type="text/csv" if fmt == "csv" else "application/json",
                download_name=os.path.basename(out_path)
            )
            return

        # Section 3 & 8: Classifier Diagnostic Report & Before/After Comparison
        if url.path == "/api/diagnostics/classifier_report":
            diag_path = os.path.join(REPORTS_DIR, "classifier_diagnostic_report.json")
            comp_path = os.path.join(REPORTS_DIR, "before_after_model_comparison.json")
            diag_data = None
            comp_data = None
            if os.path.exists(diag_path):
                with open(diag_path, "r", encoding="utf-8") as f:
                    diag_data = json.load(f)
            if os.path.exists(comp_path):
                with open(comp_path, "r", encoding="utf-8") as f:
                    comp_data = json.load(f)
            self._send_json({
                "classifier_diagnostic_report": diag_data,
                "before_after_comparison": comp_data,
                "live_profile": get_classifier().get_profile_summary()
            })
            return

        if url.path == "/api/diagnostics/input_comparison":
            with diag_logger._lock:
                recs = list(reversed(diag_logger.input_diag_history))
            self._send_json({"enabled": diag_logger.input_diag_enabled, "records": recs})
            return

        # Section 4: Controlled Expression Testing Report
        if url.path == "/api/controlled_test/report":
            self._send_json(diag_logger.get_controlled_report())
            return

        if url.path == "/api/controlled_test/export":
            fmt = qs.get("format", ["json"])[0].lower()
            fname = "controlled_expression_report.csv" if fmt == "csv" else "controlled_expression_report.json"
            fpath = os.path.join(REPORTS_DIR, fname)
            if not os.path.exists(fpath):
                with diag_logger._lock:
                    diag_logger._save_controlled_reports_locked()
            self._send_file(
                fpath,
                content_type="text/csv" if fmt == "csv" else "application/json",
                download_name=fname
            )
            return

        if url.path == "/api/classifier/inspect":
            clf = get_classifier()
            prof = clf.get_profile_summary()
            data = {
                "architecture": "nn.Sequential(InceptionResnetV1(pretrained=None, classify=False), Dropout(0.4), Linear(512, 7))",
                "checkpoint_file": prof["checkpoint"],
                "checkpoint_reported_test_acc": 0.89404296875,
                "input_dimensions": [1, 3, 160, 160],
                "output_dimensions": [1, len(clf.labels)],
                "color_conversion": "cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)",
                "normalization": "((x / 255.0) - 0.5) / 0.5 -> [-1.0, 1.0]",
                "training_preprocessing": {
                    "dataset": "deanngkl/raf-db-7emotions (aligned tight faces)",
                    "resize": "160x160 RGB",
                    "normalize": "mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]",
                    "clahe": False,
                    "logit_calibration": False
                },
                "inference_overrides": prof,
                "index_to_label_mapping": [
                    {
                        "index": i,
                        "checkpoint_label": clf.labels[i],
                        "display_label": RAW_TO_DISPLAY.get(clf.labels[i], clf.labels[i].capitalize())
                    }
                    for i in range(len(clf.labels))
                ],
                "last_debug_info": clf.last_debug_info
            }
            self._send_json(data)
            return

        if url.path == "/api/classifier/crops":
            results = evaluate_saved_crops(get_classifier(), include_thumbs=True)
            self._send_json(results)
            return

        if url.path == "/api/benchmark/report":
            report_paths = [
                os.path.join(SCRIPT_DIR, "empirical_evaluation_report.json"),
                os.path.join(PROJECT_ROOT, "face_model", "empirical_evaluation_report.json")
            ]
            report_data = None
            for rp in report_paths:
                if os.path.exists(rp):
                    with open(rp, "r", encoding="utf-8") as f:
                        report_data = json.load(f)
                    break
            if report_data:
                self._send_json(report_data)
            else:
                self._send_json({"error": "Benchmark report not generated yet"}, status=404)
            return

        if url.path == "/api/session/report":
            report = evaluator.completed_report or evaluator.finalize_session()
            self._send_json(report)
            return

        if url.path == "/api/session/status":
            self._send_json(evaluator.get_status_snapshot())
            return

        # Part A & B: Dataset Collection & Validation
        if url.path == "/api/dataset/status":
            self._send_json(dataset_collector.get_status())
            return

        if url.path == "/api/dataset/samples":
            lbl = qs.get("label", ["ALL"])[0]
            rev_st = qs.get("review_status", ["ALL"])[0]
            limit = int(qs.get("limit", ["48"])[0])
            samples = dataset_collector.list_samples(label=lbl, review_status=rev_st, limit=limit, include_thumbs=True)
            self._send_json({"samples": samples, "status": dataset_collector.get_status()})
            return

        if url.path == "/api/dataset/review_report":
            self._send_json(dataset_collector.get_review_report())
            return

        if url.path == "/api/dataset/validation_report":
            rep = dataset_validator.validate(apply_exclusions=False, save_reports=True)
            self._send_json(rep)
            return

        if url.path == "/api/dataset/export_manifest":
            self._send_file(
                dataset_collector.meta_path,
                content_type="application/json",
                download_name="dataset_metadata.json"
            )
            return

        # Part H: Controlled A/B/C Model Comparison
        if url.path == "/api/model_compare/report":
            comp = get_ab_comparator()
            comp.reload_inventory()
            self._send_json(comp.get_summary_and_report())
            return

        if url.path == "/api/model_compare/export":
            fmt = qs.get("format", ["json"])[0].lower()
            fname = "model_abc_comparison_report.csv" if fmt == "csv" else "model_abc_comparison_report.json"
            fpath = os.path.join(REPORTS_DIR, fname)
            if not os.path.exists(fpath):
                comp = get_ab_comparator()
                with comp._lock:
                    comp._save_report_locked()
            self._send_file(
                fpath,
                content_type="text/csv" if fmt == "csv" else "application/json",
                download_name=fname
            )
            return

        # Fallback to standard static file server
        super().do_GET()

    def do_POST(self):
        url = urlparse(self.path)

        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)
        payload = {}
        if body:
            try:
                payload = json.loads(body.decode("utf-8"))
                if isinstance(payload, str):
                    payload = json.loads(payload)
            except Exception:
                payload = {}

        if url.path == "/api/predict_frame":
            self._handle_predict_frame(payload)
            return

        if url.path == "/api/predict_sample":
            self._handle_predict_sample(payload)
            return

        if url.path == "/api/classifier/compare_preprocessing":
            self._handle_compare_preprocessing(payload)
            return

        if url.path == "/api/text/analyze":
            text_val = payload.get("text", "")
            if not isinstance(text_val, str) or not text_val.strip():
                self._send_json({"error": "Please enter non-empty text to analyze."}, status=400)
                return
            if len(text_val) > 10000:
                self._send_json({"error": "Input text exceeds 10,000 character limit."}, status=400)
                return
            ta = get_text_analyzer()
            try:
                result = ta.analyze(text_val)
                self._send_json({"result": result, "history": ta.get_history()})
            except ValueError as e:
                self._send_json({"error": str(e)}, status=400)
            return

        if url.path == "/api/text/clear_history":
            res = get_text_analyzer().clear_history()
            self._send_json(res)
            return

        if url.path == "/api/diagnostics/input_capture":
            enabled = bool(payload.get("enabled", not diag_logger.input_diag_enabled))
            clf = get_classifier()
            with inference_lock:
                diag_logger.input_diag_enabled = enabled
                clf.capture_model_input = enabled
                if not enabled:
                    clf._last_model_input_bgr = None
            self._send_json({"enabled": enabled})
            return

        if url.path == "/api/diagnostics/set_profile":
            profile_name = payload.get("profile", DEFAULT_FACE_PROFILE)
            if profile_name not in PROFILES:
                self._send_json({"error": f"Unknown profile: {profile_name}"}, status=400)
                return
            if profile_name == "v8_disgust_recovery":
                v8_cfg = PROFILES[profile_name]
                if not (os.path.exists(resolve_model_file(v8_cfg.get("onnx_model"))) or os.path.exists(resolve_model_file(v8_cfg.get("checkpoint")))):
                    self._send_json({"error": "face_model_v8_disgust_recovery.onnx / .pt not found in models/. Run SignalWell_V8_Disgust_Recovery.ipynb in Colab first."}, status=400)
                    return
            clf = get_classifier()
            with inference_lock:
                summary = clf.set_profile(profile_name)
                face_ema_tracker.clear()
            self._send_json({"status": "updated", "profile_summary": summary})
            return

        if url.path == "/api/controlled_test/start":
            target = payload.get("target_expression", "Happy")
            interval_sec = int(payload.get("interval_sec", 10))
            stabilization_sec = float(payload.get("stabilization_sec", 1.5))
            expression_intensity = payload.get("expression_intensity", "standard")
            clf = get_classifier()
            with inference_lock:
                face_ema_tracker.clear()
                clf.reset_temporal_state()
            res = diag_logger.start_controlled_test(
                target, interval_sec=interval_sec, stabilization_sec=stabilization_sec,
                expression_intensity=expression_intensity,
            )
            self._send_json(res)
            return

        if url.path == "/api/controlled_test/stop":
            res = diag_logger.stop_controlled_test(active_profile=get_classifier().profile_name)
            self._send_json({"status": "stopped", "result": res, "report": diag_logger.get_controlled_report()})
            return

        if url.path == "/api/controlled_test/toggle_sample_valid":
            test_id = payload.get("test_id", "")
            sample_id = int(payload.get("sample_id", 0))
            valid = bool(payload.get("valid", True))
            updated = diag_logger.toggle_controlled_sample_valid(test_id, sample_id, valid)
            if updated is None:
                self._send_json({"error": "Controlled test sample not found"}, status=404)
                return
            self._send_json({"status": "updated", "result": updated, "report": diag_logger.get_controlled_report()})
            return

        if url.path == "/api/classifier/save_crop":
            self._handle_save_crop(payload)
            return

        if url.path == "/api/classifier/seed_samples":
            saved = seed_default_sample_crops(get_detector(), padding=0.15, make_square=True)
            results = evaluate_saved_crops(get_classifier(), include_thumbs=True)
            self._send_json({"seeded": saved, **results})
            return

        if url.path == "/api/classifier/update_label":
            crop_id = payload.get("id")
            expected = normalize_expected_label(payload.get("expected_emotion", "Unlabeled"))
            manifest = load_manifest()
            updated = False
            for item in manifest.get("crops", []):
                if item.get("id") == crop_id or item.get("filename") == crop_id:
                    item["expected_emotion"] = expected
                    updated = True
            save_manifest(manifest)
            self._send_json({"updated": updated, "expected_emotion": expected})
            return

        if url.path == "/api/classifier/delete_crop":
            crop_id = payload.get("id")
            manifest = load_manifest()
            remaining = []
            deleted = False
            for item in manifest.get("crops", []):
                if item.get("id") == crop_id or item.get("filename") == crop_id:
                    fp = os.path.join(CROPS_DIR, item.get("filename", ""))
                    if os.path.exists(fp):
                        os.remove(fp)
                    deleted = True
                else:
                    remaining.append(item)
            manifest["crops"] = remaining
            save_manifest(manifest)
            self._send_json({"deleted": deleted})
            return

        if url.path == "/api/session/start":
            dur = int(payload.get("duration", 60))
            evaluator.start_session(duration_sec=dur)
            clf = get_classifier()
            with inference_lock:
                face_ema_tracker.clear()
                clf.reset_temporal_state()
            self._send_json({"status": "started", "sessionId": evaluator.session_id, "duration": dur})
            return

        if url.path == "/api/session/stop":
            report = evaluator.finalize_session()
            json_file = evaluator.export_json()
            csv_file = evaluator.export_csv()
            html_file = evaluator.export_html_dashboard()
            diag_logger.export_prediction_logs("json")
            diag_logger.export_prediction_logs("csv")
            self._send_json({
                "status": "stopped",
                "report": report,
                "exported": {
                    "json": os.path.basename(json_file),
                    "csv": os.path.basename(csv_file),
                    "html": os.path.basename(html_file)
                }
            })
            return

        if url.path == "/api/session/reset":
            evaluator.reset_session()
            clf = get_classifier()
            with inference_lock:
                face_ema_tracker.clear()
                clf.reset_temporal_state()
            self._send_json({"status": "reset"})
            return

        # Part A & B: Dataset Collection & Validation POST Endpoints
        if url.path == "/api/dataset/start":
            lbl = payload.get("label", "Happy")
            subj = payload.get("subject_id", "primary_user")
            target_cnt = int(payload.get("target_count", 0))
            min_iv = float(payload.get("min_interval_sec", 0.45))
            clf = get_classifier()
            try:
                st = dataset_collector.start_capture(
                    label=lbl,
                    subject_id=subj,
                    target_count=target_cnt,
                    min_interval_sec=min_iv,
                    trim_w_frac=clf.trim_w_frac,
                    trim_h_frac=clf.trim_h_frac,
                )
                self._send_json(st)
            except ValueError as e:
                self._send_json({"error": str(e)}, status=400)
            return

        if url.path == "/api/dataset/pause":
            self._send_json(dataset_collector.pause_capture())
            return

        if url.path == "/api/dataset/stop":
            self._send_json(dataset_collector.stop_capture())
            return

        if url.path == "/api/dataset/sample_action":
            sid = payload.get("sample_id", "")
            action = payload.get("action", "exclude")
            reviewed_label = payload.get("reviewed_label")
            reason = payload.get("reason", "")
            try:
                rec = dataset_collector.update_sample_status(
                    sid, action, reviewed_label=reviewed_label, reason=reason
                )
                if rec is None:
                    self._send_json({"error": "Sample not found"}, status=404)
                    return
                self._send_json({"updated": rec, "status": dataset_collector.get_status()})
            except ValueError as e:
                self._send_json({"error": str(e)}, status=400)
            return

        if url.path == "/api/dataset/validate":
            apply_excl = bool(payload.get("apply_exclusions", False))
            rep = dataset_validator.validate(apply_exclusions=apply_excl, save_reports=True)
            self._send_json(rep)
            return

        # Part H: Controlled A/B/C Model Comparison POST Endpoints
        if url.path == "/api/model_compare/capture":
            self._handle_model_compare_capture(payload)
            return

        if url.path == "/api/model_compare/reset":
            comp = get_ab_comparator()
            comp.reset_trials()
            self._send_json(comp.get_summary_and_report())
            return

        self.send_error(404, "Endpoint not found")

    def _handle_save_crop(self, payload):
        """Extracts and saves a YOLO-generated face crop from a frame or sample file for classifier testing."""
        expected = payload.get("expected_emotion", "Unlabeled")
        note = payload.get("note", "")
        source_name = payload.get("source", "webcam")
        img_b64 = payload.get("image", "")
        sample_filename = payload.get("filename", "")

        frame = None
        if img_b64:
            if "," in img_b64:
                img_b64 = img_b64.split(",", 1)[1]
            try:
                nparr = np.frombuffer(base64.b64decode(img_b64), np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            except Exception as e:
                self._send_json({"error": f"Invalid base64 image: {e}"}, status=400)
                return
        elif sample_filename:
            candidates = [
                os.path.join(APP_DIR, sample_filename),
                os.path.join(APP_DIR, "test_photos", os.path.basename(sample_filename)),
                os.path.join(SCRIPT_DIR, "test_photos", os.path.basename(sample_filename))
            ]
            for c in candidates:
                if os.path.exists(c):
                    frame = cv2.imread(c)
                    source_name = os.path.basename(c)
                    break

        if frame is None:
            self._send_json({"error": "No valid image or sample filename provided"}, status=400)
            return

        det = get_detector()
        clf = get_classifier()
        entry, err = save_yolo_crop_from_frame(
            frame, det, expected_emotion=expected,
            source_name=source_name, padding=0.15, make_square=True, note=note
        )
        if err:
            self._send_json({"error": err}, status=400)
            return

        crop_bgr = cv2.imread(os.path.join(CROPS_DIR, entry["filename"]))
        diag = clf.inspect_crop_direct(crop_bgr)
        self._send_json({"entry": entry, "diagnostic": diag})

    def _handle_predict_frame(self, payload):
        """Processes a live webcam frame sent as base64 JPEG from the browser."""
        img_b64 = payload.get("image", "")
        if not img_b64:
            self._send_json({"error": "No image data provided"}, status=400)
            return

        if "," in img_b64:
            img_b64 = img_b64.split(",", 1)[1]

        try:
            img_bytes = base64.b64decode(img_b64)
            nparr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        except Exception as e:
            self._send_json({"error": f"Invalid image encoding: {e}"}, status=400)
            return

        if frame is None:
            self._send_json({"error": "Failed to decode image"}, status=400)
            return

        t0 = time.perf_counter()

        det = get_detector()
        clf = get_classifier()
        results = []
        cls_total_ms = 0.0
        primary_diag_entry = None

        with inference_lock:
            # 1. YOLO Face Detection (untouched)
            faces, det_ms = det.detect(frame)

            if faces:
                for idx, f in enumerate(faces):
                    xyxy = f["xyxy"]
                    # 2. Extract YOLO face crop (untouched)
                    crop, coords = det.extract_face_crop(frame, xyxy, padding=0.15, make_square=True)
                    if crop is not None:
                        crop_dims = f"{crop.shape[1]}x{crop.shape[0]}"
                        # 3. Classify emotion
                        prev_ema = face_ema_tracker.get(idx)
                        top_em, conf, probs, cls_ms = clf.predict_face(crop, prev_ema)
                        cls_total_ms += cls_ms
                        face_ema_tracker[idx] = probs

                        dbg = clf.last_debug_info or {}
                        raw_pred = dbg.get("single_frame_prediction", top_em)
                        raw_conf = float(dbg.get("single_frame_confidence", conf))
                        top2_margin = float(dbg.get("top2_margin", 0.0))
                        is_uncertain = bool(dbg.get("is_uncertain", False))
                        unc_status = dbg.get("uncertainty_status", "Confident")

                        thumb_img = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA)
                        _, thumb_buf = cv2.imencode(".jpg", thumb_img, [cv2.IMWRITE_JPEG_QUALITY, 72])
                        thumb_b64 = "data:image/jpeg;base64," + base64.b64encode(thumb_buf).decode("ascii")

                        model_input_b64 = ""
                        if idx == 0 and clf.capture_model_input and clf._last_model_input_bgr is not None:
                            _, mi_buf = cv2.imencode(".jpg", clf._last_model_input_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
                            model_input_b64 = "data:image/jpeg;base64," + base64.b64encode(mi_buf).decode("ascii")

                        second_em = dbg.get("single_frame_top2", dbg.get("top2_candidate", ""))
                        second_conf = float(dbg.get("single_frame_top2_confidence", 0.0))

                        raw_probs = dbg.get("single_frame_probs") or probs
                        raw_margin = float(dbg.get("raw_top2_margin", top2_margin))
                        raw_is_unc = bool(dbg.get("raw_is_uncertain", is_uncertain))

                        if idx == 0:
                            tot_so_far = (time.perf_counter() - t0) * 1000.0
                            primary_diag_entry = diag_logger.record_inference(
                                has_face=True,
                                classification_success=(top_em is not None and probs is not None),
                                raw_prediction=raw_pred,
                                smoothed_prediction=top_em,
                                probabilities=probs,
                                confidence=conf,
                                yolo_latency_ms=det_ms,
                                inference_latency_ms=cls_ms,
                                total_latency_ms=tot_so_far,
                                crop_dimensions=crop_dims,
                                profile=clf.profile_name,
                                raw_logits=dbg.get("raw_logits_list"),
                                raw_probabilities=raw_probs,
                                raw_confidence=raw_conf,
                                top2_margin=top2_margin,
                                raw_top2_margin=raw_margin,
                                is_uncertain=is_uncertain,
                                raw_is_uncertain=raw_is_unc,
                                uncertainty_status=unc_status,
                                crop_thumb=thumb_b64 if (diag_logger.controlled_active or diag_logger.input_diag_enabled) else "",
                                second_prediction=second_em,
                                second_confidence=second_conf,
                                preprocessing_config=dbg.get("preprocessing_config"),
                                model_input_thumb=model_input_b64
                            )

                        dataset_capture_res = None
                        if idx == 0 and dataset_collector.state == "RUNNING":
                            dataset_capture_res = dataset_collector.maybe_capture_crop(crop, det_conf=f["conf"])

                        if idx == 0 and evaluator.state == "RUNNING":
                            evaluator.record_frame(
                                has_face=True,
                                raw_emotion=raw_pred,
                                raw_conf=raw_conf,
                                smoothed_emotion=top_em,
                                probabilities=probs,
                                smoothed_conf=conf,
                                inference_latency_ms=cls_ms,
                                yolo_latency_ms=det_ms,
                                top2_margin=top2_margin,
                                is_uncertain=is_uncertain,
                                uncertainty_status=unc_status
                            )

                        results.append({
                            "box": xyxy,
                            "det_conf": round(f["conf"], 3),
                            "emotion": top_em,
                            "raw_emotion": raw_pred,
                            "smoothed_emotion": top_em,
                            "raw_confidence": round(raw_conf, 4),
                            "confidence": round(conf, 4),
                            "is_uncertain": is_uncertain,
                            "uncertainty_status": unc_status,
                            "top1_candidate": dbg.get("top1_candidate", top_em),
                            "top2_candidate": dbg.get("top2_candidate", ""),
                            "second_emotion": second_em,
                            "second_confidence": round(second_conf, 4),
                            "top2_margin": round(top2_margin, 4),
                            "preprocessing_config": dbg.get("preprocessing_config"),
                            "applied_gamma": dbg.get("applied_gamma", 1.0),
                            "emoji": EMOTION_EMOJIS.get(top_em, ""),
                            "crop_dimensions": crop_dims,
                            "probabilities": {k: round(v, 4) for k, v in (probs or {}).items()},
                            "raw_probabilities": {k: round(v, 4) for k, v in (raw_probs or {}).items()},
                            "crop_thumb": thumb_b64,
                            "model_input_thumb": model_input_b64
                        })
                    else:
                        if idx == 0:
                            tot_so_far = (time.perf_counter() - t0) * 1000.0
                            primary_diag_entry = diag_logger.record_inference(
                                has_face=True,
                                classification_success=False,
                                raw_prediction="CROP_FAILED",
                                smoothed_prediction="CROP_FAILED",
                                probabilities=None,
                                confidence=0.0,
                                yolo_latency_ms=det_ms,
                                inference_latency_ms=0.0,
                                total_latency_ms=tot_so_far,
                                crop_dimensions="0x0",
                                profile=clf.profile_name
                            )
                        dataset_capture_res = None
                        if idx == 0 and dataset_collector.state == "RUNNING":
                            dataset_capture_res = dataset_collector.maybe_capture_crop(crop, det_conf=f["conf"])

                        if idx == 0 and evaluator.state == "RUNNING":
                            evaluator.record_frame(has_face=True, cls_error=True)

                        results.append({
                            "box": xyxy,
                            "det_conf": round(f["conf"], 3),
                            "emotion": None,
                            "raw_emotion": None,
                            "confidence": 0.0,
                            "emoji": "",
                            "crop_dimensions": "0x0",
                            "probabilities": None,
                            "crop_thumb": ""
                        })
            else:
                tot_so_far = (time.perf_counter() - t0) * 1000.0
                primary_diag_entry = diag_logger.record_inference(
                    has_face=False,
                    classification_success=False,
                    raw_prediction="NO_FACE",
                    smoothed_prediction="NO_FACE",
                    probabilities=None,
                    confidence=0.0,
                    yolo_latency_ms=det_ms,
                    inference_latency_ms=0.0,
                    total_latency_ms=tot_so_far,
                    crop_dimensions="0x0",
                    profile=clf.profile_name
                )
                if evaluator.state == "RUNNING":
                    evaluator.record_frame(has_face=False)
                face_ema_tracker.clear()
                clf.reset_temporal_state()

        is_completed = False
        if evaluator.is_time_up():
            evaluator.finalize_session()
            evaluator.export_json()
            evaluator.export_csv()
            evaluator.export_html_dashboard()
            diag_logger.export_prediction_logs("json")
            diag_logger.export_prediction_logs("csv")
            is_completed = True

        t1 = time.perf_counter()
        total_ms = (t1 - t0) * 1000.0
        sess_snap = evaluator.get_status_snapshot()

        live_snap = diag_logger.get_live_snapshot(limit=12, active_profile=clf.profile_name)
        resp = {
            "has_face": len(faces) > 0,
            "face_count": len(faces),
            "faces": results,
            "det_latency_ms": round(det_ms, 1),
            "cls_latency_ms": round(cls_total_ms, 1),
            "total_latency_ms": round(total_ms, 1),
            "diag_entry": primary_diag_entry,
            "recent_diag": live_snap["recent"],
            "performance": live_snap["performance"],
            "controlled_test": live_snap["controlled_test"],
            "dataset_collection": dataset_collector.get_status() if dataset_collector.state in ("RUNNING", "PAUSED") else None,
            "session": {
                "state": sess_snap["state"],
                "session_id": sess_snap["sessionId"],
                "elapsed": sess_snap["elapsedSeconds"],
                "remaining": sess_snap["remainingSeconds"],
                "duration": sess_snap["selectedDuration"],
                "samples": sess_snap["samplesCount"],
                "is_completed": is_completed
            }
        }
        self._send_json(resp)

    def _handle_predict_sample(self, payload):
        """Processes one of the 4 authentic sample test photos."""
        filename = payload.get("filename", "")
        candidates = [
            os.path.join(APP_DIR, filename),
            os.path.join(APP_DIR, "test_photos", os.path.basename(filename)),
            os.path.join(SCRIPT_DIR, "test_photos", os.path.basename(filename))
        ]
        valid_path = None
        for c in candidates:
            if os.path.exists(c):
                valid_path = c
                break

        if not valid_path:
            self._send_json({"error": f"Sample photo not found: {filename}"}, status=404)
            return

        frame = cv2.imread(valid_path)
        if frame is None:
            self._send_json({"error": "Failed to decode sample image"}, status=500)
            return

        det = get_detector()
        clf = get_classifier()
        h, w = frame.shape[:2]
        with inference_lock:
            faces, det_ms = det.detect(frame)

            results = []
            cls_total = 0.0

            for idx, f in enumerate(faces):
                xyxy = f["xyxy"]
                crop, _ = det.extract_face_crop(frame, xyxy, padding=0.15, make_square=True)
                if crop is not None:
                    crop_dims = f"{crop.shape[1]}x{crop.shape[0]}"
                    top_em, conf, probs, cls_ms = clf.predict_face(crop)
                    cls_total += cls_ms
                    _, thumb_buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    thumb_b64 = "data:image/jpeg;base64," + base64.b64encode(thumb_buf).decode("ascii")

                    dbg = clf.last_debug_info or {}
                    if idx == 0:
                        diag_logger.record_inference(
                            has_face=True,
                            classification_success=(top_em is not None),
                            raw_prediction=dbg.get("single_frame_prediction", top_em),
                            smoothed_prediction=top_em,
                            probabilities=probs,
                            confidence=conf,
                            yolo_latency_ms=det_ms,
                            inference_latency_ms=cls_ms,
                            total_latency_ms=det_ms + cls_ms,
                            crop_dimensions=crop_dims,
                            profile=clf.profile_name,
                            raw_logits=dbg.get("raw_logits_list"),
                            raw_confidence=dbg.get("single_frame_confidence", conf),
                            top2_margin=dbg.get("top2_margin", 0.0),
                            is_uncertain=bool(dbg.get("is_uncertain", False)),
                            uncertainty_status=dbg.get("uncertainty_status", "Confident")
                        )

                    results.append({
                        "box": xyxy,
                        "det_conf": round(f["conf"], 3),
                        "emotion": top_em,
                        "raw_emotion": dbg.get("single_frame_prediction", top_em),
                        "confidence": round(conf, 3),
                        "is_uncertain": bool(dbg.get("is_uncertain", False)),
                        "uncertainty_status": dbg.get("uncertainty_status", "Confident"),
                        "top2_margin": round(float(dbg.get("top2_margin", 0.0)), 4),
                        "emoji": EMOTION_EMOJIS.get(top_em, ""),
                        "crop_dimensions": crop_dims,
                        "probabilities": {k: round(v, 4) for k, v in probs.items()},
                        "crop_thumb": thumb_b64
                    })

        resp = {
            "filename": os.path.basename(valid_path),
            "width": w,
            "height": h,
            "has_face": len(faces) > 0,
            "faces": results,
            "det_latency_ms": round(det_ms, 1),
            "cls_latency_ms": round(cls_total, 1),
            "total_latency_ms": round(det_ms + cls_total, 1)
        }
        self._send_json(resp)

    def _decode_payload_frame(self, payload):
        """Shared decoder for base64 webcam frames or local sample filenames."""
        img_b64 = payload.get("image", "")
        sample_filename = payload.get("filename", "")
        source_tag = "webcam"
        frame = None
        if img_b64:
            if "," in img_b64:
                img_b64 = img_b64.split(",", 1)[1]
            nparr = np.frombuffer(base64.b64decode(img_b64), np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        elif sample_filename:
            source_tag = os.path.basename(sample_filename)
            for c in [
                os.path.join(APP_DIR, sample_filename),
                os.path.join(APP_DIR, "test_photos", os.path.basename(sample_filename)),
                os.path.join(SCRIPT_DIR, "test_photos", os.path.basename(sample_filename))
            ]:
                if os.path.exists(c):
                    frame = cv2.imread(c)
                    break
        return frame, source_tag

    def _handle_compare_preprocessing(self, payload):
        """Runs controlled A/B/C/D/E preprocessing comparison on the exact same YOLO crop."""
        frame, _ = self._decode_payload_frame(payload)
        if frame is None:
            self._send_json({"error": "No valid image or sample filename provided"}, status=400)
            return

        det = get_detector()
        clf = get_classifier()
        with inference_lock:
            faces, det_ms = det.detect(frame)
            if not faces:
                self._send_json({"error": "No face detected in frame"}, status=400)
                return
            crop, _ = det.extract_face_crop(frame, faces[0]["xyxy"], padding=0.15, make_square=True)
            comp = clf.compare_preprocessing_variants(crop)
        self._send_json({"det_latency_ms": round(det_ms, 1), **(comp or {})})

    def _handle_model_compare_capture(self, payload):
        """Runs stateless A/B/C model comparison (v6_best vs calibrated vs v7) on identical ROI crop."""
        frame, source_tag = self._decode_payload_frame(payload)
        if frame is None:
            self._send_json({"error": "No valid image or sample filename provided"}, status=400)
            return

        manual_label = payload.get("manual_attempted_label", "Unlabeled")
        det = get_detector()
        comp = get_ab_comparator()
        with inference_lock:
            faces, det_ms = det.detect(frame)
            if not faces:
                self._send_json({"error": "No face detected in frame"}, status=400)
                return
            crop, _ = det.extract_face_crop(frame, faces[0]["xyxy"], padding=0.15, make_square=True)

        comp.reload_inventory()
        trial = comp.compare_crop(crop, manual_label=manual_label, source=source_tag)
        self._send_json({
            "det_latency_ms": round(det_ms, 1),
            "trial": trial,
            "report": comp.get_summary_and_report()
        })

    def _send_file(self, filepath, content_type="application/octet-stream", download_name=None):
        if not os.path.exists(filepath):
            self._send_json({"error": "File not found"}, status=404)
            return
        with open(filepath, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)


def run_server(port=8000):
    server = ThreadingHTTPServer(("0.0.0.0", port), IntegratedWebHandler)
    print(f"\n[OK] SignalWell Multi-Model AI Platform running at:")
    print(f"     >> Dashboard:   http://localhost:{port}/")
    print(f"     >> Face Model:  http://localhost:{port}/models/face-cam")
    print(f"     >> Text Model:  http://localhost:{port}/models/text-analysis\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Server] Shutting down...")
        server.server_close()


if __name__ == "__main__":
    run_server(8000)
