#!/usr/bin/env python3
"""
SignalWell — Central Model Configuration & Platform Registry
=============================================================
Single source of truth for:
  - Configurable face emotion model paths & active profile selection (V7 default + V6 rollback)
  - Multi-model inventory and live readiness inspection for the SignalWell dashboard
"""

import importlib.util
import json
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
CONFIG_JSON_PATH = os.path.join(MODELS_DIR, "platform_registry.json")


def _load_platform_json():
    if os.path.exists(CONFIG_JSON_PATH):
        try:
            with open(CONFIG_JSON_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


_RAW_CONFIG = _load_platform_json()
_FACE_CFG = _RAW_CONFIG.get("face_configuration", {})
_FACE_MODELS = _FACE_CFG.get("models", {})
_TEXT_CFG = _RAW_CONFIG.get("text_configuration", {})
_VOICE_CFG = _RAW_CONFIG.get("voice_configuration", {})

# Configurable filenames / paths (environment overrides supported cleanly)
DEFAULT_FACE_PROFILE = os.environ.get(
    "SIGNALWELL_FACE_PROFILE",
    _FACE_CFG.get("default_profile", "v7_crossdomain_finetuned"),
)

FACE_DETECTOR_MODEL = os.environ.get(
    "SIGNALWELL_YOLO_MODEL",
    _FACE_CFG.get("detector_model", "yolov11n-face-320.onnx"),
)

V8_ONNX_NAME = os.environ.get("SIGNALWELL_V8_ONNX", _FACE_MODELS.get("v8_disgust_onnx", "face_model_v8_disgust_recovery.onnx"))
V8_PT_NAME = os.environ.get("SIGNALWELL_V8_PT", _FACE_MODELS.get("v8_disgust_pt", "face_model_v8_disgust_recovery.pt"))
V7_ONNX_NAME = os.environ.get("SIGNALWELL_V7_ONNX", _FACE_MODELS.get("v7_onnx", "face_model_v7_crossdomain_finetuned.onnx"))
V7_PT_NAME = os.environ.get("SIGNALWELL_V7_PT", _FACE_MODELS.get("v7_pt", "face_model_v7_crossdomain_finetuned.pt"))
V6_CALIB_ONNX_NAME = os.environ.get("SIGNALWELL_V6_CALIB_ONNX", _FACE_MODELS.get("v6_calibrated_onnx", "face_model_v6_calibrated.onnx"))
V6_CALIB_PT_NAME = os.environ.get("SIGNALWELL_V6_CALIB_PT", _FACE_MODELS.get("v6_calibrated_pt", "face_model_v6_calibrated.pt"))
V6_BEST_PT_NAME = os.environ.get("SIGNALWELL_V6_BEST_PT", _FACE_MODELS.get("v6_best_pt", "face_model_v6_best.pt"))

FACE_PROFILE_DEFS = {
    "v8_disgust_recovery": {
        "display_label": "SignalWell V8 Candidate – Disgust Recovery (RAF+FERPlus)",
        "short_label": "Candidate V8: Disgust Recovery ONNX",
        "checkpoint": V8_PT_NAME,
        "onnx_model": V8_ONNX_NAME,
        "fallback_checkpoint": V6_BEST_PT_NAME,
        "trim_padded_square": True,
        "trim_w_frac": 0.73,
        "trim_h_frac": 0.73,
        "use_clahe": False,
        "adaptive_gamma": False,
        "adaptive_gamma_value": 1.0,
        "adaptive_gamma_luma_thresh": 0.0,
        "temperature": 1.0,
        "neutral_penalty": 0.0,
        "disgust_boost": 0.0,
        "uncertainty_threshold": 0.38,
        "uncertainty_margin": 0.06,
    },
    "v7_crossdomain_finetuned": {
        "display_label": "SignalWell V7 – RAF-DB + FERPlus Fine-Tuned",
        "short_label": "V7 Candidate: RAF+FERPlus ONNX (T=0.8962)",
        "checkpoint": V7_PT_NAME,
        "onnx_model": V7_ONNX_NAME,
        "fallback_checkpoint": V6_BEST_PT_NAME,
        "trim_padded_square": True,
        "trim_w_frac": 0.73,
        "trim_h_frac": 0.73,
        "use_clahe": False,
        "adaptive_gamma": False,
        "adaptive_gamma_value": 1.0,
        "adaptive_gamma_luma_thresh": 0.0,
        "temperature": 0.8962,
        "neutral_penalty": 0.0,
        "disgust_boost": 0.0,
        "uncertainty_threshold": 0.38,
        "uncertainty_margin": 0.06,
    },
    "improved_v6": {
        "display_label": "SignalWell V6 Calibrated – Production Rollback",
        "short_label": "Rollback V6: Calibrated ONNX (Tight ROI + Fear Debias)",
        "checkpoint": V6_CALIB_PT_NAME,
        "onnx_model": V6_CALIB_ONNX_NAME,
        "fallback_checkpoint": V6_BEST_PT_NAME,
        "trim_padded_square": True,
        "trim_w_frac": 0.73,
        "trim_h_frac": 0.73,
        "use_clahe": False,
        "adaptive_gamma": False,
        "adaptive_gamma_value": 1.35,
        "adaptive_gamma_luma_thresh": 110.0,
        "temperature": 1.0,
        "neutral_penalty": 0.0,
        "disgust_boost": 0.0,
        "uncertainty_threshold": 0.38,
        "uncertainty_margin": 0.06,
    },
    "baseline_v6": {
        "display_label": "SignalWell V6 Legacy Baseline (CLAHE + Pen=1.35)",
        "short_label": "Before: Legacy Baseline (CLAHE + Pen=1.35)",
        "checkpoint": V6_BEST_PT_NAME,
        "onnx_model": None,
        "fallback_checkpoint": V6_BEST_PT_NAME,
        "trim_padded_square": False,
        "trim_w_frac": 1.0,
        "trim_h_frac": 1.0,
        "use_clahe": True,
        "adaptive_gamma": False,
        "adaptive_gamma_value": 1.0,
        "adaptive_gamma_luma_thresh": 0.0,
        "temperature": 0.85,
        "neutral_penalty": 1.35,
        "disgust_boost": 0.20,
        "uncertainty_threshold": 0.38,
        "uncertainty_margin": 0.0,
    },
    "pure_raw_v6": {
        "display_label": "SignalWell V6 Original Untouched (face_model_v6_best.pt)",
        "short_label": "Raw v6 (Untouched v6_best + Full Crop)",
        "checkpoint": V6_BEST_PT_NAME,
        "onnx_model": None,
        "fallback_checkpoint": V6_BEST_PT_NAME,
        "trim_padded_square": False,
        "trim_w_frac": 1.0,
        "trim_h_frac": 1.0,
        "use_clahe": False,
        "adaptive_gamma": False,
        "adaptive_gamma_value": 1.0,
        "adaptive_gamma_luma_thresh": 0.0,
        "temperature": 1.0,
        "neutral_penalty": 0.0,
        "disgust_boost": 0.0,
        "uncertainty_threshold": 0.0,
        "uncertainty_margin": 0.0,
    },
}


def resolve_model_file(filename_or_path):
    """Resolves a model filename inside `models/` (or an explicit path override)."""
    if not filename_or_path:
        return ""
    if os.path.isabs(filename_or_path) or os.path.exists(filename_or_path):
        return os.path.abspath(filename_or_path)
    return os.path.abspath(os.path.join(MODELS_DIR, filename_or_path))


def get_profile_display_label(profile_name):
    cfg = FACE_PROFILE_DEFS.get(profile_name) or FACE_PROFILE_DEFS.get(DEFAULT_FACE_PROFILE)
    return cfg["display_label"]


def _pkg_available(name):
    return importlib.util.find_spec(name) is not None


def get_platform_registry(face_runtime_summary=None):
    """
    Returns live verified model inventory for the SignalWell multi-model dashboard.
    Checks actual files and dependencies on disk instead of hardcoding operational status.
    """
    active_prof_name = (
        face_runtime_summary.get("profile")
        if face_runtime_summary and face_runtime_summary.get("profile") in FACE_PROFILE_DEFS
        else DEFAULT_FACE_PROFILE
    )
    active_cfg = FACE_PROFILE_DEFS[active_prof_name]

    v7_onnx_path = resolve_model_file(V7_ONNX_NAME)
    v7_pt_path = resolve_model_file(V7_PT_NAME)
    v6_onnx_path = resolve_model_file(V6_CALIB_ONNX_NAME)
    v6_pt_path = resolve_model_file(V6_BEST_PT_NAME)
    yolo_path = resolve_model_file(FACE_DETECTOR_MODEL)

    face_ready = os.path.exists(yolo_path) and (os.path.exists(v7_onnx_path) or os.path.exists(v6_pt_path))

    text_engine_path = os.path.abspath(os.path.join(PROJECT_ROOT, _TEXT_CFG.get("engine_script", "text_model/situational_discourse_engine.js")))
    text_cfg_path = os.path.abspath(os.path.join(PROJECT_ROOT, _TEXT_CFG.get("config_path", "text_model/configs/text_config.json")))
    text_custom_dir = os.path.abspath(os.path.join(PROJECT_ROOT, _TEXT_CFG.get("custom_finetuned_dir", "models/text_context_v1")))
    text_roberta_dir = os.path.abspath(os.path.join(PROJECT_ROOT, _TEXT_CFG.get("roberta_onnx_dir", "models/text_roberta_goemotions")))
    custom_onnx_ok = os.path.exists(os.path.join(text_custom_dir, "onnx", "model.onnx")) or os.path.exists(os.path.join(text_custom_dir, "model.onnx"))
    roberta_onnx_ok = os.path.exists(os.path.join(text_roberta_dir, "onnx", "model_quantized.onnx")) or os.path.exists(os.path.join(text_roberta_dir, "onnx", "model.onnx"))
    ort_ready = _pkg_available("onnxruntime")
    transformers_ready = _pkg_available("transformers")
    neural_text_ready = (custom_onnx_ok or roberta_onnx_ok) and ort_ready and transformers_ready
    text_ready = (os.path.exists(text_engine_path) and os.path.exists(text_cfg_path)) or neural_text_ready

    voice_ckpt_path = os.path.abspath(os.path.join(PROJECT_ROOT, _VOICE_CFG.get("checkpoint_path", "voice_model/models/SIGNALWELL_VOICE_BEST.pt")))
    librosa_ready = _pkg_available("librosa")
    voice_ready = os.path.exists(voice_ckpt_path) and librosa_ready

    missing_voice = []
    if not os.path.exists(voice_ckpt_path):
        missing_voice.append("Trained weights (voice_model/models/SIGNALWELL_VOICE_BEST.pt)")
    if not librosa_ready:
        missing_voice.append("Audio DSP dependency (librosa)")

    models = [
        {
            "model_id": "face_emotion",
            "display_name": "Face Emotion Recognition",
            "model_type": "Computer Vision",
            "architecture": "YOLOv11n-face + InceptionResnetV1 (512 -> 7)",
            "active_model_name": active_cfg["display_label"],
            "active_profile": active_prof_name,
            "route": "/models/face-cam",
            "open_in_new_tab": True,
            "status": "Available" if face_ready else "Not Configured",
            "status_key": "available" if face_ready else "not_configured",
            "short_description": "Live webcam 7-class facial expression recognition with 0.73x0.73 tight facial ROI extraction, raw and smoothed probability telemetry, uncertainty tracking, and 1m/2m session evaluation.",
            "capabilities": [
                "Live webcam YOLO + V7 ONNX inference ([1, 3, 160, 160])",
                "Seven Ekman emotions: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise",
                "Raw vs. EMA-smoothed probabilities & Top-2 margin monitor",
                "1m / 2m session evaluation, Controlled Testing, & V6 rollback",
            ],
            "runtime_details": {
                "loaded_in_memory": bool(face_runtime_summary is not None),
                "default_profile": DEFAULT_FACE_PROFILE,
                "active_checkpoint": (
                    face_runtime_summary.get("checkpoint_path")
                    if face_runtime_summary
                    else resolve_model_file(active_cfg.get("onnx_model") or active_cfg.get("checkpoint"))
                ),
                "v7_onnx_present": os.path.exists(v7_onnx_path),
                "v7_pt_present": os.path.exists(v7_pt_path),
                "v6_rollback_present": os.path.exists(v6_onnx_path) and os.path.exists(v6_pt_path),
                "v7_pt_note": (
                    "Available locally"
                    if os.path.exists(v7_pt_path)
                    else "Stored on Google Drive from Colab Experiment D (V7 ONNX deployed locally)"
                ),
            },
        },
        {
            "model_id": "text_emotion",
            "display_name": "Text Emotion Recognition",
            "model_type": "Context-Aware Transformer NLP",
            "architecture": (
                "SignalWell Fine-Tuned RoBERTa + Contextual Attribution"
                if custom_onnx_ok and neural_text_ready
                else (
                    "RoBERTa-GoEmotions ONNX (28 -> 7) + Contextual Attribution"
                    if neural_text_ready
                    else "Contextual Situational Discourse Engine (Fallback)"
                )
            ),
            "active_model_name": (
                "SignalWell Context-Aware RoBERTa v1"
                if custom_onnx_ok and neural_text_ready
                else (
                    "SamLowe/roberta-base-go_emotions (Calibrated ONNX) + Discourse"
                    if neural_text_ready
                    else "SignalWell Discourse Fallback (No ONNX Weights Loaded)"
                )
            ),
            "active_profile": (
                "signalwell_text_context_v1_onnx"
                if custom_onnx_ok and neural_text_ready
                else ("roberta_goemotions_contextual_hybrid" if neural_text_ready else "rule_discourse_engine_fallback")
            ),
            "route": "/models/text-analysis",
            "open_in_new_tab": True,
            "status": "Available" if text_ready else "Not Configured",
            "status_key": "available" if text_ready else "not_configured",
            "short_description": (
                "Context-aware English Transformer + clause attribution engine analyzing negation scope, contrastive pivots, "
                "third-person vs. author perspective, sarcasm incongruity, mixed emotions, and emotional progression."
            ),
            "capabilities": [
                "28-class RoBERTa multi-label inference -> Ekman-7 + secondary states",
                "Author vs. third-party/quoted attribution & temporal progression",
                "Calibrated independent probabilities & explicit uncertainty flags",
                "Non-clinical crisis safety alert & per-session analysis history",
            ],
            "runtime_details": {
                "engine_script": "SignalWell/text_analyzer.py",
                "config_file": "text_model/configs/text_config.json",
                "transformer_weights_local": neural_text_ready,
                "custom_signalwell_finetuned": custom_onnx_ok and neural_text_ready,
                "roberta_onnx_present": roberta_onnx_ok,
                "onnxruntime_installed": ort_ready,
                "transformers_pkg_installed": transformers_ready,
                "engine_note": (
                    "Running custom fine-tuned SignalWell Context-Aware ONNX model."
                    if custom_onnx_ok and neural_text_ready
                    else (
                        "Running calibrated SamLowe/roberta-base-go_emotions ONNX + Contextual Attribution Layer (Colab custom fine-tuning optional via notebook)."
                        if neural_text_ready
                        else "Neural ONNX checkpoint or runtime missing; running rule-based fallback."
                    )
                ),
            },
        },
        {
            "model_id": "voice_emotion",
            "display_name": "Voice Emotion Recognition",
            "model_type": "Speech & Acoustic AI",
            "architecture": "ECAN-SER (WavLM + Multi-Scale Conformer + Dirichlet Evidential)",
            "active_model_name": "ECAN-SER Acoustic Model (Weights Missing)",
            "active_profile": "unconfigured",
            "route": "/models/voice-analysis",
            "open_in_new_tab": True,
            "status": "Available" if voice_ready else "Not Configured",
            "status_key": "available" if voice_ready else "not_configured",
            "short_description": "6-second Speech Emotion Recognition pipeline from voice_model/. Requires trained PyTorch weights and librosa to run neural evidential inference.",
            "capabilities": [
                "Planned: 6s WAV acoustic + WavLM embedding fusion",
                "Planned: Dirichlet epistemic uncertainty triage",
                "Fallback acoustic heuristics disabled to prevent fabricated confidence",
            ],
            "runtime_details": {
                "checkpoint_present": os.path.exists(voice_ckpt_path),
                "librosa_installed": librosa_ready,
                "missing_requirements": missing_voice,
            },
        },
    ]

    return {
        "platform": _RAW_CONFIG.get("platform", "SignalWell Multimodal AI Platform"),
        "registry_version": _RAW_CONFIG.get("version", "2.0.0"),
        "config_path": CONFIG_JSON_PATH,
        "models": models,
        "summary": {
            "total": len(models),
            "available": sum(1 for m in models if m["status"] == "Available"),
            "not_configured": sum(1 for m in models if m["status"] == "Not Configured"),
        },
    }
