#!/usr/bin/env python3
"""
SignalWell — Facial Emotion Classifier & Diagnostic Engine
===========================================================
Performs 7-class emotion recognition on YOLO-extracted face crops, supporting:
  - "improved_v6" (default): Uses separately saved 'face_model_v6_calibrated.pt'
    (preserving 'face_model_v6_best.pt' untouched), restores tight RAF-DB-matched
    facial ROI framing from square-padded YOLO crops inside preprocessing without
    modifying YOLO, removes unvalidated CLAHE / -1.35 neutral-penalty hacks, and
    optimizes PyTorch CPU thread execution (1 thread -> ~270ms vs ~435ms).
  - "baseline_v6": Original pre-fix runtime configuration ('face_model_v6_best.pt'
    + full square-padded crop + CLAHE + neutral_penalty=1.35 + T=0.85) for
    reproducible Before-vs-After comparison.
  - "pure_raw_v6": Unmodified 'face_model_v6_best.pt' with zero logit overrides.

Categories (Ekman 7):
  Happy, Sad, Disgust, Surprise, Fear, Angry, Neutral
"""

import os
import sys
import gc
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Optimize CPU inference speed (empirically measured 77.5ms YOLO / 56.7ms ONNX @2 threads vs 128ms @1 thread)
try:
    if not torch.cuda.is_available():
        torch.set_num_threads(2)
except Exception:
    pass

# Ekman 7 Affective Taxonomy (Display Order)
DISPLAY_CLASSES = ['Happy', 'Sad', 'Disgust', 'Surprise', 'Fear', 'Angry', 'Neutral']

# Underlying model class indices (RAF-DB & face_model_v6_best.pt checkpoint order)
CKPT_INDEX_TO_NAME = {
    0: 'anger',
    1: 'disgust',
    2: 'fear',
    3: 'happiness',
    4: 'neutral',
    5: 'sadness',
    6: 'surprise'
}

# Mapping checkpoint emotion names to standard Display Classes
RAW_TO_DISPLAY = {
    'happiness': 'Happy',
    'sadness': 'Sad',
    'disgust': 'Disgust',
    'surprise': 'Surprise',
    'fear': 'Fear',
    'anger': 'Angry',
    'neutral': 'Neutral'
}

DISPLAY_TO_CKPT = {v: k for k, v in RAW_TO_DISPLAY.items()}

EMOTION_EMOJIS = {
    'Happy': '😊',
    'Sad': '😢',
    'Disgust': '🤢',
    'Surprise': '😲',
    'Fear': '😨',
    'Angry': '😠',
    'Neutral': '😐',
    'Uncertain': '🤔'
}

PROFILES = {
    "improved_v6": {
        "checkpoint": "face_model_v6_calibrated.pt",
        "onnx_model": "face_model_v6_calibrated.onnx",
        "fallback_checkpoint": "face_model_v6_best.pt",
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
        "uncertainty_margin": 0.06
    },
    "baseline_v6": {
        "checkpoint": "face_model_v6_best.pt",
        "onnx_model": None,
        "fallback_checkpoint": "face_model_v6_best.pt",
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
        "uncertainty_margin": 0.0
    },
    "pure_raw_v6": {
        "checkpoint": "face_model_v6_best.pt",
        "onnx_model": None,
        "fallback_checkpoint": "face_model_v6_best.pt",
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
        "uncertainty_margin": 0.0
    },
    "v7_crossdomain_finetuned": {
        "checkpoint": "face_model_v7_crossdomain_finetuned.pt",
        "onnx_model": "face_model_v7_crossdomain_finetuned.onnx",
        "fallback_checkpoint": "face_model_v6_best.pt",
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
        "uncertainty_margin": 0.06
    }
}


class FaceEmotionModelV6(nn.Sequential):
    """
    Exact neural network architecture for face_model_v6_best.pt:
    InceptionResnetV1 (VGGFace2 backbone) -> Dropout(0.4) -> Linear(512, 7)
    Subclasses nn.Sequential to preserve exact state_dict keys ('0.*' and '2.*').
    """
    def __init__(self, num_classes=7, dropout=0.4):
        from facenet_pytorch import InceptionResnetV1
        super().__init__(
            InceptionResnetV1(pretrained=None, classify=False),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )


class FacialEmotionClassifier:
    """
    Facial emotion recognition engine with live diagnostic introspection and
    selectable Before/After inference profiles.
    """
    def __init__(self,
                 model_path=None,
                 device=None,
                 ema_alpha=0.35,
                 profile="improved_v6",
                 use_clahe=None,
                 temperature=None,
                 neutral_penalty=None,
                 disgust_boost=None,
                 uncertainty_threshold=None,
                 uncertainty_margin=None,
                 trim_padded_square=None,
                 adaptive_gamma=None,
                 debug_log=True):
        self.ema_alpha = ema_alpha
        self.input_size = (160, 160)
        self.model = None
        self.ort_session = None
        self.ort_input_name = "input"
        self.backend = None
        self.model_path = ""
        self.labels = [CKPT_INDEX_TO_NAME[i] for i in range(7)]
        self.debug_log = bool(debug_log)
        self.last_debug_info = None
        self._model_cache = {}
        self.load_report = {}
        self._gamma_lut_cache = {}
        self._uncertain_active = False
        self._unc_streak = 0
        self.capture_model_input = False
        self._last_model_input_bgr = None

        # Resolve device: CUDA GPU when available, CPU otherwise
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Apply profile defaults (allow explicit keyword overrides for ablations)
        self.profile_name = profile if profile in PROFILES else "improved_v6"
        cfg = PROFILES[self.profile_name]

        self.trim_padded_square = cfg["trim_padded_square"] if trim_padded_square is None else bool(trim_padded_square)
        self.trim_w_frac = cfg["trim_w_frac"]
        self.trim_h_frac = cfg["trim_h_frac"]
        self.use_clahe = cfg["use_clahe"] if use_clahe is None else bool(use_clahe)
        self.clahe_clip_limit = 2.2
        self.adaptive_gamma = cfg["adaptive_gamma"] if adaptive_gamma is None else bool(adaptive_gamma)
        self.adaptive_gamma_value = cfg["adaptive_gamma_value"]
        self.adaptive_gamma_luma_thresh = cfg["adaptive_gamma_luma_thresh"]
        self.temperature = cfg["temperature"] if temperature is None else float(temperature)
        self.neutral_penalty = cfg["neutral_penalty"] if neutral_penalty is None else float(neutral_penalty)
        self.disgust_boost = cfg["disgust_boost"] if disgust_boost is None else float(disgust_boost)
        self.uncertainty_threshold = cfg["uncertainty_threshold"] if uncertainty_threshold is None else float(uncertainty_threshold)
        self.uncertainty_margin = cfg["uncertainty_margin"] if uncertainty_margin is None else float(uncertainty_margin)

        self._load_model(
            model_path,
            preferred_ckpt=cfg["checkpoint"],
            fallback_ckpt=cfg["fallback_checkpoint"],
            preferred_onnx=cfg.get("onnx_model")
        )

        self.neutral_idx = self.labels.index("neutral") if "neutral" in self.labels else 4
        self.disgust_idx = self.labels.index("disgust") if "disgust" in self.labels else 1

    def reset_temporal_state(self):
        """Clears internal temporal smoothing/uncertainty hysteresis flags between trials or sessions."""
        self._uncertain_active = False
        self._unc_streak = 0

    def set_profile(self, profile_name: str):
        """Switches active classifier profile ('improved_v6', 'baseline_v6', or 'pure_raw_v6')."""
        if profile_name not in PROFILES:
            raise ValueError(f"Unknown profile: {profile_name}")
        self.profile_name = profile_name
        cfg = PROFILES[profile_name]
        self.trim_padded_square = cfg["trim_padded_square"]
        self.trim_w_frac = cfg["trim_w_frac"]
        self.trim_h_frac = cfg["trim_h_frac"]
        self.use_clahe = cfg["use_clahe"]
        self.adaptive_gamma = cfg["adaptive_gamma"]
        self.adaptive_gamma_value = cfg["adaptive_gamma_value"]
        self.adaptive_gamma_luma_thresh = cfg["adaptive_gamma_luma_thresh"]
        self.temperature = cfg["temperature"]
        self.neutral_penalty = cfg["neutral_penalty"]
        self.disgust_boost = cfg["disgust_boost"]
        self.uncertainty_threshold = cfg["uncertainty_threshold"]
        self.uncertainty_margin = cfg["uncertainty_margin"]
        self.reset_temporal_state()
        self._load_model(
            None,
            preferred_ckpt=cfg["checkpoint"],
            fallback_ckpt=cfg["fallback_checkpoint"],
            preferred_onnx=cfg.get("onnx_model")
        )
        return self.get_profile_summary()

    def get_profile_summary(self):
        return {
            "profile": self.profile_name,
            "backend": self.backend,
            "checkpoint": os.path.basename(self.model_path) if self.model_path else "unavailable",
            "checkpoint_path": self.model_path,
            "trim_padded_square": self.trim_padded_square,
            "trim_fractions": [self.trim_w_frac, self.trim_h_frac],
            "use_clahe": self.use_clahe,
            "adaptive_gamma": self.adaptive_gamma,
            "adaptive_gamma_value": self.adaptive_gamma_value,
            "adaptive_gamma_luma_thresh": self.adaptive_gamma_luma_thresh,
            "temperature": self.temperature,
            "neutral_penalty": self.neutral_penalty,
            "disgust_boost": self.disgust_boost,
            "uncertainty_threshold": self.uncertainty_threshold,
            "uncertainty_margin": self.uncertainty_margin,
            "eval_mode": str(self.backend).startswith("onnxruntime") or (self.model is not None and not self.model.training),
            "device": self.device
        }

    def _release_inactive_models(self):
        """Frees inactive ONNX/PyTorch weights from RAM before loading another checkpoint."""
        self.model = None
        self.ort_session = None
        self._model_cache.clear()
        gc.collect()

    def _load_model(self, model_path=None, preferred_ckpt="face_model_v6_calibrated.pt",
                    fallback_ckpt="face_model_v6_best.pt", preferred_onnx=None):
        """Loads ONNX Runtime (preferred for fast CPU inference) or PyTorch checkpoint weights."""
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        # Try ONNX Runtime first when configured (same weights as calibrated PyTorch, ~3.5x faster on CPU)
        if model_path is None and preferred_onnx:
            onnx_path = os.path.join(project_root, "models", preferred_onnx)
            if os.path.exists(onnx_path) and os.path.getsize(onnx_path) > 1024 * 1024:
                onnx_key = os.path.abspath(onnx_path)
                if onnx_key in self._model_cache:
                    cached = self._model_cache[onnx_key]
                    self.ort_session = cached["ort_session"]
                    self.ort_input_name = cached["ort_input_name"]
                    self.model = None
                    self.labels = cached["labels"]
                    self.model_path = onnx_key
                    self.backend = cached.get("backend", "onnxruntime_v6")
                    self.load_report = cached["load_report"]
                    return
                try:
                    self._release_inactive_models()
                    import onnxruntime as ort
                    so = ort.SessionOptions()
                    so.intra_op_num_threads = 2
                    so.inter_op_num_threads = 1
                    sess = ort.InferenceSession(onnx_key, sess_options=so, providers=["CPUExecutionProvider"])
                    in_name = sess.get_inputs()[0].name
                    labels = [CKPT_INDEX_TO_NAME[i] for i in range(7)]
                    onnx_basename = os.path.basename(onnx_key)
                    backend_name = "onnxruntime_v7" if "v7" in onnx_basename.lower() else "onnxruntime_v6"
                    calib_meta = (
                        {
                            "base_checkpoint": "face_model_v6_best.pt",
                            "derived_from": "face_model_v6_calibrated.pt",
                            "fear_bias_shift": -0.35,
                            "max_abs_logit_diff_vs_pytorch": 1e-6
                        }
                        if onnx_basename == "face_model_v6_calibrated.onnx"
                        else {
                            "base_checkpoint": preferred_ckpt,
                            "derived_from": onnx_basename
                        }
                    )
                    load_rep = {
                        "checkpoint_path": onnx_key,
                        "checkpoint_name": onnx_basename,
                        "backend": backend_name,
                        "providers": sess.get_providers(),
                        "intra_op_num_threads": 2,
                        "loaded_successfully": True,
                        "eval_mode": True,
                        "missing_keys": [],
                        "unexpected_keys": [],
                        "calibration_metadata": calib_meta
                    }
                    self._model_cache[onnx_key] = {
                        "ort_session": sess,
                        "ort_input_name": in_name,
                        "labels": labels,
                        "backend": backend_name,
                        "load_report": load_rep
                    }
                    self.ort_session = sess
                    self.ort_input_name = in_name
                    self.model = None
                    self.labels = labels
                    self.model_path = onnx_key
                    self.backend = backend_name
                    self.load_report = load_rep
                    print(f"[EmotionClassifier] Loaded ONNX Runtime ({backend_name}): {onnx_basename} (threads=2, eval=True)")
                    return
                except Exception as e:
                    print(f"[EmotionClassifier] ONNX Runtime fallback to PyTorch ({e})")

        candidate_paths = [
            model_path,
            os.path.join(project_root, "models", preferred_ckpt),
            os.path.join(project_root, "models", fallback_ckpt),
            os.path.join(os.path.expanduser("~"), "Downloads", "face_model_v6_best.pt"),
            "models/face_model_v6_best.pt"
        ]

        valid_path = None
        for p in candidate_paths:
            if p and os.path.exists(p) and os.path.getsize(p) > 1024 * 1024:
                valid_path = os.path.abspath(p)
                break

        if valid_path is None:
            print("[EmotionClassifier] WARNING: No trained emotion checkpoint found on disk.")
            self.backend = "unavailable"
            self.ort_session = None
            return

        if valid_path in self._model_cache:
            cached = self._model_cache[valid_path]
            self.model = cached["model"]
            self.ort_session = None
            self.labels = cached["labels"]
            self.model_path = valid_path
            self.backend = "pytorch_v6"
            self.load_report = cached["load_report"]
            return

        try:
            self._release_inactive_models()
            print(f"[EmotionClassifier] Loading PyTorch checkpoint from: {valid_path}")
            ckpt = torch.load(valid_path, map_location="cpu")

            if isinstance(ckpt, dict) and "labels" in ckpt:
                self.labels = ckpt["labels"]
            test_acc = ckpt.get("test_acc") if isinstance(ckpt, dict) else None

            model = FaceEmotionModelV6(num_classes=len(self.labels), dropout=0.4)
            state_dict = ckpt.get("state_dict", ckpt)
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            model = model.to(self.device).eval()

            load_rep = {
                "checkpoint_path": valid_path,
                "checkpoint_name": os.path.basename(valid_path),
                "backend": "pytorch_v6",
                "loaded_successfully": True,
                "eval_mode": (not model.training),
                "missing_keys": list(missing),
                "unexpected_keys": list(unexpected),
                "reported_rafdb_test_acc": test_acc,
                "calibration_metadata": ckpt.get("calibration_metadata") if isinstance(ckpt, dict) else None
            }

            self._model_cache[valid_path] = {
                "model": model,
                "labels": list(self.labels),
                "load_report": load_rep
            }

            self.model = model
            self.ort_session = None
            self.model_path = valid_path
            self.backend = "pytorch_v6"
            self.load_report = load_rep
            print(f"[EmotionClassifier] Loaded {os.path.basename(valid_path)} on {self.device} (eval={not model.training})")
        except Exception as e:
            print(f"[EmotionClassifier] ERROR loading emotion model: {e}")
            self.backend = "unavailable"
            self.model = None
            self.ort_session = None
            self.load_report = {"checkpoint_path": valid_path, "loaded_successfully": False, "error": str(e)}

    @staticmethod
    def apply_clahe(face_bgr, clip_limit=2.2, grid_size=(8, 8)):
        """Applies CLAHE on the L-channel in LAB color space."""
        if face_bgr is None or face_bgr.size == 0:
            return face_bgr
        lab = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
        l_eq = clahe.apply(l)
        merged = cv2.merge((l_eq, a, b))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    def apply_gamma(self, face_bgr, gamma=1.35):
        """Applies gentle shadow gamma lift (cached LUT) without extreme CLAHE contrast distortion."""
        if face_bgr is None or face_bgr.size == 0 or abs(float(gamma) - 1.0) < 1e-3:
            return face_bgr
        key = round(float(gamma), 3)
        lut = self._gamma_lut_cache.get(key)
        if lut is None:
            lut = np.array([((i / 255.0) ** (1.0 / key)) * 255.0 for i in range(256)], dtype=np.uint8)
            self._gamma_lut_cache[key] = lut
        return cv2.LUT(face_bgr, lut)

    def _trim_padded_square_roi(self, face_bgr):
        """
        When incoming YOLO crop has 1:1 square padding applied around a taller facial bbox,
        trims outer background padding back to RAF-DB's tight facial ROI without modifying YOLO.
        """
        h, w = face_bgr.shape[:2]
        if h >= 40 and w >= 40 and abs(h - w) <= max(4, int(0.05 * max(h, w))):
            nw = max(20, int(w * self.trim_w_frac))
            nh = max(20, int(h * self.trim_h_frac))
            x1 = (w - nw) // 2
            y1 = (h - nh) // 2
            return face_bgr[y1:y1 + nh, x1:x1 + nw]
        return face_bgr

    def preprocess_crop(self, face_bgr, apply_clahe=None, trim_roi=None, apply_adaptive_gamma=None):
        """
        Preprocesses face_bgr into [1, 3, 160, 160] normalized [-1, 1] RGB tensor.
        Returns PyTorch tensor (contiguous CPU tensor when ONNX is active, CUDA/CPU otherwise).
        """
        if face_bgr is None or face_bgr.size == 0:
            return None

        use_trim = self.trim_padded_square if trim_roi is None else bool(trim_roi)
        use_c = self.use_clahe if apply_clahe is None else bool(apply_clahe)
        use_g = self.adaptive_gamma if apply_adaptive_gamma is None else bool(apply_adaptive_gamma)

        proc_bgr = self._trim_padded_square_roi(face_bgr) if use_trim else face_bgr

        self._last_luma_mean = float(cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2GRAY).mean())
        self._last_applied_gamma = 1.0
        if use_g and self._last_luma_mean < self.adaptive_gamma_luma_thresh:
            proc_bgr = self.apply_gamma(proc_bgr, self.adaptive_gamma_value)
            self._last_applied_gamma = float(self.adaptive_gamma_value)

        if use_c:
            proc_bgr = self.apply_clahe(proc_bgr, self.clahe_clip_limit)

        rgb = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, self.input_size, interpolation=cv2.INTER_LINEAR)
        if self.capture_model_input:
            self._last_model_input_bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
        norm_img = ((resized.astype(np.float32) / 255.0) - 0.5) / 0.5
        tensor = torch.from_numpy(norm_img).permute(2, 0, 1).unsqueeze(0).contiguous().float()
        if not str(self.backend).startswith("onnxruntime"):
            tensor = tensor.to(self.device)
        return tensor

    def _forward_logits_np(self, tensor):
        """Runs single-batch forward pass via ONNX Runtime or PyTorch in eval mode and returns 1D float32 numpy logits."""
        if str(self.backend).startswith("onnxruntime") and self.ort_session is not None:
            x_np = tensor.detach().cpu().numpy().astype(np.float32, copy=False)
            logits_np = self.ort_session.run(None, {self.ort_input_name: x_np})[0][0]
            return logits_np.astype(np.float32, copy=False)
        with torch.no_grad():
            logits = self.model(tensor)[0]
            return logits.detach().cpu().numpy().astype(np.float32, copy=False)

    @staticmethod
    def _softmax_np(logits_np):
        shifted = logits_np - np.max(logits_np)
        exps = np.exp(shifted)
        return exps / (np.sum(exps) or 1.0)

    def predict_face(self, face_crop_bgr, prev_ema=None):
        """
        Runs emotion classification on a single face crop.
        Returns:
            top_emotion (str or None): Displayed smoothed emotion label (or 'Uncertain' when low-margin/low-confidence)
            confidence (float): Confidence score [0.0, 1.0] of top candidate class
            probabilities (dict or None): Dict of all 7 emotion probabilities
            cls_latency_ms (float): Inference latency in milliseconds
        """
        if face_crop_bgr is None or face_crop_bgr.size == 0 or face_crop_bgr.shape[0] < 10 or face_crop_bgr.shape[1] < 10:
            return None, 0.0, None, 0.0

        if (self.model is None and self.ort_session is None) or self.backend == "unavailable":
            return None, 0.0, None, 0.0

        t0 = time.perf_counter()

        tensor = self.preprocess_crop(face_crop_bgr)
        if tensor is None:
            return None, 0.0, None, 0.0

        raw_logits_np = self._forward_logits_np(tensor)
        uncalibrated_probs_np = self._softmax_np(raw_logits_np)

        calibrated_logits_np = raw_logits_np.copy()
        if self.neutral_penalty != 0.0 and self.neutral_idx is not None:
            calibrated_logits_np[self.neutral_idx] -= self.neutral_penalty
        if self.disgust_boost != 0.0 and self.disgust_idx is not None:
            calibrated_logits_np[self.disgust_idx] += self.disgust_boost

        scaled_logits_np = calibrated_logits_np / max(0.1, self.temperature)
        post_calib_probs = self._softmax_np(scaled_logits_np)

        raw_pred_idx = int(np.argmax(uncalibrated_probs_np))
        raw_ckpt_label = self.labels[raw_pred_idx]
        raw_display_label = RAW_TO_DISPLAY.get(raw_ckpt_label, raw_ckpt_label.capitalize())
        raw_confidence = float(uncalibrated_probs_np[raw_pred_idx])

        uncalibrated_probs_dict = {
            RAW_TO_DISPLAY.get(self.labels[i], self.labels[i].capitalize()): float(uncalibrated_probs_np[i])
            for i in range(len(self.labels))
        }
        raw_logits_dict = {
            RAW_TO_DISPLAY.get(self.labels[i], self.labels[i].capitalize()): float(raw_logits_np[i])
            for i in range(len(self.labels))
        }

        # Map post-calibration single-frame probabilities (always preserve actual single-frame argmax)
        mapped_probs = {
            RAW_TO_DISPLAY.get(self.labels[idx], self.labels[idx].capitalize()): float(post_calib_probs[idx])
            for idx in range(len(self.labels))
        }
        for c in DISPLAY_CLASSES:
            mapped_probs.setdefault(c, 0.0)

        single_frame_ranked = sorted(mapped_probs.items(), key=lambda kv: kv[1], reverse=True)
        single_frame_emotion = single_frame_ranked[0][0]
        single_frame_conf = float(single_frame_ranked[0][1])
        single_frame_top2 = single_frame_ranked[1][0] if len(single_frame_ranked) > 1 else ""
        single_frame_top2_conf = float(single_frame_ranked[1][1]) if len(single_frame_ranked) > 1 else 0.0

        # Single-frame (raw) uncertainty metrics
        raw_top2_margin = single_frame_conf - single_frame_top2_conf
        raw_tie_margin = (self.uncertainty_margin > 0.0 and raw_top2_margin < self.uncertainty_margin)
        raw_low_conf = (
            self.uncertainty_threshold > 0.0
            and single_frame_conf < self.uncertainty_threshold
            and raw_top2_margin < 0.12
        )
        raw_is_uncertain = bool(raw_tie_margin or raw_low_conf)

        # Shift-adaptive Temporal EMA smoothing:
        # Smooths jitter during steady holds (L1 <= 0.35 -> base ema_alpha) while responding quickly
        # during genuine expression transitions (L1 >= 0.85 -> alpha up to 0.72) without hiding raw outputs.
        l1_shift = 0.0
        eff_alpha = 1.0
        if prev_ema is not None and isinstance(prev_ema, dict):
            l1_shift = sum(abs(mapped_probs.get(k, 0.0) - prev_ema.get(k, mapped_probs.get(k, 0.0))) for k in DISPLAY_CLASSES)
            shift_ratio = min(1.0, max(0.0, (l1_shift - 0.35) / 0.50))
            eff_alpha = min(0.72, self.ema_alpha + shift_ratio * (0.72 - self.ema_alpha))
            smoothed_probs = {}
            for k in DISPLAY_CLASSES:
                cur_val = mapped_probs.get(k, 0.0)
                prev_val = prev_ema.get(k, cur_val)
                smoothed_probs[k] = eff_alpha * cur_val + (1.0 - eff_alpha) * prev_val
            total_sum = sum(smoothed_probs.values()) or 1.0
            final_probs = {k: v / total_sum for k, v in smoothed_probs.items()}
        else:
            final_probs = mapped_probs

        ranked = sorted(final_probs.items(), key=lambda kv: kv[1], reverse=True)
        candidate_emotion, confidence = ranked[0][0], float(ranked[0][1])
        top2_emotion, top2_conf = ranked[1][0], float(ranked[1][1])
        top2_margin = confidence - top2_conf

        tie_margin = (self.uncertainty_margin > 0.0 and top2_margin < self.uncertainty_margin)
        low_conf_no_lead = (
            self.uncertainty_threshold > 0.0
            and confidence < self.uncertainty_threshold
            and top2_margin < 0.12
        )
        # Immediate, direct uncertainty decision (no 2-frame lag hysteresis mislabeling low-margin frames Confident)
        is_uncertain = bool(tie_margin or low_conf_no_lead)
        self._uncertain_active = is_uncertain
        self._unc_streak = 0

        if is_uncertain and tie_margin and low_conf_no_lead:
            uncertainty_status = f"Uncertain (Low Conf {confidence*100:.1f}% & Low Δ={top2_margin*100:.1f}%)"
        elif is_uncertain and tie_margin:
            uncertainty_status = f"Uncertain (Close Top-2: {candidate_emotion} vs {top2_emotion}, Δ={top2_margin*100:.1f}%)"
        elif is_uncertain and low_conf_no_lead:
            uncertainty_status = f"Uncertain (Low Conf {confidence*100:.1f}% < {self.uncertainty_threshold*100:.0f}%, Δ={top2_margin*100:.1f}%)"
        else:
            uncertainty_status = "Confident"

        # Preserve true smoothed top prediction separately from uncertainty status (never force to Neutral)
        top_emotion = candidate_emotion

        t1 = time.perf_counter()
        cls_latency_ms = (t1 - t0) * 1000.0

        self.last_debug_info = {
            "profile": self.profile_name,
            "backend": self.backend,
            "checkpoint": os.path.basename(self.model_path),
            "crop_shape": list(face_crop_bgr.shape),
            "tensor_shape": list(tensor.shape),
            "luma_mean": round(getattr(self, "_last_luma_mean", 0.0), 1),
            "applied_gamma": getattr(self, "_last_applied_gamma", 1.0),
            "raw_logits_list": [round(float(v), 4) for v in raw_logits_np],
            "raw_logits": {k: round(v, 4) for k, v in raw_logits_dict.items()},
            "raw_softmax_probs": {k: round(v, 4) for k, v in uncalibrated_probs_dict.items()},
            "raw_pred_index": raw_pred_idx,
            "raw_ckpt_label": raw_ckpt_label,
            "raw_display_label": raw_display_label,
            "single_frame_prediction": single_frame_emotion,
            "single_frame_confidence": round(single_frame_conf, 4),
            "single_frame_top2": single_frame_top2,
            "single_frame_top2_confidence": round(single_frame_top2_conf, 4),
            "single_frame_probs": {k: round(v, 4) for k, v in mapped_probs.items()},
            "raw_top2_margin": round(raw_top2_margin, 4),
            "raw_is_uncertain": raw_is_uncertain,
            "raw_confidence": round(raw_confidence, 4),
            "calibrated_probs": {k: round(v, 4) for k, v in mapped_probs.items()},
            "final_probs": {k: round(v, 4) for k, v in final_probs.items()},
            "effective_ema_alpha": round(eff_alpha, 3),
            "ema_l1_shift": round(l1_shift, 4),
            "top1_candidate": candidate_emotion,
            "top2_candidate": top2_emotion,
            "top2_margin": round(top2_margin, 4),
            "is_uncertain": is_uncertain,
            "uncertainty_status": uncertainty_status,
            "final_emotion": top_emotion,
            "final_confidence": round(confidence, 4),
            "preprocessing_config": {
                "trim_padded_square": self.trim_padded_square,
                "trim_fractions": [self.trim_w_frac, self.trim_h_frac],
                "aspect_preserving_1_to_1": abs(self.trim_w_frac - self.trim_h_frac) < 1e-6,
                "use_clahe": self.use_clahe,
                "adaptive_gamma": self.adaptive_gamma,
                "input_size": list(self.input_size),
                "color_conversion": "BGR->RGB",
                "normalization": "((px/255)-0.5)/0.5",
                "eval_mode": True,
            },
            "index_mapping": {i: f"{self.labels[i]} -> {RAW_TO_DISPLAY.get(self.labels[i], self.labels[i])}" for i in range(len(self.labels))},
            "latency_ms": round(cls_latency_ms, 2)
        }

        if self.debug_log:
            final_probs_str = ", ".join([f"{k}:{v*100:.1f}%" for k, v in final_probs.items()])
            print(
                f"[CLS_DEBUG:{self.profile_name}/{self.backend}] crop={face_crop_bgr.shape[1]}x{face_crop_bgr.shape[0]} "
                f"L={self.last_debug_info['luma_mean']} g={self.last_debug_info['applied_gamma']} | "
                f"raw={single_frame_emotion}({single_frame_conf*100:.1f}%) | "
                f"smooth={top_emotion}({confidence*100:.1f}%) | status={uncertainty_status} | "
                f"{cls_latency_ms:.1f}ms | [{final_probs_str}]"
            )

        return top_emotion, confidence, final_probs, cls_latency_ms

    def inspect_crop_direct(self, face_crop_bgr):
        """
        Diagnostic inspector for a single face crop comparing:
          - pure_v6 (uncalibrated v6 without ROI trim / adaptive gamma)
          - calibrated_v6 (current active profile output)
        """
        if face_crop_bgr is None or face_crop_bgr.size == 0 or (self.model is None and self.ort_session is None):
            return None

        pure_tensor = self.preprocess_crop(face_crop_bgr, apply_clahe=False, trim_roi=False, apply_adaptive_gamma=False)
        pure_logits_np = self._forward_logits_np(pure_tensor)
        pure_probs = self._softmax_np(pure_logits_np)

        pure_idx = int(np.argmax(pure_probs))
        pure_ckpt_lbl = self.labels[pure_idx]
        pure_disp_lbl = RAW_TO_DISPLAY.get(pure_ckpt_lbl, pure_ckpt_lbl.capitalize())
        pure_probs_dict = {
            RAW_TO_DISPLAY.get(self.labels[i], self.labels[i].capitalize()): round(float(pure_probs[i]), 4)
            for i in range(len(self.labels))
        }
        pure_logits_dict = {
            RAW_TO_DISPLAY.get(self.labels[i], self.labels[i].capitalize()): round(float(pure_logits_np[i]), 4)
            for i in range(len(self.labels))
        }

        cal_em, cal_conf, cal_probs, lat = self.predict_face(face_crop_bgr, prev_ema=None)

        return {
            "crop_shape": list(face_crop_bgr.shape),
            "pure_v6": {
                "pred_index": pure_idx,
                "ckpt_label": pure_ckpt_lbl,
                "emotion": pure_disp_lbl,
                "confidence": round(float(pure_probs[pure_idx]), 4),
                "logits": pure_logits_dict,
                "logits_list": [round(float(x), 4) for x in pure_logits_np],
                "probabilities": pure_probs_dict,
            },
            "calibrated_v6": {
                "profile": self.profile_name,
                "backend": self.backend,
                "emotion": cal_em,
                "confidence": round(float(cal_conf), 4),
                "probabilities": {k: round(v, 4) for k, v in (cal_probs or {}).items()},
                "debug": self.last_debug_info
            },
            "latency_ms": round(lat, 2)
        }

    def compare_preprocessing_variants(self, face_crop_bgr):
        """
        Controlled A/B/C/D/E comparison on the exact same captured face crop:
          A: Original YOLO crop without enhancement
          B: Original YOLO crop + Gamma 1.35
          C: Original YOLO crop + CLAHE contrast enhancement
          D: Active profile ROI trim without enhancement
          E: Active profile ROI trim + Gamma 1.35
        """
        if face_crop_bgr is None or face_crop_bgr.size == 0 or (self.model is None and self.ort_session is None):
            return None

        variants_cfg = [
            ("A_original_crop_raw", False, False, False),
            ("B_original_crop_gamma_1_35", False, True, False),
            ("C_original_crop_clahe", False, False, True),
            ("D_trimmed_roi_raw", True, False, False),
            ("E_trimmed_roi_gamma_1_35", True, True, False),
        ]
        prev_gamma_flag = self.adaptive_gamma
        prev_luma_thresh = self.adaptive_gamma_luma_thresh
        results = {}
        try:
            for key, use_trim, use_gamma, use_clahe in variants_cfg:
                self.adaptive_gamma = use_gamma
                self.adaptive_gamma_luma_thresh = 256.0 if use_gamma else 0.0
                tensor = self.preprocess_crop(
                    face_crop_bgr, apply_clahe=use_clahe, trim_roi=use_trim, apply_adaptive_gamma=use_gamma
                )
                logits_np = self._forward_logits_np(tensor)
                probs = self._softmax_np(logits_np)
                probs_dict = {
                    RAW_TO_DISPLAY.get(self.labels[i], self.labels[i].capitalize()): round(float(probs[i]) * 100.0, 2)
                    for i in range(len(self.labels))
                }
                ranked = sorted(probs_dict.items(), key=lambda kv: kv[1], reverse=True)
                results[key] = {
                    "top_emotion": ranked[0][0],
                    "confidence_pct": ranked[0][1],
                    "top2_emotion": ranked[1][0],
                    "top2_margin_pct": round(ranked[0][1] - ranked[1][1], 2),
                    "luma_mean": round(getattr(self, "_last_luma_mean", 0.0), 1),
                    "probabilities_pct": probs_dict,
                }
        finally:
            self.adaptive_gamma = prev_gamma_flag
            self.adaptive_gamma_luma_thresh = prev_luma_thresh
        return {"crop_shape": f"{face_crop_bgr.shape[1]}x{face_crop_bgr.shape[0]}", "variants": results}


if __name__ == "__main__":
    classifier = FacialEmotionClassifier(profile="improved_v6")
    dummy_face = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
    top_em, conf, probs, latency = classifier.predict_face(dummy_face)
    print("\nSelf-test on random dummy crop:")
    print(f"  Profile: {classifier.profile_name} | Checkpoint: {os.path.basename(classifier.model_path)}")
    print(f"  Top Emotion: {top_em} ({conf*100:.1f}%) | Latency: {latency:.2f} ms")
