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
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Optimize CPU inference speed (empirically measured 270.7ms @1 thread vs 434.9ms @4 threads)
try:
    if not torch.cuda.is_available():
        torch.set_num_threads(1)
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
        "fallback_checkpoint": "face_model_v6_best.pt",
        "trim_padded_square": True,
        "trim_w_frac": 0.62,
        "trim_h_frac": 0.80,
        "use_clahe": False,
        "temperature": 1.0,
        "neutral_penalty": 0.0,
        "disgust_boost": 0.0,
        "uncertainty_threshold": 0.0
    },
    "baseline_v6": {
        "checkpoint": "face_model_v6_best.pt",
        "fallback_checkpoint": "face_model_v6_best.pt",
        "trim_padded_square": False,
        "trim_w_frac": 1.0,
        "trim_h_frac": 1.0,
        "use_clahe": True,
        "temperature": 0.85,
        "neutral_penalty": 1.35,
        "disgust_boost": 0.20,
        "uncertainty_threshold": 0.38
    },
    "pure_raw_v6": {
        "checkpoint": "face_model_v6_best.pt",
        "fallback_checkpoint": "face_model_v6_best.pt",
        "trim_padded_square": False,
        "trim_w_frac": 1.0,
        "trim_h_frac": 1.0,
        "use_clahe": False,
        "temperature": 1.0,
        "neutral_penalty": 0.0,
        "disgust_boost": 0.0,
        "uncertainty_threshold": 0.0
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
                 trim_padded_square=None,
                 debug_log=True):
        self.ema_alpha = ema_alpha
        self.input_size = (160, 160)
        self.model = None
        self.backend = None
        self.model_path = ""
        self.labels = [CKPT_INDEX_TO_NAME[i] for i in range(7)]
        self.debug_log = bool(debug_log)
        self.last_debug_info = None
        self._model_cache = {}
        self.load_report = {}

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
        self.temperature = cfg["temperature"] if temperature is None else float(temperature)
        self.neutral_penalty = cfg["neutral_penalty"] if neutral_penalty is None else float(neutral_penalty)
        self.disgust_boost = cfg["disgust_boost"] if disgust_boost is None else float(disgust_boost)
        self.uncertainty_threshold = cfg["uncertainty_threshold"] if uncertainty_threshold is None else float(uncertainty_threshold)

        self._load_model(model_path, preferred_ckpt=cfg["checkpoint"], fallback_ckpt=cfg["fallback_checkpoint"])

        self.neutral_idx = self.labels.index("neutral") if "neutral" in self.labels else 4
        self.disgust_idx = self.labels.index("disgust") if "disgust" in self.labels else 1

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
        self.temperature = cfg["temperature"]
        self.neutral_penalty = cfg["neutral_penalty"]
        self.disgust_boost = cfg["disgust_boost"]
        self.uncertainty_threshold = cfg["uncertainty_threshold"]
        self._load_model(None, preferred_ckpt=cfg["checkpoint"], fallback_ckpt=cfg["fallback_checkpoint"])
        return self.get_profile_summary()

    def get_profile_summary(self):
        return {
            "profile": self.profile_name,
            "checkpoint": os.path.basename(self.model_path) if self.model_path else "unavailable",
            "checkpoint_path": self.model_path,
            "trim_padded_square": self.trim_padded_square,
            "trim_fractions": [self.trim_w_frac, self.trim_h_frac],
            "use_clahe": self.use_clahe,
            "temperature": self.temperature,
            "neutral_penalty": self.neutral_penalty,
            "disgust_boost": self.disgust_boost,
            "uncertainty_threshold": self.uncertainty_threshold,
            "eval_mode": (self.model is not None and not self.model.training),
            "device": self.device
        }

    def _load_model(self, model_path=None, preferred_ckpt="face_model_v6_calibrated.pt", fallback_ckpt="face_model_v6_best.pt"):
        """Loads and verifies PyTorch checkpoint weights (caching loaded models in RAM)."""
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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
            return

        if valid_path in self._model_cache:
            cached = self._model_cache[valid_path]
            self.model = cached["model"]
            self.labels = cached["labels"]
            self.model_path = valid_path
            self.backend = "pytorch_v6"
            self.load_report = cached["load_report"]
            return

        try:
            print(f"[EmotionClassifier] Loading checkpoint from: {valid_path}")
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
            self.model_path = valid_path
            self.backend = "pytorch_v6"
            self.load_report = load_rep
            print(f"[EmotionClassifier] Loaded {os.path.basename(valid_path)} on {self.device} (eval={not model.training})")
        except Exception as e:
            print(f"[EmotionClassifier] ERROR loading emotion model: {e}")
            self.backend = "unavailable"
            self.model = None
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

    def preprocess_crop(self, face_bgr, apply_clahe=None, trim_roi=None):
        """
        Preprocesses face_bgr into [1, 3, 160, 160] normalized [-1, 1] RGB tensor.
        """
        if face_bgr is None or face_bgr.size == 0:
            return None

        use_trim = self.trim_padded_square if trim_roi is None else bool(trim_roi)
        use_c = self.use_clahe if apply_clahe is None else bool(apply_clahe)

        proc_bgr = self._trim_padded_square_roi(face_bgr) if use_trim else face_bgr
        if use_c:
            proc_bgr = self.apply_clahe(proc_bgr, self.clahe_clip_limit)

        rgb = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, self.input_size, interpolation=cv2.INTER_LINEAR)
        norm_img = ((resized.astype(np.float32) / 255.0) - 0.5) / 0.5
        tensor = torch.from_numpy(norm_img).permute(2, 0, 1).unsqueeze(0).float()
        return tensor.to(self.device)

    def predict_face(self, face_crop_bgr, prev_ema=None):
        """
        Runs emotion classification on a single face crop.
        Returns:
            top_emotion (str or None): Smoothed dominant emotion label
            confidence (float): Confidence score [0.0, 1.0]
            probabilities (dict or None): Dict of all 7 emotion probabilities
            cls_latency_ms (float): Inference latency in milliseconds
        """
        if face_crop_bgr is None or face_crop_bgr.size == 0 or face_crop_bgr.shape[0] < 10 or face_crop_bgr.shape[1] < 10:
            return None, 0.0, None, 0.0

        if self.model is None or self.backend == "unavailable":
            return None, 0.0, None, 0.0

        t0 = time.perf_counter()

        tensor = self.preprocess_crop(face_crop_bgr)
        if tensor is None:
            return None, 0.0, None, 0.0

        with torch.no_grad():
            logits = self.model(tensor)
            raw_logits_np = logits[0].cpu().numpy()
            uncalibrated_probs_np = F.softmax(logits, dim=1)[0].cpu().numpy()

            calibrated_logits = logits.clone()
            if self.neutral_penalty != 0.0 and self.neutral_idx is not None:
                calibrated_logits[0, self.neutral_idx] -= self.neutral_penalty
            if self.disgust_boost != 0.0 and self.disgust_idx is not None:
                calibrated_logits[0, self.disgust_idx] += self.disgust_boost

            scaled_logits = calibrated_logits / max(0.1, self.temperature)
            probs_t = F.softmax(scaled_logits, dim=1)[0]
            post_calib_probs = probs_t.cpu().numpy()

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

        # Map post-calibration single-frame probabilities (raw_prediction for current profile)
        mapped_probs = {
            RAW_TO_DISPLAY.get(self.labels[idx], self.labels[idx].capitalize()): float(post_calib_probs[idx])
            for idx in range(len(self.labels))
        }
        for c in DISPLAY_CLASSES:
            mapped_probs.setdefault(c, 0.0)

        single_frame_emotion = max(mapped_probs, key=mapped_probs.get)
        single_frame_conf = float(mapped_probs[single_frame_emotion])
        if self.uncertainty_threshold > 0.0 and single_frame_conf < self.uncertainty_threshold:
            single_frame_emotion = "Uncertain"

        # Temporal Exponential Moving Average (EMA) smoothing
        if prev_ema is not None and isinstance(prev_ema, dict):
            smoothed_probs = {}
            for k in DISPLAY_CLASSES:
                cur_val = mapped_probs.get(k, 0.0)
                prev_val = prev_ema.get(k, cur_val)
                smoothed_probs[k] = self.ema_alpha * cur_val + (1.0 - self.ema_alpha) * prev_val
            total_sum = sum(smoothed_probs.values()) or 1.0
            final_probs = {k: v / total_sum for k, v in smoothed_probs.items()}
        else:
            final_probs = mapped_probs

        candidate_emotion = max(final_probs, key=final_probs.get)
        confidence = float(final_probs[candidate_emotion])

        if self.uncertainty_threshold > 0.0 and confidence < self.uncertainty_threshold:
            top_emotion = "Uncertain"
        else:
            top_emotion = candidate_emotion

        t1 = time.perf_counter()
        cls_latency_ms = (t1 - t0) * 1000.0

        self.last_debug_info = {
            "profile": self.profile_name,
            "checkpoint": os.path.basename(self.model_path),
            "crop_shape": list(face_crop_bgr.shape),
            "tensor_shape": list(tensor.shape),
            "raw_logits_list": [round(float(v), 4) for v in raw_logits_np],
            "raw_logits": {k: round(v, 4) for k, v in raw_logits_dict.items()},
            "raw_softmax_probs": {k: round(v, 4) for k, v in uncalibrated_probs_dict.items()},
            "raw_pred_index": raw_pred_idx,
            "raw_ckpt_label": raw_ckpt_label,
            "raw_display_label": raw_display_label,
            "single_frame_prediction": single_frame_emotion,
            "single_frame_confidence": round(single_frame_conf, 4),
            "raw_confidence": round(raw_confidence, 4),
            "calibrated_probs": {k: round(v, 4) for k, v in mapped_probs.items()},
            "final_probs": {k: round(v, 4) for k, v in final_probs.items()},
            "final_emotion": top_emotion,
            "final_confidence": round(confidence, 4),
            "index_mapping": {i: f"{self.labels[i]} -> {RAW_TO_DISPLAY.get(self.labels[i], self.labels[i])}" for i in range(len(self.labels))},
            "latency_ms": round(cls_latency_ms, 2)
        }

        if self.debug_log:
            final_probs_str = ", ".join([f"{k}:{v*100:.1f}%" for k, v in final_probs.items()])
            print(
                f"[CLS_DEBUG:{self.profile_name}] crop={face_crop_bgr.shape[1]}x{face_crop_bgr.shape[0]} | "
                f"raw={single_frame_emotion} (idx={raw_pred_idx}:{raw_ckpt_label}->{raw_display_label}) | "
                f"smoothed={top_emotion} ({confidence*100:.1f}%) | {cls_latency_ms:.1f}ms | [{final_probs_str}]"
            )

        return top_emotion, confidence, final_probs, cls_latency_ms

    def inspect_crop_direct(self, face_crop_bgr):
        """
        Diagnostic inspector for a single face crop comparing:
          - pure_v6 (uncalibrated v6 without ROI trim)
          - calibrated_v6 (current active profile output)
        """
        if face_crop_bgr is None or face_crop_bgr.size == 0 or self.model is None:
            return None

        # Run pure uncalibrated check against current active model weights without ROI trim / CLAHE
        pure_tensor = self.preprocess_crop(face_crop_bgr, apply_clahe=False, trim_roi=False)
        with torch.no_grad():
            pure_logits = self.model(pure_tensor)[0]
            pure_probs = F.softmax(pure_logits, dim=0).cpu().numpy()

        pure_idx = int(np.argmax(pure_probs))
        pure_ckpt_lbl = self.labels[pure_idx]
        pure_disp_lbl = RAW_TO_DISPLAY.get(pure_ckpt_lbl, pure_ckpt_lbl.capitalize())
        pure_probs_dict = {
            RAW_TO_DISPLAY.get(self.labels[i], self.labels[i].capitalize()): round(float(pure_probs[i]), 4)
            for i in range(len(self.labels))
        }
        pure_logits_dict = {
            RAW_TO_DISPLAY.get(self.labels[i], self.labels[i].capitalize()): round(float(pure_logits[i].item()), 4)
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
                "logits_list": [round(float(x), 4) for x in pure_logits.cpu().numpy()],
                "probabilities": pure_probs_dict,
            },
            "calibrated_v6": {
                "profile": self.profile_name,
                "emotion": cal_em,
                "confidence": round(float(cal_conf), 4),
                "probabilities": {k: round(v, 4) for k, v in (cal_probs or {}).items()},
                "debug": self.last_debug_info
            },
            "latency_ms": round(lat, 2)
        }


if __name__ == "__main__":
    classifier = FacialEmotionClassifier(profile="improved_v6")
    dummy_face = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
    top_em, conf, probs, latency = classifier.predict_face(dummy_face)
    print("\nSelf-test on random dummy crop:")
    print(f"  Profile: {classifier.profile_name} | Checkpoint: {os.path.basename(classifier.model_path)}")
    print(f"  Top Emotion: {top_em} ({conf*100:.1f}%) | Latency: {latency:.2f} ms")
