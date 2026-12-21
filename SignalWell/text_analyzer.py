#!/usr/bin/env python3
"""
SignalWell — Context-Aware Transformer + Situational Discourse Analyzer
=======================================================================
Production inference backend for `POST /api/text/analyze`.

Loading Priority (singleton, loaded once and reused across requests):
  1. Custom fine-tuned SignalWell checkpoint at `models/text_context_v1/`
     (PyTorch/ONNX exported via Google Colab or train_text_situational_model.py)
  2. Verified local RoBERTa-GoEmotions ONNX checkpoint at
     `models/text_roberta_goemotions/onnx/model_quantized.onnx`
     (SamLowe/roberta-base-go_emotions, MIT license, paired with validation-only
     temperature calibration + SignalWell Contextual Discourse & Attribution layer)
  3. Explicit `rule_discourse_engine_fallback` if neural weights/dependencies are absent.

Never fabricates Transformer status when neural weights are unavailable, and
clearly separates calibrated multi-label model probabilities, relative Ekman
distribution, third-party vs. author attribution, emotional progression, and
explicit uncertainty indicators.
"""

import json
import os
import re
import sys
import threading
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
TEXT_MODEL_DIR = os.path.join(PROJECT_ROOT, "text_model")
TEXT_CONFIG_PATH = os.path.join(TEXT_MODEL_DIR, "configs", "text_config.json")

if TEXT_MODEL_DIR not in sys.path:
    sys.path.insert(0, TEXT_MODEL_DIR)

from context_detector import SemanticContextDetector  # noqa: E402
from contextual_discourse import segment_narrative  # noqa: E402
from emotion_taxonomy import (  # noqa: E402
    DISPLAY_LABEL,
    EKMAN_7,
    GOEMOTIONS_28,
    GOEMOTIONS_SECONDARY_UNMAPPED,
    project_goemotions_to_ekman,
)
from response_generator import generate_explanation_and_response  # noqa: E402
from slang_normalizer import SlangAnalyzer  # noqa: E402

# Model directory candidates
CUSTOM_TEXT_MODEL_DIR = os.environ.get(
    "SIGNALWELL_TEXT_CUSTOM_DIR",
    os.path.join(PROJECT_ROOT, "models", "text_context_v1"),
)
PRETRAINED_ROBERTA_DIR = os.environ.get(
    "SIGNALWELL_TEXT_ROBERTA_DIR",
    os.path.join(PROJECT_ROOT, "models", "text_roberta_goemotions"),
)

# Legacy fallback patterns kept strictly for explicit fallback mode when neural weights are missing
LEGACY_PIVOT_RE = re.compile(
    r"\b(but|however|yet|nevertheless|nonetheless|although|even though|though|finally|at last|on the other hand)\b",
    re.IGNORECASE,
)
LEGACY_NEGATION_RE = re.compile(r"\b(not|never|no longer|hardly|scarcely|without)\b", re.IGNORECASE)
LEGACY_LEXICON = {
    "happy": ["happy", "joy", "excited", "thrilled", "proud", "great", "love", "relieved", "relief", "calm", "better"],
    "sad": ["sad", "crying", "depressed", "sobbing", "hollow", "empty", "lonely", "heartbroken", "grief", "disappointed"],
    "angry": ["angry", "furious", "annoyed", "mad", "infuriating", "hate", "irritated"],
    "fear": ["scared", "terrified", "anxious", "dread", "panic", "nervous", "afraid", "worry", "worried"],
    "disgust": ["disgusted", "sick", "gross", "nauseated", "repulsed", "revolting"],
    "surprise": ["shocked", "unexpected", "suddenly", "stunned", "amazed", "unbelievable"],
}


class TextEmotionAnalyzer:
    """Thread-safe contextual NLP + Discourse engine with singleton model reuse."""

    def __init__(self, max_history: int = 50):
        self._lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._history: List[dict] = []
        self._max_history = int(max_history)
        self._config = self._load_config()
        self._slang_analyzer = SlangAnalyzer()
        self._context_detector = SemanticContextDetector()

        keywords = self._config.get("crisis_safety", {}).get("keywords", [])
        self._crisis_re = (
            re.compile("|".join(re.escape(k.lower()) for k in keywords), re.IGNORECASE)
            if keywords
            else None
        )

        # Runtime neural state (lazy-loaded on first analyze() or preloaded once via warm_load())
        self._model_initialized = False
        self._ort_session = None
        self._ort_input_names = set()
        self._tokenizer = None
        self._id2label: Dict[int, str] = {i: n for i, n in enumerate(GOEMOTIONS_28)}
        self._temperature: float = 1.0
        self._calibration_info: dict = {}
        self._runtime_meta: dict = {
            "backend": "initializing",
            "model_version": "unloaded",
            "transformer_loaded": False,
            "transformer_weights_local": False,
            "custom_signalwell_finetuned": False,
            "model_path": None,
        }

    @staticmethod
    def _load_config() -> dict:
        if os.path.exists(TEXT_CONFIG_PATH):
            with open(TEXT_CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _resolve_onnx_bundle(self, base_dir: str) -> Optional[dict]:
        """Checks if an ONNX directory or parent bundle exists with tokenizer + config."""
        if not base_dir or not os.path.exists(base_dir):
            return None
        candidates = [os.path.join(base_dir, "onnx"), base_dir]
        for folder in candidates:
            if not os.path.isdir(folder):
                continue
            onnx_file = None
            for fname in ("model.onnx", "model_quantized.onnx"):
                p = os.path.join(folder, fname)
                if os.path.exists(p):
                    onnx_file = p
                    break
            tok_ok = os.path.exists(os.path.join(folder, "tokenizer.json")) or os.path.exists(
                os.path.join(folder, "vocab.json")
            )
            cfg_path = os.path.join(folder, "config.json")
            if onnx_file and tok_ok and os.path.exists(cfg_path):
                return {
                    "root_dir": base_dir,
                    "asset_dir": folder,
                    "onnx_path": onnx_file,
                    "config_path": cfg_path,
                }
        return None

    def _ensure_model_loaded(self):
        if self._model_initialized:
            return
        with self._model_lock:
            if self._model_initialized:
                return
            try:
                import onnxruntime as ort
                from transformers import AutoTokenizer

                custom_bundle = self._resolve_onnx_bundle(CUSTOM_TEXT_MODEL_DIR)
                base_bundle = self._resolve_onnx_bundle(PRETRAINED_ROBERTA_DIR)
                chosen = custom_bundle or base_bundle
                is_custom = bool(custom_bundle)

                if chosen:
                    with open(chosen["config_path"], "r", encoding="utf-8") as f:
                        cfg_json = json.load(f)
                    raw_id2label = cfg_json.get("id2label", {})
                    if raw_id2label:
                        self._id2label = {int(k): str(v).lower() for k, v in raw_id2label.items()}

                    cal_path = os.path.join(chosen["root_dir"], "calibration.json")
                    if os.path.exists(cal_path):
                        with open(cal_path, "r", encoding="utf-8") as f:
                            self._calibration_info = json.load(f)
                            self._temperature = max(0.25, float(self._calibration_info.get("temperature", 1.0)))

                    meta_path = os.path.join(chosen["root_dir"], "metadata.json")
                    loaded_meta = {}
                    if os.path.exists(meta_path):
                        with open(meta_path, "r", encoding="utf-8") as f:
                            loaded_meta = json.load(f)

                    opts = ort.SessionOptions()
                    opts.inter_op_num_threads = 1
                    opts.intra_op_num_threads = min(4, os.cpu_count() or 2)
                    self._ort_session = ort.InferenceSession(
                        chosen["onnx_path"],
                        sess_options=opts,
                        providers=["CPUExecutionProvider"],
                    )
                    self._ort_input_names = {inp.name for inp in self._ort_session.get_inputs()}
                    self._tokenizer = AutoTokenizer.from_pretrained(chosen["asset_dir"], local_files_only=True)
                    sem_ok = self._context_detector._ensure_loaded()

                    model_ver = (
                        loaded_meta.get("model_version", "signalwell_text_context_v1")
                        if is_custom
                        else "roberta_goemotions_contextual_hybrid_v1"
                    )
                    self._runtime_meta = {
                        "name": (
                            "SignalWell Context-Aware RoBERTa Text Engine (Fine-Tuned)"
                            if is_custom
                            else "SignalWell Contextual RoBERTa-GoEmotions + Discourse Engine"
                        ),
                        "version": self._config.get("version", "9.0.0"),
                        "model_version": model_ver,
                        "backend": (
                            "signalwell_text_context_v1_onnx"
                            if is_custom
                            else "roberta_goemotions_contextual_hybrid"
                        ),
                        "base_model_id": loaded_meta.get("base_backbone", "SamLowe/roberta-base-go_emotions"),
                        "transformer_loaded": True,
                        "transformer_weights_local": True,
                        "custom_signalwell_finetuned": bool(
                            is_custom and loaded_meta.get("custom_signalwell_finetuned", True)
                        ),
                        "model_path": chosen["onnx_path"],
                        "onnx_quantized": "quantized" in os.path.basename(chosen["onnx_path"]).lower(),
                        "calibration_temperature": self._temperature,
                        "calibration_source": self._calibration_info.get("calibration_split", "uncalibrated"),
                        "semantic_encoder": "Xenova/all-MiniLM-L6-v2 (ONNX)" if sem_ok else "unavailable",
                        "slang_dictionary_version": "10.0.0",
                        "language_support": ["en"],
                        "license": "MIT (SamLowe/roberta-base-go_emotions) + Apache-2.0 (MiniLM-L6-v2)",
                    }
                    self._model_initialized = True
                    return
            except Exception as exc:
                self._runtime_meta = {
                    "name": "SignalWell Text Fallback Engine (Neural Load Error)",
                    "version": self._config.get("version", "9.0.0"),
                    "model_version": "rule_discourse_engine_fallback",
                    "backend": "rule_discourse_engine_fallback",
                    "transformer_loaded": False,
                    "transformer_weights_local": False,
                    "custom_signalwell_finetuned": False,
                    "fallback_reason": str(exc),
                    "model_path": None,
                }
                self._model_initialized = True
                return

            self._runtime_meta = {
                "name": "SignalWell Text Fallback Engine (No Local Checkpoint)",
                "version": self._config.get("version", "9.0.0"),
                "model_version": "rule_discourse_engine_fallback",
                "backend": "rule_discourse_engine_fallback",
                "transformer_loaded": False,
                "transformer_weights_local": False,
                "custom_signalwell_finetuned": False,
                "fallback_reason": "No local ONNX Transformer model directory found under models/.",
                "model_path": None,
            }
            self._model_initialized = True

    def warm_load(self) -> dict:
        self._ensure_model_loaded()
        return dict(self._runtime_meta)

    def get_status(self) -> dict:
        custom_ready = self._resolve_onnx_bundle(CUSTOM_TEXT_MODEL_DIR) is not None
        base_ready = self._resolve_onnx_bundle(PRETRAINED_ROBERTA_DIR) is not None
        return {
            "initialized": self._model_initialized,
            "custom_checkpoint_present": custom_ready,
            "pretrained_roberta_present": base_ready,
            "transformer_weights_local": custom_ready or base_ready,
            "runtime_meta": dict(self._runtime_meta),
        }

    def _run_onnx_logits(self, texts: List[str]) -> np.ndarray:
        """Runs batched ONNX inference across clean sub-batches of up to 24 texts."""
        all_logits = []
        for i in range(0, len(texts), 24):
            chunk = texts[i : i + 24]
            enc = self._tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="np",
            )
            ort_inputs = {k: v for k, v in enc.items() if k in self._ort_input_names}
            all_logits.append(self._ort_session.run(None, ort_inputs)[0])
        return np.concatenate(all_logits, axis=0)

    def _logits_to_prediction(self, logit_vec: np.ndarray) -> dict:
        scaled = logit_vec / max(0.25, self._temperature)
        row = 1.0 / (1.0 + np.exp(-np.clip(scaled, -30.0, 30.0)))
        probs_28 = {self._id2label.get(i, f"label_{i}"): float(row[i]) for i in range(len(row))}
        ek_raw, ek_norm = project_goemotions_to_ekman(probs_28)
        top_go = sorted(probs_28.items(), key=lambda kv: kv[1], reverse=True)
        top_ek = max(ek_raw.items(), key=lambda kv: kv[1])[0]
        return {
            "probs_28": probs_28,
            "top_go": top_go[:6],
            "ekman_raw": ek_raw,
            "ekman_norm": ek_norm,
            "top_ekman": top_ek,
            "top_ekman_prob": float(ek_raw[top_ek]),
        }

    def _infer_transformer_batch(self, texts: List[str]) -> List[dict]:
        """Runs a batched ONNX forward pass with temperature-calibrated sigmoids."""
        unique_texts = []
        idx_map = {}
        for t in texts:
            clean = (t or "").strip() or "."
            if clean not in idx_map:
                idx_map[clean] = len(unique_texts)
                unique_texts.append(clean)

        logits_mat = self._run_onnx_logits(unique_texts)
        unique_outputs = [self._logits_to_prediction(row) for row in logits_mat]
        return [unique_outputs[idx_map[(t or "").strip() or "."]] for t in texts]

    def _infer_document_with_chunking(self, text: str) -> tuple:
        """
        Handles long narratives using overlapping token windows (max_tokens=200,
        stride=140 -> 60-token overlap) so long paragraphs are never silently truncated.
        """
        token_ids = self._tokenizer.encode(text, add_special_tokens=False)
        token_count = len(token_ids)
        if token_count <= 220:
            pred = self._infer_transformer_batch([text])[0]
            return pred, {"token_count": token_count, "chunk_count": 1, "truncated": False}

        chunks = []
        step = 140
        win = 200
        for start in range(0, token_count, step):
            sub_ids = token_ids[start : start + win]
            chunks.append(self._tokenizer.decode(sub_ids, skip_special_tokens=True))
            if start + win >= token_count:
                break

        logits_mat = self._run_onnx_logits(chunks)
        # Gentle progression-aware weighting slightly emphasizing narrative conclusion
        n_ch = len(chunks)
        w = np.linspace(0.85, 1.15, n_ch)
        w = w / np.sum(w)
        weighted_logits = np.sum(logits_mat * w[:, None], axis=0)
        doc_pred = self._logits_to_prediction(weighted_logits)
        return doc_pred, {"token_count": token_count, "chunk_count": n_ch, "truncated": False}

    @staticmethod
    def _classify_pos_vs_neg_28(probs_28: dict) -> dict:
        pos = max(
            probs_28.get("joy", 0.0),
            probs_28.get("admiration", 0.0),
            probs_28.get("love", 0.0),
            probs_28.get("excitement", 0.0),
            probs_28.get("approval", 0.0),
            probs_28.get("amusement", 0.0),
            probs_28.get("relief", 0.0),
            probs_28.get("pride", 0.0),
        )
        neg = max(
            probs_28.get("sadness", 0.0),
            probs_28.get("disappointment", 0.0),
            probs_28.get("anger", 0.0),
            probs_28.get("annoyance", 0.0),
            probs_28.get("fear", 0.0),
            probs_28.get("nervousness", 0.0),
            probs_28.get("disgust", 0.0),
            probs_28.get("grief", 0.0),
            probs_28.get("remorse", 0.0),
            probs_28.get("disapproval", 0.0),
        )
        return {"positive": pos, "negative": neg}

    def analyze(self, raw_text: str) -> dict:
        text = (raw_text or "").strip()
        if not text:
            raise ValueError("Input text cannot be empty.")

        self._ensure_model_loaded()
        crisis_match = bool(self._crisis_re and self._crisis_re.search(text.lower()))

        if not self._runtime_meta.get("transformer_loaded") or self._ort_session is None:
            return self._analyze_fallback(text, crisis_match)

        # Layer 3 + Layer 2/4: Informal language normalization, contextual slang, & semantic situation detection
        slang_info = self._slang_analyzer.analyze(text)
        work_text = slang_info.get("normalized_text") or text
        context_info = self._context_detector.analyze(text, work_text)

        # Layer 1 + 5: Narrative clause segmentation & Transformer inference
        seg = segment_narrative(work_text)
        clauses = seg["clauses"]
        sarc_cands = seg["sarcasm_candidates"]

        # Context-preserving document chunking for long paragraphs + batched clause inference
        full_pred, doc_chunk_info = self._infer_document_with_chunking(work_text)
        to_infer = [c.get("inference_text", c["text"]) for c in clauses] + [s["event_span"] for s in sarc_cands]
        batch_preds = self._infer_transformer_batch(to_infer) if to_infer else []
        clause_preds = batch_preds[: len(clauses)]
        event_preds = batch_preds[len(clauses) :]

        # Attach model outputs directly to each clause
        clause_records = []
        for c, cp in zip(clauses, clause_preds):
            p28 = cp["probs_28"]
            clause_records.append({
                **c,
                "ekman_raw": cp["ekman_raw"],
                "ekman_norm": cp["ekman_norm"],
                "probs_28": p28,
                "top_emotion_key": cp["top_ekman"],
                "top_emotion": DISPLAY_LABEL[cp["top_ekman"]],
                "top_prob": round(cp["top_ekman_prob"], 4),
                "top_go": [(k, round(v, 3)) for k, v in cp["top_go"][:3]],
                "caring_score": round(float(p28.get("caring", 0.0)), 4),
                "confusion_score": round(float(p28.get("confusion", 0.0)), 4),
            })

        # 2. Check evaluative incongruity / sarcasm using Transformer clash + adverse cue
        sarcasm_detected = False
        cross_clause_sarcasm = False
        sarcasm_evidence = None
        for idx_sc, cand in enumerate(sarc_cands):
            c_rec = clause_records[cand["clause_idx"]]
            ev_pred = event_preds[idx_sc]
            c_pn = self._classify_pos_vs_neg_28(c_rec["probs_28"])
            ev_pn = self._classify_pos_vs_neg_28(ev_pred["probs_28"])
            if (c_pn["positive"] >= 0.34 or re.search(r"\b(just what i needed|oh brilliant|oh fantastic|oh wonderful)\b", c_rec["text"], re.I)) and (ev_pn["negative"] >= 0.20 or cand["has_adverse_cue"]):
                sarcasm_detected = True
                if cand.get("cross_clause"):
                    cross_clause_sarcasm = True
                sarcasm_evidence = {
                    "praise_span": cand["praise_span"],
                    "event_span": cand["event_span"],
                    "literal_positive_score": round(c_pn["positive"], 3),
                    "event_negative_score": round(ev_pn["negative"], 3),
                }
                # Transform that sarcastic clause into irony-adjusted anger/disgust scores grounded in its positive intensity
                ironic_strength = min(0.92, max(0.58, 0.50 + 0.35 * c_pn["positive"]))
                c_rec["ekman_raw"]["angry"] = round(ironic_strength, 4)
                c_rec["ekman_raw"]["disgust"] = round(ironic_strength * 0.48, 4)
                c_rec["ekman_raw"]["happy"] = 0.02
                c_rec["ekman_raw"]["surprise"] = min(c_rec["ekman_raw"].get("surprise", 0.0), 0.15)
                c_rec["top_emotion_key"] = "angry"
                c_rec["top_emotion"] = "Angry"
                c_rec["top_prob"] = round(ironic_strength, 4)
                c_rec["irony_adjusted"] = True

        # 3. Separate Author perspective from Third-Party / Quoted perspectives
        author_clauses = [c for c in clause_records if c["owner"] == "author"]
        other_clauses = [c for c in clause_records if c["owner"] == "other_person"]
        quoted_clauses = [c for c in clause_records if c["owner"] == "quoted_speaker"]
        ambig_clauses = [c for c in clause_records if c["owner"] == "ambiguous"]

        other_party_emotions = [
            {
                "subject": c["owner_label"] or "Other person",
                "text": c["text"],
                "emotion": c["top_emotion"],
                "emotion_key": c["top_emotion_key"],
                "probability_pct": round(c["top_prob"] * 100.0, 1),
                "granular_labels": [g for g, _ in c["top_go"]],
            }
            for c in other_clauses
        ]
        quoted_emotions = [
            {
                "subject": c["owner_label"] or "Quoted speaker",
                "text": c["text"],
                "emotion": c["top_emotion"],
                "emotion_key": c["top_emotion_key"],
                "probability_pct": round(c["top_prob"] * 100.0, 1),
            }
            for c in quoted_clauses
        ]

        # 4. Aggregate Author Ekman activations respecting temporal supersession & contrastive resolution
        author_pool = author_clauses if author_clauses else (ambig_clauses if ambig_clauses else clause_records)
        primary_subject = (
            "author"
            if author_clauses
            else ("ambiguous" if ambig_clauses else ("other_person" if other_clauses else "quoted_speaker"))
        )

        # Distinguish temporal shift (past -> present) vs outcome reversal ('until') vs simultaneous mixed emotions
        has_until_reversal = any(c["role"] == "reversal_outcome" for c in author_pool)
        if has_until_reversal:
            past_author = [c for c in author_pool if c["role"] != "reversal_outcome"]
            present_author = [c for c in author_pool if c["role"] == "reversal_outcome"]
            has_temporal_recovery = bool(past_author and present_author)
        else:
            present_author = [c for c in author_pool if c["temporal_frame"] != "past"]
            past_author = [c for c in author_pool if c["temporal_frame"] == "past"]
            has_temporal_recovery = bool(past_author and present_author)

        hypothetical_author = [c for c in author_pool if c["temporal_frame"] == "hypothetical"]
        real_present_author = [c for c in present_author if c["temporal_frame"] != "hypothetical"]
        active_author = real_present_author if real_present_author else (present_author if present_author else author_pool)

        # Compute weighted active author Ekman vector (factual-neutral background setups must not drown emotional resolutions)
        has_emotional_author_clause = any(
            c["top_emotion_key"] != "neutral" and c["top_prob"] >= 0.30
            for c in active_author
        )
        weights = []
        for idx_a, c in enumerate(active_author):
            w = 1.0
            if len(active_author) > 1:
                if has_emotional_author_clause and c["top_emotion_key"] == "neutral":
                    w = 0.20 if idx_a < len(active_author) - 1 else 0.70
                elif c["role"] in ("resolution", "reversal_outcome", "main_resolution", "author_response") or idx_a == len(active_author) - 1:
                    w = 1.45
                elif c["role"] == "concessive_premise":
                    w = 0.85
            weights.append(w)

        w_sum = sum(weights) or 1.0
        weighted_ekman = {k: 0.0 for k in EKMAN_7}
        multi_label_peak_ekman = {k: 0.0 for k in EKMAN_7}
        for c, w in zip(active_author, weights):
            for k in EKMAN_7:
                val = float(c["ekman_raw"].get(k, 0.0))
                weighted_ekman[k] += (w / w_sum) * val
                if val > multi_label_peak_ekman[k]:
                    multi_label_peak_ekman[k] = val

        # Guard against Reddit 'disapproval' on first-person self-doubt ("I don't think I can manage...") false-firing Angry
        for c in active_author:
            p28 = c["probs_28"]
            if (
                re.search(r"\b(i don't think|i do not think|not sure i can|doubt i can|whether i can)\b", c["text"], re.I)
                and p28.get("disapproval", 0.0) >= 0.45
                and p28.get("anger", 0.0) < 0.12
                and p28.get("annoyance", 0.0) < 0.22
            ):
                weighted_ekman["angry"] = min(weighted_ekman["angry"], 0.22)
                weighted_ekman["fear"] = max(weighted_ekman["fear"], 0.32 + 0.4 * p28.get("nervousness", 0.0) + 0.3 * p28.get("disappointment", 0.0))
                weighted_ekman["sad"] = max(weighted_ekman["sad"], 0.28 + 0.5 * p28.get("disappointment", 0.0))

        # If single author clause and full-text wasn't distorted by sarcasm/third-party noise, anchor cleanly with chunk-preserved doc context
        if (
            len(clauses) == 1
            and not sarcasm_detected
            and not other_clauses
            and not quoted_clauses
        ):
            # Preserve any first-person self-doubt adjustment applied above
            if not re.search(r"\b(i don't think|i do not think|not sure i can|doubt i can)\b", text, re.I):
                weighted_ekman = dict(full_pred["ekman_raw"])
                multi_label_peak_ekman = dict(full_pred["ekman_raw"])

        # Handle Third-Party Empathy response (Author stayed/supported someone else in distress)
        max_caring = max((c["caring_score"] for c in active_author), default=0.0)
        is_caring_support = bool(other_clauses and max_caring >= 0.28)
        if is_caring_support and not sarcasm_detected:
            # Ensure friend's distress does not spill into author's personal vector
            # Boost author's calm/supportive balance slightly from Transformer's own 'caring'/'approval'/'neutral' scores
            active_mean_neutral = sum(c["ekman_raw"].get("neutral", 0.0) for c in active_author) / max(1, len(active_author))
            active_mean_happy = sum(c["ekman_raw"].get("happy", 0.0) for c in active_author) / max(1, len(active_author))
            weighted_ekman["neutral"] = max(weighted_ekman["neutral"], 0.45 * max_caring + 0.55 * active_mean_neutral)
            weighted_ekman["happy"] = max(weighted_ekman["happy"], 0.35 * max_caring + 0.50 * active_mean_happy)

        # Handle elliptical negation contrast resolution ("I thought I would be happy, but I'm not.")
        if (
            len(active_author) >= 2
            and not sarcasm_detected
            and re.match(r"^(?:i['’]?m|i am|it['’]?s|it is)\s+not\.?$", active_author[-1]["text"].strip(), re.I)
            and active_author[-2]["top_emotion_key"] == "happy"
        ):
            weighted_ekman["sad"] = max(weighted_ekman["sad"], 0.62)
            weighted_ekman["happy"] = min(weighted_ekman["happy"], 0.14)
            weighted_ekman["neutral"] = min(weighted_ekman["neutral"], 0.22)

        # Round independent Ekman multi-label scores before supporting semantic/slang contextual calibration
        multi_label_ekman = {k: round(min(1.0, max(0.0, weighted_ekman[k])), 4) for k in EKMAN_7}

        # Supporting Layer 3 (Gen-Z Slang / Hinglish contextual resolution) — supports rather than blindly overriding RoBERTa
        slang_applied = False
        if slang_info.get("has_slang") and not sarcasm_detected:
            s_hints = slang_info.get("ekman_hints", {})
            s_items = slang_info.get("detected_slang", [])
            has_amused_slang = any(x.get("resolved_sense") in ("amused_laughter", "laughing_crying", "laughing_hard", "playful_banter", "dark_humor_amused") for x in s_items)
            # Only dampen literal distress if humor slang + cues clearly resolved an amused idiom like "I'm dead 😂"
            if has_amused_slang and "happy" in s_hints:
                multi_label_ekman["happy"] = max(multi_label_ekman["happy"], min(0.88, s_hints["happy"] + 0.08))
                multi_label_ekman["sad"] = min(multi_label_ekman["sad"], 0.18)
                multi_label_ekman["fear"] = min(multi_label_ekman["fear"], 0.15)
                slang_applied = True
            else:
                non_neut_max = max(multi_label_ekman[k] for k in EKMAN_7 if k != "neutral")
                for ek_target, sw in s_hints.items():
                    if ek_target == "neutral" or ek_target not in multi_label_ekman:
                        continue
                    if multi_label_ekman["neutral"] >= non_neut_max * 0.85 or non_neut_max < 0.42 or multi_label_ekman[ek_target] < sw * 0.65:
                        multi_label_ekman[ek_target] = round(max(multi_label_ekman[ek_target], min(0.86, sw * 0.88)), 4)
                        slang_applied = True
                if slang_applied and any(k != "neutral" and multi_label_ekman[k] >= 0.45 for k in s_hints):
                    multi_label_ekman["neutral"] = min(multi_label_ekman["neutral"], 0.30)

        # Supporting Layer 2 & 4 (MiniLM Semantic Situation Similarity for zero-keyword indirect statements)
        semantic_applied = False
        top_sem = context_info.get("top_semantic_situation")
        if (
            top_sem
            and not sarcasm_detected
            and not slang_applied
            and primary_subject == "author"
            and len(clauses) <= 3
        ):
            non_neut_peak = max(multi_label_ekman[k] for k in EKMAN_7 if k != "neutral")
            top_roberta_raw = max(multi_label_ekman.values())
            sem_hint = top_sem.get("ekman_hint", "neutral")
            sem_sim = float(top_sem.get("similarity", 0.0))
            is_weak_roberta = (multi_label_ekman["neutral"] >= non_neut_peak * 0.85 or non_neut_peak < 0.38)
            if sem_hint == "neutral":
                if top_roberta_raw < 0.50 or top_sem.get("id") in ("academic_neutral_schedule", "everyday_routine_neutral", "pending_result_uncertainty"):
                    if non_neut_peak < 0.45:
                        multi_label_ekman["neutral"] = max(multi_label_ekman["neutral"], min(0.78, 0.35 + 0.45 * sem_sim))
            elif is_weak_roberta and sem_sim >= float(top_sem.get("min_sim", 0.40)) and sem_hint in multi_label_ekman:
                # Only trigger semantic boost if not explicitly positive-reversal neutral/happy clause winning
                sem_score = round(min(0.74, 0.30 + 0.50 * sem_sim), 4)
                multi_label_ekman[sem_hint] = max(multi_label_ekman[sem_hint], sem_score)
                multi_label_ekman["neutral"] = min(multi_label_ekman["neutral"], max(0.18, multi_label_ekman["neutral"] * 0.35))
                semantic_applied = True

        # Track co-occurring mixed emotion peaks from separate active clauses
        mixed_peak_ekman = {
            k: round(min(1.0, max(multi_label_ekman[k], multi_label_peak_ekman[k] if len(active_author) > 1 and not has_temporal_recovery else 0.0)), 4)
            for k in EKMAN_7
        }

        tot_norm = sum(multi_label_ekman.values()) or 1.0
        probs_norm = {k: round(multi_label_ekman[k] / tot_norm, 4) for k in EKMAN_7}
        ranked = sorted(probs_norm.items(), key=lambda kv: kv[1], reverse=True)
        top_key = ranked[0][0]
        top_display = DISPLAY_LABEL[top_key]

        # Calibrated model probability for the winning emotion vs normalized percentage share
        calibrated_prob = max(multi_label_ekman[top_key], mixed_peak_ekman[top_key]) if sarcasm_detected else multi_label_ekman[top_key]
        calibrated_confidence_pct = round(min(99.5, max(1.0, calibrated_prob * 100.0)), 1)
        relative_share_pct = round(ranked[0][1] * 100.0, 1)

        # 5. Secondary Emotions & Genuine Mixed-Emotion Detection (exclude 'neutral' absence-of-emotion from secondary badges)
        secondary_emotions = []
        for k in EKMAN_7:
            if k == top_key or k == "neutral":
                continue
            indep = mixed_peak_ekman[k]
            if indep >= 0.24:
                secondary_emotions.append({
                    "emotion": DISPLAY_LABEL[k],
                    "key": k,
                    "probability_pct": round(indep * 100.0, 1),
                    "source": "author_narrative" if author_clauses else "text_clause",
                })
        secondary_emotions.sort(key=lambda x: x["probability_pct"], reverse=True)
        secondary_emotions = secondary_emotions[:3]

        # Fine-grained contextual nuances (GoEmotions 28-class + Slang/Semantic nuances like Relief, Pride, Stress, Contentment, Loneliness)
        fine_grained_emotions = []
        seen_fg = set()
        fg_pool = active_author if not sarcasm_detected else clause_records
        for g_name in GOEMOTIONS_28:
            if g_name == "neutral":
                continue
            peak_val = max((c["probs_28"].get(g_name, 0.0) for c in fg_pool), default=0.0)
            if peak_val >= 0.14:
                seen_fg.add(g_name.lower())
                fine_grained_emotions.append({
                    "label": g_name.capitalize(),
                    "key": g_name,
                    "probability_pct": round(peak_val * 100.0, 1),
                })
        for n_hint in slang_info.get("nuance_hints", []):
            if n_hint.lower() not in seen_fg:
                seen_fg.add(n_hint.lower())
                fine_grained_emotions.append({
                    "label": n_hint,
                    "key": n_hint.lower().replace(" ", "_"),
                    "probability_pct": round(calibrated_confidence_pct * 0.85, 1),
                })
        if top_sem and top_sem.get("nuance") and semantic_applied:
            sem_n = top_sem["nuance"]
            if sem_n.lower() not in seen_fg:
                seen_fg.add(sem_n.lower())
                fine_grained_emotions.append({
                    "label": sem_n,
                    "key": sem_n.lower().replace(" ", "_"),
                    "probability_pct": round(float(top_sem["similarity"]) * 75.0, 1),
                })
        fine_grained_emotions.sort(key=lambda x: x["probability_pct"], reverse=True)
        fine_grained_emotions = fine_grained_emotions[:6]

        # Cognitive / relational unmapped states ("caring", "confusion", "curiosity", "desire", "realization")
        cognitive_signals = []
        max_28 = {}
        for g_name in GOEMOTIONS_SECONDARY_UNMAPPED:
            peak_g = max((c["probs_28"].get(g_name, 0.0) for c in active_author), default=0.0)
            max_28[g_name] = peak_g
            if peak_g >= 0.18:
                meta_info = GOEMOTIONS_SECONDARY_UNMAPPED[g_name]
                cognitive_signals.append({
                    "label": g_name.capitalize(),
                    "key": g_name,
                    "probability_pct": round(peak_g * 100.0, 1),
                    "role": meta_info["role"],
                    "note": meta_info["meaning"],
                })
        cognitive_signals.sort(key=lambda x: x["probability_pct"], reverse=True)

        # 6. Emotional Progression (Starting -> Turning Point -> Current)
        if len(clause_records) >= 2 and not cross_clause_sarcasm and (seg["has_pivot"] or has_temporal_recovery):
            start_c = past_author[0] if past_author else clause_records[0]
            end_c = active_author[-1]
            turning_pt = seg["pivots"][-1] if seg["pivots"] else "temporal shift"
            progression = {
                "has_progression": start_c["top_emotion_key"] != end_c["top_emotion_key"] or seg["has_pivot"],
                "starting_context": {
                    "emotion": start_c["top_emotion"],
                    "temporal_frame": start_c["temporal_frame"],
                    "excerpt": start_c["text"],
                },
                "turning_point": turning_pt,
                "current_context": {
                    "emotion": top_display,
                    "temporal_frame": end_c["temporal_frame"],
                    "excerpt": end_c["text"],
                },
            }
        else:
            progression = {
                "has_progression": False,
                "starting_context": None,
                "turning_point": None,
                "current_context": {
                    "emotion": top_display,
                    "temporal_frame": active_author[-1]["temporal_frame"] if active_author else "present",
                    "excerpt": active_author[-1]["text"] if active_author else text,
                },
            }

        # 7. Supporting Evidence (strictly grounded verbatim excerpts from input)
        supporting_evidence = []
        for c in clause_records[:4]:
            supporting_evidence.append({
                "excerpt": c["text"],
                "owner": c["owner"],
                "temporal_frame": c["temporal_frame"],
                "detected_emotion": c["top_emotion"],
                "probability_pct": round(c["top_prob"] * 100.0, 1),
                "negations": c["negations"],
            })

        # 8. Uncertainty Detection (Part 9)
        word_count = len(text.split())
        second_indep = mixed_peak_ekman[ranked[1][0]] if len(ranked) > 1 else 0.0
        margin_indep = max(0.0, multi_label_ekman[top_key] - second_indep)
        uncertainty_reasons = []
        if word_count <= 2 and calibrated_prob < 0.55:
            uncertainty_reasons.append("Very short input lacks contextual detail.")
        if calibrated_prob < 0.34:
            uncertainty_reasons.append("Low peak model probability across all seven classes.")
        if max_28.get("confusion", 0.0) >= 0.30:
            uncertainty_reasons.append("High cognitive confusion / ambiguity signal detected.")
        if margin_indep < 0.07 and len(secondary_emotions) == 0:
            uncertainty_reasons.append("Narrow margin between leading emotion candidates.")
        if primary_subject in ("other_person", "quoted_speaker"):
            uncertainty_reasons.append(f"Narrative primarily describes {primary_subject.replace('_', ' ')} rather than author's own mood.")
        if top_sem and top_sem.get("id") == "pending_result_uncertainty":
            uncertainty_reasons.append("Outcome has not been revealed yet (pending / uncertain expectation).")

        is_uncertain = bool(uncertainty_reasons)
        uncertainty_level = (
            "high" if (calibrated_prob < 0.28 or word_count < 2) else ("moderate" if is_uncertain else "low")
        )

        # Layer 7: Grounded Explanation ("Understanding Your Message") + Tailored Response ("A Thought for You")
        attr_payload = {
            "primary_subject": primary_subject,
            "author_emotion": top_display if primary_subject == "author" else None,
            "other_party_emotions": other_party_emotions,
            "quoted_emotions": quoted_emotions,
            "temporal_perspective": active_author[-1]["temporal_frame"] if active_author else "present",
            "has_hypothetical": bool(hypothetical_author),
        }
        gen = generate_explanation_and_response(
            text=text,
            primary_emotion=top_display,
            calibrated_prob_pct=calibrated_confidence_pct,
            secondary_emotions=secondary_emotions,
            fine_grained_emotions=fine_grained_emotions,
            context_info=context_info,
            slang_info=slang_info,
            attribution=attr_payload,
            progression=progression,
            uncertainty={"is_uncertain": is_uncertain, "level": uncertainty_level, "reasons": uncertainty_reasons},
            crisis_triggered=crisis_match,
            supporting_evidence=supporting_evidence,
            is_sarcastic=sarcasm_detected,
        )
        understanding_summary = gen["understanding_summary"]
        thought_for_you = gen["thought_for_you"]

        # 10. Descriptive Language Tone Indicators (No synthetic stress index or clinical claims)
        valence = (
            multi_label_ekman["happy"] * 0.90
            - (
                multi_label_ekman["sad"] * 0.80
                + multi_label_ekman["angry"] * 0.85
                + multi_label_ekman["fear"] * 0.75
                + multi_label_ekman["disgust"] * 0.70
            )
        )
        arousal = min(
            1.0,
            0.12
            + multi_label_ekman["angry"] * 0.82
            + multi_label_ekman["fear"] * 0.80
            + multi_label_ekman["surprise"] * 0.86
            + multi_label_ekman["happy"] * 0.56,
        )

        # Compatibility archetype label
        archetype = "standard_contextual"
        if sarcasm_detected:
            archetype = "sarcastic_frustration"
        elif is_caring_support:
            archetype = "empathy_caring"
        elif has_temporal_recovery and top_key == "happy":
            archetype = "relief_recovery"
        elif len(secondary_emotions) >= 1 and multi_label_ekman[top_key] >= 0.35:
            archetype = "mixed_affective_state"
        elif hypothetical_author and not real_present_author:
            archetype = "hypothetical_scenario"

        record = {
            "id": f"TXT-{datetime.now().strftime('%H%M%S%f')[:9]}",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "text": text,
            "preview": text[:90] + ("..." if len(text) > 90 else ""),
            "top_emotion": top_display,
            "primary_emotion": top_display,
            "top_emotion_key": top_key,
            "confidence_pct": calibrated_confidence_pct,
            "calibrated_confidence_pct": calibrated_confidence_pct,
            "relative_score_pct": relative_share_pct,
            "multi_label_scores_pct": {DISPLAY_LABEL[k]: round(mixed_peak_ekman[k] * 100.0, 1) for k in EKMAN_7},
            "probabilities_pct": {DISPLAY_LABEL[k]: round(probs_norm[k] * 100.0, 1) for k in EKMAN_7},
            "ranked": [
                {
                    "emotion": DISPLAY_LABEL[k],
                    "key": k,
                    "score_pct": round(probs_norm[k] * 100.0, 1),
                    "model_prob_pct": round(mixed_peak_ekman[k] * 100.0, 1),
                }
                for k, _ in ranked
            ],
            "secondary_emotions": secondary_emotions,
            "fine_grained_emotions": fine_grained_emotions,
            "cognitive_signals": cognitive_signals,
            "contextual_summary": understanding_summary,
            "understanding_summary": understanding_summary,
            "thought_for_you": thought_for_you,
            "detected_contexts": context_info.get("contexts_detected", []),
            "situation_cues": context_info.get("situation_cues", []),
            "semantic_matches": context_info.get("semantic_matches", []),
            "detected_slang": slang_info.get("detected_slang", []),
            "supporting_evidence": supporting_evidence,
            "emotional_progression": progression,
            "emotion_attribution": attr_payload,
            "uncertainty": {
                "is_uncertain": is_uncertain,
                "level": uncertainty_level,
                "margin_pct": round(margin_indep * 100.0, 1),
                "reasons": uncertainty_reasons,
            },
            "valence": round(max(-1.0, min(1.0, valence)), 2),
            "arousal": round(arousal, 2),
            "stress_index": None,
            "crisis_triggered": crisis_match,
            "model_version": self._runtime_meta.get("model_version"),
            "wellbeing_note": (
                "Contextual emotion estimate derived from written language. Not a psychological diagnosis, "
                "clinical measurement, or clinical stress index."
            ),
            "discourse": {
                "has_pivot": seg["has_pivot"],
                "pivot_word": seg["pivots"][-1] if seg["pivots"] else None,
                "premise": clauses[0]["text"] if len(clauses) > 1 else text,
                "resolution": clauses[-1]["text"] if clauses else text,
                "has_negation": bool(seg["all_negations"]),
                "negations": seg["all_negations"],
                "is_other_attribution": bool(other_clauses),
                "is_sarcastic": sarcasm_detected,
                "archetype": archetype,
                "clause_count": len(clauses),
                "sentence_count": len(seg["sentences"]),
                "token_count": doc_chunk_info["token_count"],
                "chunk_count": doc_chunk_info["chunk_count"],
                "truncated": doc_chunk_info["truncated"],
            },
            "engine_info": dict(self._runtime_meta),
        }

        with self._lock:
            self._history.insert(0, record)
            if len(self._history) > self._max_history:
                self._history = self._history[: self._max_history]

        return record

    def _score_legacy_rule_only(self, text: str) -> dict:
        """Pure stateless legacy rule baseline without altering session history (used for ablation comparisons)."""
        lower = text.lower()
        scores = {k: (0.25 if k == "neutral" else 0.08) for k in EKMAN_7}
        has_neg = bool(LEGACY_NEGATION_RE.search(lower))
        for emo, words in LEGACY_LEXICON.items():
            for w in words:
                if re.search(rf"\b{re.escape(w)}\b", lower):
                    if has_neg and emo == "happy":
                        scores["sad"] += 0.35
                    else:
                        scores[emo] += 0.35
        tot = sum(scores.values()) or 1.0
        probs = {k: round(v / tot, 4) for k, v in scores.items()}
        ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        return {
            "top_emotion": DISPLAY_LABEL[ranked[0][0]],
            "top_emotion_key": ranked[0][0],
            "confidence_pct": round(ranked[0][1] * 100.0, 1),
            "ranked": [{"emotion": DISPLAY_LABEL[k], "key": k, "score_pct": round(v * 100.0, 1)} for k, v in ranked],
            "has_negation": has_neg,
            "has_pivot": bool(LEGACY_PIVOT_RE.search(lower)),
        }

    def _analyze_fallback(self, text: str, crisis_match: bool) -> dict:
        """Explicit rule fallback used ONLY when Transformer ONNX/dependencies cannot load."""
        legacy = self._score_legacy_rule_only(text)
        top_disp = legacy["top_emotion"]
        top_key = legacy["top_emotion_key"]
        ranked = legacy["ranked"]
        probs = {r["key"]: round(r["score_pct"] / 100.0, 4) for r in ranked}
        record = {
            "id": f"TXT-{datetime.now().strftime('%H%M%S%f')[:9]}",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "text": text,
            "preview": text[:90] + ("..." if len(text) > 90 else ""),
            "top_emotion": top_disp,
            "primary_emotion": top_disp,
            "top_emotion_key": top_key,
            "confidence_pct": legacy["confidence_pct"],
            "calibrated_confidence_pct": None,
            "relative_score_pct": legacy["confidence_pct"],
            "multi_label_scores_pct": {DISPLAY_LABEL[k]: round(v * 100.0, 1) for k, v in probs.items()},
            "probabilities_pct": {DISPLAY_LABEL[k]: round(v * 100.0, 1) for k, v in probs.items()},
            "ranked": ranked,
            "secondary_emotions": [],
            "fine_grained_emotions": [],
            "cognitive_signals": [],
            "contextual_summary": "Fallback lexical engine active because neural Transformer weights are unavailable.",
            "understanding_summary": "Fallback lexical engine active because neural Transformer weights are unavailable.",
            "thought_for_you": {
                "type": "neutral_acknowledgement",
                "title": "Fallback Mode Notice",
                "message": "The neural Transformer weights could not be loaded; only a limited lexical fallback ran for this message.",
                "is_positive_moment": False,
            },
            "detected_contexts": [],
            "situation_cues": [],
            "semantic_matches": [],
            "detected_slang": [],
            "supporting_evidence": [{"excerpt": text, "owner": "author", "temporal_frame": "present", "detected_emotion": top_disp, "probability_pct": legacy["confidence_pct"], "negations": []}],
            "emotional_progression": {"has_progression": False, "starting_context": None, "turning_point": None, "current_context": {"emotion": top_disp, "excerpt": text}},
            "emotion_attribution": {"primary_subject": "author", "author_emotion": top_disp, "other_party_emotions": [], "quoted_emotions": [], "temporal_perspective": "present", "has_hypothetical": False},
            "uncertainty": {"is_uncertain": True, "level": "high", "margin_pct": 0.0, "reasons": ["Neural Transformer checkpoint not loaded (fallback mode active)."]},
            "valence": 0.0,
            "arousal": 0.25,
            "stress_index": None,
            "crisis_triggered": crisis_match,
            "model_version": "rule_discourse_engine_fallback",
            "wellbeing_note": "Fallback heuristic estimate; neural contextual Transformer weights unavailable.",
            "discourse": {"has_pivot": legacy["has_pivot"], "pivot_word": None, "has_negation": legacy["has_negation"], "archetype": "fallback"},
            "engine_info": dict(self._runtime_meta),
        }
        with self._lock:
            self._history.insert(0, record)
            if len(self._history) > self._max_history:
                self._history = self._history[: self._max_history]
        return record

    def get_history(self) -> List[dict]:
        with self._lock:
            return list(self._history)

    def clear_history(self) -> dict:
        with self._lock:
            self._history.clear()
        return {"status": "cleared", "count": 0}
