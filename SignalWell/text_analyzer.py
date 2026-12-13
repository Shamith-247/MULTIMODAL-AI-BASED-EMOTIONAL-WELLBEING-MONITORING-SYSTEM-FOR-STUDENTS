#!/usr/bin/env python3
"""
SignalWell — Contextual Situational Text Emotion Analyzer (Backend Engine)
===========================================================================
Direct Python runtime counterpart of `text_model/situational_discourse_engine.js`
and `text_model/configs/text_config.json`.

Computes 7-class Ekman emotion probabilities (angry, disgust, fear, happy,
neutral, sad, surprise), contrastive pivot decomposition (25% premise / 75%
resolution), negation inversion, third-party empathy attribution, situational
archetypes, Valence [-1, 1], Arousal [0, 1], Stress Index [0, 100], and
crisis safety detection without fabricating ungrounded Transformer predictions.
"""

import json
import os
import re
import threading
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
TEXT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "text_model", "configs", "text_config.json")

EKMAN_7 = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
DISPLAY_LABEL = {
    "angry": "Angry",
    "disgust": "Disgust",
    "fear": "Fear",
    "happy": "Happy",
    "neutral": "Neutral",
    "sad": "Sad",
    "surprise": "Surprise",
}

PIVOT_REGEX = re.compile(
    r"\b(but|however|yet|nevertheless|nonetheless|although|even though|though|finally|at last|on the other hand)\b",
    re.IGNORECASE,
)
OTHER_ATTRIBUTION_REGEX = re.compile(
    r"\b(my friend|my roommate|my sister|my brother|they|she|he|everyone)\s+(was|were|started|kept)\s+(crying|cried|sobbing|screaming|furious|panicking|freaking out)\b",
    re.IGNORECASE,
)
SARCASM_TRIGGERS = re.compile(
    r"\b(oh fantastic|oh wonderful|just great|truly the highlight|what a joy|what a lovely day)\b",
    re.IGNORECASE,
)
CATASTROPHE_WORDS = re.compile(
    r"\b(blue-screened|crashed|failed|deleted|lost|broke down|destroyed|corrupted)\b",
    re.IGNORECASE,
)
RELIEF_TRIGGERS = re.compile(
    r"\b(weight off (my|our) (shoulders|chest)|negative and clean|finally pass|passed cleanly|turned out benign|thank god|all over now)\b",
    re.IGNORECASE,
)
IMPOSTOR_TRIGGERS = re.compile(
    r"\b(felt like a fraud|felt like an imposter|complete fraud|just got lucky|stomach instantly sank|don't belong here|imposter syndrome)\b",
    re.IGNORECASE,
)
BURNOUT_TRIGGERS = re.compile(
    r"\b(blank cursor|staring for hours|don't even feel anxious|hollow and empty|numb|burned out|exhausted to my bones)\b",
    re.IGNORECASE,
)
CARING_TRIGGERS = re.compile(
    r"\b(stayed with (her|him|them)|comfort|listened until|held (her|his) hand|made dinner for|took care of)\b",
    re.IGNORECASE,
)
NEGATION_REGEX = re.compile(r"\b(not|never|no longer|hardly|scarcely|without)\b", re.IGNORECASE)

LEXICON = {
    "happy": [
        "happy", "joy", "excited", "thrilled", "won", "proud", "great", "love",
        "blessed", "smile", "accomplished", "cannot wait", "can't wait", "looking forward", "excited to",
    ],
    "sad": ["sad", "crying", "depressed", "sobbing", "hollow", "empty", "lonely", "heartbroken", "hurts", "grief"],
    "angry": ["angry", "furious", "annoyed", "mad", "infuriating", "hated", "hate", "pissed", "irritated"],
    "fear": ["scared", "terrified", "anxious", "dread", "panic", "nervous", "fraud", "afraid", "worry"],
    "disgust": ["disgusted", "sick", "gross", "nauseated", "repulsed", "revolting"],
    "surprise": ["shocked", "unexpected", "suddenly", "stunned", "amazed", "unbelievable", "collapsed"],
    "relief": ["relief", "relieved", "weight off", "negative", "passed", "clean", "solved", "safe"],
}


class TextEmotionAnalyzer:
    """Thread-safe situational text emotion engine backed by `text_model/` config and rules."""

    def __init__(self, max_history=50):
        self._lock = threading.Lock()
        self._history = []
        self._max_history = int(max_history)
        self._config = self._load_config()
        keywords = self._config.get("crisis_safety", {}).get("keywords", [])
        if keywords:
            self._crisis_re = re.compile(
                "|".join(re.escape(k.lower()) for k in keywords), re.IGNORECASE
            )
        else:
            self._crisis_re = None

    @staticmethod
    def _load_config():
        if os.path.exists(TEXT_CONFIG_PATH):
            with open(TEXT_CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    @staticmethod
    def split_discourse(text):
        matches = list(PIVOT_REGEX.finditer(text))
        if not matches:
            return {"hasPivot": False, "pivotWord": None, "premise": text, "resolution": text}
        last = matches[-1]
        pivot_word = last.group(0)
        return {
            "hasPivot": True,
            "pivotWord": pivot_word,
            "premise": text[:last.start()].strip(),
            "resolution": text[last.end():].strip(),
        }

    @staticmethod
    def score_clause(clause_text):
        lower = clause_text.lower()
        scores = {
            "angry": 0.1,
            "disgust": 0.05,
            "fear": 0.1,
            "happy": 0.1,
            "neutral": 0.25,
            "sad": 0.1,
            "surprise": 0.1,
        }
        has_negation = bool(NEGATION_REGEX.search(lower))
        for emo, words in LEXICON.items():
            for w in words:
                if w in lower:
                    if emo == "relief":
                        scores["happy"] += 0.35
                        scores["neutral"] += 0.15
                    elif has_negation and emo in ("happy", "sad"):
                        if emo == "happy":
                            scores["sad"] += 0.35
                            scores["happy"] = max(0.01, scores["happy"] - 0.25)
                        else:
                            scores["neutral"] += 0.25
                            scores["happy"] += 0.15
                    elif emo in scores:
                        scores[emo] += 0.35
        return scores

    def analyze(self, raw_text):
        text = (raw_text or "").strip()
        if not text:
            raise ValueError("Input text cannot be empty.")

        lower = text.lower()
        crisis_match = bool(self._crisis_re and self._crisis_re.search(lower))
        has_negation = bool(NEGATION_REGEX.search(lower))

        discourse = self.split_discourse(text)
        if discourse["hasPivot"]:
            premise_scores = self.score_clause(discourse["premise"])
            res_scores = self.score_clause(discourse["resolution"])
            probs = {
                emo: 0.25 * premise_scores.get(emo, 0.1) + 0.75 * res_scores.get(emo, 0.1)
                for emo in EKMAN_7
            }
        else:
            probs = self.score_clause(text)

        is_other = bool(OTHER_ATTRIBUTION_REGEX.search(lower))
        is_sarcasm = bool(SARCASM_TRIGGERS.search(lower) and CATASTROPHE_WORDS.search(lower))
        is_relief = bool(RELIEF_TRIGGERS.search(lower))
        is_impostor = bool(IMPOSTOR_TRIGGERS.search(lower))
        is_burnout = bool(BURNOUT_TRIGGERS.search(lower))
        is_caring = bool(CARING_TRIGGERS.search(lower) and is_other)

        archetype = "standard"
        if is_sarcasm:
            archetype = "sarcastic_frustration"
            probs["angry"] += 0.55
            probs["disgust"] += 0.35
            probs["happy"] = 0.01
            probs["neutral"] = 0.05
        elif is_relief:
            archetype = "relief_after_crisis"
            probs["happy"] += 0.60
            probs["surprise"] += 0.25
            probs["sad"] = max(0.01, probs["sad"] * 0.15)
            probs["fear"] = max(0.01, probs["fear"] * 0.15)
        elif is_impostor:
            archetype = "impostor_syndrome"
            probs["fear"] += 0.55
            probs["sad"] += 0.25
            probs["happy"] = 0.02
        elif is_caring:
            archetype = "empathy_caring"
            probs["happy"] += 0.30
            probs["neutral"] += 0.30
            probs["sad"] = max(0.05, probs["sad"] * 0.20)
        elif is_burnout:
            archetype = "academic_burnout_numbness"
            probs["sad"] += 0.45
            probs["neutral"] += 0.35
            probs["fear"] += 0.15

        total = sum(probs.get(emo, 0.05) for emo in EKMAN_7) or 1.0
        probs = {emo: round(probs.get(emo, 0.05) / total, 4) for emo in EKMAN_7}

        valence = (
            (probs["happy"] * 0.9)
            - (probs["sad"] * 0.8 + probs["angry"] * 0.85 + probs["fear"] * 0.75 + probs["disgust"] * 0.7)
        )
        arousal = (
            probs["angry"] * 0.85 + probs["fear"] * 0.8 + probs["surprise"] * 0.9 + probs["happy"] * 0.6
        ) + 0.1
        stress_index = min(
            100.0,
            max(
                0.0,
                round(
                    (
                        probs["angry"] * 40.0
                        + probs["fear"] * 40.0
                        + probs["sad"] * 30.0
                        + (35.0 if archetype == "academic_burnout_numbness" else 0.0)
                    )
                    * 100.0
                )
                / 100.0,
            ),
        )

        ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        top_key = ranked[0][0]
        top_display = DISPLAY_LABEL.get(top_key, top_key.capitalize())
        confidence_pct = round(ranked[0][1] * 100.0, 1)

        record = {
            "id": f"TXT-{datetime.now().strftime('%H%M%S%f')[:9]}",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "text": text,
            "preview": text[:90] + ("..." if len(text) > 90 else ""),
            "top_emotion": top_display,
            "top_emotion_key": top_key,
            "confidence_pct": confidence_pct,
            "probabilities_pct": {DISPLAY_LABEL[k]: round(v * 100.0, 1) for k, v in probs.items()},
            "ranked": [
                {"emotion": DISPLAY_LABEL[k], "key": k, "score_pct": round(v * 100.0, 1)}
                for k, v in ranked
            ],
            "valence": round(valence, 2),
            "arousal": round(min(1.0, arousal), 2),
            "stress_index": round(stress_index, 1),
            "crisis_triggered": crisis_match,
            "discourse": {
                "has_pivot": discourse["hasPivot"],
                "pivot_word": discourse["pivotWord"],
                "premise": discourse["premise"],
                "resolution": discourse["resolution"],
                "has_negation": has_negation,
                "is_other_attribution": is_other,
                "archetype": archetype,
            },
            "engine_info": {
                "name": "SignalWell Contextual Situational Discourse Engine",
                "version": self._config.get("version", "8.0.0"),
                "backend": "rule_discourse_engine",
                "transformer_weights_local": False,
                "note": "Real 7-class probabilities computed by SignalWell's discourse/archetype engine (not a local RoBERTa neural checkpoint).",
            },
        }

        with self._lock:
            self._history.insert(0, record)
            if len(self._history) > self._max_history:
                self._history = self._history[:self._max_history]

        return record

    def get_history(self):
        with self._lock:
            return list(self._history)

    def clear_history(self):
        with self._lock:
            self._history.clear()
        return {"status": "cleared", "count": 0}
