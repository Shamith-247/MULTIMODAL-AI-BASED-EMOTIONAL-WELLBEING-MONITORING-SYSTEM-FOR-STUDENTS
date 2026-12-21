"""
SignalWell — Contextual Gen-Z Slang, Hinglish & Informal Language Analyzer
=========================================================================
Reads extensible rules from `text_model/slang_lexicon.json`.

Key principle: Slang NEVER maps blindly to a static emotion.
The resolved sense (e.g., "I'm dead 😂" -> amused vs "I'm dead, 3 exams" -> stressed)
depends dynamically on local clause & emoji cues and supplies supporting
semantic glosses rather than unconditionally overriding the Transformer.
"""

import json
import os
import re
from typing import Dict, List

LEXICON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "slang_lexicon.json")

COMMON_MISSPELLINGS = {
    r"\bexmas\b": "exams",
    r"\bassginment\b": "assignment",
    r"\bassignmnt\b": "assignment",
    r"\bpresentaion\b": "presentation",
    r"\binterveiw\b": "interview",
    r"\bdepresed\b": "depressed",
    r"\banxoius\b": "anxious",
    r"\btmrw\b": "tomorrow",
    r"\btdy\b": "today",
    r"\bbcoz\b": "because",
    r"\bcuz\b": "because",
    r"\bwht\b": "what",
    r"\bhw\b": "how",
    r"\bdidnt\b": "did not",
    r"\bdont\b": "do not",
    r"\bcant\b": "cannot",
    r"\bwont\b": "will not",
    r"\bcouldnt\b": "could not",
    r"\bim\b": "I am",
    r"\bive\b": "I have",
    r"\bidk\b": "I do not know",
}


class SlangAnalyzer:
    """Extensible contextual slang disambiguator backed by `slang_lexicon.json`."""

    def __init__(self, lexicon_path: str = LEXICON_PATH):
        with open(lexicon_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.abbreviations: Dict[str, str] = data.get("abbreviations", {})
        self.expressions: List[dict] = []
        for expr in data.get("expressions", []):
            compiled = [re.compile(pat, re.IGNORECASE) for pat in expr.get("patterns", [])]
            self.expressions.append({**expr, "_compiled": compiled})

    @staticmethod
    def normalize_informal_spelling(text: str) -> str:
        """Squashes exaggerated letter repeats ('sooooo' -> 'soo') and fixes common typos."""
        out = re.sub(r"([a-zA-Z])\1{2,}", r"\1\1", text)
        for pat, rep in COMMON_MISSPELLINGS.items():
            out = re.sub(pat, rep, out, flags=re.IGNORECASE)
        return out

    def expand_abbreviations(self, text: str) -> str:
        def _rep(match):
            tok = match.group(0)
            low = tok.lower()
            return self.abbreviations.get(low, tok)

        if not self.abbreviations:
            return text
        keys = "|".join(re.escape(k) for k in sorted(self.abbreviations.keys(), key=len, reverse=True))
        return re.sub(rf"\b(?:{keys})\b", _rep, text, flags=re.IGNORECASE)

    def analyze(self, raw_text: str) -> dict:
        norm_text = self.normalize_informal_spelling(raw_text or "")
        expanded_text = self.expand_abbreviations(norm_text)
        lower = expanded_text.lower()
        raw_lower = (raw_text or "").lower()

        detected = []
        ekman_hints: Dict[str, float] = {}
        nuance_hints: List[str] = []
        gloss_parts: List[str] = []

        for expr in self.expressions:
            matched_spans = []
            for cre in expr["_compiled"]:
                for m in cre.finditer(raw_text or ""):
                    matched_spans.append(m.group(0))
                if not matched_spans:
                    for m in cre.finditer(expanded_text):
                        matched_spans.append(m.group(0))
            if not matched_spans:
                continue

            meanings = expr.get("possible_meanings", {})
            best_sense_key = expr.get("default_sense")
            best_hits = -1

            for sense_key, sdata in meanings.items():
                cues = sdata.get("cues", [])
                hits = 0
                for cue in cues:
                    if cue in raw_lower or cue in lower:
                        hits += 1
                # Special check for emoji_laugh / humor overrides on ambiguous distress slang like "I'm dead" / "cooked" / "crying" / "losing it"
                if hits > best_hits:
                    best_hits = hits
                    best_sense_key = sense_key

            # If multiple senses tied at 0 cue hits, inspect broad humor/stress anchors
            if best_hits == 0 and len(meanings) > 1:
                if any(x in raw_text for x in ("😂", "🤣")) or re.search(r"\b(funny|joke|hilarious|lol|lmao|haha)\b", lower):
                    for sk in meanings:
                        if any(t in sk for t in ("amused", "laugh", "banter", "positive", "humor")):
                            best_sense_key = sk
                            break
                elif re.search(r"\b(exam|exams|test|viva|assignment|deadline|fail|failed|sleep|tired|sad|stress|marks|cgpa|study|studying)\b", lower):
                    for sk in meanings:
                        if any(t in sk for t in ("distress", "exhaust", "stress", "sad", "overwhelm", "loss", "doom", "negative")):
                            best_sense_key = sk
                            break

            # Specific W/L disambiguation
            if expr["id"] == "w_l_moment":
                first_span = matched_spans[0].lower()
                if re.search(r"\bw\b", first_span):
                    best_sense_key = "win_moment"
                elif re.search(r"\bl\b", first_span):
                    best_sense_key = "loss_moment"

            chosen = meanings.get(best_sense_key) or next(iter(meanings.values()))
            w = float(expr.get("confidence_weight", 0.7))
            for rank_idx, ek in enumerate(chosen.get("ekman_tendency", [])):
                decayed_w = w * (1.0 - 0.08 * rank_idx)
                ekman_hints[ek] = max(ekman_hints.get(ek, 0.0), round(decayed_w, 4))
            for n in chosen.get("nuances", []):
                if n not in nuance_hints:
                    nuance_hints.append(n)

            gloss_parts.append(chosen.get("gloss", ""))
            detected.append({
                "id": expr["id"],
                "phrase": matched_spans[0],
                "label": expr["display"],
                "origin": expr["origin"],
                "resolved_sense": best_sense_key,
                "meaning": chosen.get("gloss", ""),
                "ekman_tendency": chosen.get("ekman_tendency", []),
                "nuances": chosen.get("nuances", []),
                "cues_matched": best_hits,
            })

        return {
            "has_slang": bool(detected),
            "normalized_text": expanded_text,
            "detected_slang": detected,
            "ekman_hints": ekman_hints,
            "nuance_hints": nuance_hints,
            "contextual_gloss": "; ".join([g for g in gloss_parts if g]),
        }
