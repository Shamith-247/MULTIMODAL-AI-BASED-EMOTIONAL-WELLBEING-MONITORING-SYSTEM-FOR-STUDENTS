"""
SignalWell — Semantic Situation & Student / Everyday Context Layer
==================================================================
Combines:
  1. MiniLM-L6-v2 ONNX sentence embeddings (`Xenova/all-MiniLM-L6-v2`, Apache-2.0)
     to recognize indirect / no-keyword emotional meanings via cosine similarity.
  2. Domain & activity context tagging across Academic, College, Career, Social,
     and Everyday Life topics — strictly WITHOUT letting an academic word like
     "exam" automatically dictate Fear when the sentence is neutral or confident.
"""

import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DEFAULT_MINILM_DIR = os.path.join(PROJECT_ROOT, "models", "text_semantic_minilm")

# Situational semantic anchors with optional implicit emotion tendency when Transformer sees neutral/ambiguous phrasing
SEMANTIC_PROTOTYPES = [
    {
        "id": "academic_unmet_effort",
        "label": "Unmet academic effort",
        "domain": "Academic examination",
        "prototype": "I studied hard for weeks and prepared everything, yet still could not clear the exam or performed poorly.",
        "ekman_hint": "sad",
        "nuance": "Disappointment",
        "min_sim": 0.43,
    },
    {
        "id": "academic_procrastination_stalled",
        "label": "Stalled studying / avoidance",
        "domain": "Academic overwhelm",
        "prototype": "I keep opening my laptop trying to work, but cannot bring myself to start studying or concentrate.",
        "ekman_hint": "fear",
        "nuance": "Overwhelmed",
        "min_sim": 0.45,
    },
    {
        "id": "academic_parent_pressure",
        "label": "Family expectation pressure",
        "domain": "Student family pressure",
        "prototype": "My parents spent so much on my education and sacrificed a lot, and I do not want to disappoint them.",
        "ekman_hint": "fear",
        "nuance": "Anxiety",
        "min_sim": 0.45,
    },
    {
        "id": "academic_unprepared_stress",
        "label": "Unprepared exam stress",
        "domain": "Exam preparation",
        "prototype": "I have exams or assignments due very soon and I have not studied or prepared anything yet.",
        "ekman_hint": "fear",
        "nuance": "Stress",
        "min_sim": 0.47,
    },
    {
        "id": "academic_neutral_schedule",
        "label": "Scheduled academic event (neutral update)",
        "domain": "College schedule",
        "prototype": "I have an exam tomorrow, lectures this afternoon, or regular classes scheduled today.",
        "ekman_hint": "neutral",
        "nuance": None,
        "min_sim": 0.46,
    },
    {
        "id": "academic_breakthrough_relief",
        "label": "Breakthrough & relief after struggle",
        "domain": "Learning progress",
        "prototype": "After struggling for a long time, I finally understood the difficult concept, debugged the issue, or passed unexpectedly.",
        "ekman_hint": "happy",
        "nuance": "Relief",
        "min_sim": 0.43,
    },
    {
        "id": "career_offer_milestone",
        "label": "Internship / career milestone",
        "domain": "Career & placements",
        "prototype": "I got selected for my internship, received a job offer, or achieved a proud milestone.",
        "ekman_hint": "happy",
        "nuance": "Pride",
        "min_sim": 0.46,
    },
    {
        "id": "social_exclusion_uninvited",
        "label": "Social exclusion / left out",
        "domain": "Social belonging",
        "prototype": "Everyone went out together without asking or inviting me, and I feel left out with no group.",
        "ekman_hint": "sad",
        "nuance": "Loneliness",
        "min_sim": 0.42,
    },
    {
        "id": "withdrawal_fatigue",
        "label": "Exhaustion or social withdrawal",
        "domain": "Personal energy",
        "prototype": "Everything feels exhausting lately, I stayed in my room all day and did not feel like talking to anyone.",
        "ekman_hint": "sad",
        "nuance": "Exhaustion",
        "min_sim": 0.43,
    },
    {
        "id": "everyday_contentment",
        "label": "Everyday enjoyment & contentment",
        "domain": "Everyday enjoyment",
        "prototype": "Today was peaceful and enjoyable, I got my favourite food, bought something meaningful with my own savings, or had a great day with friends and family.",
        "ekman_hint": "happy",
        "nuance": "Contentment",
        "min_sim": 0.39,
    },
    {
        "id": "everyday_commute_setback",
        "label": "Daily routine delay or hassle",
        "domain": "Daily commute / schedule",
        "prototype": "I woke up late, missed my bus again, got stuck in traffic, and reached college late.",
        "ekman_hint": "angry",
        "nuance": "Frustration",
        "min_sim": 0.42,
    },
    {
        "id": "everyday_routine_neutral",
        "label": "Ordinary daily routine",
        "domain": "Everyday routine",
        "prototype": "I attended my classes, finished normal chores, came back to my hostel room, and had an ordinary day.",
        "ekman_hint": "neutral",
        "nuance": None,
        "min_sim": 0.43,
    },
    {
        "id": "pending_result_uncertainty",
        "label": "Awaiting unrevealed outcome",
        "domain": "Pending outcome",
        "prototype": "I have not opened my exam result or email yet and do not know what happened.",
        "ekman_hint": "neutral",
        "nuance": "Anticipation",
        "min_sim": 0.43,
    },
    {
        "id": "physical_anxiety_dread",
        "label": "Physical tension & exam/deadline dread",
        "domain": "Academic / Presentation anxiety",
        "prototype": "My chest feels tight, hands are trembling or cannot hold still, or my eyes keep checking the portal with zero hours left before deadlines.",
        "ekman_hint": "fear",
        "nuance": "Anxiety",
        "min_sim": 0.36,
    },
    {
        "id": "technical_crash_sabotage",
        "label": "Lost work / disruption setback",
        "domain": "Project / Technical setback",
        "prototype": "Someone deleted my shared lab folder, the lab server wiped unsaved code, or my partner never pushed their module before review.",
        "ekman_hint": "angry",
        "nuance": "Frustration",
        "min_sim": 0.39,
    },
    {
        "id": "academic_completion_win",
        "label": "Academic win & praise received",
        "domain": "Academic accomplishment",
        "prototype": "Submitted my thesis ahead of deadline, solved the dynamic programming assignment cleanly, got invited to the final HR round, or received praise for my work.",
        "ekman_hint": "happy",
        "nuance": "Pride",
        "min_sim": 0.38,
    },
    {
        "id": "social_belonging_warmth",
        "label": "Supportive social & family connection",
        "domain": "Social connection",
        "prototype": "My best friend listened patiently, seniors organized a warm welcome, my wingmates invited me to study, or my family called warmly to check in.",
        "ekman_hint": "happy",
        "nuance": "Gratitude",
        "min_sim": 0.38,
    },
    {
        "id": "lonely_unnoticed",
        "label": "Loneliness & unreturned messages",
        "domain": "Social isolation",
        "prototype": "Nobody replied to my group chat message, walking crowded hallways with nobody to call, or feeling ignored.",
        "ekman_hint": "sad",
        "nuance": "Loneliness",
        "min_sim": 0.38,
    },
]

DOMAIN_TOPIC_PATTERNS = [
    ("Academic / Examinations", r"\b(exam|exams|examination|midterm|midterms|viva|practical|test|quiz|marks|grades?|cgpa|sgpa|score|backlog|backlogs|kt|syllabus|semester|reappear|pass(?:ed)?|fail(?:ed)?)\b"),
    ("College Activities", r"\b(lecture|lectures|class|classes|attendance|assignment|assignments|homework|lab|seminar|workshop|presentation|internals?|faculty|professor|teacher|campus)\b"),
    ("Projects & Career", r"\b(project|prototype|code|coding|bug|bugs|debug|debugging|deployment|streak|recursion|github|internship|placement|placements|interview|interviews|shortlist(?:ed)?|offer|job|resume|career)\b"),
    ("Social & Student Life", r"\b(friend|friends|roommate|roommates|classmate|classmates|hostel|mess|family|parents|mom|dad|home|homesick|lonely|left out|group|brother|sister|relationship)\b"),
    ("Everyday Personal Life", r"\b(food|dinner|lunch|breakfast|coffee|tea|bus|train|traffic|woke up|sleep|sleeping|movie|movies|music|game|games|gaming|shopping|savings|bought|walk|gym|exercise|travel|travelling)\b"),
]


class SemanticContextDetector:
    """Lazy-loaded MiniLM ONNX semantic encoder + student/everyday domain detector."""

    def __init__(self, model_dir: str = DEFAULT_MINILM_DIR):
        self.model_dir = model_dir
        self._loaded = False
        self._session = None
        self._tokenizer = None
        self._input_names = set()
        self._proto_vecs: Optional[np.ndarray] = None

    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return self._session is not None
        self._loaded = True
        try:
            onnx_path = os.path.join(self.model_dir, "onnx", "model_quantized.onnx")
            if not os.path.exists(onnx_path):
                onnx_path = os.path.join(self.model_dir, "model_quantized.onnx")
            if not os.path.exists(onnx_path):
                return False

            import onnxruntime as ort
            from transformers import AutoTokenizer

            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = min(2, os.cpu_count() or 1)
            self._session = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
            self._input_names = {i.name for i in self._session.get_inputs()}
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
            proto_texts = [p["prototype"] for p in SEMANTIC_PROTOTYPES]
            self._proto_vecs = self._embed(proto_texts)
            return True
        except Exception:
            self._session = None
            return False

    def _embed(self, texts: List[str]) -> np.ndarray:
        enc = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="np",
        )
        ort_in = {k: v for k, v in enc.items() if k in self._input_names}
        # token_type_ids zero fallback if MiniLM onnx expects it
        if "token_type_ids" in self._input_names and "token_type_ids" not in ort_in:
            ort_in["token_type_ids"] = np.zeros_like(ort_in["input_ids"])
        out = self._session.run(None, ort_in)[0]  # [B, seq, hidden]
        mask = enc["attention_mask"][:, :, None].astype(np.float32)
        pooled = np.sum(out * mask, axis=1) / np.maximum(1e-9, np.sum(mask, axis=1))
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return pooled / np.maximum(1e-9, norms)

    def analyze(self, text: str, normalized_text: Optional[str] = None) -> dict:
        clean = (normalized_text or text or "").strip()
        lower = clean.lower()

        # 1. Domain tags from actual topic content (descriptive ONLY, never forces an emotion!)
        domains = []
        for label, pat in DOMAIN_TOPIC_PATTERNS:
            if re.search(pat, lower, re.IGNORECASE):
                domains.append(label)

        # 2. MiniLM Semantic Prototype Similarity
        semantic_matches = []
        top_proto = None
        if self._ensure_loaded() and clean:
            vec = self._embed([clean])[0]  # [384]
            sims = self._proto_vecs @ vec
            ranked_idx = np.argsort(-sims)[:3]
            for idx in ranked_idx:
                p = SEMANTIC_PROTOTYPES[int(idx)]
                sim = float(sims[int(idx)])
                if sim >= p["min_sim"]:
                    semantic_matches.append({
                        "id": p["id"],
                        "label": p["label"],
                        "domain": p["domain"],
                        "similarity": round(sim, 3),
                        "ekman_hint": p["ekman_hint"],
                        "nuance": p["nuance"],
                    })
            if semantic_matches:
                top_proto = semantic_matches[0]

        # Contextual situation signals grounded in phrasing structure
        high_effort = bool(re.search(r"\b(studied|prepared|worked|tried)\s+(?:all\s+\w+|for\s+(?:weeks|days|months|hours)|so\s+hard|really\s+hard)\b", lower))
        unmet_expectation = bool(re.search(r"\b(still\s+couldn'?t|lower\s+than\s+expected|expected\s+better|didn'?t\s+go\s+well|went\s+wrong|barely\s+passed)\b", lower))
        positive_breakthrough = bool(re.search(r"\b(finally\s+(?:understood|finished|completed|got|solved|cleared)|passed\s+after|streak|with\s+my\s+own\s+savings|helped\s+my\s+friend|got\s+selected|job\s+offer|internship\s+offer)\b", lower))

        situation_cues = []
        if high_effort:
            situation_cues.append("High preparation effort")
        if unmet_expectation:
            situation_cues.append("Unmet expectation")
        if positive_breakthrough:
            situation_cues.append("Positive milestone / breakthrough")
        if top_proto and top_proto["label"] not in situation_cues:
            situation_cues.append(top_proto["label"])

        return {
            "semantic_encoder_loaded": self._session is not None,
            "contexts_detected": domains if domains else ([top_proto["domain"]] if top_proto else ["Personal reflection"]),
            "semantic_matches": semantic_matches,
            "top_semantic_situation": top_proto,
            "situation_cues": situation_cues,
        }
