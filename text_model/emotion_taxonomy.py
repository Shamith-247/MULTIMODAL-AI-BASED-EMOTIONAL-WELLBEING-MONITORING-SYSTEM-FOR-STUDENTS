"""
SignalWell — Verified Emotion Taxonomy & Cross-Dataset Mapping
==============================================================
Single source of truth for mapping:
  1. SamLowe/roberta-base-go_emotions & GoEmotions 28-class multi-label space
  2. EmpatheticDialogues 32-class speaker situation space
  3. SignalWell 7 primary Ekman classes:
     [angry, disgust, fear, happy, neutral, sad, surprise]

Design rule: Ambiguous, cognitive, and relational labels (caring, confusion,
curiosity, desire, realization) are preserved as separate secondary/cognitive
signals rather than being blindly forced into primary Ekman categories.
"""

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

# Verified exact index order of SamLowe/roberta-base-go_emotions (28 labels)
GOEMOTIONS_28 = [
    "admiration",      # 0
    "amusement",       # 1
    "anger",           # 2
    "annoyance",       # 3
    "approval",        # 4
    "caring",          # 5
    "confusion",       # 6
    "curiosity",       # 7
    "desire",          # 8
    "disappointment",  # 9
    "disapproval",     # 10
    "disgust",         # 11
    "embarrassment",   # 12
    "excitement",      # 13
    "fear",            # 14
    "gratitude",       # 15
    "grief",           # 16
    "joy",             # 17
    "love",            # 18
    "nervousness",     # 19
    "optimism",        # 20
    "pride",           # 21
    "realization",     # 22
    "relief",          # 23
    "remorse",         # 24
    "sadness",         # 25
    "surprise",        # 26
    "neutral",         # 27
]

# Weighted Ekman projection used on multi-label Transformer probabilities.
# Cognitive/relational states are NOT collapsed blindly into Ekman primary classes.
GOEMOTIONS_TO_EKMAN_WEIGHTS = {
    "angry": {
        "anger": 1.00,
        "annoyance": 0.72,
        "disapproval": 0.38,
    },
    "disgust": {
        "disgust": 1.00,
    },
    "fear": {
        "fear": 1.00,
        "nervousness": 0.88,
    },
    "happy": {
        "joy": 1.00,
        "excitement": 0.92,
        "relief": 0.92,
        "amusement": 0.88,
        "gratitude": 0.88,
        "pride": 0.90,
        "love": 0.85,
        "optimism": 0.78,
        "admiration": 0.72,
        "approval": 0.60,
    },
    "neutral": {
        "neutral": 1.00,
    },
    "sad": {
        "sadness": 1.00,
        "grief": 1.00,
        "disappointment": 0.88,
        "remorse": 0.82,
        "embarrassment": 0.68,
    },
    "surprise": {
        "surprise": 1.00,
    },
}

# Explicit cognitive, relational, and unmapped/ambiguous GoEmotions states
GOEMOTIONS_SECONDARY_UNMAPPED = {
    "caring": {
        "role": "relational_prosocial",
        "meaning": "Compassion, concern, or supportive action toward another person",
        "ambiguity_note": "Often occurs alongside another person's sadness/fear; author state is empathy/care, not personal distress.",
    },
    "confusion": {
        "role": "cognitive_uncertainty",
        "meaning": "Uncertainty or difficulty understanding a situation",
        "ambiguity_note": "Signals ambiguity; boosts uncertainty indicator rather than forcing a mood label.",
    },
    "curiosity": {
        "role": "cognitive_inquiry",
        "meaning": "Questioning, exploratory interest, or seeking clarification",
        "ambiguity_note": "Primarily neutral/inquisitive rather than strong valence.",
    },
    "desire": {
        "role": "motivational_ambiguous",
        "meaning": "Wishing, wanting, or longing",
        "ambiguity_note": "Valence depends on whether goal is hopeful or unmet.",
    },
    "realization": {
        "role": "cognitive_epiphany",
        "meaning": "Sudden awareness or reflection",
        "ambiguity_note": "Valence depends on the realized event.",
    },
}

# Exact dataset label mapping for GoEmotions (supervised Ekman primary target when unambiguous)
GOEMOTIONS_DIRECT_EKMAN = {
    "anger": "angry",
    "annoyance": "angry",
    "disapproval": "angry",
    "disgust": "disgust",
    "fear": "fear",
    "nervousness": "fear",
    "admiration": "happy",
    "amusement": "happy",
    "approval": "happy",
    "excitement": "happy",
    "gratitude": "happy",
    "joy": "happy",
    "love": "happy",
    "optimism": "happy",
    "pride": "happy",
    "relief": "happy",
    "neutral": "neutral",
    "disappointment": "sad",
    "embarrassment": "sad",
    "grief": "sad",
    "remorse": "sad",
    "sadness": "sad",
    "surprise": "surprise",
    # Kept unmapped for single-label Ekman projection (preserved in 28-label multi-label mode):
    "caring": None,
    "confusion": None,
    "curiosity": None,
    "desire": None,
    "realization": None,
}

# Mapping from EmpatheticDialogues 32 emotion labels -> GoEmotions labels & SignalWell Ekman 7
EMPATHETIC_TO_GOEMOTIONS = {
    "afraid": ["fear"],
    "angry": ["anger"],
    "annoyed": ["annoyance"],
    "anticipating": ["optimism", "excitement"],
    "anxious": ["nervousness", "fear"],
    "apprehensive": ["nervousness"],
    "ashamed": ["embarrassment", "remorse"],
    "caring": ["caring"],
    "confident": ["pride", "optimism"],
    "content": ["joy", "relief"],
    "devastated": ["grief", "sadness"],
    "disappointed": ["disappointment"],
    "disgusted": ["disgust"],
    "embarrassed": ["embarrassment"],
    "excited": ["excitement", "joy"],
    "faithful": ["love", "gratitude"],
    "furious": ["anger"],
    "grateful": ["gratitude"],
    "guilty": ["remorse"],
    "hopeful": ["optimism"],
    "impressed": ["admiration"],
    "jealous": ["annoyance"],
    "joyful": ["joy"],
    "lonely": ["sadness"],
    "nostalgic": ["sadness", "love"],  # inherently mixed
    "prepared": ["optimism", "approval"],
    "proud": ["pride"],
    "sad": ["sadness"],
    "sentimental": ["love", "sadness"],  # inherently mixed
    "surprised": ["surprise"],
    "terrified": ["fear"],
    "trusting": ["approval"],
}

EMPATHETIC_TO_EKMAN = {
    "afraid": "fear",
    "angry": "angry",
    "annoyed": "angry",
    "anticipating": "happy",
    "anxious": "fear",
    "apprehensive": "fear",
    "ashamed": "sad",
    "caring": None,  # Relational/ambiguous in Ekman 7; retained in 28-class multi-label as 'caring'
    "confident": "happy",
    "content": "happy",
    "devastated": "sad",
    "disappointed": "sad",
    "disgusted": "disgust",
    "embarrassed": "sad",
    "excited": "happy",
    "faithful": "happy",
    "furious": "angry",
    "grateful": "happy",
    "guilty": "sad",
    "hopeful": "happy",
    "impressed": "happy",
    "jealous": "angry",
    "joyful": "happy",
    "lonely": "sad",
    "nostalgic": None,  # Mixed bittersweet; excluded from hard 1-of-7 Ekman label
    "prepared": "happy",
    "proud": "happy",
    "sad": "sad",
    "sentimental": None,  # Mixed bittersweet; excluded from hard 1-of-7 Ekman label
    "surprised": "surprise",
    "terrified": "fear",
    "trusting": "happy",
}


def project_goemotions_to_ekman(probs_28):
    """
    Converts a 28-label GoEmotions probability dict (independent sigmoid scores
    in [0, 1]) into calibrated Ekman-7 independent activation scores in [0, 1]
    AND relative normalized scores summing to 1.0 across Ekman-7.

    Does NOT force cognitive/relational labels (caring, confusion, curiosity,
    desire, realization) into artificial Ekman spikes.
    """
    ekman_raw = {}
    for ek_cls, subweights in GOEMOTIONS_TO_EKMAN_WEIGHTS.items():
        # Combine via noisy-OR / max-blended activation so co-occurring nuances reinforce slightly without exceeding 1.0
        best = 0.0
        rest_prod = 1.0
        for label_name, weight in subweights.items():
            p = max(0.0, min(1.0, float(probs_28.get(label_name, 0.0))))
            weighted = p * weight
            if weighted > best:
                best = weighted
            rest_prod *= (1.0 - weighted * 0.35)
        noisy_or = 1.0 - rest_prod
        # Blend max component + slight noisy-OR support, bounded to [0, 1]
        score = min(1.0, 0.78 * best + 0.22 * noisy_or)
        # Keep neutral gated only by actual neutral probability (not accidental low noise)
        if ek_cls == "neutral":
            score = max(0.0, min(1.0, float(probs_28.get("neutral", 0.0))))
        ekman_raw[ek_cls] = round(score, 4)

    total = sum(ekman_raw.values())
    if total <= 1e-6:
        ekman_norm = {k: (1.0 if k == "neutral" else 0.0) for k in EKMAN_7}
    else:
        ekman_norm = {k: round(ekman_raw[k] / total, 4) for k in EKMAN_7}

    return ekman_raw, ekman_norm
