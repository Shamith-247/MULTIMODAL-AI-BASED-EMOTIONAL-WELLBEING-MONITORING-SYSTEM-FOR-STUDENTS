"""
SignalWell — Grounded Contextual Explanation & Supportive Response Generator
============================================================================
Produces two distinct sections directly from actual input evidence and model scores:
  1. "Understanding Your Message": transparent non-diagnostic explanation of why
     the model reached its estimate (contexts, slang, progression, attribution).
  2. "A Thought for You": relevant, natural, supportive remark, positive appreciation
     (only when genuinely positive/earned), mixed-emotion validation, or neutral reply.
"""

import re
from typing import Dict, List


def generate_explanation_and_response(
    text: str,
    primary_emotion: str,
    calibrated_prob_pct: float,
    secondary_emotions: List[dict],
    fine_grained_emotions: List[dict],
    context_info: dict,
    slang_info: dict,
    attribution: dict,
    progression: dict,
    uncertainty: dict,
    crisis_triggered: bool,
    supporting_evidence: List[dict],
    is_sarcastic: bool = False,
) -> Dict[str, object]:
    lower = (text or "").lower()
    contexts = context_info.get("contexts_detected", [])
    cues = context_info.get("situation_cues", [])
    top_sem = context_info.get("top_semantic_situation")
    slang_items = slang_info.get("detected_slang", [])
    subj = attribution.get("primary_subject", "author")
    others = attribution.get("other_party_emotions", [])

    # 1. Build grounded "Understanding Your Message" explanation (never claims internal certainty)
    parts = []
    if subj == "other_person" and others:
        o = others[0]
        parts.append(
            f"Your message appears to describe {o['subject']}'s {o['emotion'].lower()} reaction rather than explicitly stating your own personal mood."
        )
    elif subj == "quoted_speaker":
        parts.append(
            f"The primary affective tone ({primary_emotion}) comes from quoted or reported speech rather than a direct first-person statement."
        )
    elif is_sarcastic:
        parts.append(
            f"Your message pairs outwardly positive wording with an unwanted setback or burden, which suggests ironic frustration ({primary_emotion})."
        )
    elif progression.get("has_progression") and progression.get("starting_context") and progression.get("current_context"):
        s_emo = progression["starting_context"]["emotion"]
        c_emo = progression["current_context"]["emotion"]
        tp = progression.get("turning_point") or "shift"
        if s_emo != c_emo:
            parts.append(
                f"Your message suggests an emotional shift from earlier {s_emo} across '{tp}' toward {c_emo}."
            )
        else:
            parts.append(
                f"Your message suggests {primary_emotion} across connected clauses (with '{tp}' shaping the contrast)."
            )
    elif secondary_emotions:
        sec_names = ", ".join(s["emotion"] for s in secondary_emotions[:2])
        parts.append(
            f"Your message suggests a mixed emotional context led by {primary_emotion}, alongside notable signals of {sec_names}."
        )
    elif uncertainty.get("is_uncertain") and primary_emotion == "Neutral":
        parts.append(
            "Your message looks informational or still unfolding without strong emotional cues, so SignalWell avoids forcing a definitive mood label."
        )
    else:
        parts.append(
            f"Based on the phrasing and surrounding situation, your message may be expressing {primary_emotion}"
            + (f" ({fine_grained_emotions[0]['label']})" if fine_grained_emotions else "")
            + f" ({calibrated_prob_pct}% model signal)."
        )

    if contexts:
        parts.append(f"Identified context: {', '.join(contexts[:3])}.")
    if slang_items:
        slang_desc = ", ".join(f"'{s['phrase']}' ({s['meaning']})" for s in slang_items[:2])
        parts.append(f"Informal language interpreted in context: {slang_desc}.")
    elif cues:
        parts.append(f"Situational pattern noted: {', '.join(cues[:2])}.")

    explanation = " ".join(parts)

    # 2. Build natural, non-generic "A Thought for You" (appreciation / support / mixed / neutral / crisis)
    if crisis_triggered:
        thought = {
            "type": "crisis_support",
            "title": "Immediate Support Matters",
            "message": (
                "If things feel overwhelming or unsafe right now, you do not have to carry it alone. "
                "Please consider reaching out to a trusted friend, family member, campus counselor, or local support helpline (such as 988 or local emergency services)."
            ),
            "is_positive_moment": False,
        }
        return {"understanding_summary": explanation, "thought_for_you": thought}

    if subj == "other_person" and not secondary_emotions and primary_emotion in ("Angry", "Sad", "Fear"):
        thought = {
            "type": "empathy_observation",
            "title": "Supporting Others Takes Energy",
            "message": (
                "Notice when someone close to you is having a hard time, it can indirectly weigh on your day too. "
                "Check in with how you are feeling separately as well."
            ),
            "is_positive_moment": False,
        }
        return {"understanding_summary": explanation, "thought_for_you": thought}

    sec_keys = {s["key"] for s in secondary_emotions}
    fg_keys = {g["key"] for g in fine_grained_emotions}

    # Mixed Emotions explicitly validated
    if (
        len(secondary_emotions) >= 1
        and ((primary_emotion == "Happy" and bool(sec_keys & {"sad", "fear", "angry"})) or (primary_emotion in ("Sad", "Fear") and "happy" in sec_keys))
    ):
        thought = {
            "type": "mixed_validation",
            "title": "Holding Two Feelings at Once",
            "message": (
                "It is completely natural for positive appreciation and uncertainty, worry, or sadness to exist together—such as feeling proud while nervous, or happy for a friend while uncertain about your own path."
            ),
            "is_positive_moment": primary_emotion == "Happy",
        }
        return {"understanding_summary": explanation, "thought_for_you": thought}

    # Happiness Sharing & Appreciation Moments (STRICTLY when genuinely Happy/Surprise-positive)
    if primary_emotion == "Happy":
        if re.search(r"\b(understood|figured out|recursion|concept|solved|debugged)\b", lower):
            msg = "That is a satisfying breakthrough! Challenging concepts and bugs take real persistence, and working through them deserves credit."
            title = "Learning Breakthrough"
        elif re.search(r"\b(streak|consistent|consistency|30-day|habit|days straight)\b", lower):
            msg = "Maintaining consistent effort over time takes genuine discipline—that steady progress is worth celebrating."
            title = "Consistent Progress"
        elif re.search(r"\b(internship|job offer|placed|selected|accepted|offer letter|promotion)\b", lower):
            msg = "Congratulations! That is an exciting milestone, and the preparation behind it is worth appreciating."
            title = "Milestone Worth Celebrating"
        elif re.search(r"\b(helped my friend|stayed with|listened|comforted|supported)\b", lower):
            msg = "That was genuinely thoughtful of you. Supporting someone else through a tough moment makes a real difference."
            title = "Meaningful Kindness"
        elif re.search(r"\b(family|friends|favourite food|favorite food|peaceful|enjoyed|own savings|bought something)\b", lower):
            msg = "It is lovely that you could enjoy that moment—simple everyday wins and good time with people who matter go a long way."
            title = "Moments Worth Appreciating"
        elif re.search(r"\b(completed|finished|project|deployed|passed|cleared|presentation|viva|confident)\b", lower):
            msg = "Well done seeing that through! Pushing past tough preparation into completion is an accomplishment worth recognizing."
            title = "Effort & Achievement"
        else:
            msg = "Glad to hear something went well for you—taking a brief pause to notice positive moments helps build resilience."
            title = "Positive Moment"
        thought = {
            "type": "appreciation",
            "title": title,
            "message": msg,
            "is_positive_moment": True,
        }
        return {"understanding_summary": explanation, "thought_for_you": thought}

    # Supportive Suggestions tailored to context + affective pattern
    if primary_emotion == "Fear" or "Stress" in context_info.get("situation_cues", []) or "nervousness" in fg_keys:
        if re.search(r"\b(exam|exams|test|viva|assignment|deadline|haven't studied|not prepared|syllabus|backlog|kt)\b", lower):
            msg = "That sounds like a heavy load right now. Pick the highest-weight topic or smallest concrete step first, work in short focused blocks, and take brief breaks to reset."
        elif re.search(r"\b(cannot bring myself|procrastinat|opening my laptop|stuck|lost)\b", lower):
            msg = "When a task feels overwhelming, starting is often the hardest part. Try committing to just 10 low-pressure minutes on one small piece rather than the whole workload."
        elif re.search(r"\b(parents|disappoint|placement|interview)\b", lower):
            msg = "Feeling pressure to meet high expectations is very common for students. Focus on the preparation steps within your control today rather than carrying the entire outcome all at once."
        else:
            msg = "Notice what feels most uncertain right now, and break it down into one manageable next action you can handle today."
        thought = {"type": "support", "title": "Steadying the Next Step", "message": msg, "is_positive_moment": False}

    elif primary_emotion == "Sad":
        if re.search(r"\b(worked hard|studied|prepared|marks|lower than expected|failed|couldn't clear|disappoint|fumbled|rejected)\b", lower):
            msg = "It is understandable to feel let down when outcomes do not reflect the effort you invested. One assessment or rejection does not define your capability or long-term growth."
        elif re.search(r"\b(left out|nobody|exclude|belong|alone|lonely|homesick|miss home|staying in my room|roommate)\b", lower):
            msg = "Feeling disconnected or missing home can be heavy. When you feel ready, a short message or low-pressure conversation with one trusted friend or family member can help."
        elif re.search(r"\b(exhausting|drained|burnout|tired|barely surviving|empty)\b", lower):
            msg = "Running on empty makes everything feel heavier than usual. Real rest and stepping away briefly from constant academic pressure can help your energy recover."
        else:
            msg = "It makes sense to pause when things feel heavy. Be gentle with yourself and give yourself space to process the setback."
        thought = {"type": "support", "title": "A Grounded Reminder", "message": msg, "is_positive_moment": False}

    elif primary_emotion in ("Angry", "Disgust"):
        if is_sarcastic:
            msg = "Back-to-back hassles and unexpected disruptions are genuinely irritating. Stepping away for a few minutes before tackling the next fix can help clear frustration."
        else:
            msg = "Frustration often signals crossed boundaries or repeated delays. Once the initial spike cools down, decide what practical adjustment helps protect your time."
        thought = {"type": "support", "title": "Working Through Frustration", "message": msg, "is_positive_moment": False}

    elif primary_emotion == "Surprise":
        thought = {
            "type": "neutral_acknowledgement",
            "title": "Unexpected Turn",
            "message": "Unexpected shifts take a moment to absorb—give yourself a minute to take in what changed before deciding your next move.",
            "is_positive_moment": False,
        }

    else:
        # Neutral / Routine / Pending Outcome — calm acknowledgement, never manufactured excitement
        if top_sem and top_sem.get("id") == "pending_result_uncertainty":
            msg = "Waiting before checking an outcome can bring quiet suspense. Take your time opening it when you feel settled."
        else:
            msg = "Sounds like a steady everyday update. Thanks for checking in and taking a moment to reflect on your day."
        thought = {"type": "neutral_acknowledgement", "title": "Checking In", "message": msg, "is_positive_moment": False}

    return {"understanding_summary": explanation, "thought_for_you": thought}
