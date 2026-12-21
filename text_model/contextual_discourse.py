"""
SignalWell — Context-Aware Clause Segmentation, Attribution, Temporal & Irony Parser
===================================================================================
Works alongside the RoBERTa / DeBERTa Transformer model to provide:
  1. Multi-sentence & discourse-pivot segmentation (including pre-posed concessions
     like "Although A, B" as well as "A, but B", "A; however, B", "A, so B").
  2. Clause-level subject attribution:
     author | other_person | quoted_speaker | ambiguous
  3. Temporal & conditional scoping:
     present | past | future_concern | hypothetical
  4. Negation scope extraction for explainability without blind polarity flipping.
  5. General evaluative incongruity extraction (split spans for sarcasm/irony check).
"""

import re
from typing import Dict, List, Optional

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'\u201c])|;\s+(?=[A-Za-z\"'\u201c])|\n+")
QUOTE_SPAN_RE = re.compile(r'["\u201c]([^"\u201d]{4,})["\u201d]')

CONTRASTIVE_CONNECTOR_RE = re.compile(
    r"(?:,\s*|;\s*|\s+)\b(but|however|yet|nevertheless|nonetheless|even though|although|though|while|whereas|on the other hand|despite that|until)\b\s*,?\s*|[,;]\s*\b(still)\b\s*,?\s*",
    re.IGNORECASE,
)
PREPOSED_CONCESSION_RE = re.compile(
    r"^\s*(although|even though|though|while|whereas|despite)\b([^,]{4,}),\s*(.+)$",
    re.IGNORECASE,
)
CAUSAL_RESULT_RE = re.compile(
    r"(?:[,;]\s*\b(so)\b|(?:,\s*|\s+)\b(therefore|thus|because|and i|and now)\b)\s+",
    re.IGNORECASE,
)

# First-person / author anchors
AUTHOR_SUBJECT_RE = re.compile(
    r"\b(i|i'm|im|i've|ive|i'd|id|i'll|ill|we|we're|we've|our|my stomach|my heart|my chest|my mind|i feel|i felt|i am|i was|i remain|i remained)\b",
    re.IGNORECASE,
)
AUTHOR_EXPERIENCER_ME_RE = re.compile(
    r"\b(?:supported|helped|comforted|cheered|reassured|encouraged|trusted|left|excluded|ignored|inviting|blamed|rejected|told)\s+(?:me|us)\b|\b(?:without|for|by)\s+\w+ing\s+(?:me|us)\b",
    re.IGNORECASE,
)
AUTHOR_SELF_FEEL_RE = re.compile(
    r"\b(i|i'm|i am|i was|i felt|i feel|i became|i remained|i stay|i stayed|i tried|i spent|i cannot|i can't|i never expected|i don't think|i keep|i'm worried|my friend|my chest)\b",
    re.IGNORECASE,
)

# Explicit third-party noun phrases / pronouns
OTHER_SUBJECT_START_RE = re.compile(
    r"^\s*(?:my|the|her|his|their|a|an)?\s*(friend|friends|roommate|sister|brother|mother|mom|father|dad|parents|partner|girlfriend|boyfriend|classmate|classmates|professor|teacher|boss|coworker|colleague|she|he|they|everyone|somebody|someone|nobody)\b",
    re.IGNORECASE,
)
REPORTED_SPEECH_RE = re.compile(
    r"\b(said|told me|told us|asked me|yelled|screamed|whispered|wrote|posted|texted)\b",
    re.IGNORECASE,
)

PAST_TIME_RE = re.compile(
    r"\b(yesterday|last week|last month|last night|earlier|used to|back then|initially|at first|previously|once)\b",
    re.IGNORECASE,
)
PRESENT_ANCHOR_RE = re.compile(
    r"\b(today|now|right now|finally|at last|currently|becoming|anymore|these days|at the moment|lately)\b",
    re.IGNORECASE,
)
FUTURE_CONCERN_RE = re.compile(
    r"\b(tomorrow|next week|next month|upcoming|going to|about to|might happen|could happen|what might)\b",
    re.IGNORECASE,
)
HYPOTHETICAL_RE = re.compile(
    r"^\s*(if|suppose|assuming|unless|in case|what if)\b|\b(would have|would feel|might have|could have)\b",
    re.IGNORECASE,
)
NEGATION_PHRASE_RE = re.compile(
    r"\b(not\s+\w+|never\s+\w+|no longer\s+\w+|don't\s+\w+|didn't\s+\w+|can't\s+\w+|cannot\s+\w+|hardly\s+\w+|nothing\s+\w+|neither\s+\w+)\b",
    re.IGNORECASE,
)

# Positive praise / hyperbole openers that often invert when paired with an adverse event or unwanted burden
POSITIVE_PRAISE_PREFIX_RE = re.compile(
    r"^\s*(?:oh\s+|how\s+)?(just what i needed|fantastic|wonderful|awesome|great|just great|brilliant|lovely|wow|amazing|what a joy|what a lovely day|truly the highlight|i absolutely love|i just love)\b[,!.\s]*(.+)$",
    re.IGNORECASE,
)
ADVERSE_OUTCOME_CUE_RE = re.compile(
    r"\b(crash(?:ed|ing)?|blue-screened|fail(?:ed|ing)?|bombed|broke(?:n)?|deleted|lost|corrupted|rejected|ruined|wrecked|waiting\s+\w*\s*hours?|stuck|late|missed|left\s+\w*\s*early|again|flat tire|broke down|error|bug|freezing|froze|another\s+(?:assignment|exam|examination|8\s*am\s*class|class|test|quiz|deadline|meeting|problem|rejection)|due\s+(?:tomorrow|today|tonight|soon)|during\s+submission)\b",
    re.IGNORECASE,
)


def classify_subject_owner(clause_text: str) -> Dict[str, Optional[str]]:
    """Determines whether a clause describes the Author, Other Person, Quoted Speaker, or Ambiguous."""
    text = clause_text.strip()
    if QUOTE_SPAN_RE.fullmatch(text):
        return {"owner": "quoted_speaker", "label": "Quoted statement"}

    # Check if clause explicitly starts with or centers on a third person and lacks self-state verbs
    other_m = OTHER_SUBJECT_START_RE.search(text)
    if REPORTED_SPEECH_RE.search(text) and QUOTE_SPAN_RE.search(text):
        return {"owner": "quoted_speaker", "label": "Quoted / reported speech"}

    has_i_subject = bool(re.search(r"^\s*(?:and|so|yet|but|while|though|until)?\s*(?:i|i'm|i've|i'd|we|we're|my heart|my stomach)\b", text, re.I))
    has_other_start = bool(other_m)

    # Clauses describing relational actions toward the author ("my friends supported me", "without inviting me") reflect author impact
    if AUTHOR_EXPERIENCER_ME_RE.search(text):
        return {"owner": "author", "label": "Author (relational experience)"}

    if has_other_start and not has_i_subject:
        # Check if clause contains first-person emotional reaction about other ("my brother was angry, while I remained calm" is split; "I felt worried about her" starts with I)
        subj = other_m.group(1).lower()
        return {"owner": "other_person", "label": subj}

    if AUTHOR_SUBJECT_RE.search(text):
        return {"owner": "author", "label": "Author"}

    if has_other_start:
        return {"owner": "other_person", "label": other_m.group(1).lower()}

    # First-person narratives often omit 'I' in coordinated predicate clauses ("stayed with her", "helped her feel better", "sold out before I...")
    if re.search(r"\b(helped|stayed with|listened|made dinner|comforted|tried to support)\b", text, re.I):
        return {"owner": "author", "label": "Author"}

    return {"owner": "author" if len(text.split()) >= 3 else "ambiguous", "label": "Author (inferred)" if len(text.split()) >= 3 else "Ambiguous"}


def classify_temporal_and_modality(clause_text: str) -> Dict[str, object]:
    """Tags temporal frame (past / present / future_concern) and conditionality."""
    lower = clause_text.lower()
    is_hypothetical = bool(HYPOTHETICAL_RE.search(lower))
    has_present = bool(PRESENT_ANCHOR_RE.search(lower))
    has_past = bool(PAST_TIME_RE.search(lower)) or bool(
        re.search(r"\b(was|were|used to be|had been|felt|thought)\b", lower)
        and not re.search(r"\b(am|feel|feels|currently|today|now)\b", lower)
    )
    has_future = bool(FUTURE_CONCERN_RE.search(lower))

    # Present feeling about a future possibility ("I am worried about what might happen next week") is PRESENT worry!
    if re.search(r"\b(i am|i'm|feel|feeling)\s+\w*\s*(worried|anxious|excited|nervous|scared|hopeful)\b", lower) and has_future:
        frame = "present"
        horizon = "future_oriented_present"
    elif is_hypothetical and not re.search(r"\b(i am|i feel|right now)\b", lower):
        frame = "hypothetical"
        horizon = "conditional"
    elif has_present:
        frame = "present"
        horizon = "current"
    elif has_past:
        frame = "past"
        horizon = "prior_context"
    elif has_future:
        frame = "future_concern"
        horizon = "upcoming"
    else:
        frame = "present"
        horizon = "current"

    return {
        "temporal_frame": frame,
        "horizon": horizon,
        "is_hypothetical": is_hypothetical,
    }


def segment_narrative(raw_text: str) -> Dict[str, object]:
    """
    Decomposes an arbitrary multi-sentence paragraph into semantic clauses,
    preserving pivots, causal transitions, quotes, negation phrases, and
    potential evaluative incongruity spans.
    """
    text = (raw_text or "").strip()
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if not sentences:
        sentences = [text]

    clauses = []
    pivots_found = []
    sarcasm_candidates = []

    clause_idx = 0
    for sent_idx, sent in enumerate(sentences):
        leading_conn = None
        m_lead = re.match(r"^(however|yet|but|nevertheless|nonetheless|still)\b[,:\s]+(.+)$", sent, re.I)
        if m_lead and sent_idx > 0:
            leading_conn = m_lead.group(1).strip()
            pivots_found.append(leading_conn)
            sent = m_lead.group(2).strip()

        # Inspect pre-posed concession first: "Although A, B"
        m_pre = PREPOSED_CONCESSION_RE.match(sent)
        if m_pre:
            conn = m_pre.group(1).strip()
            sub_clause = m_pre.group(2).strip()
            main_clause = m_pre.group(3).strip()
            pivots_found.append(conn)
            raw_parts = [
                (sub_clause, "concessive_premise", conn),
                (main_clause, "main_resolution", conn),
            ]
        else:
            # Split along mid-sentence contrastive pivots (", but ", "; however, ", ", yet ", " while ")
            parts = []
            last_end = 0
            saw_pivot = False
            for m in CONTRASTIVE_CONNECTOR_RE.finditer(sent):
                conn_word = (m.group(1) or m.group(2) or "").strip()
                seg = sent[last_end:m.start()].strip(" ,;")
                if seg:
                    parts.append((seg, "premise" if not parts else "transition", conn_word))
                pivots_found.append(conn_word)
                last_end = m.end()
                saw_pivot = True
            tail = sent[last_end:].strip(" ,;")
            if saw_pivot and tail:
                res_role = "reversal_outcome" if pivots_found[-1].lower() == "until" else "resolution"
                parts.append((tail, res_role, pivots_found[-1]))
            elif not saw_pivot:
                # Split causal clause transitions when subject switches between Author and Other Person
                # (e.g. "My friend was crying..., so I stayed..." OR "I was angry because my friend failed")
                m_causal = CAUSAL_RESULT_RE.search(sent)
                if m_causal:
                    c1 = sent[:m_causal.start()].strip(" ,;")
                    c2 = sent[m_causal.end():].strip(" ,;")
                    if c1 and c2:
                        o1 = classify_subject_owner(c1)["owner"]
                        o2 = classify_subject_owner(c2)["owner"]
                        if o1 != o2:
                            role1 = "context_trigger" if o1 == "other_person" else "author_reaction"
                            role2 = "author_response" if o2 == "author" else "other_context"
                            conn_c = (m_causal.group(1) or m_causal.group(2) or "").strip()
                            parts.append((c1, role1, conn_c))
                            parts.append((c2, role2, conn_c))
                if not parts:
                    parts.append((sent, "statement", None))
            raw_parts = parts

        for seg_text, disc_role, connector in raw_parts:
            if not seg_text:
                continue
            subj_info = classify_subject_owner(seg_text)
            temp_info = classify_temporal_and_modality(seg_text)
            negs = NEGATION_PHRASE_RE.findall(seg_text)

            # Check intra-clause sarcasm split ("Oh fantastic, my laptop crashed again" or "I absolutely love waiting...")
            m_pos = POSITIVE_PRAISE_PREFIX_RE.match(seg_text)
            sarc_split = None
            if m_pos:
                praise_span = m_pos.group(1).strip()
                event_span = m_pos.group(2).strip()
                if event_span:
                    sarc_split = {
                        "clause_idx": clause_idx,
                        "praise_span": praise_span,
                        "event_span": event_span,
                        "has_adverse_cue": bool(ADVERSE_OUTCOME_CUE_RE.search(event_span)),
                    }
                    sarcasm_candidates.append(sarc_split)

            # Ellipsis subject restoration ONLY for model context clarity (verbatim text stays unmodified)
            inf_text = seg_text
            if subj_info["owner"] == "author" and disc_role in ("resolution", "reversal_outcome", "main_resolution", "author_response", "transition"):
                if re.match(r"^(worried|anxious|nervous|scared|terrified|excited|relieved|proud|sad|disappointed|frustrated|angry|confused|unsure|hopeful|grateful|overwhelmed|ashamed|lonely|hurt|ready|not\s+(?:happy|sad|ready|sure))\b", seg_text, re.I):
                    inf_text = f"I am {seg_text}"
                elif re.match(r"^(still\s+(?:feel|worried|nervous|anxious|scared)|feel\b|stayed\b|helped\b|tried\b|spent\b)", seg_text, re.I):
                    inf_text = f"I {seg_text}"

            clauses.append({
                "index": clause_idx,
                "sentence_index": sent_idx,
                "text": seg_text,
                "inference_text": inf_text,
                "role": disc_role,
                "connector": connector,
                "owner": subj_info["owner"],
                "owner_label": subj_info["label"],
                "temporal_frame": temp_info["temporal_frame"],
                "horizon": temp_info["horizon"],
                "is_hypothetical": temp_info["is_hypothetical"],
                "negations": negs,
                "has_adverse_cue": bool(ADVERSE_OUTCOME_CUE_RE.search(seg_text)),
            })
            clause_idx += 1

    # Also check cross-sentence sarcasm: short praise sentence followed by adverse sentence ("That was just great. I failed another test.")
    for i in range(len(clauses) - 1):
        c_cur, c_nxt = clauses[i], clauses[i + 1]
        if (
            len(c_cur["text"].split()) <= 7
            and re.search(r"\b(great|fantastic|wonderful|awesome|brilliant|lovely|perfect|amazing)\b", c_cur["text"], re.I)
            and c_nxt["has_adverse_cue"]
        ):
            sarcasm_candidates.append({
                "clause_idx": i,
                "praise_span": c_cur["text"],
                "event_span": c_nxt["text"],
                "has_adverse_cue": True,
                "cross_clause": True,
            })

    return {
        "sentences": sentences,
        "clauses": clauses,
        "has_pivot": bool(pivots_found),
        "pivots": pivots_found,
        "sarcasm_candidates": sarcasm_candidates,
        "all_negations": [n for c in clauses for n in c["negations"]],
    }
