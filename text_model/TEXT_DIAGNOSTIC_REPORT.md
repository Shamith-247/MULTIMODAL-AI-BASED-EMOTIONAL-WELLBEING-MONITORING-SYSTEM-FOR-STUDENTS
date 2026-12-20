# SignalWell Text Emotion Model — Diagnostic & Architecture Audit Report

**Audit Date:** 2026-12-16  
**Audited Scope:** `SignalWell/text_analyzer.py`, `text_model/situational_discourse_engine.js`, `text_model/text_pipeline.py`, `text_model/train_text_situational_model.py`, `text_model/configs/text_config.json`, `SignalWell/app/text_analysis.html`, `SignalWell/yolo_emotion_web_server.py`, `SignalWell/model_config.py`.

---

## 1. Executive Audit Findings

The audited production endpoint `POST /api/text/analyze` uses `TextEmotionAnalyzer` (`SignalWell/text_analyzer.py`), which executes a purely rule-based keyword-and-regex pipeline (`backend: "rule_discourse_engine"`, `transformer_weights_local: false`).

While the frontend and `text_model/README.md` previously framed the module around *Contrastive Situational Discourse* and optional `SamLowe/roberta-base-go_emotions` integration, inspection of the source files revealed **no neural inference and no runnable fine-tuning pipeline**:

1. `SignalWell/text_analyzer.py` computes 7-class scores via substring matching against `LEXICON`, hardcoded clause priors, regex checks, and fixed additive boosts (`probs["angry"] += 0.55`, `probs["sad"] *= 0.20`, etc.).
2. `text_model/situational_discourse_engine.js` mirrors the identical rule engine in JavaScript.
3. `text_model/text_pipeline.py` runs a 4-branch regex `if/elif/else` script (`is_sarcasm`, `is_relief`, `is_other`, `neutral`) returning static confidence values (`0.88`, `0.92`, `0.82`, `0.75`).
4. `text_model/train_text_situational_model.py` only parses arguments and calls `AutoTokenizer.from_pretrained(...)` + `AutoModelForSequenceClassification.from_pretrained(...)` without loading any dataset, mapping labels, training, calibrating, or saving a checkpoint.
5. `SignalWell/yolo_emotion_web_server.py` (line 216) and `SignalWell/model_config.py` (line 265) hardcode `transformer_weights_local: False` rather than inspecting live loaded model weights.

---

## 2. Specific Root Causes of Contextual Misclassification

| Failure Mode | Exact Code Root Cause | Observed Failure Example |
|---|---|---|
| **Substring Keyword Traps & Double-Negation Breakdown** | `text_analyzer.py` line 136 checks `if w in lower` without word boundaries, then applies clause-wide negation inversion whenever `NEGATION_REGEX` appears anywhere in the clause (`happy` -> `sad +0.35`, `sad` -> `neutral +0.25, happy +0.15`). | `"I am not unhappy."` contains substring `"happy"` inside `"unhappy"` and `"not"` anywhere in the clause, falsely triggering `sad += 0.35` instead of positive/mildly positive composure. `"I never expected to feel this good."` triggers `has_negation=True` (`"never"`) even though `"never expected"` amplifies surprise/joy rather than negating happiness. |
| **Brittle Pivot Over-Generalization (`25% / 75%`)** | `split_discourse` matches only the *last* match in `PIVOT_REGEX` and unconditionally mixes `0.25 * premise + 0.75 * resolution`. Concessive triggers like `although` and `even though` reverse clause priority depending on clause position. | `"I am proud of my achievement, although I still feel nervous."` drops the main achievement clause (`proud -> 25%`) while letting `"never..."` / `"nervous"` dominate at `75%`, suppressing mixed emotions into a single forced label. |
| **Third-Party Attribution Blindness Outside Fixed Regexes** | `OTHER_ATTRIBUTION_REGEX` only matches specific `(my friend\|roommate\|sister\|brother\|they\|she\|he\|everyone) (was\|were\|started\|kept) (crying\|cried\|sobbing\|screaming\|furious\|panicking\|freaking out)`. Any other third-person verb, tense, noun phrase (`"my classmate"`, `"Rachel"`, `"the customer"`), or passive structure falls through to self-attribution. | `"My friend was sad and crying after her interview, so I listened and supported her."` misses `CARING_TRIGGERS` unless exact phrasing (`"stayed with her"`, `"held her hand"`) appears, falsely attributing the friend's `sad` / `disappointed` state to the author. |
| **Narrow Hardcoded Sarcasm & Figurative Matching** | Sarcasm requires exact phrase match from 6 triggers (`SARCASM_TRIGGERS`) co-occurring with 8 words (`CATASTROPHE_WORDS`). | Everyday sarcasm such as `"That was just great. I bombed the quiz too."` or `"I absolutely love waiting three hours for an app to load."` fails to trigger sarcasm, letting `"love"` / `"great"` score as `Happy`. |
| **Single-Label Softmax Masking Mixed Emotions** | Normalizing heuristic scores (`v / sum`) forces all 7 categories to compete zero-sum and labels `max(probs) * 100` as `"confidence_pct"`, even on empty-lexicon or ambiguous sentences (where uniform/prior bias yields arbitrary winners). | `"I am sad that college is ending, but excited about my future."` suppresses `sad` to keep scores summing to 100%, rather than reporting `Happy`/`Excitement` alongside secondary `Sadness` with multi-label scores. |
| **Missing Temporal & Hypothetical Scoping** | No differentiation between past tense (`"I used to feel anxious"`), present (`"today I feel calm"`), and hypothetical/conditional (`"If this fails, I'd panic"`). | Historical distress phrases inflate present stress and fear scores identically to active present-tense distress. |
| **Uncalibrated Heuristic Stress & Clinical Risk Framing** | `stress_index` sums heuristic class probabilities (`angry*40 + fear*40 + sad*30`) cleanly disguised as `0–100%` alongside `confidence_pct`. Needs explicit non-clinical estimate disclaimers and uncertainty flagging on low-confidence/contradictory inputs. | Low-signal inputs produce misleadingly structured numeric percentages instead of explicit `Uncertain / Ambiguous` signals. |

---

## 3. Target Contextual NLP Architecture

To replace heuristic keyword domination with genuine contextual comprehension while maintaining structured reasoning for narrative attribution, temporal perspective, and explainability:

1. **Multi-Label Contextual Transformer Stage (`RoBERTa` / `DeBERTa`):**
   - **Pretrained Base Inspected:** `SamLowe/roberta-base-go_emotions` (`RobertaForSequenceClassification`, 28 labels from GoEmotions with independent sigmoid probabilities, MIT license, `model_max_length=512`, English).
   - **Verified Label Taxonomy Mapping:** Explicitly maps the 28 granular emotions into SignalWell's 7 primary classes (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`) while tracking non-Ekman/secondary states (`caring`, `confusion`, `curiosity`, `desire`, `realization`) separately instead of blindly collapsing unrelated categories.
   - **Custom Fine-Tuning Candidate Path (`models/text_context_v1/`):** Colab GPU fine-tuning on **GoEmotions** + **EmpatheticDialogues** + **adversarial minimal-pair contextual set** with group/conversation-level leakage prevention and validation-only temperature scaling.
2. **Clause-Level Contextual Discourse & Attribution Layer (Hybrid Reasoning):**
   - Segments multi-clause narratives into clauses (`sentence`, `contrastive pivot`, `concessive subordination`).
   - Classifies each clause's **subject owner** (`author`, `other_person`, `quoted_speaker`, `ambiguous`), **temporal frame** (`past`, `present`, `future_concern`, `hypothetical`), **negation scope**, and **irony/incongruity cues**.
   - Runs **batch Transformer inference** on `[full_text, premise/author_clauses, third_party_clauses]` in a single fast forward pass so third-person emotions (`Friend: Sad`) are preserved and reported separately while **Author Perspective** anchors the primary self-report estimate.
   - **Anti-Override Safeguard:** Discourse signals modulate clause aggregation when genuine attribution/temporal/sarcastic separation is detected, and trigger explicit **Uncertainty Flags** whenever Transformer confidence is low, margin is narrow, or clause signals strongly contradict without clear resolution—never blindly overriding high-confidence Transformer semantics with keyword boosts.
3. **Production Runtime Architecture (`SignalWell/text_analyzer.py`):**
   - Thread-safe singleton initialization (`get_text_analyzer()`).
   - Loads `models/text_context_v1/` (fine-tuned ONNX/PyTorch checkpoint) if present, else verified local `models/text_roberta_goemotions/` (`SamLowe/roberta-base-go_emotions` ONNX/PyTorch), else explicit `rule_discourse_engine_fallback` — always reporting exact loaded artifact paths and training provenance honestly in `engine_info` and `/api/registry`.
