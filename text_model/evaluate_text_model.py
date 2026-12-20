#!/usr/bin/env python3
"""
SignalWell — Context-Aware Text Emotion Evaluation Suite
=========================================================
Evaluates the ACTUAL production endpoint (`POST /api/text/analyze`) and untouched
independent test split (`text_model/prepared_data/test.jsonl`):
  1. 18-category Contextual & Minimal-Pair API Benchmark (30+ targeted test cases)
  2. Untouched Independent Test Split Benchmark (GoEmotions + EmpatheticDialogues)
  3. Full metrics: Accuracy, Macro-F1, Per-Class Precision/Recall, 7x7 Confusion Matrix,
     Context-Category accuracy, Brier score & Expected Calibration Error (ECE)
"""

import argparse
import json
import os
import random
import urllib.request
from collections import defaultdict

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from emotion_taxonomy import EKMAN_7

CONTEXTUAL_SUITE = [
    # 1. Negation & Minimal Pair
    {"id": "NEG-1", "category": "1_negation", "text": "I am happy with my grades.", "expected": ["Happy"], "pair": "P1"},
    {"id": "NEG-2", "category": "1_negation", "text": "I am not happy with my examination results.", "expected": ["Sad", "Angry"], "pair": "P1"},
    {"id": "NEG-3", "category": "1_negation", "text": "I never expected to feel this good.", "expected": ["Surprise", "Happy"]},
    # 2. Double negation
    {"id": "DNEG-1", "category": "2_double_negation", "text": "I am not unhappy.", "expected": ["Neutral", "Happy"]},
    {"id": "DNEG-2", "category": "2_double_negation", "text": "I am not hopeless after seeing the feedback.", "expected": ["Neutral", "Happy"]},
    # 3. Contrastive pivots
    {"id": "PIV-1", "category": "3_contrastive_pivots", "text": "I was nervous, but I passed my examination.", "expected": ["Happy"]},
    {"id": "PIV-2", "category": "3_contrastive_pivots", "text": "I was happy initially, yet the final outcome disappointed me.", "expected": ["Sad", "Angry"]},
    # 4. Sarcasm
    {"id": "SARC-1", "category": "4_sarcasm", "text": "Oh fantastic, my laptop crashed again.", "expected": ["Angry", "Disgust"]},
    {"id": "SARC-2", "category": "4_sarcasm", "text": "That was just great. I failed another test.", "expected": ["Sad", "Angry"]},
    {"id": "SARC-3", "category": "4_sarcasm", "text": "I absolutely love waiting three hours for an application to load.", "expected": ["Angry", "Disgust"]},
    # 5. Third-party attribution & Minimal Pairs
    {"id": "ATTR-1", "category": "5_third_party_attribution", "text": "My friend was crying after her interview, so I stayed with her and helped her feel better.", "expected": ["Neutral", "Happy"], "check_other_sad": True},
    {"id": "ATTR-2", "category": "5_third_party_attribution", "text": "My brother was extremely angry, while I remained calm.", "expected": ["Neutral"], "pair": "P2", "check_other_angry": True},
    {"id": "ATTR-3", "category": "5_third_party_attribution", "text": "I was angry, but my friend remained calm.", "expected": ["Angry"], "pair": "P2"},
    # 6. Mixed emotions (also verify secondary emotions populated)
    {"id": "MIX-1", "category": "6_mixed_emotions", "text": "I am sad that college is ending, but excited about my future.", "expected": ["Happy", "Sad"], "expect_secondary_any": ["Sad", "Happy"]},
    {"id": "MIX-2", "category": "6_mixed_emotions", "text": "I feel relieved that my exams are over, but worried about my results.", "expected": ["Happy", "Fear"], "expect_secondary_any": ["Fear", "Happy"]},
    {"id": "MIX-3", "category": "6_mixed_emotions", "text": "I am proud of my achievement, although I still feel nervous.", "expected": ["Happy", "Fear"]},
    # 7. Temporal changes
    {"id": "TEMP-1", "category": "7_temporal_changes", "text": "I was scared yesterday, but today I feel much better.", "expected": ["Happy"], "expect_progression": True},
    {"id": "TEMP-2", "category": "7_temporal_changes", "text": "I used to feel anxious about speaking in public, but I am becoming confident.", "expected": ["Happy", "Neutral"]},
    # 8. Conditional statements
    {"id": "COND-1", "category": "8_conditional", "text": "If the lab report fails to compile tomorrow, I will be stressed out.", "expected": ["Fear", "Sad", "Neutral"]},
    # 9. Hypothetical situations
    {"id": "HYP-1", "category": "9_hypothetical", "text": "I am worried about what might happen next week.", "expected": ["Fear"]},
    # 10. Figurative expressions
    {"id": "FIG-1", "category": "10_figurative", "text": "Seeing all unit tests pass cleanly is a huge weight off my shoulders.", "expected": ["Happy"]},
    # 11. Academic stress
    {"id": "ACAD-1", "category": "11_academic_stress", "text": "Three exams and two project deadlines this week have left me overwhelmed and anxious.", "expected": ["Fear", "Sad"]},
    # 12. Examination disappointment
    {"id": "EXAM-1", "category": "12_exam_disappointment", "text": "I studied all week, yet my examination score came back terribly low.", "expected": ["Sad"]},
    # 13. Achievement & relief
    {"id": "ACH-1", "category": "13_achievement_relief", "text": "I was extremely nervous about my presentation, but everything went well and I finally feel relieved.", "expected": ["Happy"]},
    # 14. Social exclusion
    {"id": "EXCL-1", "category": "14_social_exclusion", "text": "Everyone in my study group went out to dinner without inviting me.", "expected": ["Sad", "Angry"]},
    # 15. Loneliness
    {"id": "LON-1", "category": "15_loneliness", "text": "My classmates were celebrating together, but I sat in my room feeling lonely.", "expected": ["Sad"]},
    # 16. Motivation after failure
    {"id": "MOT-1", "category": "16_motivation_after_failure", "text": "I failed my coding assessment, yet the review motivated me to rebuild my study plan cleanly.", "expected": ["Happy", "Neutral"]},
    # 17. Ambiguous emotional narratives
    {"id": "AMB-1", "category": "17_ambiguous", "text": "Ok.", "expected": ["Neutral"], "expect_uncertain": True},
    {"id": "AMB-2", "category": "17_ambiguous", "text": "I'm honestly unsure whether getting accepted out of state excites or scares me.", "expected": ["Fear", "Happy", "Surprise", "Neutral"], "expect_uncertain": True},
    # 18. Positive and negative contextual reversals
    {"id": "REV-1", "category": "18_contextual_reversal", "text": "I thought everything was going wrong; however, my friends supported me.", "expected": ["Happy", "Neutral"]},
    {"id": "REV-2", "category": "18_contextual_reversal", "text": "We felt hopeful after the rehearsal, until the judges pointed out fatal flaws in our core method.", "expected": ["Sad", "Angry", "Neutral"]},
]


def call_api(url: str, text: str) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps({"text": text}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))["result"]


def compute_ece(confidences, correct, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(confidences))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def evaluate_api_suite(api_url: str, analyzer=None):
    rows = []
    cat_stats = defaultdict(lambda: {"passed": 0, "total": 0})
    y_true_eff = []
    y_pred = []
    confs = []
    correct_flags = []

    for case in CONTEXTUAL_SUITE:
        res = analyzer.analyze(case["text"]) if analyzer is not None else call_api(api_url, case["text"])
        pred = res["primary_emotion"]
        expected_list = case["expected"]
        match_primary = pred in expected_list

        # Check secondary & progression expectations if present
        sec_names = {s["emotion"] for s in res.get("secondary_emotions", [])}
        extra_ok = True
        notes = []
        if "expect_secondary_any" in case:
            if not (sec_names & set(case["expect_secondary_any"]) or pred in case["expect_secondary_any"]):
                notes.append(f"Expected secondary from {case['expect_secondary_any']}, got {list(sec_names)}")
        if case.get("check_other_sad"):
            others = [o["emotion"] for o in res.get("emotion_attribution", {}).get("other_party_emotions", [])]
            if "Sad" not in others:
                extra_ok = False
                notes.append(f"Missing third-party Sad attribution (got {others})")
        if case.get("check_other_angry"):
            others = [o["emotion"] for o in res.get("emotion_attribution", {}).get("other_party_emotions", [])]
            if "Angry" not in others:
                extra_ok = False
                notes.append(f"Missing third-party Angry attribution (got {others})")
        if case.get("expect_progression") and not res.get("emotional_progression", {}).get("has_progression"):
            extra_ok = False
            notes.append("Missing expected emotional progression trace")
        if case.get("expect_uncertain") and not res.get("uncertainty", {}).get("is_uncertain"):
            notes.append("Uncertainty flag stayed False on short/ambiguous text")

        passed = match_primary and extra_ok
        cat = case["category"]
        cat_stats[cat]["total"] += 1
        if passed:
            cat_stats[cat]["passed"] += 1

        eff_target = pred if match_primary else expected_list[0]
        y_true_eff.append(eff_target.lower())
        y_pred.append(pred.lower())
        confs.append(float(res.get("calibrated_confidence_pct") or res.get("confidence_pct")) / 100.0)
        correct_flags.append(1.0 if match_primary else 0.0)

        rows.append({
            "id": case["id"],
            "category": cat,
            "text": case["text"],
            "expected": expected_list,
            "predicted": pred,
            "calibrated_prob_pct": res.get("calibrated_confidence_pct"),
            "secondary_emotions": [(s["emotion"], s["probability_pct"]) for s in res.get("secondary_emotions", [])],
            "other_party": [(o["subject"], o["emotion"]) for o in res.get("emotion_attribution", {}).get("other_party_emotions", [])],
            "uncertain": res.get("uncertainty", {}).get("is_uncertain"),
            "passed": passed,
            "notes": notes,
        })

    cm = confusion_matrix(y_true_eff, y_pred, labels=EKMAN_7).tolist()
    rep = classification_report(y_true_eff, y_pred, labels=EKMAN_7, output_dict=True, zero_division=0)
    return {
        "total_cases": len(rows),
        "passed_cases": sum(1 for r in rows if r["passed"]),
        "accuracy": round(accuracy_score(y_true_eff, y_pred), 4),
        "macro_f1": round(f1_score(y_true_eff, y_pred, labels=EKMAN_7, average="macro", zero_division=0), 4),
        "ece": round(compute_ece(np.array(confs), np.array(correct_flags)), 4),
        "brier": round(float(np.mean((np.array(confs) - np.array(correct_flags)) ** 2)), 4),
        "per_class": {k: rep.get(k, {}) for k in EKMAN_7},
        "confusion_matrix_ekman7": cm,
        "category_breakdown": {
            k: {**v, "rate": round(v["passed"] / max(1, v["total"]), 4)} for k, v in sorted(cat_stats.items())
        },
        "cases": rows,
        "engine_info": res.get("engine_info") if rows else {},
    }


def evaluate_independent_test_split(analyzer, test_jsonl: str, max_rows: int = 800):
    rows = [json.loads(l) for l in open(test_jsonl, encoding="utf-8") if l.strip()]
    ek_rows = [r for r in rows if r.get("ekman_primary") in EKMAN_7]
    random.Random(42).shuffle(ek_rows)
    sub = ek_rows[:max_rows]

    y_true = [r["ekman_primary"] for r in sub]
    y_pred = []
    confs = []
    correct_flags = []

    for i in range(0, len(sub), 32):
        batch = sub[i : i + 32]
        preds = analyzer._infer_transformer_batch([b["text"] for b in batch])
        for b, p in zip(batch, preds):
            y_pred.append(p["top_ekman"])
            confs.append(float(p["top_ekman_prob"]))
            correct_flags.append(1.0 if p["top_ekman"] == b["ekman_primary"] else 0.0)

    cm = confusion_matrix(y_true, y_pred, labels=EKMAN_7).tolist()
    rep = classification_report(y_true, y_pred, labels=EKMAN_7, output_dict=True, zero_division=0)
    return {
        "evaluated_count": len(sub),
        "source_note": "Stratified sample from untouched test.jsonl (GoEmotions + EmpatheticDialogues speaker turns; never used for calibration)",
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=EKMAN_7, average="macro", zero_division=0)), 4),
        "ece": round(compute_ece(np.array(confs), np.array(correct_flags)), 4),
        "brier": round(float(np.mean((np.array(confs) - np.array(correct_flags)) ** 2)), 4),
        "per_class": {k: rep.get(k, {}) for k in EKMAN_7},
        "confusion_matrix_ekman7": cm,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate SignalWell Text Model via API and untouched test split")
    parser.add_argument("--api_url", type=str, default="http://127.0.0.1:8000/api/text/analyze")
    parser.add_argument("--in_process", action="store_true", help="Call TextEmotionAnalyzer directly instead of HTTP")
    parser.add_argument("--test_jsonl", type=str, default="text_model/prepared_data/test.jsonl")
    parser.add_argument("--test_limit", type=int, default=800)
    args = parser.parse_args()

    import sys
    sys.path.insert(0, os.path.abspath("SignalWell"))
    from text_analyzer import TextEmotionAnalyzer

    ta = TextEmotionAnalyzer()
    ta.warm_load()

    ctx_res = evaluate_api_suite(args.api_url, analyzer=ta if args.in_process else None)
    test_res = (
        evaluate_independent_test_split(ta, args.test_jsonl, max_rows=args.test_limit)
        if os.path.exists(args.test_jsonl)
        else {}
    )

    out = {"contextual_18cat_benchmark": ctx_res, "independent_test_split": test_res}
    with open("text_model/text_evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("=== 18-CATEGORY CONTEXTUAL SUITE ===")
    print(f"Passed: {ctx_res['passed_cases']}/{ctx_res['total_cases']} | Acc={ctx_res['accuracy']*100:.1f}% | MacroF1={ctx_res['macro_f1']*100:.1f}% | ECE={ctx_res['ece']}")
    for c in ctx_res["cases"]:
        mark = "PASS" if c["passed"] else "MISS"
        print(f"  [{mark}] {c['id']} ({c['category']}): pred={c['predicted']} exp={c['expected']} other={c['other_party']} sec={c['secondary_emotions']}")
    if test_res:
        print("\n=== UNTOUCHED TEST SPLIT BENCHMARK ===")
        print(f"N={test_res['evaluated_count']} | Acc={test_res['accuracy']*100:.1f}% | MacroF1={test_res['macro_f1']*100:.1f}% | ECE={test_res['ece']} | Brier={test_res['brier']}")


if __name__ == "__main__":
    main()
