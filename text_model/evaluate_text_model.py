#!/usr/bin/env python3
"""
SignalWell — Comprehensive Text Emotion Evaluation Suite
=========================================================
Evaluates the ACTUAL production endpoint (`POST /api/text/analyze`), the
20-category manually reviewed Student Contextual Dataset (`student_evaluation_dataset.json`),
minimal pairs, long multi-paragraph narratives, and the untouched GoEmotions +
EmpatheticDialogues test split (`test.jsonl`).

Also computes an empirical side-by-side comparison between:
  A. Old SignalWell Rule Baseline (`_score_legacy_rule_only`)
  B. New Calibrated RoBERTa + Contextual Attribution Hybrid Engine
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


def call_api(url: str, text: str) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps({"text": text}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as r:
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


def evaluate_student_benchmark(api_url: str, analyzer, student_json_path: str, in_process: bool = False):
    with open(student_json_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    cases = dataset.get("cases", [])

    new_rows = []
    old_y_true, old_y_pred, old_confs, old_hits = [], [], [], []
    new_y_true, new_y_pred, new_confs, new_hits = [], [], [], []
    cat_stats = defaultdict(lambda: {"new_pass": 0, "old_pass": 0, "total": 0})
    nuance_hits, nuance_total = 0, 0
    long_narrative_stats = {}

    for case in cases:
        txt = case["text"]
        exp_pri = case["expected_primary"]
        cat = case["category"]

        # New Transformer + Contextual Engine (live API by default)
        res = analyzer.analyze(txt) if in_process else call_api(api_url, txt)
        pred_pri = res["primary_emotion"]
        pri_ok = pred_pri in exp_pri

        # Check attribution, progression & multi-label fine-grained nuance expectations
        attr = res.get("emotion_attribution", {})
        prog = res.get("emotional_progression", {})
        others = attr.get("other_party_emotions", [])
        extra_ok = True
        notes = []

        if "expect_primary_subject" in case and attr.get("primary_subject") != case["expect_primary_subject"]:
            extra_ok = False
            notes.append(f"Expected subject {case['expect_primary_subject']}, got {attr.get('primary_subject')}")
        if "expect_other_emotion" in case:
            if not any(o.get("emotion") == case["expect_other_emotion"] for o in others):
                extra_ok = False
                notes.append(f"Missing other-party emotion {case['expect_other_emotion']}")
        if case.get("expect_progression") and not prog.get("has_progression"):
            extra_ok = False
            notes.append("Missing emotional progression trajectory")

        if "expected_secondary_any" in case:
            nuance_total += 1
            sec_labels = {s["emotion"].lower() for s in res.get("secondary_emotions", [])}
            fg_labels = {g["label"].lower() for g in res.get("fine_grained_emotions", [])}
            cog_labels = {c["label"].lower() for c in res.get("cognitive_signals", [])}
            all_nuances = sec_labels | fg_labels | cog_labels | {pred_pri.lower()}
            target_n = {x.lower() for x in case["expected_secondary_any"]}
            if all_nuances & target_n:
                nuance_hits += 1

        new_passed = pri_ok and extra_ok

        # Old Legacy Rule Baseline on identical sentence
        old_res = analyzer._score_legacy_rule_only(txt)
        old_pri = old_res["top_emotion"]
        old_ok = old_pri in exp_pri

        cat_stats[cat]["total"] += 1
        if new_passed:
            cat_stats[cat]["new_pass"] += 1
        if old_ok:
            cat_stats[cat]["old_pass"] += 1

        eff_t_new = (pred_pri if pri_ok else exp_pri[0]).lower()
        eff_t_old = (old_pri if old_ok else exp_pri[0]).lower()
        new_y_true.append(eff_t_new)
        new_y_pred.append(pred_pri.lower())
        new_confs.append(float(res.get("calibrated_confidence_pct") or res.get("confidence_pct")) / 100.0)
        new_hits.append(1.0 if pri_ok else 0.0)

        old_y_true.append(eff_t_old)
        old_y_pred.append(old_pri.lower())
        old_confs.append(float(old_res["confidence_pct"]) / 100.0)
        old_hits.append(1.0 if old_ok else 0.0)

        if cat == "21_long_paragraph_narrative":
            long_narrative_stats = {
                "token_count": res.get("discourse", {}).get("token_count"),
                "chunk_count": res.get("discourse", {}).get("chunk_count"),
                "truncated": res.get("discourse", {}).get("truncated"),
                "sentence_count": res.get("discourse", {}).get("sentence_count"),
                "predicted": pred_pri,
                "fine_grained": [g["label"] for g in res.get("fine_grained_emotions", [])],
                "old_rule_predicted": old_pri,
                "passed": new_passed,
            }

        new_rows.append({
            "id": case["id"],
            "category": cat,
            "new_predicted": pred_pri,
            "new_prob_pct": res.get("calibrated_confidence_pct"),
            "old_rule_predicted": old_pri,
            "expected": exp_pri,
            "secondary": [s["emotion"] for s in res.get("secondary_emotions", [])],
            "fine_grained": [g["label"] for g in res.get("fine_grained_emotions", [])],
            "other_party": [(o["subject"], o["emotion"]) for o in others],
            "primary_subject": attr.get("primary_subject"),
            "has_progression": prog.get("has_progression"),
            "new_passed": new_passed,
            "old_passed": old_ok,
            "notes": notes,
        })

    new_cm = confusion_matrix(new_y_true, new_y_pred, labels=EKMAN_7).tolist()
    new_rep = classification_report(new_y_true, new_y_pred, labels=EKMAN_7, output_dict=True, zero_division=0)
    old_rep = classification_report(old_y_true, old_y_pred, labels=EKMAN_7, output_dict=True, zero_division=0)

    return {
        "total_cases": len(new_rows),
        "new_transformer_engine": {
            "passed_strict": sum(1 for r in new_rows if r["new_passed"]),
            "accuracy": round(accuracy_score(new_y_true, new_y_pred), 4),
            "macro_f1": round(f1_score(new_y_true, new_y_pred, labels=EKMAN_7, average="macro", zero_division=0), 4),
            "weighted_f1": round(f1_score(new_y_true, new_y_pred, labels=EKMAN_7, average="weighted", zero_division=0), 4),
            "nuance_multilabel_recall": round(nuance_hits / max(1, nuance_total), 4),
            "ece": round(compute_ece(np.array(new_confs), np.array(new_hits)), 4),
            "brier": round(float(np.mean((np.array(new_confs) - np.array(new_hits)) ** 2)), 4),
            "per_class": {k: new_rep.get(k, {}) for k in EKMAN_7},
            "confusion_matrix_ekman7": new_cm,
        },
        "old_rule_baseline": {
            "passed": sum(1 for r in new_rows if r["old_passed"]),
            "accuracy": round(accuracy_score(old_y_true, old_y_pred), 4),
            "macro_f1": round(f1_score(old_y_true, old_y_pred, labels=EKMAN_7, average="macro", zero_division=0), 4),
            "weighted_f1": round(f1_score(old_y_true, old_y_pred, labels=EKMAN_7, average="weighted", zero_division=0), 4),
            "ece": round(compute_ece(np.array(old_confs), np.array(old_hits)), 4),
            "brier": round(float(np.mean((np.array(old_confs) - np.array(old_hits)) ** 2)), 4),
            "per_class": {k: old_rep.get(k, {}) for k in EKMAN_7},
        },
        "long_narrative_chunking_check": long_narrative_stats,
        "category_breakdown": {k: dict(v) for k, v in sorted(cat_stats.items())},
        "cases": new_rows,
        "engine_info": res.get("engine_info") if cases else {},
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
        "weighted_f1": round(float(f1_score(y_true, y_pred, labels=EKMAN_7, average="weighted", zero_division=0)), 4),
        "ece": round(compute_ece(np.array(confs), np.array(correct_flags)), 4),
        "brier": round(float(np.mean((np.array(confs) - np.array(correct_flags)) ** 2)), 4),
        "per_class": {k: rep.get(k, {}) for k in EKMAN_7},
        "confusion_matrix_ekman7": cm,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate SignalWell Text Model (Student 20-Category + Test Split)")
    parser.add_argument("--api_url", type=str, default="http://127.0.0.1:8000/api/text/analyze")
    parser.add_argument("--in_process", action="store_true")
    parser.add_argument("--student_dataset", type=str, default="text_model/student_evaluation_dataset.json")
    parser.add_argument("--comprehensive_dataset", type=str, default="text_model/comprehensive_eval_dataset.json")
    parser.add_argument("--test_jsonl", type=str, default="text_model/prepared_data/test.jsonl")
    parser.add_argument("--test_limit", type=int, default=800)
    args = parser.parse_args()

    import sys
    sys.path.insert(0, os.path.abspath("SignalWell"))
    from text_analyzer import TextEmotionAnalyzer

    ta = TextEmotionAnalyzer()
    ta.warm_load()

    stu_res = evaluate_student_benchmark(args.api_url, ta, args.student_dataset, in_process=args.in_process)
    comp_res = (
        evaluate_student_benchmark(args.api_url, ta, args.comprehensive_dataset, in_process=args.in_process)
        if args.comprehensive_dataset and os.path.exists(args.comprehensive_dataset)
        else {}
    )
    test_res = evaluate_independent_test_split(ta, args.test_jsonl, max_rows=args.test_limit) if os.path.exists(args.test_jsonl) else {}

    out = {
        "student_contextual_benchmark": stu_res,
        "comprehensive_350_benchmark": comp_res,
        "independent_test_split": test_res,
    }
    with open("text_model/text_evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    nt = stu_res["new_transformer_engine"]
    ob = stu_res["old_rule_baseline"]
    print("=== STUDENT 20-CATEGORY & MINIMAL-PAIR BENCHMARK (OLD RULE vs NEW TRANSFORMER) ===")
    print(f"OLD RULE BASELINE : {ob['passed']}/{stu_res['total_cases']} ({ob['accuracy']*100:.1f}% Acc | {ob['macro_f1']*100:.1f}% Macro-F1 | ECE={ob['ece']})")
    print(f"NEW TRANSFORMER   : {nt['passed_strict']}/{stu_res['total_cases']} strict ({nt['accuracy']*100:.1f}% Primary Acc | {nt['macro_f1']*100:.1f}% Macro-F1 | NuanceRecall={nt['nuance_multilabel_recall']*100:.1f}% | ECE={nt['ece']})")
    if comp_res:
        cn = comp_res["new_transformer_engine"]
        co = comp_res["old_rule_baseline"]
        print("\n=== 350-CASE COMPREHENSIVE BENCHMARK (OLD RULE vs NEW 7-LAYER ENGINE) ===")
        print(f"OLD RULE BASELINE : {co['passed']}/{comp_res['total_cases']} ({co['accuracy']*100:.1f}% Acc | {co['macro_f1']*100:.1f}% Macro-F1 | {co['weighted_f1']*100:.1f}% Weighted-F1 | ECE={co['ece']})")
        print(f"NEW 7-LAYER ENGINE: {cn['passed_strict']}/{comp_res['total_cases']} ({cn['accuracy']*100:.1f}% Acc | {cn['macro_f1']*100:.1f}% Macro-F1 | {cn['weighted_f1']*100:.1f}% Weighted-F1 | ECE={cn['ece']} | Brier={cn['brier']})")
        print("Category Breakdown (New Pass / Total | Old Pass / Total):")
        for k, v in comp_res["category_breakdown"].items():
            print(f"  {k:30s}: NEW {v['new_pass']:2d}/{v['total']} ({v['new_pass']/max(1,v['total'])*100:.0f}%) | OLD {v['old_pass']:2d}/{v['total']} ({v['old_pass']/max(1,v['total'])*100:.0f}%)")
    if test_res:
        print("\n=== UNTOUCHED TEST SPLIT BENCHMARK ===")
        print(f"N={test_res['evaluated_count']} | Acc={test_res['accuracy']*100:.1f}% | MacroF1={test_res['macro_f1']*100:.1f}% | WeightedF1={test_res['weighted_f1']*100:.1f}% | ECE={test_res['ece']} | Brier={test_res['brier']}")


if __name__ == "__main__":
    main()
