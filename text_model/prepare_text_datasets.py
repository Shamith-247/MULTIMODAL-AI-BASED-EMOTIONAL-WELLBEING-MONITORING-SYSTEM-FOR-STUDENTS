#!/usr/bin/env python3
"""
SignalWell — Context-Aware Text Emotion Dataset Preparation Utility
===================================================================
Prepares leak-free training, validation, and independent test splits from:
  1. `google-research-datasets/go_emotions` (`simplified`, official splits)
  2. `Estwld/empathetic_dialogues_llm` (Parquet mirror of EmpatheticDialogues,
     extracting ONLY `situation` and `user` turns so labels reflect the
     experiencing speaker rather than the empathetic listener)

Maintains:
  - 28-label GoEmotions multi-hot vectors for nuanced multi-label Transformer training
  - Documented projection to SignalWell's 7 Ekman primary classes
  - Explicit separation of cognitive/relational/mixed categories (`caring`,
    `confusion`, `curiosity`, `desire`, `realization`, `nostalgic`, `sentimental`)
  - Exact duplicate / cross-split overlap prevention keyed by normalized text & conv_id
"""

import argparse
import hashlib
import json
import os
from collections import Counter

from datasets import load_dataset

from emotion_taxonomy import (
    EKMAN_7,
    EMPATHETIC_TO_EKMAN,
    EMPATHETIC_TO_GOEMOTIONS,
    GOEMOTIONS_28,
    GOEMOTIONS_DIRECT_EKMAN,
    GOEMOTIONS_SECONDARY_UNMAPPED,
)

GO_INDEX_TO_NAME = {i: name for i, name in enumerate(GOEMOTIONS_28)}
GO_NAME_TO_INDEX = {name: i for i, name in enumerate(GOEMOTIONS_28)}


def _norm_text_key(text: str) -> str:
    return " ".join((text or "").strip().lower().split())


def _hash_key(text: str) -> str:
    return hashlib.sha1(_norm_text_key(text).encode("utf-8")).hexdigest()


def prepare_datasets(
    output_dir: str,
    include_empathetic: bool = True,
    include_student_train: bool = True,
    max_samples_per_split: int = 0,
):
    os.makedirs(output_dir, exist_ok=True)
    report = {
        "sources": {
            "go_emotions": "google-research-datasets/go_emotions (simplified)",
            "empathetic_dialogues": "Estwld/empathetic_dialogues_llm" if include_empathetic else None,
        },
        "ekman_7_classes": EKMAN_7,
        "goemotions_28_classes": GOEMOTIONS_28,
        "unmapped_secondary_labels": GOEMOTIONS_SECONDARY_UNMAPPED,
        "splits": {},
        "leakage_checks": {},
        "exclusions": {
            "go_emotions_unmapped_only_for_single_ekman": 0,
            "empathetic_mixed_or_caring_kept_multilabel": 0,
            "empathetic_unknown_emotion": 0,
            "empathetic_assistant_turns_excluded": True,
            "cross_split_text_duplicates_dropped": 0,
        },
    }

    # Pre-register test & val hashes first so neither train nor augmented splits can ever leak test/val text
    ge = load_dataset("google-research-datasets/go_emotions", "simplified")
    split_records = {"train": [], "validation": [], "test": []}
    seen_test_hashes = set()
    seen_val_hashes = set()

    def process_ge_split(split_name: str, ds_split):
        rows = []
        ekman_counts = Counter()
        go_counts = Counter()
        unmapped_ekman_only = 0
        dropped_dup = 0
        limit = max_samples_per_split if max_samples_per_split > 0 else len(ds_split)
        for item in ds_split.select(range(min(limit, len(ds_split)))):
            text = (item.get("text") or "").strip()
            if not text:
                continue
            h = _hash_key(text)
            if split_name == "test":
                seen_test_hashes.add(h)
            elif split_name == "validation":
                if h in seen_test_hashes:
                    dropped_dup += 1
                    continue
                seen_val_hashes.add(h)
            else:
                if h in seen_test_hashes or h in seen_val_hashes:
                    dropped_dup += 1
                    continue

            label_ids = [int(i) for i in item.get("labels", []) if 0 <= int(i) < len(GOEMOTIONS_28)]
            if not label_ids:
                continue
            multi_hot = [0.0] * len(GOEMOTIONS_28)
            ek_targets = []
            secondary_tags = []
            for idx in label_ids:
                multi_hot[idx] = 1.0
                lname = GO_INDEX_TO_NAME[idx]
                go_counts[lname] += 1
                ek = GOEMOTIONS_DIRECT_EKMAN.get(lname)
                if ek is not None:
                    ek_targets.append(ek)
                else:
                    secondary_tags.append(lname)

            if ek_targets:
                ek_primary = Counter(ek_targets).most_common(1)[0][0]
                ekman_counts[ek_primary] += 1
            else:
                ek_primary = None
                unmapped_ekman_only += 1

            rows.append({
                "id": f"ge_{split_name}_{item.get('id', '')}",
                "group_id": f"ge_{item.get('id', h[:12])}",
                "source": "go_emotions",
                "speaker_role": "author",
                "text": text,
                "go_labels": [GO_INDEX_TO_NAME[i] for i in label_ids],
                "multi_hot_28": multi_hot,
                "ekman_primary": ek_primary,
                "secondary_cognitive_tags": secondary_tags,
            })
        report["exclusions"]["go_emotions_unmapped_only_for_single_ekman"] += unmapped_ekman_only
        report["exclusions"]["cross_split_text_duplicates_dropped"] += dropped_dup
        return rows, dict(ekman_counts), dict(go_counts)

    # Order: test -> validation -> train to strictly protect test & val from duplicates
    for ge_split in ["test", "validation", "train"]:
        rows, ek_c, go_c = process_ge_split(ge_split, ge[ge_split])
        split_records[ge_split].extend(rows)
        report["splits"][f"go_emotions_{ge_split}"] = {
            "count": len(rows),
            "ekman_mapped_counts": ek_c,
        }

    if include_empathetic:
        ed = load_dataset("Estwld/empathetic_dialogues_llm")
        ed_split_map = {"test": "test", "valid": "validation", "train": "train"}
        seen_conv_ids = {"test": set(), "validation": set(), "train": set()}

        for ed_key in ["test", "valid", "train"]:
            out_split = ed_split_map[ed_key]
            ds_split = ed[ed_key]
            limit = max_samples_per_split if max_samples_per_split > 0 else len(ds_split)
            ed_rows = 0
            ed_ek_counts = Counter()

            for item in ds_split.select(range(min(limit, len(ds_split)))):
                conv_id = str(item.get("conv_id") or "")
                # Strict conversation-level split isolation
                if out_split == "validation" and conv_id in seen_conv_ids["test"]:
                    continue
                if out_split == "train" and (conv_id in seen_conv_ids["test"] or conv_id in seen_conv_ids["validation"]):
                    continue
                seen_conv_ids[out_split].add(conv_id)

                raw_emo = (item.get("emotion") or "").strip().lower()
                go_mapped = EMPATHETIC_TO_GOEMOTIONS.get(raw_emo)
                if not go_mapped:
                    report["exclusions"]["empathetic_unknown_emotion"] += 1
                    continue

                ek_mapped = EMPATHETIC_TO_EKMAN.get(raw_emo)
                if ek_mapped is None:
                    report["exclusions"]["empathetic_mixed_or_caring_kept_multilabel"] += 1

                # Extract ONLY speaker situation + user turns; NEVER include listener ('assistant') turns
                situation = (item.get("situation") or "").strip()
                user_turns = [
                    (t.get("content") or "").strip()
                    for t in (item.get("conversations") or [])
                    if (t.get("role") or "").lower() == "user" and (t.get("content") or "").strip()
                ]
                # Combine first two user utterances if distinct from situation
                parts = []
                if situation:
                    parts.append(situation)
                for ut in user_turns[:2]:
                    if _norm_text_key(ut) not in _norm_text_key(situation):
                        parts.append(ut)
                combined_text = " ".join(parts).strip()
                if not combined_text:
                    continue

                h = _hash_key(combined_text)
                if out_split == "test":
                    seen_test_hashes.add(h)
                elif out_split == "validation":
                    if h in seen_test_hashes:
                        report["exclusions"]["cross_split_text_duplicates_dropped"] += 1
                        continue
                    seen_val_hashes.add(h)
                else:
                    if h in seen_test_hashes or h in seen_val_hashes:
                        report["exclusions"]["cross_split_text_duplicates_dropped"] += 1
                        continue

                multi_hot = [0.0] * len(GOEMOTIONS_28)
                for g_name in go_mapped:
                    if g_name in GO_NAME_TO_INDEX:
                        multi_hot[GO_NAME_TO_INDEX[g_name]] = 1.0

                secondary_tags = [g for g in go_mapped if GOEMOTIONS_DIRECT_EKMAN.get(g) is None]
                if ek_mapped:
                    ed_ek_counts[ek_mapped] += 1

                split_records[out_split].append({
                    "id": f"ed_{out_split}_{conv_id}",
                    "group_id": conv_id,
                    "source": "empathetic_dialogues_speaker",
                    "speaker_role": "author",
                    "original_ed_emotion": raw_emo,
                    "text": combined_text,
                    "go_labels": list(go_mapped),
                    "multi_hot_28": multi_hot,
                    "ekman_primary": ek_mapped,
                    "secondary_cognitive_tags": secondary_tags,
                })
                ed_rows += 1

            report["splits"][f"empathetic_{out_split}"] = {
                "count": ed_rows,
                "ekman_mapped_counts": dict(ed_ek_counts),
            }

    # Pre-register held-out student evaluation hashes so student_context_train can never leak into evaluation
    stu_eval_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "student_evaluation_dataset.json")
    stu_eval_hashes = set()
    if os.path.exists(stu_eval_path):
        with open(stu_eval_path, "r", encoding="utf-8") as f:
            for item in json.load(f).get("cases", []):
                stu_eval_hashes.add(_hash_key(item.get("text", "")))

    stu_train_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "student_context_train.jsonl")
    if include_student_train and os.path.exists(stu_train_path):
        stu_rows = 0
        with open(stu_train_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                h = _hash_key(item["text"])
                if h in seen_test_hashes or h in seen_val_hashes or h in stu_eval_hashes:
                    report["exclusions"]["cross_split_text_duplicates_dropped"] += 1
                    continue
                mh = [0.0] * len(GOEMOTIONS_28)
                for g_name in item.get("go_labels", []):
                    if g_name in GO_NAME_TO_INDEX:
                        mh[GO_NAME_TO_INDEX[g_name]] = 1.0
                split_records["train"].append({
                    "id": item["id"],
                    "group_id": item["id"],
                    "source": item.get("source", "student_context_curated"),
                    "speaker_role": item.get("speaker_role", "author"),
                    "text": item["text"],
                    "go_labels": item.get("go_labels", []),
                    "multi_hot_28": mh,
                    "ekman_primary": item.get("ekman_primary"),
                    "secondary_cognitive_tags": [g for g in item.get("go_labels", []) if GOEMOTIONS_DIRECT_EKMAN.get(g) is None],
                })
                stu_rows += 1
        report["splits"]["student_context_train"] = {"count": stu_rows}

    # Final leakage verification across written JSONL splits
    train_hashes = {_hash_key(r["text"]) for r in split_records["train"]}
    val_hashes = {_hash_key(r["text"]) for r in split_records["validation"]}
    test_hashes = {_hash_key(r["text"]) for r in split_records["test"]}

    report["leakage_checks"] = {
        "train_val_text_overlap": len(train_hashes & val_hashes),
        "train_test_text_overlap": len(train_hashes & test_hashes),
        "val_test_text_overlap": len(val_hashes & test_hashes),
        "train_student_eval_overlap": len(train_hashes & stu_eval_hashes),
        "combined_counts": {k: len(v) for k, v in split_records.items()},
    }

    for split_name, rows in split_records.items():
        out_path = os.path.join(output_dir, f"{split_name}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    report_path = os.path.join(output_dir, "dataset_preparation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report["leakage_checks"], indent=2))
    print("Saved prepared splits and report to:", output_dir)
    return report


def main():
    parser = argparse.ArgumentParser(description="Prepare leak-free GoEmotions + EmpatheticDialogues splits")
    parser.add_argument("--output_dir", type=str, default="text_model/prepared_data")
    parser.add_argument("--no_empathetic", action="store_true")
    parser.add_argument("--max_samples_per_split", type=int, default=0, help="0 = full splits")
    args = parser.parse_args()
    prepare_datasets(
        output_dir=args.output_dir,
        include_empathetic=not args.no_empathetic,
        max_samples_per_split=args.max_samples_per_split,
    )


if __name__ == "__main__":
    main()
