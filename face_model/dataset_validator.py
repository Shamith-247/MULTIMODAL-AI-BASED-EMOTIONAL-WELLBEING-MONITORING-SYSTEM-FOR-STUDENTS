#!/usr/bin/env python3
"""
SignalWell Part B — Dataset Validation Utility
===============================================
Audits SignalWell_Dataset/ for:
  - Image corruption / decode failures
  - Missing labels / metadata mismatches
  - Incorrect folder names & empty class folders
  - Exact SHA-256 duplicates
  - Very similar consecutive frames within a session (dHash & MAD)
  - Incorrect dimensions / severe aspect ratio mismatch / non-RGB channels
  - Poor-quality crops (blurry Laplacian variance, under/over-exposure)
  - Class imbalance across the 7 emotion classes

Never silently discards images: every removed or flagged image is explicitly
reported with its exact file path and reason in JSON + Markdown reports.
"""

import os
import json
import shutil
import hashlib
import argparse
from datetime import datetime
from collections import defaultdict

import cv2
import numpy as np

from dataset_manager import (
    DATASET_CLASSES,
    TARGET_IMPROVEMENT_CLASSES,
    PRESERVATION_CLASSES,
    DEFAULT_DATASET_DIR,
    DEFAULT_TARGET_MIN,
    MIN_TARGET_SESSIONS,
    EXCLUDED_DIRNAME,
    compute_dhash,
    hamming_hex,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(SCRIPT_DIR, "diagnostic_reports")
VALID_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


class DatasetValidator:
    """Comprehensive audit & quarantine utility for SignalWell_Dataset."""

    def __init__(
        self,
        dataset_dir: str = DEFAULT_DATASET_DIR,
        min_dim: int = 80,
        min_blur_var: float = 18.0,
        min_luma: float = 22.0,
        max_luma: float = 235.0,
        consecutive_mad_thresh: float = 4.0,
        consecutive_dhash_thresh: int = 2,
    ):
        self.dataset_dir = os.path.abspath(dataset_dir)
        self.min_dim = int(min_dim)
        self.min_blur_var = float(min_blur_var)
        self.min_luma = float(min_luma)
        self.max_luma = float(max_luma)
        self.consecutive_mad_thresh = float(consecutive_mad_thresh)
        self.consecutive_dhash_thresh = int(consecutive_dhash_thresh)

    def _inspect_directory_structure(self):
        unexpected_folders = []
        root_loose_files = []
        empty_folders = []
        class_files = {c: [] for c in DATASET_CLASSES}

        if not os.path.exists(self.dataset_dir):
            return unexpected_folders, root_loose_files, list(DATASET_CLASSES), class_files

        for entry in sorted(os.listdir(self.dataset_dir)):
            full = os.path.join(self.dataset_dir, entry)
            if os.path.isdir(full):
                if entry in (EXCLUDED_DIRNAME, "__pycache__", ".ipynb_checkpoints"):
                    continue
                if entry not in DATASET_CLASSES:
                    unexpected_folders.append(entry)
                    continue
                imgs = sorted(
                    fn for fn in os.listdir(full)
                    if fn.lower().endswith(VALID_EXTS)
                )
                class_files[entry] = imgs
                if len(imgs) == 0:
                    empty_folders.append(entry)
            else:
                if entry != "dataset_metadata.json":
                    root_loose_files.append(entry)

        for c in DATASET_CLASSES:
            if not os.path.isdir(os.path.join(self.dataset_dir, c)) and c not in empty_folders:
                empty_folders.append(c)

        return unexpected_folders, root_loose_files, empty_folders, class_files

    def validate(self, apply_exclusions: bool = False, save_reports: bool = True):
        """
        Runs full validation pass.
        If apply_exclusions=True, moves invalid/duplicate images into _excluded/<Class>/
        and logs every action transparently; if False, audits without moving files.
        """
        os.makedirs(REPORTS_DIR, exist_ok=True)
        meta_path = os.path.join(self.dataset_dir, "dataset_metadata.json")
        metadata = {}
        meta_by_rel = {}
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    metadata = json.load(f)
                for s in metadata.get("samples", []):
                    rel = (s.get("rel_path") or "").replace("\\", "/")
                    if rel:
                        meta_by_rel[rel] = s
            except Exception:
                metadata = {}

        unexpected_folders, root_loose_files, empty_folders, class_files = self._inspect_directory_structure()

        seen_sha = {}
        removed_items = []
        warnings = []
        valid_by_class = {c: 0 for c in DATASET_CLASSES}
        approved_by_class = {c: 0 for c in DATASET_CLASSES}
        unreviewed_by_class = {c: 0 for c in DATASET_CLASSES}
        total_by_class = {c: len(class_files[c]) for c in DATASET_CLASSES}
        removed_by_class = {c: 0 for c in DATASET_CLASSES}
        sessions_approved_by_class = {c: set() for c in DATASET_CLASSES}

        excluded_folder_counts = {}
        for c in DATASET_CLASSES:
            excl_dir = os.path.join(self.dataset_dir, EXCLUDED_DIRNAME, c)
            if os.path.isdir(excl_dir):
                excluded_folder_counts[c] = len([fn for fn in os.listdir(excl_dir) if fn.lower().endswith(VALID_EXTS)])
            else:
                excluded_folder_counts[c] = 0

        issue_counts = {
            "corrupt_images": 0,
            "missing_label_or_metadata": 0,
            "incorrect_dimensions": 0,
            "poor_quality_crops": 0,
            "exact_duplicates": 0,
            "similar_consecutive_frames": 0,
        }

        prev_by_session = {}  # (cls_name, session_id) -> (patch32, dhash, rel_path)

        for cls_name in DATASET_CLASSES:
            for fn in class_files[cls_name]:
                full_path = os.path.join(self.dataset_dir, cls_name, fn)
                rel_path = f"{cls_name}/{fn}"
                reasons = []

                # 1. Metadata & label consistency check
                meta_rec = meta_by_rel.get(rel_path)
                if meta_rec is not None:
                    meta_lbl = meta_rec.get("label")
                    if not meta_lbl:
                        issue_counts["missing_label_or_metadata"] += 1
                        reasons.append("missing_label_in_metadata")
                    elif meta_lbl != cls_name:
                        issue_counts["missing_label_or_metadata"] += 1
                        reasons.append(f"label_mismatch (folder={cls_name}, meta={meta_lbl})")
                else:
                    # Image manually added without metadata record — allowed if valid, logged as notice
                    warnings.append(f"Unindexed image (folder label '{cls_name}' assumed): {rel_path}")

                # 2. Decode & corruption check
                img = cv2.imread(full_path, cv2.IMREAD_UNCHANGED)
                if img is None or img.size == 0:
                    issue_counts["corrupt_images"] += 1
                    reasons.append("corrupt_or_unreadable_image")
                else:
                    if img.ndim != 3 or img.shape[2] != 3:
                        issue_counts["incorrect_dimensions"] += 1
                        reasons.append(f"non_rgb_channels (shape={list(img.shape)})")
                    h, w = img.shape[:2]
                    aspect = (w / h) if h > 0 else 0.0
                    if w < self.min_dim or h < self.min_dim:
                        issue_counts["incorrect_dimensions"] += 1
                        reasons.append(f"dimensions_too_small ({w}x{h} < {self.min_dim}x{self.min_dim})")
                    elif aspect < 0.70 or aspect > 1.40:
                        issue_counts["incorrect_dimensions"] += 1
                        reasons.append(f"abnormal_crop_aspect ({w}x{h}, ratio={aspect:.2f})")

                    # 3. Exact SHA-256 duplicate check
                    with open(full_path, "rb") as f:
                        sha = hashlib.sha256(f.read()).hexdigest()
                    if sha in seen_sha:
                        issue_counts["exact_duplicates"] += 1
                        reasons.append(f"exact_duplicate_of:{seen_sha[sha]}")
                    else:
                        seen_sha[sha] = rel_path

                    # 4. Quality checks (blur + exposure)
                    bgr = img[:, :, :3] if (img.ndim == 3 and img.shape[2] >= 3) else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                    luma = float(gray.mean())
                    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                    if blur_var < self.min_blur_var:
                        issue_counts["poor_quality_crops"] += 1
                        reasons.append(f"too_blurry (lap_var={blur_var:.1f} < {self.min_blur_var})")
                    if luma < self.min_luma:
                        issue_counts["poor_quality_crops"] += 1
                        reasons.append(f"severely_underexposed (luma={luma:.1f} < {self.min_luma})")
                    elif luma > self.max_luma:
                        issue_counts["poor_quality_crops"] += 1
                        reasons.append(f"severely_overexposed (luma={luma:.1f} > {self.max_luma})")

                    # 5. Very similar consecutive frame check within same session
                    sess_key = meta_rec.get("session_id", "manual") if meta_rec else "manual"
                    patch = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
                    dhash = compute_dhash(gray)
                    prev_entry = prev_by_session.get((cls_name, sess_key))
                    if prev_entry is not None and not reasons:
                        prev_patch, prev_dhash, prev_rel = prev_entry
                        mad = float(np.mean(np.abs(patch - prev_patch)))
                        hdist = hamming_hex(dhash, prev_dhash)
                        if mad < self.consecutive_mad_thresh or hdist <= self.consecutive_dhash_thresh:
                            issue_counts["similar_consecutive_frames"] += 1
                            reasons.append(
                                f"near_identical_consecutive_frame (vs {prev_rel}, MAD={mad:.2f}, dHash_dist={hdist})"
                            )
                    if not reasons:
                        prev_by_session[(cls_name, sess_key)] = (patch, dhash, rel_path)

                if reasons:
                    removed_by_class[cls_name] += 1
                    entry_rec = {
                        "rel_path": rel_path,
                        "class": cls_name,
                        "reasons": reasons,
                        "action": "moved_to_excluded" if apply_exclusions else "flagged_for_exclusion",
                    }
                    removed_items.append(entry_rec)
                    if apply_exclusions and os.path.exists(full_path):
                        excl_cls_dir = os.path.join(self.dataset_dir, EXCLUDED_DIRNAME, cls_name)
                        os.makedirs(excl_cls_dir, exist_ok=True)
                        shutil.move(full_path, os.path.join(excl_cls_dir, fn))
                        excluded_folder_counts[cls_name] += 1
                        if meta_rec is not None:
                            meta_rec["status"] = "excluded"
                            meta_rec["review_status"] = "excluded"
                            meta_rec["manually_reviewed_label"] = None
                            meta_rec["excluded_reason"] = "; ".join(reasons)
                        metadata.setdefault("excluded_log", []).append({
                            "sample_id": meta_rec.get("sample_id", fn) if meta_rec else fn,
                            "rel_path": rel_path,
                            "label": cls_name,
                            "action": "validator_excluded",
                            "reason": "; ".join(reasons),
                            "timestamp": datetime.now().isoformat(timespec="seconds")
                        })
                else:
                    valid_by_class[cls_name] += 1
                    rev_st = meta_rec.get("review_status") if meta_rec else None
                    if rev_st == "approved" and (meta_rec.get("manually_reviewed_label") in DATASET_CLASSES):
                        approved_by_class[cls_name] += 1
                        if meta_rec.get("session_id"):
                            sessions_approved_by_class[cls_name].add(meta_rec["session_id"])
                    else:
                        unreviewed_by_class[cls_name] += 1

        if apply_exclusions and metadata and os.path.isdir(self.dataset_dir):
            tmp_m = meta_path + ".tmp"
            with open(tmp_m, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2)
            os.replace(tmp_m, meta_path)

        total_all = sum(total_by_class.values())
        valid_all = sum(valid_by_class.values())
        removed_all = sum(removed_by_class.values())
        nonzero_counts = [v for v in valid_by_class.values() if v > 0]
        imbalance_ratio = round(max(nonzero_counts) / min(nonzero_counts), 2) if len(nonzero_counts) >= 2 else None

        summary_table = []
        class_distribution = {}
        for c in DATASET_CLASSES:
            tot = total_by_class[c]
            val = valid_by_class[c]
            rem = removed_by_class[c]
            app = approved_by_class[c]
            unr = unreviewed_by_class[c]
            excl_n = excluded_folder_counts.get(c, 0)
            sess_n = len(sessions_approved_by_class[c])
            pct = round((val / valid_all) * 100.0, 2) if valid_all > 0 else 0.0
            is_target = c in TARGET_IMPROVEMENT_CLASSES
            if is_target:
                if val == 0:
                    status = "TARGET NEEDED (0 crops)"
                elif app >= DEFAULT_TARGET_MIN and sess_n >= MIN_TARGET_SESSIONS:
                    status = f"TARGET READY ({app} ok, {sess_n} sess)"
                else:
                    status = f"TARGET IN PROGRESS (App={app}/{DEFAULT_TARGET_MIN}, {sess_n}/{MIN_TARGET_SESSIONS} sess)"
            else:
                if val == 0:
                    status = "OPTIONAL PRESERVE (RAF-DB Replay)"
                else:
                    status = f"PRESERVE ANCHOR (App={app}, {sess_n} sess)"
            summary_table.append({
                "class": c,
                "role": "target_improve" if is_target else "preserve_optional",
                "total_images": tot,
                "valid_images": val,
                "removed_images": rem,
                "approved_reviewed": app,
                "unreviewed": unr,
                "excluded_quarantined": excl_n,
                "distinct_approved_sessions": sess_n,
                "valid_share_pct": pct,
                "collection_status": status
            })
            class_distribution[c] = {"valid_count": val, "approved_reviewed": app, "unreviewed": unr, "excluded": excl_n, "share_pct": pct}

        duplicate_total = issue_counts["exact_duplicates"] + issue_counts["similar_consecutive_frames"]
        report = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "dataset_dir": self.dataset_dir,
            "mode": "apply_exclusions" if apply_exclusions else "audit_only",
            "total_images": total_all,
            "valid_images": valid_all,
            "approved_reviewed_total": sum(approved_by_class.values()),
            "unreviewed_total": sum(unreviewed_by_class.values()),
            "excluded_quarantined_total": sum(excluded_folder_counts.values()),
            "removed_or_flagged_images": removed_all,
            "duplicate_count": issue_counts["exact_duplicates"],
            "similar_consecutive_count": issue_counts["similar_consecutive_frames"],
            "total_redundancy_count": duplicate_total,
            "invalid_image_count": (
                issue_counts["corrupt_images"]
                + issue_counts["missing_label_or_metadata"]
                + issue_counts["incorrect_dimensions"]
                + issue_counts["poor_quality_crops"]
            ),
            "issue_breakdown": issue_counts,
            "summary_table": summary_table,
            "class_distribution": class_distribution,
            "imbalance_max_to_min_ratio": imbalance_ratio,
            "empty_class_folders": empty_folders,
            "missing_target_classes": [
                c for c in TARGET_IMPROVEMENT_CLASSES
                if approved_by_class[c] < DEFAULT_TARGET_MIN or len(sessions_approved_by_class[c]) < MIN_TARGET_SESSIONS
            ],
            "targeted_mode_ready": all(
                approved_by_class[c] >= DEFAULT_TARGET_MIN and len(sessions_approved_by_class[c]) >= MIN_TARGET_SESSIONS
                for c in TARGET_IMPROVEMENT_CLASSES
            ),
            "target_improvement_classes": TARGET_IMPROVEMENT_CLASSES,
            "preservation_classes": PRESERVATION_CLASSES,
            "incorrect_folder_names": unexpected_folders,
            "unexpected_root_files": root_loose_files,
            "dataset_directory_structure": {
                "root": "SignalWell_Dataset/",
                "expected_class_folders": DATASET_CLASSES,
                "counts_found": total_by_class,
                "excluded_quarantine_folder": EXCLUDED_DIRNAME,
                "metadata_file": "dataset_metadata.json" if os.path.exists(meta_path) else "MISSING"
            },
            "removed_images_log": removed_items,
            "warnings": warnings[:100]
        }

        if save_reports:
            json_out = os.path.join(REPORTS_DIR, "dataset_validation_report.json")
            md_out = os.path.join(REPORTS_DIR, "dataset_validation_report.md")
            with open(json_out, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            self._write_markdown_report(report, md_out)

        return report

    @staticmethod
    def _write_markdown_report(rep: dict, md_path: str):
        lines = [
            "# SignalWell Webcam Dataset Validation Report",
            "",
            f"- **Generated:** `{rep['generated_at']}`",
            f"- **Dataset Directory:** `{rep['dataset_dir']}`",
            f"- **Mode:** `{rep['mode']}`",
            f"- **Total Images:** {rep['total_images']} | **Valid:** {rep['valid_images']} | **Removed/Flagged:** {rep['removed_or_flagged_images']}",
            f"- **Review Status Breakdown:** Approved (Training-Eligible)={rep.get('approved_reviewed_total', 0)} | Unreviewed (Blocked)={rep.get('unreviewed_total', 0)} | Excluded (`_excluded/`)={rep.get('excluded_quarantined_total', 0)}",
            f"- **Exact Duplicates:** {rep['duplicate_count']} | **Near-Identical Consecutive Frames:** {rep['similar_consecutive_count']} | **Corrupt/Invalid/Poor-Quality:** {rep['invalid_image_count']}",
            f"- **Empty Class Folders:** {', '.join(rep['empty_class_folders']) or 'None'}",
            f"- **Incorrect Folder Names:** {', '.join(rep['incorrect_folder_names']) or 'None'}",
            f"- **Class Imbalance (max/min nonzero):** {rep['imbalance_max_to_min_ratio']}",
            "",
            "## Class Summary",
            "",
            "| Class | Total | Valid | Approved (Reviewed) | Unreviewed | Excluded (`_excluded/`) | Removed/Flagged | Sessions (Approved) | Status |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for row in rep["summary_table"]:
            lines.append(
                f"| {row['class']} | {row['total_images']} | {row['valid_images']} | "
                f"{row.get('approved_reviewed', 0)} | {row.get('unreviewed', 0)} | {row.get('excluded_quarantined', 0)} | "
                f"{row['removed_images']} | {row.get('distinct_approved_sessions', 0)} | {row['collection_status']} |"
            )
        lines += [
            "",
            "## Dataset Directory Structure",
            "",
            "```text",
            "SignalWell_Dataset/",
        ]
        for c in DATASET_CLASSES:
            lines.append(f"  {c}/   ({rep['dataset_directory_structure']['counts_found'].get(c, 0)} files)")
        lines += [
            f"  {EXCLUDED_DIRNAME}/   (excluded/invalid quarantine)",
            f"  dataset_metadata.json ({rep['dataset_directory_structure']['metadata_file']})",
            "```",
            "",
            "## Explicitly Reported Removed / Excluded Images",
            "",
        ]
        if rep["removed_images_log"]:
            lines.append("| File | Class | Action | Reason(s) |")
            lines.append("|---|---|---|---|")
            for item in rep["removed_images_log"]:
                lines.append(f"| `{item['rel_path']}` | {item['class']} | {item['action']} | {'; '.join(item['reasons'])} |")
        else:
            lines.append("No corrupt, duplicate, or invalid crops were flagged.")

        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate SignalWell_Dataset facial crops")
    parser.add_argument("--dataset-dir", default=DEFAULT_DATASET_DIR)
    parser.add_argument("--apply-exclusions", action="store_true", help="Move flagged images to _excluded/")
    args = parser.parse_args()

    validator = DatasetValidator(dataset_dir=args.dataset_dir)
    rep = validator.validate(apply_exclusions=args.apply_exclusions, save_reports=True)
    print(f"Total={rep['total_images']} | Valid={rep['valid_images']} | Flagged/Removed={rep['removed_or_flagged_images']}")
    for row in rep["summary_table"]:
        print(f"  {row['class']:10s} Total={row['total_images']:4d} | Valid={row['valid_images']:4d} | Removed={row['removed_images']:4d} | {row['collection_status']}")
