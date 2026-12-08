#!/usr/bin/env python3
"""
SignalWell Part A — Webcam Dataset Collection Manager
======================================================
Captures tight, YOLO-detected, ROI-trimmed facial expression crops directly
into SignalWell_Dataset/<Label>/ folders for fine-tuning on Google Colab.

Strict guarantees:
  - Never saves full webcam frames (only tight facial ROI crops).
  - Never treats manual target labels as verified dataset ground truth.
  - Prevents near-identical consecutive frame flooding via min-interval +
    32x32 grayscale MAD & 64-bit dHash similarity filtering.
  - Supports Start / Pause / Resume / Stop, per-class counters (200-300 target),
    sample review thumbnails, Exclude (unclear -> _excluded/), and Delete.
"""

import os
import re
import json
import time
import shutil
import hashlib
import threading
from datetime import datetime
from collections import Counter

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DEFAULT_DATASET_DIR = os.path.join(PROJECT_ROOT, "SignalWell_Dataset")

DATASET_CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
TARGET_IMPROVEMENT_CLASSES = ["Sad", "Fear", "Neutral", "Angry"]
PRESERVATION_CLASSES = ["Happy", "Disgust", "Surprise"]
EXCLUDED_DIRNAME = "_excluded"
DEFAULT_TARGET_MIN = 50
DEFAULT_TARGET_MAX = 75
MIN_TARGET_SESSIONS = 3

COLLECTION_GUIDANCE = {
    "Sad": "TARGET: Capture both subtle downcast brow/lip droop and clearer sad expressions across >=3 sessions.",
    "Fear": "TARGET: Raise upper eyelids with horizontal lip tension (distinguishable from wide-mouth Surprise) across >=3 sessions.",
    "Neutral": "TARGET: Capture genuinely relaxed blank faces under different lighting angles and head positions (reduces Angry bias).",
    "Angry": "TARGET: Furrow eyebrows downward without nose-bridge scrunch so Angry stays distinct from Disgust across >=3 sessions.",
    "Happy": "PRESERVE (Optional): Already working well. Leave empty to rely on RAF-DB replay, or add a small 20-30 sample preservation set.",
    "Disgust": "PRESERVE (Optional): Already working well. Leave empty to rely on RAF-DB replay, or add a small 20-30 sample preservation set.",
    "Surprise": "PRESERVE (Optional): Already working well. Leave empty to rely on RAF-DB replay, or add a small 20-30 sample preservation set.",
}


def compute_dhash(gray_img, hash_size=8) -> str:
    """Computes a 64-bit difference hash (hex) for perceptual similarity checks."""
    resized = cv2.resize(gray_img, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return f"{bits:016x}"


def hamming_hex(h1: str, h2: str) -> int:
    if not h1 or not h2:
        return 64
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def extract_tight_roi(face_crop_bgr, trim_w_frac=0.73, trim_h_frac=0.73):
    """
    Reproduces FacialEmotionClassifier._trim_padded_square_roi() so saved
    webcam training crops have the exact same facial framing as inference.
    """
    if face_crop_bgr is None or face_crop_bgr.size == 0:
        return None
    h, w = face_crop_bgr.shape[:2]
    if h >= 40 and w >= 40 and abs(h - w) <= max(4, int(0.05 * max(h, w))):
        nw = max(20, int(w * trim_w_frac))
        nh = max(20, int(h * trim_h_frac))
        x1 = (w - nw) // 2
        y1 = (h - nh) // 2
        return face_crop_bgr[y1:y1 + nh, x1:x1 + nw].copy()
    return face_crop_bgr.copy()


class DatasetCollector:
    """Thread-safe webcam facial ROI dataset collector & sample manager."""

    def __init__(self, dataset_dir: str = DEFAULT_DATASET_DIR):
        self.dataset_dir = os.path.abspath(dataset_dir)
        self.meta_path = os.path.join(self.dataset_dir, "dataset_metadata.json")
        self._lock = threading.Lock()

        # Collection state machine: IDLE | COUNTDOWN | RUNNING | PAUSED | STOPPED
        self.state = "IDLE"
        self.active_label = "Sad"
        self.active_session_id = ""
        self.active_subject_id = "primary_user"
        self.trim_w_frac = 0.73
        self.trim_h_frac = 0.73
        self.min_interval_sec = 0.45
        self.mad_threshold = 4.5
        self.dhash_threshold = 2
        self.min_crop_px = 64

        self.started_at = 0.0
        self.last_saved_wall = 0.0
        self.last_saved_patch = None
        self.last_saved_dhash = ""
        self.session_saved_count = 0
        self.session_skipped_similar = 0
        self.session_skipped_quality = 0
        self.target_per_session = 0  # 0 = continuous until stopped

        self._ensure_directories()
        self.metadata = self._load_or_init_metadata()

    def _ensure_directories(self):
        os.makedirs(self.dataset_dir, exist_ok=True)
        for cls_name in DATASET_CLASSES:
            os.makedirs(os.path.join(self.dataset_dir, cls_name), exist_ok=True)
        os.makedirs(os.path.join(self.dataset_dir, EXCLUDED_DIRNAME), exist_ok=True)

    def _load_or_init_metadata(self):
        if os.path.exists(self.meta_path):
            try:
                with open(self.meta_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and "samples" in data:
                    data.setdefault("excluded_log", [])
                    data.setdefault("sessions", [])
                    data["target_classes"] = list(TARGET_IMPROVEMENT_CLASSES)
                    data["preservation_classes"] = list(PRESERVATION_CLASSES)
                    data["target_per_class"] = f"{DEFAULT_TARGET_MIN}-{DEFAULT_TARGET_MAX} (targeted classes across >={MIN_TARGET_SESSIONS} sessions)"
                    return data
            except Exception:
                pass
        data = {
            "dataset_name": "SignalWell_Dataset",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "label_disclaimer": (
                "Labels assigned during live webcam collection are manual attempted "
                "expression targets, not third-party verified ground truth."
            ),
            "classes": list(DATASET_CLASSES),
            "target_classes": list(TARGET_IMPROVEMENT_CLASSES),
            "preservation_classes": list(PRESERVATION_CLASSES),
            "target_per_class": f"{DEFAULT_TARGET_MIN}-{DEFAULT_TARGET_MAX} (targeted classes across >={MIN_TARGET_SESSIONS} sessions)",
            "sessions": [],
            "samples": [],
            "excluded_log": []
        }
        self._save_metadata_locked(data)
        return data

    def _save_metadata_locked(self, data=None):
        payload = data if data is not None else self.metadata
        tmp_path = self.meta_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, self.meta_path)

    def _get_disk_class_counts_locked(self):
        counts = {}
        for cls_name in DATASET_CLASSES:
            cls_dir = os.path.join(self.dataset_dir, cls_name)
            if os.path.isdir(cls_dir):
                files = [
                    fn for fn in os.listdir(cls_dir)
                    if fn.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp"))
                ]
                counts[cls_name] = len(files)
            else:
                counts[cls_name] = 0
        return counts

    def start_capture(
        self,
        label: str,
        subject_id: str = "primary_user",
        target_count: int = 0,
        min_interval_sec: float = 0.45,
        trim_w_frac: float = 0.73,
        trim_h_frac: float = 0.73,
    ):
        if label not in DATASET_CLASSES:
            raise ValueError(f"Unsupported label '{label}'. Must be one of {DATASET_CLASSES}")
        clean_subj = re.sub(r"[^A-Za-z0-9_-]", "_", (subject_id or "primary_user").strip()) or "primary_user"
        now = datetime.now()

        with self._lock:
            self._ensure_directories()
            seq_s = len(self.metadata.get("sessions", [])) + 1
            sess_id = f"DC-{now.strftime('%Y%m%d-%H%M%S')}-S{seq_s:03d}-{label[:3].upper()}"
            self.active_label = label
            self.active_subject_id = clean_subj
            self.active_session_id = sess_id
            self.trim_w_frac = float(trim_w_frac)
            self.trim_h_frac = float(trim_h_frac)
            self.min_interval_sec = max(0.15, float(min_interval_sec))
            self.target_per_session = max(0, int(target_count))

            self.started_at = time.time()
            self.last_saved_wall = 0.0
            self.last_saved_patch = None
            self.last_saved_dhash = ""
            self.session_saved_count = 0
            self.session_skipped_similar = 0
            self.session_skipped_quality = 0
            self.state = "RUNNING"

            self.metadata["sessions"].append({
                "session_id": sess_id,
                "label": label,
                "subject_id": clean_subj,
                "started_at": now.isoformat(timespec="seconds"),
                "ended_at": None,
                "trim_fractions": [self.trim_w_frac, self.trim_h_frac],
                "saved_count": 0,
                "skipped_similar": 0,
                "skipped_quality": 0
            })
            self._save_metadata_locked()

        return self.get_status()

    def pause_capture(self):
        with self._lock:
            if self.state == "RUNNING":
                self.state = "PAUSED"
            elif self.state == "PAUSED":
                self.state = "RUNNING"
                self.last_saved_wall = 0.0
        return self.get_status()

    def stop_capture(self):
        with self._lock:
            if self.state in ("RUNNING", "PAUSED"):
                self.state = "IDLE"
                for s in reversed(self.metadata.get("sessions", [])):
                    if s.get("session_id") == self.active_session_id:
                        s["ended_at"] = datetime.now().isoformat(timespec="seconds")
                        s["saved_count"] = self.session_saved_count
                        s["skipped_similar"] = self.session_skipped_similar
                        s["skipped_quality"] = self.session_skipped_quality
                        break
                self._save_metadata_locked()
        return self.get_status()

    def maybe_capture_crop(self, padded_face_crop_bgr, det_conf: float = 0.0):
        """
        Called inside /api/predict_frame using the existing YOLO face crop.
        Extracts tight facial ROI, filters near-identical consecutive frames & poor quality,
        and saves ONLY the facial ROI PNG under SignalWell_Dataset/<Label>/.
        """
        if padded_face_crop_bgr is None or padded_face_crop_bgr.size == 0:
            return {"captured": False, "reason": "empty_crop"}

        now_wall = time.time()
        with self._lock:
            if self.state != "RUNNING":
                return {"captured": False, "reason": "not_running"}

            if self.target_per_session > 0 and self.session_saved_count >= self.target_per_session:
                self.state = "IDLE"
                return {"captured": False, "reason": "target_reached"}

            if (now_wall - self.last_saved_wall) < self.min_interval_sec:
                return {"captured": False, "reason": "interval_throttle"}

            roi = extract_tight_roi(padded_face_crop_bgr, self.trim_w_frac, self.trim_h_frac)
            if roi is None or roi.shape[0] < self.min_crop_px or roi.shape[1] < self.min_crop_px:
                self.session_skipped_quality += 1
                return {"captured": False, "reason": "crop_too_small"}

            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            luma_mean = float(gray.mean())
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if luma_mean < 18.0 or luma_mean > 240.0 or sharpness < 12.0:
                self.session_skipped_quality += 1
                return {"captured": False, "reason": "poor_lighting_or_blur"}

            patch = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
            cur_dhash = compute_dhash(gray)
            if self.last_saved_patch is not None:
                mad = float(np.mean(np.abs(patch - self.last_saved_patch)))
                dist = hamming_hex(cur_dhash, self.last_saved_dhash)
                if mad < self.mad_threshold or dist <= self.dhash_threshold:
                    self.session_skipped_similar += 1
                    return {"captured": False, "reason": f"near_duplicate (MAD={mad:.1f}, dHash={dist})"}

            # Save lossless PNG of tight facial ROI (no full webcam frame ever written!)
            cls_dir = os.path.join(self.dataset_dir, self.active_label)
            os.makedirs(cls_dir, exist_ok=True)
            seq_idx = self.session_saved_count + 1
            ts_ms = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            fname = f"{self.active_label}_{self.active_session_id}_{seq_idx:04d}_{ts_ms}.png"
            out_path = os.path.join(cls_dir, fname)
            ok = cv2.imwrite(out_path, roi)
            if not ok or not os.path.exists(out_path):
                return {"captured": False, "reason": "disk_write_failed"}

            with open(out_path, "rb") as f:
                sha256 = hashlib.sha256(f.read()).hexdigest()

            rel_path = os.path.join(self.active_label, fname).replace("\\", "/")
            sample_id = f"SMP-{self.active_session_id}-{seq_idx:04d}"
            raw_h, raw_w = padded_face_crop_bgr.shape[:2]
            roi_h, roi_w = roi.shape[:2]

            record = {
                "sample_id": sample_id,
                "filename": fname,
                "rel_path": rel_path,
                "label": self.active_label,
                "manual_attempted_label": self.active_label,
                "manually_reviewed_label": None,
                "review_status": "unreviewed",
                "reviewed_at": None,
                "review_reason": None,
                "label_source": "manual_attempted_unreviewed",
                "is_verified_ground_truth": False,
                "session_id": self.active_session_id,
                "subject_id": self.active_subject_id,
                "captured_at": datetime.now().isoformat(timespec="milliseconds"),
                "yolo_det_conf": round(float(det_conf), 4),
                "raw_crop_dims": f"{raw_w}x{raw_h}",
                "roi_crop_dims": f"{roi_w}x{roi_h}",
                "trim_fractions": [self.trim_w_frac, self.trim_h_frac],
                "luma_mean": round(luma_mean, 1),
                "sharpness_laplacian": round(sharpness, 1),
                "dhash": cur_dhash,
                "sha256": sha256,
                "status": "valid"
            }

            self.metadata["samples"].append(record)
            self.session_saved_count += 1
            self.last_saved_wall = now_wall
            self.last_saved_patch = patch
            self.last_saved_dhash = cur_dhash

            # Update active session metadata entry and persist periodically / cleanly
            for s in reversed(self.metadata.get("sessions", [])):
                if s.get("session_id") == self.active_session_id:
                    s["saved_count"] = self.session_saved_count
                    s["skipped_similar"] = self.session_skipped_similar
                    s["skipped_quality"] = self.session_skipped_quality
                    break
            self._save_metadata_locked()

            if self.target_per_session > 0 and self.session_saved_count >= self.target_per_session:
                self.state = "IDLE"
                for s in reversed(self.metadata.get("sessions", [])):
                    if s.get("session_id") == self.active_session_id:
                        s["ended_at"] = datetime.now().isoformat(timespec="seconds")
                        break
                self._save_metadata_locked()

            return {"captured": True, "sample_id": sample_id, "rel_path": rel_path, "roi_dims": f"{roi_w}x{roi_h}"}

    def list_samples(self, label: str = None, session_id: str = None, review_status: str = "ALL", limit: int = 40, include_thumbs: bool = True):
        import base64
        with self._lock:
            items = []
            # Scan samples in reverse chronological order
            for s in reversed(self.metadata.get("samples", [])):
                eff_rev = s.get("review_status") or ("excluded" if s.get("status") == "excluded" else ("deleted" if s.get("status") == "deleted" else "unreviewed"))
                if label and label != "ALL" and s.get("label") != label:
                    continue
                if review_status and review_status != "ALL" and eff_rev != review_status:
                    continue
                if session_id and s.get("session_id") != session_id:
                    continue
                full_p = os.path.join(self.dataset_dir, s.get("rel_path", ""))
                if s.get("status") == "excluded" or eff_rev == "excluded":
                    full_p = os.path.join(self.dataset_dir, EXCLUDED_DIRNAME, s.get("label", ""), s.get("filename", ""))
                if s.get("status") == "deleted" or not os.path.exists(full_p):
                    continue
                item = dict(s)
                item.setdefault("manual_attempted_label", s.get("label"))
                item["review_status"] = eff_rev
                item["is_verified_ground_truth"] = False  # Never auto-promoted
                if include_thumbs:
                    img = cv2.imread(full_p)
                    if img is not None:
                        th = cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA)
                        ok, buf = cv2.imencode(".jpg", th, [cv2.IMWRITE_JPEG_QUALITY, 75])
                        if ok:
                            item["thumb_b64"] = "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")
                items.append(item)
                if len(items) >= limit:
                    break
            return items

    def update_sample_status(self, sample_id: str, action: str, reviewed_label: str = None, reason: str = ""):
        """
        action:
          - 'approve': manually confirms displayed expression matches label (or reassigns reviewed_label while preserving manual_attempted_label). Keeps is_verified_ground_truth=False.
          - 'exclude': moves image out of SignalWell_Dataset/<Label>/ into _excluded/<Label>/ (unclear, transitional, or incorrect) and logs reason.
          - 'restore': restores image from _excluded/<Label>/ back into SignalWell_Dataset/<Label>/ as 'unreviewed'.
          - 'delete': deletes file permanently and records deletion in excluded_log.
        """
        with self._lock:
            target_rec = None
            for s in self.metadata.get("samples", []):
                if s.get("sample_id") == sample_id or s.get("filename") == sample_id:
                    target_rec = s
                    break
            if target_rec is None:
                return None

            lbl = target_rec["label"]
            fn = target_rec["filename"]
            active_path = os.path.join(self.dataset_dir, lbl, fn)
            excl_dir = os.path.join(self.dataset_dir, EXCLUDED_DIRNAME, lbl)
            excl_path = os.path.join(excl_dir, fn)
            target_rec.setdefault("manual_attempted_label", lbl)
            target_rec["is_verified_ground_truth"] = False  # Strict invariant

            if action == "approve":
                final_lbl = reviewed_label if reviewed_label in DATASET_CLASSES else lbl
                dest_dir = os.path.join(self.dataset_dir, final_lbl)
                os.makedirs(dest_dir, exist_ok=True)
                dest_path = os.path.join(dest_dir, fn)
                src_path = excl_path if (target_rec.get("status") == "excluded" and os.path.exists(excl_path)) else active_path
                if os.path.exists(src_path) and os.path.abspath(src_path) != os.path.abspath(dest_path):
                    shutil.move(src_path, dest_path)
                target_rec["label"] = final_lbl
                target_rec["rel_path"] = f"{final_lbl}/{fn}"
                target_rec["manually_reviewed_label"] = final_lbl
                target_rec["review_status"] = "approved"
                target_rec["reviewed_at"] = datetime.now().isoformat(timespec="seconds")
                target_rec["review_reason"] = reason or (
                    "reassigned_during_manual_review" if final_lbl != target_rec["manual_attempted_label"] else "confirmed_expression_match"
                )
                target_rec["label_source"] = "manually_reviewed_webcam_label"
                target_rec["status"] = "valid"
                target_rec.pop("excluded_reason", None)
            elif action == "exclude":
                if os.path.exists(active_path):
                    os.makedirs(excl_dir, exist_ok=True)
                    shutil.move(active_path, excl_path)
                target_rec["status"] = "excluded"
                target_rec["review_status"] = "excluded"
                target_rec["manually_reviewed_label"] = None
                target_rec["reviewed_at"] = datetime.now().isoformat(timespec="seconds")
                target_rec["review_reason"] = reason or "manual_unclear_or_transitional"
                target_rec["excluded_reason"] = target_rec["review_reason"]
                self.metadata["excluded_log"].append({
                    "sample_id": target_rec["sample_id"],
                    "rel_path": target_rec["rel_path"],
                    "label": lbl,
                    "manual_attempted_label": target_rec["manual_attempted_label"],
                    "action": "excluded",
                    "reason": target_rec["excluded_reason"],
                    "timestamp": datetime.now().isoformat(timespec="seconds")
                })
            elif action == "restore":
                if os.path.exists(excl_path):
                    os.makedirs(os.path.join(self.dataset_dir, lbl), exist_ok=True)
                    shutil.move(excl_path, active_path)
                target_rec["status"] = "valid"
                target_rec["review_status"] = "unreviewed"
                target_rec["manually_reviewed_label"] = None
                target_rec["label_source"] = "manual_attempted_unreviewed"
                target_rec.pop("excluded_reason", None)
            elif action == "delete":
                for p in (active_path, excl_path):
                    if os.path.exists(p):
                        os.remove(p)
                target_rec["status"] = "deleted"
                target_rec["review_status"] = "deleted"
                target_rec["manually_reviewed_label"] = None
                target_rec["excluded_reason"] = reason or "manual_delete_incorrect"
                self.metadata["excluded_log"].append({
                    "sample_id": target_rec["sample_id"],
                    "rel_path": target_rec["rel_path"],
                    "label": lbl,
                    "manual_attempted_label": target_rec["manual_attempted_label"],
                    "action": "deleted",
                    "reason": target_rec["excluded_reason"],
                    "timestamp": datetime.now().isoformat(timespec="seconds")
                })
            else:
                raise ValueError(f"Unsupported sample action: {action}")

            self._save_metadata_locked()
            return dict(target_rec)

    def get_review_report_locked(self):
        """Builds per-emotion breakdown of approved (training-eligible), unreviewed, excluded, and deleted samples."""
        per_class = {}
        sessions_by_class = {c: set() for c in DATASET_CLASSES}
        for c in DATASET_CLASSES:
            per_class[c] = {
                "class": c,
                "approved_reviewed": 0,
                "unreviewed": 0,
                "excluded": 0,
                "deleted": 0,
                "reassigned_count": 0,
                "distinct_approved_sessions": 0,
            }

        for s in self.metadata.get("samples", []):
            lbl = s.get("label")
            if lbl not in per_class:
                continue
            eff_rev = s.get("review_status") or (
                "excluded" if s.get("status") == "excluded" else ("deleted" if s.get("status") == "deleted" else "unreviewed")
            )
            if eff_rev == "approved" and s.get("status", "valid") == "valid":
                per_class[lbl]["approved_reviewed"] += 1
                if s.get("manually_reviewed_label") and s.get("manual_attempted_label") and s["manually_reviewed_label"] != s["manual_attempted_label"]:
                    per_class[lbl]["reassigned_count"] += 1
                if s.get("session_id"):
                    sessions_by_class[lbl].add(s["session_id"])
            elif eff_rev == "excluded" or s.get("status") == "excluded":
                per_class[lbl]["excluded"] += 1
            elif eff_rev == "deleted" or s.get("status") == "deleted":
                per_class[lbl]["deleted"] += 1
            else:
                per_class[lbl]["unreviewed"] += 1

        for c in DATASET_CLASSES:
            per_class[c]["distinct_approved_sessions"] = len(sessions_by_class[c])

        totals = {
            "approved_reviewed": sum(v["approved_reviewed"] for v in per_class.values()),
            "unreviewed": sum(v["unreviewed"] for v in per_class.values()),
            "excluded": sum(v["excluded"] for v in per_class.values()),
            "deleted": sum(v["deleted"] for v in per_class.values()),
        }
        return {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "label_integrity_note": (
                "Approved webcam crops carry manually_reviewed_label with is_verified_ground_truth=false. "
                "Only review_status=='approved' crops outside _excluded/ are permitted in supervised fine-tuning."
            ),
            "totals": totals,
            "per_emotion": list(per_class.values()),
            "sessions_by_class": {c: sorted(sessions_by_class[c]) for c in DATASET_CLASSES},
        }

    def get_review_report(self):
        with self._lock:
            return self.get_review_report_locked()

    def get_status(self):
        with self._lock:
            counts = self._get_disk_class_counts_locked()
            rev_rep = self.get_review_report_locked()
            approved_map = {r["class"]: r["approved_reviewed"] for r in rev_rep["per_emotion"]}
            unreviewed_map = {r["class"]: r["unreviewed"] for r in rev_rep["per_emotion"]}
            excluded_map = {r["class"]: r["excluded"] for r in rev_rep["per_emotion"]}
            sess_count_map = {r["class"]: r["distinct_approved_sessions"] for r in rev_rep["per_emotion"]}
            total_valid = sum(counts.values())
            progress = {}
            for c in DATASET_CLASSES:
                is_target = c in TARGET_IMPROVEMENT_CLASSES
                t_min = DEFAULT_TARGET_MIN if is_target else 0
                t_max = DEFAULT_TARGET_MAX if is_target else 30
                app_n = approved_map.get(c, 0)
                pct_app = round(min(100.0, (app_n / t_min) * 100.0), 1) if t_min > 0 else (100.0 if app_n > 0 else 0.0)
                pct_raw = round(min(100.0, (counts[c] / t_min) * 100.0), 1) if t_min > 0 else (100.0 if counts[c] > 0 else 0.0)
                progress[c] = {
                    "role": "target_improve" if is_target else "preserve_optional",
                    "count": counts[c],
                    "approved_count": app_n,
                    "unreviewed_count": unreviewed_map.get(c, 0),
                    "excluded_count": excluded_map.get(c, 0),
                    "distinct_approved_sessions": sess_count_map.get(c, 0),
                    "required_sessions": MIN_TARGET_SESSIONS if is_target else 0,
                    "target_min": t_min,
                    "target_max": t_max,
                    "pct_of_min_target": pct_raw,
                    "pct_approved_target": pct_app,
                    "guidance": COLLECTION_GUIDANCE.get(c, ""),
                }
            return {
                "dataset_dir": self.dataset_dir,
                "state": self.state,
                "active_label": self.active_label,
                "active_session_id": self.active_session_id,
                "active_subject_id": self.active_subject_id,
                "trim_fractions": [self.trim_w_frac, self.trim_h_frac],
                "target_per_session": self.target_per_session,
                "target_classes": list(TARGET_IMPROVEMENT_CLASSES),
                "preservation_classes": list(PRESERVATION_CLASSES),
                "collection_guidance": COLLECTION_GUIDANCE,
                "session_saved_count": self.session_saved_count,
                "session_skipped_similar": self.session_skipped_similar,
                "session_skipped_quality": self.session_skipped_quality,
                "total_dataset_images": total_valid,
                "review_totals": rev_rep["totals"],
                "review_per_emotion": rev_rep["per_emotion"],
                "class_counts": counts,
                "class_progress": progress,
                "sessions_count": len(self.metadata.get("sessions", [])),
                "excluded_count": len(self.metadata.get("excluded_log", [])),
            }
