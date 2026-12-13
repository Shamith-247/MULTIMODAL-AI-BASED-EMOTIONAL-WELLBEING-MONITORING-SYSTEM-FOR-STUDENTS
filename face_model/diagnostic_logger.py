#!/usr/bin/env python3
"""
SignalWell — Live Prediction Diagnostics, Structured Logging & Controlled Expression Testing
=============================================================================================
Implements:
  1. Live prediction diagnostics buffer (timestamps, raw/smoothed class, 7 probs,
     max probability, latency, face crop dimensions, classification success/failure).
  2. Structured JSON & CSV prediction logs saved to SignalWell/diagnostic_reports/.
  3. Controlled Expression Testing Mode where a user selects an attempted expression
     label (Happy, Sad, Disgust, Surprise, Fear, Angry, Neutral) and records actual
     model outputs without treating manual labels as verified dataset ground truth.
  4. Real-time pipeline performance tracking (YOLO ms, emotion ms, total ms, FPS,
     successful vs failed classifications).
"""

import os
import csv
import json
import time
import threading
from datetime import datetime
from collections import Counter, deque

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(SCRIPT_DIR, "diagnostic_reports")
DISPLAY_CLASSES = ['Happy', 'Sad', 'Disgust', 'Surprise', 'Fear', 'Angry', 'Neutral']


class DiagnosticLogger:
    def __init__(self, max_memory_records=2000):
        os.makedirs(REPORTS_DIR, exist_ok=True)
        self._lock = threading.Lock()
        self.start_wall = time.time()
        self.records = deque(maxlen=max_memory_records)

        # Cumulative performance stats (Section 7) & sliding window telemetry
        self.total_frames = 0
        self.successful_classifications = 0
        self.failed_classifications = 0
        self.no_face_frames = 0
        self.yolo_latencies = deque(maxlen=100)
        self.cls_latencies = deque(maxlen=100)
        self.total_latencies = deque(maxlen=100)
        self.completed_frame_times = deque(maxlen=100)
        self.successful_cls_times = deque(maxlen=100)
        self.fps_window_sec = 10.0

        # Controlled Expression Testing state (Section 4)
        self.controlled_active = False
        self.controlled_target = None
        self.controlled_intensity = "standard"
        self.controlled_started_at = 0.0
        self.controlled_stabilize_until = 0.0
        self.controlled_interval_sec = 10
        self.controlled_stabilization_sec = 1.5
        self.controlled_samples = []
        self.controlled_history = []  # Completed tests across expressions

        # Optional Original Crop vs Model Input diagnostic capture (off by default)
        self.input_diag_enabled = False
        self.input_diag_history = deque(maxlen=30)

    def _format_elapsed_mmss(self, now_ts):
        elapsed = max(0, int(now_ts - self.start_wall))
        mins = elapsed // 60
        secs = elapsed % 60
        return f"{mins:02d}:{secs:02d}"

    def record_inference(self,
                         has_face: bool,
                         classification_success: bool,
                         raw_prediction: str,
                         smoothed_prediction: str,
                         probabilities: dict,
                         confidence: float,
                         yolo_latency_ms: float,
                         inference_latency_ms: float,
                         total_latency_ms: float,
                         crop_dimensions: str,
                         profile: str = "improved_v6",
                         raw_logits: list = None,
                          raw_probabilities: dict = None,
                         raw_confidence: float = None,
                         top2_margin: float = None,
                         raw_top2_margin: float = None,
                         is_uncertain: bool = False,
                         raw_is_uncertain: bool = False,
                         uncertainty_status: str = "Confident",
                         crop_thumb: str = "",
                         second_prediction: str = "",
                         second_confidence: float = 0.0,
                         preprocessing_config: dict = None,
                         model_input_thumb: str = ""):
        """
        Records a single inference cycle (success or failure) with exact measured outputs.
        Keeps raw single-frame probabilities/predictions strictly separate from smoothed probabilities/predictions.
        """
        now_ts = time.time()
        mmss = self._format_elapsed_mmss(now_ts)
        iso = datetime.now().isoformat(timespec="seconds")

        def _to_pct_dict(prob_map):
            if prob_map and isinstance(prob_map, dict):
                return {c: round(float(prob_map.get(c, 0.0)) * 100.0, 1) for c in DISPLAY_CLASSES}
            return {c: 0.0 for c in DISPLAY_CLASSES}

        probs_pct = _to_pct_dict(probabilities)
        raw_probs_pct = _to_pct_dict(raw_probabilities) if raw_probabilities else dict(probs_pct)

        conf_pct = round(float(confidence or 0.0) * 100.0, 1)
        raw_conf_pct = round(float(raw_confidence if raw_confidence is not None else (confidence or 0.0)) * 100.0, 1)
        margin_pct = round(float(top2_margin if top2_margin is not None else 0.0) * 100.0, 1)
        raw_margin_pct = round(float(raw_top2_margin if raw_top2_margin is not None else (top2_margin or 0.0)) * 100.0, 1)

        entry = {
            "timestamp": mmss,
            "iso_timestamp": iso,
            "raw_prediction": raw_prediction or ("NO_FACE" if not has_face else "FAILED"),
            "smoothed_prediction": smoothed_prediction or ("NO_FACE" if not has_face else "FAILED"),
            "raw_confidence": raw_conf_pct,
            "smoothed_confidence": conf_pct,
            "confidence": conf_pct,
            "second_prediction": second_prediction,
            "second_confidence": round(float(second_confidence or 0.0) * 100.0, 1),
            "top2_margin_pct": margin_pct,
            "raw_top2_margin_pct": raw_margin_pct,
            "is_uncertain": bool(is_uncertain),
            "raw_is_uncertain": bool(raw_is_uncertain),
            "uncertainty_status": uncertainty_status or "Confident",
            "probabilities": probs_pct,
            "raw_probabilities": raw_probs_pct,
            "smoothed_probabilities": probs_pct,
            "inference_latency_ms": round(float(inference_latency_ms), 1),
            "yolo_latency_ms": round(float(yolo_latency_ms), 1),
            "total_latency_ms": round(float(total_latency_ms), 1),
            "crop_dimensions": crop_dimensions or "0x0",
            "preprocessing_config": preprocessing_config or {},
            "classification_success": bool(classification_success),
            "has_face": bool(has_face),
            "profile": profile
        }
        if raw_logits is not None:
            entry["raw_logits"] = [round(float(x), 3) for x in raw_logits]

        with self._lock:
            self.total_frames += 1
            self.completed_frame_times.append(now_ts)
            self.yolo_latencies.append(float(yolo_latency_ms))
            self.total_latencies.append(float(total_latency_ms))

            if not has_face:
                self.no_face_frames += 1
            elif classification_success:
                self.successful_classifications += 1
                self.successful_cls_times.append(now_ts)
                self.cls_latencies.append(float(inference_latency_ms))
            else:
                self.failed_classifications += 1

            self.records.append(entry)

            if self.controlled_active and classification_success and now_ts >= self.controlled_stabilize_until:
                ctrl_sample = {
                    **entry,
                    "sample_id": len(self.controlled_samples) + 1,
                    "expected_expression": self.controlled_target,
                    "valid": True,
                }
                if crop_thumb:
                    ctrl_sample["crop_thumb"] = crop_thumb
                self.controlled_samples.append(ctrl_sample)

            if self.input_diag_enabled and classification_success:
                self.input_diag_history.append({
                    "timestamp": iso,
                    "crop_dimensions": crop_dimensions or "0x0",
                    "model_input_dimensions": "160x160",
                    "top_emotion": entry["raw_prediction"],
                    "confidence_pct": raw_conf_pct,
                    "second_emotion": second_prediction,
                    "second_confidence_pct": entry["second_confidence"],
                    "smoothed_emotion": entry["smoothed_prediction"],
                    "smoothed_confidence_pct": conf_pct,
                    "probabilities_pct": probs_pct,
                    "preprocessing_config": preprocessing_config or {},
                    "original_crop_thumb": crop_thumb,
                    "model_input_thumb": model_input_thumb,
                })

        return entry

    @staticmethod
    def _latency_stats(values_deque):
        if not values_deque:
            return {"avg": 0.0, "median": 0.0, "p95": 0.0, "last": 0.0}
        arr = sorted(float(v) for v in values_deque)
        n = len(arr)
        avg = sum(arr) / n
        mid = n // 2
        med = arr[mid] if (n % 2 == 1) else (arr[mid - 1] + arr[mid]) * 0.5
        p95_idx = min(n - 1, max(0, int(0.95 * (n - 1))))
        return {
            "avg": round(avg, 1),
            "median": round(med, 1),
            "p95": round(arr[p95_idx], 1),
            "last": round(float(values_deque[-1]), 1),
        }

    def get_performance_summary(self, active_profile="improved_v6"):
        now_ts = time.time()
        with self._lock:
            y_stats = self._latency_stats(self.yolo_latencies)
            e_stats = self._latency_stats(self.cls_latencies)
            t_stats = self._latency_stats(self.total_latencies)

            cutoff = now_ts - self.fps_window_sec
            recent_frames = [t for t in self.completed_frame_times if t >= cutoff]
            recent_cls = [t for t in self.successful_cls_times if t >= cutoff]

            completed_fps = 0.0
            if len(recent_frames) >= 2:
                span = max(0.05, recent_frames[-1] - recent_frames[0])
                completed_fps = (len(recent_frames) - 1) / span
            elif len(recent_frames) == 1 and t_stats["last"] > 0:
                completed_fps = 1000.0 / t_stats["last"]

            cls_per_sec = 0.0
            if len(recent_cls) >= 2:
                span_c = max(0.05, recent_cls[-1] - recent_cls[0])
                cls_per_sec = (len(recent_cls) - 1) / span_c
            elif len(recent_cls) == 1 and t_stats["last"] > 0:
                cls_per_sec = 1000.0 / t_stats["last"]

            return {
                "active_profile": active_profile,
                "fps_window_sec": self.fps_window_sec,
                "window_sample_count": len(self.total_latencies),
                "total_frames": self.total_frames,
                "successful_classifications": self.successful_classifications,
                "failed_classifications": self.failed_classifications,
                "no_face_frames": self.no_face_frames,
                "avg_yolo_latency_ms": y_stats["avg"],
                "median_yolo_latency_ms": y_stats["median"],
                "p95_yolo_latency_ms": y_stats["p95"],
                "last_yolo_latency_ms": y_stats["last"],
                "avg_emotion_latency_ms": e_stats["avg"],
                "median_emotion_latency_ms": e_stats["median"],
                "p95_emotion_latency_ms": e_stats["p95"],
                "last_emotion_latency_ms": e_stats["last"],
                "avg_total_latency_ms": t_stats["avg"],
                "median_total_latency_ms": t_stats["median"],
                "p95_total_latency_ms": t_stats["p95"],
                "last_total_latency_ms": t_stats["last"],
                "actual_avg_fps": round(completed_fps, 2),
                "completed_fps": round(completed_fps, 2),
                "successful_classifications_per_sec": round(cls_per_sec, 2),
            }

    def get_live_snapshot(self, limit=25, active_profile="improved_v6"):
        perf = self.get_performance_summary(active_profile=active_profile)
        with self._lock:
            recent = list(self.records)[-limit:]
            latest = recent[-1] if recent else None
            ctrl_status = {
                "active": self.controlled_active,
                "stabilizing": bool(self.controlled_active and time.time() < self.controlled_stabilize_until),
                "stabilize_remaining_sec": round(max(0.0, self.controlled_stabilize_until - time.time()), 1) if self.controlled_active else 0.0,
                "target_expression": self.controlled_target,
                "sample_count": len(self.controlled_samples),
                "elapsed_sec": round(max(0.0, time.time() - max(self.controlled_started_at, self.controlled_stabilize_until)), 1) if self.controlled_active else 0.0
            }
        return {
            "latest": latest,
            "recent": list(reversed(recent)),
            "performance": perf,
            "controlled_test": ctrl_status
        }

    def export_prediction_logs(self, fmt="json"):
        """Saves all recorded prediction logs to SignalWell/diagnostic_reports/ in JSON or CSV."""
        os.makedirs(REPORTS_DIR, exist_ok=True)
        with self._lock:
            snapshot = list(self.records)

        if fmt == "csv":
            out_path = os.path.join(REPORTS_DIR, "live_prediction_log.csv")
            headers = [
                "timestamp", "iso_timestamp", "profile", "has_face", "classification_success",
                "crop_dimensions", "raw_prediction", "raw_confidence",
                "smoothed_prediction", "smoothed_confidence", "top2_margin_pct",
                "is_uncertain", "uncertainty_status",
                "yolo_latency_ms", "inference_latency_ms", "total_latency_ms",
                "raw_Happy", "raw_Sad", "raw_Disgust", "raw_Surprise", "raw_Fear", "raw_Angry", "raw_Neutral",
                "Happy", "Sad", "Disgust", "Surprise", "Fear", "Angry", "Neutral"
            ]
            with open(out_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(headers)
                for r in snapshot:
                    p = r.get("probabilities", {})
                    rp = r.get("raw_probabilities", p)
                    writer.writerow([
                        r["timestamp"], r["iso_timestamp"], r.get("profile", ""),
                        r["has_face"], r["classification_success"], r["crop_dimensions"],
                        r["raw_prediction"], r.get("raw_confidence", r["confidence"]),
                        r["smoothed_prediction"], r.get("smoothed_confidence", r["confidence"]),
                        r.get("top2_margin_pct", 0.0), r.get("is_uncertain", False),
                        r.get("uncertainty_status", "Confident"),
                        r["yolo_latency_ms"], r["inference_latency_ms"], r["total_latency_ms"],
                        rp.get("Happy", 0.0), rp.get("Sad", 0.0), rp.get("Disgust", 0.0),
                        rp.get("Surprise", 0.0), rp.get("Fear", 0.0), rp.get("Angry", 0.0), rp.get("Neutral", 0.0),
                        p.get("Happy", 0.0), p.get("Sad", 0.0), p.get("Disgust", 0.0),
                        p.get("Surprise", 0.0), p.get("Fear", 0.0), p.get("Angry", 0.0),
                        p.get("Neutral", 0.0)
                    ])
            return out_path
        else:
            out_path = os.path.join(REPORTS_DIR, "live_prediction_log.json")
            payload = {
                "generated_at": datetime.now().isoformat(),
                "total_records": len(snapshot),
                "performance": self.get_performance_summary(),
                "predictions": snapshot
            }
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            return out_path

    # =========================================================================
    # CONTROLLED EXPRESSION TESTING MODE (SECTION 4 / PART 2)
    # =========================================================================
    def start_controlled_test(self, target_expression: str, interval_sec: int = 10, stabilization_sec: float = 1.5, expression_intensity: str = "standard"):
        if target_expression not in DISPLAY_CLASSES:
            target_expression = "Neutral"
        intensity_clean = str(expression_intensity or "standard").strip().lower()
        if intensity_clean not in ("standard", "clear", "mild"):
            intensity_clean = "standard"
        now_ts = time.time()
        stab_s = max(0.0, float(stabilization_sec))
        with self._lock:
            self.controlled_active = True
            self.controlled_target = target_expression
            self.controlled_intensity = intensity_clean
            self.controlled_started_at = now_ts
            self.controlled_stabilization_sec = stab_s
            self.controlled_stabilize_until = now_ts + stab_s
            self.controlled_interval_sec = int(interval_sec)
            self.controlled_samples = []
        return {
            "status": "running",
            "manual_target_label": target_expression,
            "expression_intensity": intensity_clean,
            "interval_sec": int(interval_sec),
            "stabilization_sec": stab_s,
            "note": "Manual testing label (attempted expression), NOT verified ground truth. Buffer cleared with brief stabilization period."
        }

    @staticmethod
    def _compute_controlled_summary(test_id, ts, active_profile, target, duration, all_samples, intensity="standard"):
        valid_samples = [s for s in all_samples if s.get("valid", True)]
        discarded_count = len(all_samples) - len(valid_samples)
        n = len(valid_samples)

        raw_counts = Counter(s["raw_prediction"] for s in valid_samples)
        smooth_counts = Counter(s["smoothed_prediction"] for s in valid_samples)
        uncertain_cnt = sum(1 for s in valid_samples if s.get("is_uncertain"))

        most_freq_raw = raw_counts.most_common(1)[0][0] if raw_counts else "None"
        most_freq_smooth = smooth_counts.most_common(1)[0][0] if smooth_counts else "None"

        avg_probs = {}
        avg_raw_probs = {}
        for c in DISPLAY_CLASSES:
            avg_probs[c] = round(
                sum(s["probabilities"].get(c, 0.0) for s in valid_samples) / n, 2
            ) if n > 0 else 0.0
            avg_raw_probs[c] = round(
                sum(s.get("raw_probabilities", s["probabilities"]).get(c, 0.0) for s in valid_samples) / n, 2
            ) if n > 0 else 0.0

        uncertain_raw_cnt = sum(1 for s in valid_samples if s.get("raw_is_uncertain"))
        crop_dims_seen = sorted({s.get("crop_dimensions", "0x0") for s in valid_samples if s.get("crop_dimensions")})
        prep_cfg = valid_samples[0].get("preprocessing_config", {}) if n > 0 else {}

        distribution = {}
        for cls_name, cnt in smooth_counts.items():
            distribution[cls_name] = {
                "count": cnt,
                "percentage": round((cnt / n) * 100.0, 2) if n > 0 else 0.0
            }

        raw_agree = sum(1 for s in valid_samples if s["raw_prediction"] == target)
        smooth_agree = sum(1 for s in valid_samples if s["smoothed_prediction"] == target)

        transitions = 0
        for i in range(1, n):
            if valid_samples[i]["smoothed_prediction"] != valid_samples[i - 1]["smoothed_prediction"]:
                transitions += 1
        stability_pct = (
            round(((n - 1 - transitions) / (n - 1)) * 100.0, 2) if n > 1 else (100.0 if n == 1 else 0.0)
        )

        # Strip thumbnails only on JSON serialization? Keep lightweight thumbnail for UI sample review
        return {
            "test_id": test_id,
            "timestamp": ts,
            "profile": active_profile,
            "manual_attempted_expression": target,
            "expression_intensity": intensity,
            "is_verified_ground_truth": False,
            "duration_sec": duration,
            "prediction_count": n,
            "total_captured_samples": len(all_samples),
            "discarded_count": discarded_count,
            "uncertain_count": uncertain_cnt,
            "uncertain_pct": round((uncertain_cnt / n) * 100.0, 2) if n > 0 else 0.0,
            "uncertain_raw_count": uncertain_raw_cnt,
            "crop_dimensions_seen": crop_dims_seen,
            "preprocessing_config": prep_cfg,
            "most_frequently_predicted_raw": most_freq_raw,
            "most_frequently_predicted_smoothed": most_freq_smooth,
            "attempted_match_raw_count": raw_agree,
            "attempted_match_smoothed_count": smooth_agree,
            "prediction_stability_pct": stability_pct,
            "consecutive_transitions": transitions,
            "average_raw_probabilities_pct": avg_raw_probs,
            "average_probabilities_pct": avg_probs,
            "average_smoothed_probabilities_pct": avg_probs,
            "prediction_distribution_smoothed": distribution,
            "raw_distribution_counts": dict(raw_counts),
            "attempted_label_agreement_raw_pct": round((raw_agree / n) * 100.0, 2) if n > 0 else 0.0,
            "attempted_label_agreement_smoothed_pct": round((smooth_agree / n) * 100.0, 2) if n > 0 else 0.0,
            "samples": all_samples
        }

    def stop_controlled_test(self, active_profile="improved_v6"):
        with self._lock:
            if not self.controlled_active and not self.controlled_samples:
                return None

            self.controlled_active = False
            target = self.controlled_target or "Neutral"
            intensity = self.controlled_intensity or "standard"
            samples = list(self.controlled_samples)
            duration = round(time.time() - self.controlled_started_at, 2) if self.controlled_started_at else 0.0
            result = self._compute_controlled_summary(
                f"CTRL-{datetime.now().strftime('%H%M%S')}",
                datetime.now().isoformat(timespec="seconds"),
                active_profile,
                target,
                duration,
                samples,
                intensity=intensity,
            )
            self.controlled_history.append(result)
            self._save_controlled_reports_locked()
            return result

    def toggle_controlled_sample_valid(self, test_id: str, sample_id: int, valid: bool):
        """Marks an individual controlled-test sample as valid or discarded and recomputes stats + confusion matrix."""
        with self._lock:
            for idx, t in enumerate(self.controlled_history):
                if t["test_id"] == test_id:
                    updated = False
                    for s in t.get("samples", []):
                        if s.get("sample_id") == int(sample_id):
                            s["valid"] = bool(valid)
                            updated = True
                    if updated:
                        self.controlled_history[idx] = self._compute_controlled_summary(
                            t["test_id"], t["timestamp"], t["profile"],
                            t["manual_attempted_expression"], t["duration_sec"], t["samples"],
                            intensity=t.get("expression_intensity", "standard")
                        )
                        self._save_controlled_reports_locked()
                        return self.controlled_history[idx]
            return None

    def _build_controlled_confusion_matrix_locked(self):
        idx_map = {c: i for i, c in enumerate(DISPLAY_CLASSES)}
        k = len(DISPLAY_CLASSES)
        matrix_raw = [[0] * k for _ in range(k)]
        matrix_smoothed = [[0] * k for _ in range(k)]
        uncertain_by_expected = {c: 0 for c in DISPLAY_CLASSES}
        valid_total = 0

        for t in self.controlled_history:
            gt = t.get("manual_attempted_expression")
            if gt not in idx_map:
                continue
            r_i = idx_map[gt]
            for s in t.get("samples", []):
                if not s.get("valid", True):
                    continue
                valid_total += 1
                if s.get("is_uncertain"):
                    uncertain_by_expected[gt] += 1
                raw_p = s.get("raw_prediction")
                sm_p = s.get("smoothed_prediction")
                if raw_p in idx_map:
                    matrix_raw[r_i][idx_map[raw_p]] += 1
                if sm_p in idx_map:
                    matrix_smoothed[r_i][idx_map[sm_p]] += 1

        disg_idx = idx_map["Disgust"]
        ang_idx = idx_map["Angry"]
        neu_idx = idx_map["Neutral"]
        disg_samples = [
            s for t in self.controlled_history if t.get("manual_attempted_expression") == "Disgust"
            for s in t.get("samples", []) if s.get("valid", True)
        ]
        disg_n = len(disg_samples)
        disg_avg_prob = (
            round(
                sum(float(s.get("raw_probabilities", s.get("probabilities", {})).get("Disgust", 0.0)) for s in disg_samples) / disg_n,
                2,
            )
            if disg_n > 0 else 0.0
        )
        disg_top1_pct = round((matrix_raw[disg_idx][disg_idx] / disg_n) * 100.0, 2) if disg_n > 0 else 0.0

        return {
            "matrix_note": "Controlled user-test confusion matrix over manual attempted labels, NOT a formal independent dataset benchmark.",
            "is_verified_ground_truth": False,
            "labels": list(DISPLAY_CLASSES),
            "total_valid_samples": valid_total,
            "matrix_raw_predictions": matrix_raw,
            "matrix_smoothed_predictions": matrix_smoothed,
            "uncertain_counts_by_attempted_expression": uncertain_by_expected,
            "disgust_diagnostics": {
                "valid_disgust_samples": disg_n,
                "avg_disgust_raw_prob_pct": disg_avg_prob,
                "disgust_top1_raw_agreement_pct": disg_top1_pct,
                "disgust_to_angry_raw": int(matrix_raw[disg_idx][ang_idx]),
                "angry_to_disgust_raw": int(matrix_raw[ang_idx][disg_idx]),
                "disgust_to_neutral_raw": int(matrix_raw[disg_idx][neu_idx]),
            },
        }

    def get_controlled_report(self):
        with self._lock:
            return {
                "disclaimer": (
                    "Manual attempted expression labels are testing targets only, "
                    "not verified ground-truth annotations. Agreement rates reflect "
                    "attempted-expression alignment, not independent dataset accuracy."
                ),
                "active_test": {
                    "active": self.controlled_active,
                    "manual_attempted_expression": self.controlled_target,
                    "current_sample_count": len(self.controlled_samples)
                },
                "completed_tests": list(self.controlled_history),
                "controlled_confusion_matrix": self._build_controlled_confusion_matrix_locked(),
            }

    def _save_controlled_reports_locked(self):
        os.makedirs(REPORTS_DIR, exist_ok=True)
        json_path = os.path.join(REPORTS_DIR, "controlled_expression_report.json")
        csv_path = os.path.join(REPORTS_DIR, "controlled_expression_report.csv")

        # Save JSON without bloating disk with base64 crop thumbs if huge? Keep compact export copy without crop_thumb blobs
        compact_tests = []
        for t in self.controlled_history:
            t_copy = dict(t)
            t_copy["samples"] = [{k: v for k, v in s.items() if k != "crop_thumb"} for s in t.get("samples", [])]
            compact_tests.append(t_copy)

        payload = {
            "generated_at": datetime.now().isoformat(),
            "disclaimer": "Manual target labels reflect attempted expression during live testing, not verified ground truth.",
            "controlled_confusion_matrix": self._build_controlled_confusion_matrix_locked(),
            "tests": compact_tests
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        headers = [
            "test_id", "timestamp", "profile", "manual_attempted_expression", "is_verified_ground_truth",
            "duration_sec", "prediction_count", "discarded_count", "uncertain_count", "uncertain_pct",
            "attempted_match_raw_count", "attempted_match_smoothed_count",
            "most_frequently_predicted_raw", "most_frequently_predicted_smoothed",
            "prediction_stability_pct", "consecutive_transitions",
            "attempted_label_agreement_raw_pct", "attempted_label_agreement_smoothed_pct",
            "raw_avg_Happy", "raw_avg_Sad", "raw_avg_Disgust", "raw_avg_Surprise", "raw_avg_Fear", "raw_avg_Angry", "raw_avg_Neutral",
            "avg_Happy", "avg_Sad", "avg_Disgust", "avg_Surprise", "avg_Fear", "avg_Angry", "avg_Neutral"
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(headers)
            for t in self.controlled_history:
                ap = t["average_probabilities_pct"]
                arp = t.get("average_raw_probabilities_pct", ap)
                w.writerow([
                    t["test_id"], t["timestamp"], t["profile"], t["manual_attempted_expression"], False,
                    t["duration_sec"], t["prediction_count"], t.get("discarded_count", 0),
                    t.get("uncertain_count", 0), t.get("uncertain_pct", 0.0),
                    t.get("attempted_match_raw_count", 0), t.get("attempted_match_smoothed_count", 0),
                    t["most_frequently_predicted_raw"], t["most_frequently_predicted_smoothed"],
                    t.get("prediction_stability_pct", 0.0), t.get("consecutive_transitions", 0),
                    t["attempted_label_agreement_raw_pct"], t["attempted_label_agreement_smoothed_pct"],
                    arp.get("Happy", 0.0), arp.get("Sad", 0.0), arp.get("Disgust", 0.0),
                    arp.get("Surprise", 0.0), arp.get("Fear", 0.0), arp.get("Angry", 0.0), arp.get("Neutral", 0.0),
                    ap.get("Happy", 0.0), ap.get("Sad", 0.0), ap.get("Disgust", 0.0),
                    ap.get("Surprise", 0.0), ap.get("Fear", 0.0), ap.get("Angry", 0.0), ap.get("Neutral", 0.0)
                ])
        return json_path, csv_path
