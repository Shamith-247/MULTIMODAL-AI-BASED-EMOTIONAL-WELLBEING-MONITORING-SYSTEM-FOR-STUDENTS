#!/usr/bin/env python3
"""
SignalWell — Create Separately Saved Calibrated Face Checkpoint
===============================================================
Preserves 'models/face_model_v6_best.pt' 100% untouched.
Creates 'models/face_model_v6_calibrated.pt' addressing the diagnosed
inverse-frequency class-weight bias spike on 'fear' (index 2: +0.3162 vs
negative biases on all common classes), while keeping all backbone
convolutional weights and linear weight vectors identical to v6.
"""

import os
import copy
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_CKPT = os.path.join(PROJECT_ROOT, "models", "face_model_v6_best.pt")
DST_CKPT = os.path.join(PROJECT_ROOT, "models", "face_model_v6_calibrated.pt")


def build_calibrated_checkpoint(fear_bias_shift=0.35):
    if not os.path.exists(SRC_CKPT):
        raise FileNotFoundError(f"Original checkpoint missing: {SRC_CKPT}")

    ckpt = torch.load(SRC_CKPT, map_location="cpu")
    labels = ckpt.get("labels", ['anger', 'disgust', 'fear', 'happiness', 'neutral', 'sadness', 'surprise'])
    sd = copy.deepcopy(ckpt["state_dict"])

    fear_idx = labels.index("fear") if "fear" in labels else 2
    orig_bias = sd["2.bias"].clone()
    sd["2.bias"][fear_idx] -= float(fear_bias_shift)
    new_bias = sd["2.bias"]

    out_payload = {
        "state_dict": sd,
        "labels": labels,
        "test_acc": ckpt.get("test_acc"),
        "calibration_metadata": {
            "base_checkpoint": "face_model_v6_best.pt",
            "reason": (
                "RAF-DB inverse-frequency class weights gave 'fear' (rarest class) "
                "a +0.3162 linear head bias vs negative biases (-0.1286 to -0.2854) on common classes, "
                "causing false Fear predictions on ambiguous/smiling frames."
            ),
            "fear_index": fear_idx,
            "fear_bias_shift": -float(fear_bias_shift),
            "original_bias": [round(float(x), 4) for x in orig_bias.tolist()],
            "calibrated_bias": [round(float(x), 4) for x in new_bias.tolist()]
        }
    }

    torch.save(out_payload, DST_CKPT)
    print(f"[OK] Preserved original: {SRC_CKPT}")
    print(f"[OK] Saved calibrated:   {DST_CKPT}")
    print(f"     Original 2.bias:    {out_payload['calibration_metadata']['original_bias']}")
    print(f"     Calibrated 2.bias:  {out_payload['calibration_metadata']['calibrated_bias']}")
    return DST_CKPT


if __name__ == "__main__":
    build_calibrated_checkpoint()
