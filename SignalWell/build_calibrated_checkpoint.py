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
import sys
import copy
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

SRC_CKPT = os.path.join(PROJECT_ROOT, "models", "face_model_v6_best.pt")
DST_CKPT = os.path.join(PROJECT_ROOT, "models", "face_model_v6_calibrated.pt")
DST_ONNX = os.path.join(PROJECT_ROOT, "models", "face_model_v6_calibrated.onnx")


def export_onnx(model_state_dict, num_classes=7, onnx_path=DST_ONNX):
    """Deterministically exports the calibrated FaceEmotionModelV6 checkpoint to ONNX."""
    from emotion_classifier import FaceEmotionModelV6
    model = FaceEmotionModelV6(num_classes=num_classes, dropout=0.4)
    missing, unexpected = model.load_state_dict(model_state_dict, strict=False)
    if missing:
        raise RuntimeError(f"Missing keys when exporting ONNX: {missing}")
    bad_unexpected = [k for k in unexpected if not k.startswith("0.logits.")]
    if bad_unexpected:
        raise RuntimeError(f"Unexpected non-logits keys when exporting ONNX: {bad_unexpected}")
    model.eval()
    dummy_input = torch.randn(1, 3, 160, 160, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamo=False
    )
    print(f"[OK] Exported ONNX:      {onnx_path} ({os.path.getsize(onnx_path) / (1024*1024):.1f} MB)")
    return onnx_path


def build_calibrated_checkpoint(fear_bias_shift=0.35, also_export_onnx=True):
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
    if also_export_onnx:
        export_onnx(sd, num_classes=len(labels), onnx_path=DST_ONNX)
    return DST_CKPT


if __name__ == "__main__":
    build_calibrated_checkpoint()
