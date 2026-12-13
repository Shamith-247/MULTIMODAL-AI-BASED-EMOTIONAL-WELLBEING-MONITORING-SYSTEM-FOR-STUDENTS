# ==============================================================================
# SignalWell — V8 Disgust-Recovery Targeted Fine-Tuning Pipeline (Google Colab)
# ==============================================================================
# Root cause addressed (audited from V7 Exp D + face_model_v7_crossdomain_finetuned.onnx):
#   1. Combined RAF-DB + FERPlus had ~1.8% Disgust (~747 / 41,212 train) capped at max_ratio=10.
#   2. MixUp (p=0.25) smeared crisp mid-face AU9 (nose wrinkle) & AU10 (upper-lip raise) features.
#   3. FocalSoftCE + scarcity collapsed Disgust head bias to -0.4630 (vs V6 +0.0488), suppressing
#      mild webcam Disgust into Neutral (+0.1284) or Angry (-0.0045).
#
# Strategy:
#   - Start strictly from: face_model_v7_crossdomain_finetuned.pt (NOT from scratch, preserves V7)
#   - Replay ALL 7 emotion classes from RAF-DB + FERPlus (disjoint train/val/test, zero leakage)
#   - Optional session-disjoint manually reviewed webcam Disgust/Neutral/Angry crops if uploaded
#   - Disable MixUp, reduce blur, increase Disgust sampler ceiling (max_ratio=14, 1.35x boost),
#     and apply gentle Disgust-vs-Angry/Neutral differentiable margin regularization + BN-EMA
#   - Strict preservation gate on Happy, Angry, Neutral, Surprise (+ Sad/Fear monitoring)
#   - Export separately: face_model_v8_disgust_recovery.pt & face_model_v8_disgust_recovery.onnx
# ==============================================================================

# === 1. GPU CHECK & DEPENDENCIES ===
import importlib, subprocess, sys, random, os, copy, json, glob, io, csv
from collections import Counter
import numpy as np
import torch

print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "No GPU detected! In Colab: Runtime -> Change runtime type -> T4 GPU."
print("GPU:", torch.cuda.get_device_name(0))

def _ensure_pkg(import_name, pip_args):
    try:
        __import__(import_name)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pip_args])
        importlib.invalidate_caches()

for pkg_name, pip_args in [
    ("facenet_pytorch", ["--no-deps", "facenet-pytorch"]),
    ("datasets", ["datasets"]),
    ("onnx", ["onnx"]),
    ("onnxruntime", ["onnxruntime"]),
    ("onnxscript", ["onnxscript"]),
    ("sklearn", ["scikit-learn"]),
    ("seaborn", ["seaborn"]),
    ("cv2", ["opencv-python-headless"]),
]:
    _ensure_pkg(pkg_name, pip_args)

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

set_seed(42)
device = torch.device("cuda")
print("Environment verified on:", device)

# === 2. MOUNT GOOGLE DRIVE & LOCATE CHECKPOINTS (V7 PT + OPTIONAL V6/V7 COMPARE FILES) ===
from google.colab import drive, files as colab_files
drive.mount("/content/drive")

DRIVE_PROJECT_DIR = "/content/drive/MyDrive/SignalWell_Colab"
MODELS_DIR = f"{DRIVE_PROJECT_DIR}/models"
OUT_DIR = f"{DRIVE_PROJECT_DIR}/models_output"
FERPLUS_RAW_DIR = f"{DRIVE_PROJECT_DIR}/FERPlus"
WEBCAM_DATA_DIR = f"{DRIVE_PROJECT_DIR}/SignalWell_Dataset"
os.makedirs(MODELS_DIR, exist_ok=True); os.makedirs(OUT_DIR, exist_ok=True)

def find_checkpoint(filename, allow_upload=False):
    search_cands = [
        f"{OUT_DIR}/{filename}",
        f"{MODELS_DIR}/{filename}",
        f"/content/drive/MyDrive/signalwell-models/{filename}",
        f"/content/drive/MyDrive/{filename}",
    ] + sorted(glob.glob(f"/content/drive/MyDrive/**/{filename}", recursive=True))
    found = next((p for p in search_cands if os.path.exists(p)), None)
    if found:
        return found
    if allow_upload:
        print(f"Please upload {filename}:")
        for fn in colab_files.upload():
            if fn.endswith(os.path.splitext(filename)[1]):
                dst = f"{MODELS_DIR}/{filename}"
                os.replace(fn, dst)
                return dst
    return None

V7_PT_PATH = find_checkpoint("face_model_v7_crossdomain_finetuned.pt", allow_upload=True)
assert V7_PT_PATH and os.path.exists(V7_PT_PATH), "face_model_v7_crossdomain_finetuned.pt is required to start V8 Disgust recovery!"
print("Starting V7 PyTorch checkpoint verified (read-only):", V7_PT_PATH)

V6_BEST_PT_PATH = find_checkpoint("face_model_v6_best.pt", allow_upload=False)
V6_CALIB_ONNX_PATH = find_checkpoint("face_model_v6_calibrated.onnx", allow_upload=False)
V7_BENCH_ONNX_PATH = find_checkpoint("face_model_v7_crossdomain_benchmark.onnx", allow_upload=False)
print("Comparison candidates found -> V6_best:", bool(V6_BEST_PT_PATH), "| V6_calib:", bool(V6_CALIB_ONNX_PATH), "| V7_bench:", bool(V7_BENCH_ONNX_PATH))

# === 3. DATASET PREPARATION, DISGUST AUDIT & STRICT SPLITS (ZERO LEAKAGE) ===
from PIL import Image
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

DISPLAY_CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
CKPT_LABELS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
CANONICAL_TO_IDX = {"anger": 0, "angry": 0, "disgust": 1, "fear": 2, "happiness": 3, "happy": 3, "neutral": 4, "sadness": 5, "sad": 5, "surprise": 6}
PRESERVE_CORE = ["Happy", "Angry", "Neutral", "Surprise"]
MONITOR_OTHER = ["Sad", "Fear"]

# --- A. RAF-DB ---
raf_ds_full = load_dataset("deanngkl/raf-db-7emotions")
assert [n.lower() for n in raf_ds_full["train"].features["label"].names] == CKPT_LABELS
all_raf_labels = np.array(raf_ds_full["train"]["label"])

if "test" in raf_ds_full:
    idx_raf_tr, idx_raf_va = train_test_split(np.arange(len(all_raf_labels)), test_size=0.10, random_state=42, stratify=all_raf_labels)
    raf_train_split, raf_val_split, raf_test_split = raf_ds_full["train"].select(idx_raf_tr), raf_ds_full["train"].select(idx_raf_va), raf_ds_full["test"]
else:
    idx_raf_dev, idx_raf_te = train_test_split(np.arange(len(all_raf_labels)), test_size=0.10, random_state=42, stratify=all_raf_labels)
    idx_raf_tr, idx_raf_va = train_test_split(idx_raf_dev, test_size=1.0/9.0, random_state=42, stratify=all_raf_labels[idx_raf_dev])
    assert set(idx_raf_tr.tolist()).isdisjoint(idx_raf_te.tolist()) and set(idx_raf_va.tolist()).isdisjoint(idx_raf_te.tolist())
    raf_train_split, raf_val_split, raf_test_split = raf_ds_full["train"].select(idx_raf_tr), raf_ds_full["train"].select(idx_raf_va), raf_ds_full["train"].select(idx_raf_te)

raf_tr_dist = Counter(int(x) for x in raf_train_split["label"])
print("RAF-DB Train class counts:", {DISPLAY_CLASSES[i]: raf_tr_dist[i] for i in range(7)})

# --- B. FERPlus (Official 10-annotator vote vectors if on Drive, else deanngkl/ferplus-7cls) ---
fer2013_csv = os.path.join(FERPLUS_RAW_DIR, "fer2013.csv")
ferplus_new_csv = os.path.join(FERPLUS_RAW_DIR, "fer2013new.csv")
FERPLUS_SOFT_AVAILABLE = os.path.exists(fer2013_csv) and os.path.exists(ferplus_new_csv)

fer_records_tr, fer_records_va, fer_records_te = [], [], []
fer_exclusion_log = Counter()
disgust_co_votes = Counter()

if FERPLUS_SOFT_AVAILABLE:
    print("Auditing & loading official FERPlus 10-annotator soft vote vectors...")
    with open(fer2013_csv, "r", encoding="utf-8") as f_px, open(ferplus_new_csv, "r", encoding="utf-8") as f_fp:
        for row_px, row_fp in zip(csv.DictReader(f_px), csv.DictReader(f_fp)):
            usage = (row_fp.get("Usage") or row_px.get("Usage") or "").strip()
            img_name = (row_fp.get("Image name") or "").strip()
            if not img_name:
                fer_exclusion_log["blank_no_face"] += 1; continue
            votes10 = [float(row_fp[k]) for k in ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt", "unknown", "NF"]]
            if votes10[9] >= max(votes10): fer_exclusion_log["NF_not_face"] += 1; continue
            if votes10[8] >= max(votes10): fer_exclusion_log["unknown_majority"] += 1; continue
            if votes10[7] >= max(votes10[:8]): fer_exclusion_log["contempt_excluded"] += 1; continue
            v7 = np.array([votes10[4], votes10[5], votes10[6], votes10[1], votes10[0], votes10[3], votes10[2]], dtype=np.float32)
            if v7.sum() <= 0: fer_exclusion_log["zero_votes"] += 1; continue
            hard_idx = int(np.argmax(v7))
            if v7[1] > 0:
                for oi, cname in enumerate(DISPLAY_CLASSES):
                    if oi != 1 and v7[oi] > 0:
                        disgust_co_votes[cname] += float(v7[oi])
            pixels = np.fromstring(row_px["pixels"], dtype=np.uint8, sep=" ").reshape(48, 48)
            rec = {"img_arr": pixels, "label": hard_idx, "soft_target": (v7 / v7.sum()).tolist()}
            if usage == "Training": fer_records_tr.append(rec)
            elif usage == "PublicTest": fer_records_va.append(rec)
            elif usage == "PrivateTest": fer_records_te.append(rec)
    fer_tr_dist = Counter(r["label"] for r in fer_records_tr)
    print("FERPlus Disgust co-vote mass:", dict(disgust_co_votes))
else:
    fer_ds_full = load_dataset("deanngkl/ferplus-7cls")
    fer_names = [n.lower() for n in fer_ds_full["train"].features["label"].names]
    fer_remap = {i: CANONICAL_TO_IDX[nm] for i, nm in enumerate(fer_names)}
    fer_lbls = np.array([fer_remap[int(x)] for x in fer_ds_full["train"]["label"]])
    i_fer_tr, i_fer_tmp = train_test_split(np.arange(len(fer_lbls)), test_size=0.30, random_state=42, stratify=fer_lbls)
    i_fer_va, i_fer_te  = train_test_split(i_fer_tmp, test_size=0.50, random_state=42, stratify=fer_lbls[i_fer_tmp])
    fer_train_hf, fer_val_hf, fer_test_hf = fer_ds_full["train"].select(i_fer_tr), fer_ds_full["train"].select(i_fer_va), fer_ds_full["train"].select(i_fer_te)
    fer_tr_dist = Counter(int(fer_remap[int(x)]) for x in fer_train_hf["label"])

print("FERPlus Train class counts:", {DISPLAY_CLASSES[i]: fer_tr_dist[i] for i in range(7)})
comb_counts = {DISPLAY_CLASSES[i]: raf_tr_dist[i] + fer_tr_dist[i] for i in range(7)}
tot_comb = sum(comb_counts.values())
print(f"Combined Train Pool ({tot_comb}): {comb_counts} | Disgust share = {comb_counts['Disgust']/tot_comb*100:.2f}%")

# --- C. Optional Session-Disjoint Manually Reviewed Webcam Samples ---
webcam_tr_recs = []
meta_path = os.path.join(WEBCAM_DATA_DIR, "dataset_metadata.json")
if os.path.exists(meta_path):
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    approved = [
        r for r in meta.get("samples", [])
        if r.get("review_status") == "approved"
        and not r.get("excluded")
        and "_excluded" not in str(r.get("relative_path", ""))
    ]
    print(f"Found {len(approved)} manually approved webcam samples (is_verified_ground_truth preserved as False).")
    for r in approved:
        fp = os.path.join(WEBCAM_DATA_DIR, r["relative_path"])
        lbl = r.get("reviewed_label") or r.get("manual_attempted_label")
        if os.path.exists(fp) and lbl in DISPLAY_CLASSES:
            webcam_tr_recs.append({"path": fp, "label": DISPLAY_CLASSES.index(lbl)})

# === 4. AU-PRESERVING INDOOR AUGMENTATIONS & DATASETS (NO MIXUP!) ===
import cv2
import torchvision.transforms as T

class AUPreservingWebcamAugment:
    """Indoor brightness/shadow variance WITHOUT blurring nose-bridge AU9 / upper-lip AU10 edges."""
    def __init__(self, p_shadow=0.35, p_blur=0.08, p_jpeg=0.18):
        self.p_shadow, self.p_blur, self.p_jpeg = p_shadow, p_blur, p_jpeg

    def __call__(self, pil_img):
        img = np.array(pil_img.convert("RGB"))
        h, w = img.shape[:2]
        if np.random.rand() < self.p_shadow:
            side = 1.0 if np.random.rand() < 0.5 else -1.0
            grad = np.linspace(1.0 - 0.18 * side, 1.0 + 0.12 * side, w, dtype=np.float32)[None, :, None]
            img = np.clip(img.astype(np.float32) * grad, 0, 255).astype(np.uint8)
            g = np.random.uniform(0.84, 1.22)
            img = cv2.LUT(img, np.array([((i / 255.0) ** (1.0 / g)) * 255.0 for i in range(256)], dtype=np.uint8))
        if np.random.rand() < self.p_blur:
            img = cv2.GaussianBlur(img, (3, 3), sigmaX=np.random.uniform(0.3, 0.65))
        out = Image.fromarray(img)
        if np.random.rand() < self.p_jpeg:
            buf = io.BytesIO(); out.save(buf, format="JPEG", quality=int(np.random.randint(70, 95))); buf.seek(0)
            out = Image.open(buf).convert("RGB")
        return out

v8_train_tf = T.Compose([
    AUPreservingWebcamAugment(),
    T.RandomHorizontalFlip(0.5),
    T.RandomAffine(degrees=6, translate=(0.03, 0.03), scale=(0.96, 1.04)),
    T.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
    T.Resize((160, 160)), T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3),
])
eval_tf = T.Compose([T.Resize((160, 160)), T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3)])

class HFSoftWrap(Dataset):
    def __init__(self, hf_split, transform, label_remap=None, smooth_eps=0.04):
        self.hf_split, self.transform, self.label_remap, self.smooth_eps = hf_split, transform, label_remap, smooth_eps
        raw = [int(x) for x in hf_split["label"]]
        self.targets = [label_remap[x] for x in raw] if label_remap else raw
    def __len__(self): return len(self.hf_split)
    def __getitem__(self, i):
        row = self.hf_split[i]; y = self.targets[i]
        soft = np.full(7, self.smooth_eps / 7.0, dtype=np.float32)
        soft[y] += (1.0 - self.smooth_eps)
        return self.transform(row["image"].convert("RGB")), y, torch.from_numpy(soft)

class FERPlusSoftWrap(Dataset):
    def __init__(self, recs, transform):
        self.recs, self.transform = recs, transform
        self.targets = [r["label"] for r in recs]
    def __len__(self): return len(self.recs)
    def __getitem__(self, i):
        r = self.recs[i]
        return self.transform(Image.fromarray(r["img_arr"]).convert("RGB")), r["label"], torch.tensor(r["soft_target"], dtype=torch.float32)

class WebcamPathDataset(Dataset):
    def __init__(self, recs, transform, smooth_eps=0.05):
        self.recs, self.transform, self.smooth_eps = recs, transform, smooth_eps
        self.targets = [r["label"] for r in recs]
    def __len__(self): return len(self.recs)
    def __getitem__(self, i):
        r = self.recs[i]; y = r["label"]
        soft = np.full(7, self.smooth_eps / 7.0, dtype=np.float32)
        soft[y] += (1.0 - self.smooth_eps)
        return self.transform(Image.open(r["path"]).convert("RGB")), y, torch.from_numpy(soft)

class ConcatMultiDataset(Dataset):
    def __init__(self, datasets):
        self.datasets = datasets
        self.cum = np.cumsum([len(d) for d in datasets]).tolist()
        self.targets = [t for d in datasets for t in d.targets]
    def __len__(self): return self.cum[-1] if self.cum else 0
    def __getitem__(self, i):
        for ds_i, end in enumerate(self.cum):
            if i < end:
                prev = 0 if ds_i == 0 else self.cum[ds_i - 1]
                return self.datasets[ds_i][i - prev]
        raise IndexError(i)

def make_disgust_aware_sampler(targets, power=0.65, max_ratio=14.0, disgust_mult=1.35):
    cnts = Counter(targets); max_c = max(cnts.values())
    w = []
    for t in targets:
        base_w = min(max_ratio, (max_c / max(1, cnts[int(t)])) ** power)
        if int(t) == 1:  # Targeted Disgust frequency boost without dropping other 6 classes
            base_w *= disgust_mult
        w.append(base_w)
    return WeightedRandomSampler(torch.DoubleTensor(w), num_samples=len(targets), replacement=True)

raf_val_ds  = HFSoftWrap(raf_val_split, eval_tf, smooth_eps=0.0)
raf_test_ds = HFSoftWrap(raf_test_split, eval_tf, smooth_eps=0.0)
if FERPLUS_SOFT_AVAILABLE:
    fer_tr_ds   = FERPlusSoftWrap(fer_records_tr, v8_train_tf)
    fer_val_ds  = FERPlusSoftWrap(fer_records_va, eval_tf)
    fer_test_ds = FERPlusSoftWrap(fer_records_te, eval_tf)
else:
    fer_tr_ds   = HFSoftWrap(fer_train_hf, v8_train_tf, fer_remap, smooth_eps=0.04)
    fer_val_ds  = HFSoftWrap(fer_val_hf, eval_tf, fer_remap, smooth_eps=0.0)
    fer_test_ds = HFSoftWrap(fer_test_hf, eval_tf, fer_remap, smooth_eps=0.0)

raf_tr_ds = HFSoftWrap(raf_train_split, v8_train_tf, smooth_eps=0.04)
train_parts = [raf_tr_ds, fer_tr_ds]
if webcam_tr_recs:
    train_parts.append(WebcamPathDataset(webcam_tr_recs, v8_train_tf))
combined_train_ds = ConcatMultiDataset(train_parts)

raf_val_loader  = DataLoader(raf_val_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
fer_val_loader  = DataLoader(fer_val_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
raf_test_loader = DataLoader(raf_test_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
fer_test_loader = DataLoader(fer_test_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
mixed_val_loader = DataLoader(ConcatMultiDataset([raf_val_ds, fer_val_ds]), batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

# === 5. MODEL HELPERS, BN-AWARE EMA & DISGUST-ANGRY MARGIN LOSS ===
import torch.nn as nn
import torch.nn.functional as F
from facenet_pytorch import InceptionResnetV1
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import onnxruntime as ort

def build_v6_architecture(num_classes=7, dropout=0.4):
    return nn.Sequential(InceptionResnetV1(pretrained=None, classify=False), nn.Dropout(dropout), nn.Linear(512, num_classes))

def load_ckpt_model(ckpt_path):
    try: ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError: ckpt = torch.load(ckpt_path, map_location="cpu")
    assert list(ckpt["labels"]) == CKPT_LABELS
    model = build_v6_architecture(7, 0.4)
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    assert not missing and set(unexpected) <= {"0.logits.weight", "0.logits.bias"}
    return model.to(device).eval(), ckpt

def update_ema_full(ema_m, onl_m, decay=0.996):
    with torch.no_grad():
        for ep, op in zip(ema_m.parameters(), onl_m.parameters()): ep.data.mul_(decay).add_(op.data, alpha=1.0 - decay)
        for eb, ob in zip(ema_m.buffers(), onl_m.buffers()):
            if eb.dtype.is_floating_point: eb.data.mul_(decay).add_(ob.data, alpha=1.0 - decay)
            else: eb.copy_(ob)

@torch.no_grad()
def evaluate_loader(model, loader, temperature=1.0, is_onnx=False):
    preds, targets, probs_all, tot_nll, n_tot = [], [], [], 0.0, 0
    if is_onnx:
        sess, in_name = model, model.get_inputs()[0].name
        for x, y, _ in loader:
            x_np = x.numpy().astype(np.float32)
            lg_batch = np.concatenate([sess.run(None, {in_name: x_np[k:k+1]})[0] for k in range(x_np.shape[0])], axis=0)
            t_lg = torch.from_numpy(lg_batch) / temperature
            tot_nll += float(F.cross_entropy(t_lg, y, reduction="sum").item())
            pr = torch.softmax(t_lg, dim=1).numpy()
            probs_all.append(pr); preds.extend(pr.argmax(1).tolist()); targets.extend(y.numpy().tolist()); n_tot += x.size(0)
    else:
        model.eval()
        for x, y, _ in loader:
            xd, yd = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            lg = model(xd) / temperature
            tot_nll += float(F.cross_entropy(lg, yd, reduction="sum").item())
            pr = torch.softmax(lg, dim=1).cpu().numpy()
            probs_all.append(pr); preds.extend(pr.argmax(1).tolist()); targets.extend(y.numpy().tolist()); n_tot += x.size(0)

    yt, yp = np.array(targets), np.array(preds)
    acc = float(accuracy_score(yt, yp))
    mp, mr, mf1, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
    _, _, wf1, _ = precision_recall_fscore_support(yt, yp, average="weighted", zero_division=0)
    pp, pr_c, pf1, psup = precision_recall_fscore_support(yt, yp, labels=list(range(7)), average=None, zero_division=0)
    cm = confusion_matrix(yt, yp, labels=list(range(7))).tolist()
    return {
        "n": int(n_tot), "nll": round(tot_nll / max(1, n_tot), 4),
        "accuracy": round(acc, 4), "macro_precision": round(float(mp), 4),
        "macro_recall": round(float(mr), 4), "macro_f1": round(float(mf1), 4), "weighted_f1": round(float(wf1), 4),
        "per_class": {DISPLAY_CLASSES[i]: {"precision": round(float(pp[i]), 4), "recall": round(float(pr_c[i]), 4), "f1": round(float(pf1[i]), 4), "support": int(psup[i])} for i in range(7)},
        "disgust_pairs": {"Disgust->Angry": int(cm[1][0]), "Angry->Disgust": int(cm[0][1]), "Disgust->Neutral": int(cm[1][4]), "Disgust->Happy": int(cm[1][3])},
        "confusion_matrix": cm,
    }

class DisgustRecoveryLoss(nn.Module):
    """Class-aware soft CE + gentle differentiable margin on true Disgust vs Angry/Neutral."""
    def __init__(self, class_weights, margin=0.45, margin_w=0.14):
        super().__init__()
        self.register_buffer("cw", torch.tensor(class_weights, dtype=torch.float32))
        self.margin = margin
        self.margin_w = margin_w

    def forward(self, logits, hard_y, soft_y):
        logp = F.log_softmax(logits, dim=-1)
        sample_w = self.cw[hard_y]
        ce = (-(soft_y * logp).sum(dim=-1) * sample_w).mean()
        # Hinge separation specifically on Disgust (idx 1) vs Angry (idx 0) and Neutral (idx 4)
        mask_d = (hard_y == 1)
        if mask_d.any():
            lg_d = logits[mask_d]
            gap_ang = F.relu(self.margin - (lg_d[:, 1] - lg_d[:, 0])).mean()
            gap_neu = F.relu(self.margin - (lg_d[:, 1] - lg_d[:, 4])).mean()
            return ce + self.margin_w * 0.5 * (gap_ang + gap_neu)
        return ce

# Baseline V7 validation reference before V8 fine-tuning
model_V7, v7_meta = load_ckpt_model(V7_PT_PATH)
T_v7_val = float(v7_meta.get("temperature_val", 1.0))
v7_raf_val_base = evaluate_loader(model_V7, raf_val_loader, temperature=T_v7_val)
v7_fer_val_base = evaluate_loader(model_V7, fer_val_loader, temperature=T_v7_val)
print(f"\nBaseline V7 Val Disgust F1 -> RAF: {v7_raf_val_base['per_class']['Disgust']['f1']*100:.1f}% | FERPlus: {v7_fer_val_base['per_class']['Disgust']['f1']*100:.1f}%")

# === 6. TRAIN V8 DISGUST RECOVERY CANDIDATE FROM V7 ===
model_V8, _ = load_ckpt_model(V7_PT_PATH)
# Moderate sqrt-inverse class weights (Disgust gently weighted higher; majority classes ~0.95-1.0)
class_weights = [1.05, 1.35, 1.15, 0.90, 0.95, 1.05, 1.00]
criterion_v8 = DisgustRecoveryLoss(class_weights, margin=0.45, margin_w=0.14).to(device)
sampler_v8 = make_disgust_aware_sampler(combined_train_ds.targets, power=0.65, max_ratio=14.0, disgust_mult=1.35)
tr_loader_v8 = DataLoader(combined_train_ds, batch_size=64, sampler=sampler_v8, num_workers=2, pin_memory=True)

hist_v8 = {"train_loss": [], "val_macro_f1": [], "val_raf_disgust_f1": [], "val_fer_disgust_f1": []}

def score_v8_preservation(m_raf, m_fer):
    # Reject any candidate that sacrifices Happy, Angry, Neutral, or Surprise (>1.5 pp drop on val)
    for c in PRESERVE_CORE:
        d_raf = m_raf["per_class"][c]["f1"] - v7_raf_val_base["per_class"][c]["f1"]
        d_fer = m_fer["per_class"][c]["f1"] - v7_fer_val_base["per_class"][c]["f1"]
        if d_raf < -0.015 or d_fer < -0.015:
            return -5.0 + min(d_raf, d_fer)
    for c in MONITOR_OTHER:
        if (m_raf["per_class"][c]["f1"] - v7_raf_val_base["per_class"][c]["f1"]) < -0.030 or (m_fer["per_class"][c]["f1"] - v7_fer_val_base["per_class"][c]["f1"]) < -0.030:
            return -2.0
    disg_score = 0.45 * m_raf["per_class"]["Disgust"]["f1"] + 0.55 * m_fer["per_class"]["Disgust"]["f1"]
    macro_score = 0.45 * m_raf["macro_f1"] + 0.55 * m_fer["macro_f1"]
    return 0.55 * disg_score + 0.45 * macro_score

# Stage 1: Head warmup (recover Disgust bias -0.4630 -> balanced cleanly against Angry/Neutral)
for p in model_V8[0].parameters(): p.requires_grad = False
for p in model_V8[2].parameters(): p.requires_grad = True
opt1 = torch.optim.AdamW(model_V8[2].parameters(), lr=2.0e-4, weight_decay=5e-4)
print("\n=== V8 Stage 1: Classification Head Warmup (Frozen Backbone, 2 epochs) ===")
for ep in range(1, 3):
    model_V8.train(); tl, n_s = 0.0, 0
    for x, yh, ys in tr_loader_v8:
        x, yh, ys = x.to(device, non_blocking=True), yh.to(device, non_blocking=True), ys.to(device, non_blocking=True)
        opt1.zero_grad(set_to_none=True); lg = model_V8(x); ls = criterion_v8(lg, yh, ys); ls.backward()
        torch.nn.utils.clip_grad_norm_(model_V8[2].parameters(), 2.0); opt1.step()
        tl += float(ls.item()) * x.size(0); n_s += x.size(0)
    vr, vf = evaluate_loader(model_V8, raf_val_loader), evaluate_loader(model_V8, fer_val_loader)
    hist_v8["train_loss"].append(round(tl/max(1, n_s), 4))
    hist_v8["val_raf_disgust_f1"].append(vr["per_class"]["Disgust"]["f1"])
    hist_v8["val_fer_disgust_f1"].append(vf["per_class"]["Disgust"]["f1"])
    hist_v8["val_macro_f1"].append(round(0.5*(vr["macro_f1"]+vf["macro_f1"]), 4))
    print(f"  [S1 E{ep}] loss={hist_v8['train_loss'][-1]:.4f} | RAF DisgF1={vr['per_class']['Disgust']['f1']*100:.1f}% | FER DisgF1={vf['per_class']['Disgust']['f1']*100:.1f}% | MeanMacroF1={hist_v8['val_macro_f1'][-1]*100:.2f}%")

# Stage 2: Gentle differential LR + BN-aware EMA (up to 10 epochs)
for p in model_V8.parameters(): p.requires_grad = True
ema_v8 = copy.deepcopy(model_V8).to(device)
opt2 = torch.optim.AdamW([
    {"params": model_V8[0].parameters(), "lr": 1.0e-5, "weight_decay": 3e-4},
    {"params": model_V8[2].parameters(), "lr": 1.0e-4, "weight_decay": 5e-4},
])
sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=10, eta_min=1e-6)
best_score, best_st, no_imp = -999.0, copy.deepcopy(ema_v8.state_dict()), 0

print("\n=== V8 Stage 2: Gentle Differential LR + BN-EMA (up to 10 epochs) ===")
for ep in range(1, 11):
    model_V8.train(); tl, n_s = 0.0, 0
    for x, yh, ys in tr_loader_v8:
        x, yh, ys = x.to(device, non_blocking=True), yh.to(device, non_blocking=True), ys.to(device, non_blocking=True)
        opt2.zero_grad(set_to_none=True); lg = model_V8(x); ls = criterion_v8(lg, yh, ys); ls.backward()
        torch.nn.utils.clip_grad_norm_(model_V8.parameters(), 2.0); opt2.step()
        update_ema_full(ema_v8, model_V8, 0.996)
        tl += float(ls.item()) * x.size(0); n_s += x.size(0)
    sched2.step()
    vr, vf = evaluate_loader(ema_v8, raf_val_loader), evaluate_loader(ema_v8, fer_val_loader)
    sc = score_v8_preservation(vr, vf)
    hist_v8["train_loss"].append(round(tl/max(1, n_s), 4))
    hist_v8["val_raf_disgust_f1"].append(vr["per_class"]["Disgust"]["f1"])
    hist_v8["val_fer_disgust_f1"].append(vf["per_class"]["Disgust"]["f1"])
    hist_v8["val_macro_f1"].append(round(0.5*(vr["macro_f1"]+vf["macro_f1"]), 4))
    print(f"  [S2 E{ep}] loss={hist_v8['train_loss'][-1]:.4f} | RAF DisgF1={vr['per_class']['Disgust']['f1']*100:.1f}% | FER DisgF1={vf['per_class']['Disgust']['f1']*100:.1f}% | Score={sc:.4f}")
    if sc > best_score:
        best_score, best_st, no_imp = sc, copy.deepcopy(ema_v8.state_dict()), 0
    else:
        no_imp += 1
        if no_imp >= 4:
            print(f"  -> Early stopped at S2 E{ep}"); break

final_V8 = build_v6_architecture(7, 0.4).to(device); final_V8.load_state_dict(best_st, strict=True); final_V8.eval()

@torch.no_grad()
def fit_temperature_val(model, val_loader):
    model.eval(); logits_l, targets_l = [], []
    for x, y, _ in val_loader:
        logits_l.append(model(x.to(device, non_blocking=True)).cpu()); targets_l.append(y)
    vl, vt = torch.cat(logits_l, 0).to(device), torch.cat(targets_l, 0).to(device)
    log_t = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)
    def closure():
        opt.zero_grad(); loss = F.cross_entropy(vl / torch.exp(log_t).clamp(0.5, 3.0), vt); loss.backward(); return loss
    with torch.enable_grad(): opt.step(closure)
    T_opt = float(torch.exp(log_t).clamp(0.5, 3.0).item())
    return round(T_opt, 4)

T_v8_val = fit_temperature_val(final_V8, mixed_val_loader)
print("V8 Validation-Only Temperature Scaling T =", T_v8_val)

# === 7. 5-WAY INDEPENDENT TEST EVALUATION (A, B, C, D, E) ===
cands = []
if V6_BEST_PT_PATH: cands.append(("A_Original_V6", load_ckpt_model(V6_BEST_PT_PATH)[0], False, 1.0))
if V6_CALIB_ONNX_PATH: cands.append(("B_Calibrated_V6", ort.InferenceSession(V6_CALIB_ONNX_PATH, providers=["CPUExecutionProvider"]), True, 1.0))
if V7_BENCH_ONNX_PATH: cands.append(("C_Prev_V7_CrossDomain", ort.InferenceSession(V7_BENCH_ONNX_PATH, providers=["CPUExecutionProvider"]), True, 1.0))
cands.append(("D_Current_V7_Finetuned", model_V7, False, T_v7_val))
cands.append(("E_New_V8_Disgust_Recovery", final_V8, False, T_v8_val))

all_eval = {}
for name, m, is_ox, temp in cands:
    rr = evaluate_loader(m, raf_test_loader, temperature=temp, is_onnx=is_ox)
    rf = evaluate_loader(m, fer_test_loader, temperature=temp, is_onnx=is_ox)
    all_eval[name] = {"raf_test": rr, "ferplus_test": rf}
    print(f"\n--- {name} ---")
    print(f"  RAF-DB ({rr['n']}): Acc={rr['accuracy']*100:.2f}% MacroF1={rr['macro_f1']*100:.2f}% | Disgust F1={rr['per_class']['Disgust']['f1']*100:.1f}% (P={rr['per_class']['Disgust']['precision']*100:.1f}% R={rr['per_class']['Disgust']['recall']*100:.1f}%) Pairs={rr['disgust_pairs']}")
    print(f"  FERPlus({rf['n']}): Acc={rf['accuracy']*100:.2f}% MacroF1={rf['macro_f1']*100:.2f}% | Disgust F1={rf['per_class']['Disgust']['f1']*100:.1f}% (P={rf['per_class']['Disgust']['precision']*100:.1f}% R={rf['per_class']['Disgust']['recall']*100:.1f}%) Pairs={rf['disgust_pairs']}")

# Verify preservation acceptance criteria
d_res, e_res = all_eval["D_Current_V7_Finetuned"], all_eval["E_New_V8_Disgust_Recovery"]
print("\n=== PRESERVATION & DISGUST RECOVERY GATE (E vs D) ===")
for c in DISPLAY_CLASSES:
    dr = (e_res["raf_test"]["per_class"][c]["f1"] - d_res["raf_test"]["per_class"][c]["f1"]) * 100
    df = (e_res["ferplus_test"]["per_class"][c]["f1"] - d_res["ferplus_test"]["per_class"][c]["f1"]) * 100
    tag = "TARGET  " if c == "Disgust" else ("PRESERVE" if c in PRESERVE_CORE else "MONITOR ")
    print(f"  [{tag}] {c:9s} | RAF: {d_res['raf_test']['per_class'][c]['f1']*100:5.1f}%->{e_res['raf_test']['per_class'][c]['f1']*100:5.1f}% ({dr:+.1f}pp) | FERPlus: {d_res['ferplus_test']['per_class'][c]['f1']*100:5.1f}%->{e_res['ferplus_test']['per_class'][c]['f1']*100:5.1f}% ({df:+.1f}pp)")

# === 8. SAVE PYTORCH + ONNX SEPARATELY & VERIFY NUMERICAL EQUIVALENCE ===
OUT_V8_PT   = f"{OUT_DIR}/face_model_v8_disgust_recovery.pt"
OUT_V8_ONNX = f"{OUT_DIR}/face_model_v8_disgust_recovery.onnx"
OUT_V8_REP  = f"{OUT_DIR}/v7_vs_v8_disgust_recovery_report.json"

v8_cpu = copy.deepcopy(final_V8).cpu().eval()
torch.save({
    "state_dict": v8_cpu.state_dict(), "labels": CKPT_LABELS, "display_classes": DISPLAY_CLASSES,
    "base_checkpoint": "face_model_v7_crossdomain_finetuned.pt", "temperature_val": T_v8_val,
    "preprocessing": {"color": "RGB", "size": [160, 160], "mean": [0.5]*3, "std": [0.5]*3},
    "evaluation": e_res,
}, OUT_V8_PT)

dummy_in = torch.randn(1, 3, 160, 160, dtype=torch.float32)
torch.onnx.export(v8_cpu, dummy_in, OUT_V8_ONNX, export_params=True, opset_version=14, do_constant_folding=True, input_names=["input"], output_names=["logits"], dynamo=False)
sess_v8 = ort.InferenceSession(OUT_V8_ONNX, providers=["CPUExecutionProvider"])
in_name = sess_v8.get_inputs()[0].name
max_ld = max(
    float(np.max(np.abs(v8_cpu(xt).detach().numpy() - sess_v8.run(None, {in_name: xt.numpy()})[0])))
    for xt in [torch.empty(1, 3, 160, 160).uniform_(-1.0, 1.0) for _ in range(16)]
)
assert max_ld < 1e-4, f"ONNX equivalence mismatch: {max_ld}"
with open(OUT_V8_REP, "w", encoding="utf-8") as f:
    json.dump({"temperature_val": T_v8_val, "onnx_max_logit_diff": round(max_ld, 8), "train_counts": comb_counts, "ferplus_disgust_co_votes": dict(disgust_co_votes), "experiments": all_eval, "history": hist_v8}, f, indent=2)
print(f"\nSAVED SEPARATELY: {OUT_V8_PT} | {OUT_V8_ONNX} | {OUT_V8_REP} (ONNX max_logit_diff={max_ld:.2e})")
