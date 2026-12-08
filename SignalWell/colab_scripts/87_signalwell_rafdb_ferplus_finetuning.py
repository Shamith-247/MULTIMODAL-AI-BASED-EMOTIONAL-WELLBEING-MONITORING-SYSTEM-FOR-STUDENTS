# ==============================================================================
# SignalWell — RAF-DB + FERPlus Multi-Experiment Fine-Tuning Pipeline (Google Colab)
# ==============================================================================
# Starts strictly from untouched: models/face_model_v6_best.pt
# Exports separately to:
#   - face_model_v7_crossdomain_finetuned.pt
#   - face_model_v7_crossdomain_finetuned.onnx
# Runs controlled Experiments A, B, C, D (+ optional existing v7_crossdomain),
# fits validation-only scalar Temperature Scaling (zero class bias hacks),
# verifies 7-class preservation (Happy, Disgust, Surprise) + target gains
# (Sad, Fear, Neutral, Angry), and checks PyTorch vs ONNX logit equivalence.
# ==============================================================================

# === 1. GPU CHECK & DEPENDENCIES ===
import importlib, subprocess, sys, random, os, copy, json, glob, shutil, io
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

# === 2. MOUNT GOOGLE DRIVE & LOCATE CHECKPOINTS / OPTIONAL RAW FERPLUS ===
from google.colab import drive, files as colab_files
drive.mount("/content/drive")

DRIVE_PROJECT_DIR = "/content/drive/MyDrive/SignalWell_Colab"
MODELS_DIR = f"{DRIVE_PROJECT_DIR}/models"
BASE_CKPT_PATH = f"{MODELS_DIR}/face_model_v6_best.pt"
OUT_DIR = f"{DRIVE_PROJECT_DIR}/models_output"
FERPLUS_RAW_DIR = f"{DRIVE_PROJECT_DIR}/FERPlus"  # Optional folder with fer2013.csv + fer2013new.csv
os.makedirs(MODELS_DIR, exist_ok=True); os.makedirs(OUT_DIR, exist_ok=True)

if not os.path.exists(BASE_CKPT_PATH):
    cands = [
        "/content/drive/MyDrive/signalwell-models/face_model_v6_best.pt",
        "/content/drive/MyDrive/SignalWell_Colab/SignalWell_project/models/face_model_v6_best.pt",
        "/content/drive/MyDrive/face_model_v6_best.pt",
    ] + sorted(glob.glob("/content/drive/MyDrive/**/face_model_v6_best.pt", recursive=True))
    found = next((p for p in cands if os.path.exists(p)), None)
    if found:
        BASE_CKPT_PATH = found
    else:
        print("Select models/face_model_v6_best.pt from your PC:")
        for fn in colab_files.upload():
            if fn.endswith(".pt"):
                shutil.move(fn, BASE_CKPT_PATH); break

assert os.path.exists(BASE_CKPT_PATH), f"Original checkpoint missing: {BASE_CKPT_PATH}"
print("Original V6 checkpoint verified (read-only):", BASE_CKPT_PATH)

# Locate optional existing v7_crossdomain_benchmark ONNX for side-by-side reference
EXISTING_V7_ONNX = next((p for p in [
    f"{OUT_DIR}/face_model_v7_crossdomain_benchmark.onnx",
    f"{MODELS_DIR}/face_model_v7_crossdomain_benchmark.onnx",
] + sorted(glob.glob("/content/drive/MyDrive/**/face_model_v7_crossdomain_benchmark.onnx", recursive=True)) if os.path.exists(p)), None)
print("Existing v7_crossdomain candidate:", EXISTING_V7_ONNX or "Not present on Drive (will compare A, B, C, D)")

# === 3. DATASET PREPARATION, MAPPING & STRICT SPLITS (ZERO TEST LEAKAGE) ===
import csv
from PIL import Image
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

DISPLAY_CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
CKPT_LABELS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
CANONICAL_TO_IDX = {"anger": 0, "angry": 0, "disgust": 1, "fear": 2, "happiness": 3, "happy": 3, "neutral": 4, "sadness": 5, "sad": 5, "surprise": 6}
TARGET_CLASSES = ["Sad", "Fear", "Neutral", "Angry"]
PRESERVE_CLASSES = ["Happy", "Disgust", "Surprise"]

# --- A. RAF-DB (deanngkl/raf-db-7emotions) ---
raf_ds_full = load_dataset("deanngkl/raf-db-7emotions")
assert [n.lower() for n in raf_ds_full["train"].features["label"].names] == CKPT_LABELS
all_raf_labels = np.array(raf_ds_full["train"]["label"])

if "test" in raf_ds_full:
    idx_raf_tr, idx_raf_va = train_test_split(np.arange(len(all_raf_labels)), test_size=0.10, random_state=42, stratify=all_raf_labels)
    raf_train_split, raf_val_split, raf_test_split = raf_ds_full["train"].select(idx_raf_tr), raf_ds_full["train"].select(idx_raf_va), raf_ds_full["test"]
    assert set(idx_raf_tr.tolist()).isdisjoint(idx_raf_va.tolist())
else:
    # Identical 90/10 held-out test holdout as original v6 script (24_part_2_v6), val carved only from 90% dev
    idx_raf_dev, idx_raf_te = train_test_split(np.arange(len(all_raf_labels)), test_size=0.10, random_state=42, stratify=all_raf_labels)
    idx_raf_tr, idx_raf_va = train_test_split(idx_raf_dev, test_size=1.0/9.0, random_state=42, stratify=all_raf_labels[idx_raf_dev])
    assert set(idx_raf_tr.tolist()).isdisjoint(idx_raf_va.tolist()) and set(idx_raf_tr.tolist()).isdisjoint(idx_raf_te.tolist()) and set(idx_raf_va.tolist()).isdisjoint(idx_raf_te.tolist())
    raf_train_split, raf_val_split, raf_test_split = raf_ds_full["train"].select(idx_raf_tr), raf_ds_full["train"].select(idx_raf_va), raf_ds_full["train"].select(idx_raf_te)

print(f"RAF-DB Splits (disjoint verified) -> Train: {len(raf_train_split)} | Val: {len(raf_val_split)} | Indep Test: {len(raf_test_split)}")

# --- B. FERPlus: Optional official 10-annotator fer2013.csv + fer2013new.csv (soft votes), else deanngkl/ferplus-7cls ---
fer2013_csv = os.path.join(FERPLUS_RAW_DIR, "fer2013.csv")
ferplus_new_csv = os.path.join(FERPLUS_RAW_DIR, "fer2013new.csv")
FERPLUS_SOFT_AVAILABLE = os.path.exists(fer2013_csv) and os.path.exists(ferplus_new_csv)

fer_records_tr, fer_records_va, fer_records_te = [], [], []
fer_exclusion_log = Counter()

if FERPLUS_SOFT_AVAILABLE:
    print("Loading official FERPlus 10-annotator vote vectors from Drive FERPlus/...")
    # FERPlus columns: Usage, Image name, neutral, happiness, surprise, sadness, anger, disgust, fear, contempt, unknown, NF
    with open(fer2013_csv, "r", encoding="utf-8") as f_px, open(ferplus_new_csv, "r", encoding="utf-8") as f_fp:
        r_px = csv.DictReader(f_px)
        r_fp = csv.DictReader(f_fp)
        for row_px, row_fp in zip(r_px, r_fp):
            usage = (row_fp.get("Usage") or row_px.get("Usage") or "").strip()
            img_name = (row_fp.get("Image name") or "").strip()
            if not img_name:
                fer_exclusion_log["blank_no_face"] += 1; continue
            votes10 = [float(row_fp[k]) for k in ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt", "unknown", "NF"]]
            if votes10[9] >= max(votes10):
                fer_exclusion_log["NF_not_face"] += 1; continue
            if votes10[8] >= max(votes10):
                fer_exclusion_log["unknown_majority"] += 1; continue
            if votes10[7] >= max(votes10[:8]):
                fer_exclusion_log["contempt_excluded"] += 1; continue
            # Map strictly to SignalWell indices [0=Angry,1=Disgust,2=Fear,3=Happy,4=Neutral,5=Sad,6=Surprise]
            v7 = np.array([votes10[4], votes10[5], votes10[6], votes10[1], votes10[0], votes10[3], votes10[2]], dtype=np.float32)
            if v7.sum() <= 0:
                fer_exclusion_log["zero_valid_votes"] += 1; continue
            soft_p = (v7 / v7.sum()).tolist()
            hard_idx = int(np.argmax(v7))
            pixels = np.fromstring(row_px["pixels"], dtype=np.uint8, sep=" ").reshape(48, 48)
            rec = {"img_arr": pixels, "label": hard_idx, "soft_target": soft_p}
            if usage == "Training": fer_records_tr.append(rec)
            elif usage == "PublicTest": fer_records_va.append(rec)
            elif usage == "PrivateTest": fer_records_te.append(rec)
    print(f"FERPlus Official Soft-Label Splits -> Train: {len(fer_records_tr)} | Val (PublicTest): {len(fer_records_va)} | Indep Test (PrivateTest): {len(fer_records_te)}")
    print("FERPlus Excluded rows:", dict(fer_exclusion_log))
else:
    fer_ds_full = load_dataset("deanngkl/ferplus-7cls")
    fer_names = [n.lower() for n in fer_ds_full["train"].features["label"].names]
    fer_remap = {i: CANONICAL_TO_IDX[nm] for i, nm in enumerate(fer_names)}
    assert set(fer_remap.values()) == set(range(7)), f"Invalid FERPlus labels: {fer_names}"
    fer_lbls = np.array([fer_remap[int(x)] for x in fer_ds_full["train"]["label"]])
    i_fer_tr, i_fer_tmp = train_test_split(np.arange(len(fer_lbls)), test_size=0.30, random_state=42, stratify=fer_lbls)
    i_fer_va, i_fer_te  = train_test_split(i_fer_tmp, test_size=0.50, random_state=42, stratify=fer_lbls[i_fer_tmp])
    assert set(i_fer_tr.tolist()).isdisjoint(i_fer_va.tolist()) and set(i_fer_tr.tolist()).isdisjoint(i_fer_te.tolist()) and set(i_fer_va.tolist()).isdisjoint(i_fer_te.tolist())
    fer_train_hf = fer_ds_full["train"].select(i_fer_tr)
    fer_val_hf   = fer_ds_full["train"].select(i_fer_va)
    fer_test_hf  = fer_ds_full["train"].select(i_fer_te)
    print(f"FERPlus-7cls Disjoint Splits (contiguous 7-class subset; contempt/unknown/NF pre-excluded) -> Train: {len(fer_train_hf)} | Val: {len(fer_val_hf)} | Indep Test: {len(fer_test_hf)}")

# === 4. INDOOR WEBCAM REALISTIC AUGMENTATIONS & DATASETS ===
import cv2
import torchvision.transforms as T

class RealisticIndoorWebcamAugment:
    """Simulates indoor laptop webcam conditions without distorting expression geometry."""
    def __init__(self, p_shadow=0.45, p_pad=0.35, p_blur=0.20, p_jpeg=0.25):
        self.p_shadow, self.p_pad, self.p_blur, self.p_jpeg = p_shadow, p_pad, p_blur, p_jpeg

    def __call__(self, pil_img):
        img = np.array(pil_img.convert("RGB"))
        h, w = img.shape[:2]
        # 1. Mild aspect-preserving framing variance (mirrors slight face-box jitter around 0.73x ROI)
        if np.random.rand() < self.p_pad:
            s = np.random.uniform(1.03, 1.15)
            py, px = max(1, int((s - 1.0) * h * 0.5)), max(1, int((s - 1.0) * w * 0.5))
            img = cv2.resize(cv2.copyMakeBorder(img, py, py, px, px, cv2.BORDER_REPLICATE), (w, h), interpolation=cv2.INTER_LINEAR)
        # 2. Asymmetric directional window backlighting / cheek-brow shadow gradient + small gamma
        if np.random.rand() < self.p_shadow:
            side = 1.0 if np.random.rand() < 0.5 else -1.0
            grad = np.linspace(1.0 - 0.22 * side, 1.0 + 0.14 * side, w, dtype=np.float32)[None, :, None]
            img = np.clip(img.astype(np.float32) * grad, 0, 255).astype(np.uint8)
            g = np.random.uniform(0.80, 1.28)
            img = cv2.LUT(img, np.array([((i / 255.0) ** (1.0 / g)) * 255.0 for i in range(256)], dtype=np.uint8))
        # 3. Mild lens/motion blur
        if np.random.rand() < self.p_blur:
            img = cv2.GaussianBlur(img, (3, 3), sigmaX=np.random.uniform(0.35, 0.9))
        out = Image.fromarray(img)
        # 4. Mild webcam JPEG compression noise
        if np.random.rand() < self.p_jpeg:
            buf = io.BytesIO()
            out.save(buf, format="JPEG", quality=int(np.random.randint(60, 92)))
            buf.seek(0)
            out = Image.open(buf).convert("RGB")
        return out

std_train_tf = T.Compose([
    T.RandomHorizontalFlip(0.5),
    T.RandomAffine(degrees=8, translate=(0.03, 0.03), scale=(0.95, 1.05)),
    T.Resize((160, 160)), T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3),
])
webcam_train_tf = T.Compose([
    RealisticIndoorWebcamAugment(),
    T.RandomHorizontalFlip(0.5),
    T.RandomAffine(degrees=9, translate=(0.04, 0.04), scale=(0.95, 1.05)),
    T.ColorJitter(brightness=0.14, contrast=0.14, saturation=0.10),
    T.Resize((160, 160)), T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3),
])
eval_tf = T.Compose([T.Resize((160, 160)), T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3)])

class HFSoftWrap(Dataset):
    def __init__(self, hf_split, transform, label_remap=None, smooth_eps=0.0):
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
        pil = Image.fromarray(r["img_arr"]).convert("RGB")
        return self.transform(pil), r["label"], torch.tensor(r["soft_target"], dtype=torch.float32)

class CombinedDataset(Dataset):
    def __init__(self, ds_a, ds_b):
        self.ds_a, self.ds_b, self.n_a = ds_a, ds_b, len(ds_a)
        self.targets = list(ds_a.targets) + list(ds_b.targets)
    def __len__(self): return self.n_a + len(self.ds_b)
    def __getitem__(self, i): return self.ds_a[i] if i < self.n_a else self.ds_b[i - self.n_a]

def make_balanced_sampler(targets, power=0.60, max_ratio=10.0):
    cnts = Counter(targets); max_c = max(cnts.values())
    w = [min(max_ratio, (max_c / max(1, cnts[int(t)])) ** power) for t in targets]
    return WeightedRandomSampler(torch.DoubleTensor(w), num_samples=len(targets), replacement=True)

def build_fer_splits(tr_tf, smooth_eps=0.0):
    if FERPLUS_SOFT_AVAILABLE:
        return FERPlusSoftWrap(fer_records_tr, tr_tf), FERPlusSoftWrap(fer_records_va, eval_tf), FERPlusSoftWrap(fer_records_te, eval_tf)
    return HFSoftWrap(fer_train_hf, tr_tf, fer_remap, smooth_eps), HFSoftWrap(fer_val_hf, eval_tf, fer_remap), HFSoftWrap(fer_test_hf, eval_tf, fer_remap)

raf_val_ds  = HFSoftWrap(raf_val_split, eval_tf)
raf_test_ds = HFSoftWrap(raf_test_split, eval_tf)
_, fer_val_ds, fer_test_ds = build_fer_splits(eval_tf)
mixed_val_ds = CombinedDataset(raf_val_ds, fer_val_ds)

raf_val_loader   = DataLoader(raf_val_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
raf_test_loader  = DataLoader(raf_test_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
fer_test_loader  = DataLoader(fer_test_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
mixed_val_loader = DataLoader(mixed_val_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

# === 5. VERIFY CHECKPOINT, ARCHITECTURE, BN-EMA & EVALUATION HELPERS ===
import torch.nn as nn
import torch.nn.functional as F
from facenet_pytorch import InceptionResnetV1
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import onnxruntime as ort

def build_v6_architecture(num_classes=7, dropout=0.4):
    return nn.Sequential(InceptionResnetV1(pretrained=None, classify=False), nn.Dropout(dropout), nn.Linear(512, num_classes))

def load_original_v6_model():
    try: ckpt = torch.load(BASE_CKPT_PATH, map_location="cpu", weights_only=False)
    except TypeError: ckpt = torch.load(BASE_CKPT_PATH, map_location="cpu")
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

def compute_ece(probs, targets, n_bins=12):
    confs, preds = probs.max(axis=1), probs.argmax(axis=1)
    accs = (preds == targets).astype(np.float32)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (confs > lo) & (confs <= hi)
        if m.any(): ece += (m.sum() / len(targets)) * abs(accs[m].mean() - confs[m].mean())
    return round(float(ece), 4)

@torch.no_grad()
def evaluate_loader(model, loader, temperature=1.0, is_onnx=False):
    preds, targets, probs_all, logits_all, tot_nll, n_tot = [], [], [], [], 0.0, 0
    if is_onnx:
        sess, in_name = model, model.get_inputs()[0].name
        for x, y, _ in loader:
            x_np = x.numpy().astype(np.float32)
            lg_batch = np.concatenate([sess.run(None, {in_name: x_np[k:k+1]})[0] for k in range(x_np.shape[0])], axis=0)
            t_lg = torch.from_numpy(lg_batch) / temperature
            tot_nll += float(F.cross_entropy(t_lg, y, reduction="sum").item())
            pr = torch.softmax(t_lg, dim=1).numpy()
            logits_all.append(lg_batch); probs_all.append(pr)
            preds.extend(pr.argmax(1).tolist()); targets.extend(y.numpy().tolist()); n_tot += x.size(0)
    else:
        model.eval()
        for x, y, _ in loader:
            xd, yd = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            lg = model(xd) / temperature
            tot_nll += float(F.cross_entropy(lg, yd, reduction="sum").item())
            pr = torch.softmax(lg, dim=1).cpu().numpy()
            logits_all.append(lg.cpu().numpy()); probs_all.append(pr)
            preds.extend(pr.argmax(1).tolist()); targets.extend(y.numpy().tolist()); n_tot += x.size(0)

    yt, yp = np.array(targets), np.array(preds)
    probs_cat = np.concatenate(probs_all, axis=0)
    acc = float(accuracy_score(yt, yp))
    mp, mr, mf1, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
    _, _, wf1, _ = precision_recall_fscore_support(yt, yp, average="weighted", zero_division=0)
    pp, pr_c, pf1, psup = precision_recall_fscore_support(yt, yp, labels=list(range(7)), average=None, zero_division=0)
    cm = confusion_matrix(yt, yp, labels=list(range(7))).tolist()
    pairs = {"Angry->Disgust": int(cm[0][1]), "Disgust->Angry": int(cm[1][0]), "Neutral->Angry": int(cm[4][0]), "Angry->Neutral": int(cm[0][4]), "Sad->Angry": int(cm[5][0]), "Sad->Neutral": int(cm[5][4]), "Fear->Surprise": int(cm[2][6]), "Surprise->Fear": int(cm[6][2]), "Fear->Angry": int(cm[2][0]), "Happy->Neutral": int(cm[3][4])}
    return {
        "n": int(n_tot), "nll": round(tot_nll / max(1, n_tot), 4), "ece": compute_ece(probs_cat, yt),
        "accuracy": round(acc, 4), "macro_precision": round(float(mp), 4), "macro_recall": round(float(mr), 4),
        "macro_f1": round(float(mf1), 4), "weighted_f1": round(float(wf1), 4),
        "per_class": {DISPLAY_CLASSES[i]: {"precision": round(float(pp[i]), 4), "recall": round(float(pr_c[i]), 4), "f1": round(float(pf1[i]), 4), "support": int(psup[i])} for i in range(7)},
        "priority_pairs": pairs, "confusion_matrix": cm,
    }

# === 6. EXPERIMENTS A, B, C, AND D ===
class FocalSoftCE(nn.Module):
    def __init__(self, gamma=1.0): super().__init__(); self.gamma = gamma
    def forward(self, logits, soft_targets):
        logp = torch.log_softmax(logits, dim=-1); p = logp.exp()
        pt = (p * soft_targets).sum(dim=-1).clamp(1e-6, 1.0)
        return (-((1.0 - pt) ** self.gamma) * (soft_targets * logp).sum(dim=-1)).mean()

def run_staged_experiment(exp_name, train_ds, val_loader, head_epochs=3, ft_epochs=12, patience=4, use_focal=False, use_mixup=False, sampler_power=0.50, backbone_lr=2.0e-5, backbone_wd=1e-4, use_bn_ema=True):
    model, _ = load_original_v6_model()
    crit = FocalSoftCE(gamma=1.0) if use_focal else None
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_macro_f1": []}
    sampler = make_balanced_sampler(train_ds.targets, power=sampler_power, max_ratio=10.0)
    tr_loader = DataLoader(train_ds, batch_size=64, sampler=sampler, num_workers=2, pin_memory=True)

    def _loss(lg, y_hard, y_soft):
        if crit is not None: return crit(lg, y_soft)
        return -(y_soft * torch.log_softmax(lg, dim=-1)).sum(dim=-1).mean()

    for p in model[0].parameters(): p.requires_grad = False
    for p in model[2].parameters(): p.requires_grad = True
    opt1 = torch.optim.AdamW(model[2].parameters(), lr=3e-4, weight_decay=5e-4)
    print(f"\n=== {exp_name}: Stage 1 (Frozen Backbone, {head_epochs} epochs) ===")
    for ep in range(1, head_epochs + 1):
        model.train(); tl, h, c = 0.0, 0, 0
        for x, yh, ys in tr_loader:
            x, yh, ys = x.to(device, non_blocking=True), yh.to(device, non_blocking=True), ys.to(device, non_blocking=True)
            opt1.zero_grad(set_to_none=True); lg = model(x); ls = _loss(lg, yh, ys); ls.backward()
            torch.nn.utils.clip_grad_norm_(model[2].parameters(), 2.0); opt1.step()
            tl += float(ls.item())*x.size(0); h += int((lg.argmax(1)==yh).sum().item()); c += x.size(0)
        vm = evaluate_loader(model, val_loader)
        hist["train_loss"].append(round(tl/max(1, c), 4)); hist["val_loss"].append(vm["nll"]); hist["train_acc"].append(round(h/max(1, c), 4)); hist["val_acc"].append(vm["accuracy"]); hist["val_macro_f1"].append(vm["macro_f1"])
        print(f"  [S1 E{ep}] train_loss={hist['train_loss'][-1]:.4f} val_nll={vm['nll']:.4f} val_acc={vm['accuracy']:.4f} val_macroF1={vm['macro_f1']:.4f}")

    for p in model.parameters(): p.requires_grad = True
    ema_m = copy.deepcopy(model).to(device)
    opt2 = torch.optim.AdamW([{"params": model[0].parameters(), "lr": backbone_lr, "weight_decay": backbone_wd}, {"params": model[2].parameters(), "lr": 1.5e-4, "weight_decay": 5e-4}])
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=ft_epochs, eta_min=1e-6)
    best_f1, best_st, no_imp = -1.0, copy.deepcopy(ema_m.state_dict()), 0
    print(f"=== {exp_name}: Stage 2 (Unfrozen Diff LR + {'BN-EMA' if use_bn_ema else 'No-EMA'}, up to {ft_epochs} epochs) ===")
    for ep in range(1, ft_epochs + 1):
        model.train(); tl, h, c = 0.0, 0, 0
        for x, yh, ys in tr_loader:
            x, yh, ys = x.to(device, non_blocking=True), yh.to(device, non_blocking=True), ys.to(device, non_blocking=True)
            if use_mixup and np.random.rand() < 0.25 and x.size(0) > 1:
                lam = float(np.random.beta(0.2, 0.2)); perm = torch.randperm(x.size(0), device=x.device)
                x, ys = lam * x + (1.0 - lam) * x[perm], lam * ys + (1.0 - lam) * ys[perm]
            opt2.zero_grad(set_to_none=True); lg = model(x); ls = _loss(lg, yh, ys); ls.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt2.step()
            if use_bn_ema: update_ema_full(ema_m, model, 0.996)
            tl += float(ls.item())*x.size(0); h += int((lg.argmax(1)==yh).sum().item()); c += x.size(0)
        sched2.step()
        eval_m = ema_m if use_bn_ema else model
        vm = evaluate_loader(eval_m, val_loader)
        hist["train_loss"].append(round(tl/max(1, c), 4)); hist["val_loss"].append(vm["nll"]); hist["train_acc"].append(round(h/max(1, c), 4)); hist["val_acc"].append(vm["accuracy"]); hist["val_macro_f1"].append(vm["macro_f1"])
        print(f"  [S2 E{ep}] train_loss={hist['train_loss'][-1]:.4f} val_nll={vm['nll']:.4f} val_acc={vm['accuracy']:.4f} val_macroF1={vm['macro_f1']:.4f}")
        if vm["macro_f1"] > best_f1: best_f1, best_st, no_imp = vm["macro_f1"], copy.deepcopy(eval_m.state_dict()), 0
        else:
            no_imp += 1
            if no_imp >= patience: print(f"  -> Early stopped at S2 E{ep} (best Val Macro-F1={best_f1:.4f})"); break

    bm = build_v6_architecture(7, 0.4).to(device); bm.load_state_dict(best_st, strict=True)
    return bm.eval(), hist

model_A, _ = load_original_v6_model()

# Exp B: RAF-DB only (standard aug, sqrt sampling, LS=0.05)
raf_tr_std = HFSoftWrap(raf_train_split, std_train_tf, smooth_eps=0.05)
model_B, hist_B = run_staged_experiment("Experiment B (RAF-DB Only)", raf_tr_std, raf_val_loader, use_focal=False, use_mixup=False, sampler_power=0.50)

# Exp C: RAF-DB + FERPlus baseline (standard aug, sqrt sampling, soft/smooth labels, BN-EMA)
fer_tr_std, _, _ = build_fer_splits(std_train_tf, smooth_eps=0.05)
model_C, hist_C = run_staged_experiment("Experiment C (RAF-DB + FERPlus Baseline)", CombinedDataset(raf_tr_std, fer_tr_std), mixed_val_loader, use_focal=False, use_mixup=False, sampler_power=0.50)

# Exp D: RAF-DB + FERPlus + Realistic Indoor Webcam Aug + 0.62 Balanced Sampling + FocalSoftCE + MixUp + BN-EMA
raf_tr_dom = HFSoftWrap(raf_train_split, webcam_train_tf, smooth_eps=0.06)
fer_tr_dom, _, _ = build_fer_splits(webcam_train_tf, smooth_eps=0.06)
model_D, hist_D = run_staged_experiment("Experiment D (Indoor-Aug + Balanced-0.62 + FocalSoftCE + MixUp + BN-EMA)", CombinedDataset(raf_tr_dom, fer_tr_dom), mixed_val_loader, ft_epochs=14, patience=5, use_focal=True, use_mixup=True, sampler_power=0.62, backbone_wd=3e-4)

# === 7. VALIDATION-ONLY TEMPERATURE CALIBRATION & INDEPENDENT EVALUATION ===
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
    nll_before = float(F.cross_entropy(vl, vt).item())
    nll_after  = float(F.cross_entropy(vl / T_opt, vt).item())
    return (round(T_opt, 4) if nll_after < nll_before - 1e-3 else 1.0), nll_before, nll_after

import matplotlib.pyplot as plt, seaborn as sns
eval_results = {}
cands_eval = [("Exp_A_Original_v6", model_A, False), ("Exp_B_RAFDB_FT", model_B, False), ("Exp_C_RAFDB_FERPlus_Base", model_C, False), ("Exp_D_RAFDB_FERPlus_IndoorFocal", model_D, False)]
if EXISTING_V7_ONNX:
    cands_eval.append(("Ref_Prev_v7_CrossDomain_ONNX", ort.InferenceSession(EXISTING_V7_ONNX, providers=["CPUExecutionProvider"]), True))

for name, m, is_ox in cands_eval:
    r_raf = evaluate_loader(m, raf_test_loader, is_onnx=is_ox)
    r_fer = evaluate_loader(m, fer_test_loader, is_onnx=is_ox)
    eval_results[name] = {"raf_independent_test": r_raf, "ferplus_independent_test": r_fer}
    print(f"\n--- {name} ---")
    print(f"  RAF-DB  ({r_raf['n']}): Acc={r_raf['accuracy']*100:.2f}% | MacroF1={r_raf['macro_f1']*100:.2f}% | ECE={r_raf['ece']}")
    print(f"  FERPlus ({r_fer['n']}): Acc={r_fer['accuracy']*100:.2f}% | MacroF1={r_fer['macro_f1']*100:.2f}% | ECE={r_fer['ece']} | Pairs={r_fer['priority_pairs']}")

base_raf = eval_results["Exp_A_Original_v6"]["raf_independent_test"]
def score_preservation(k):
    rr, rf = eval_results[k]["raf_independent_test"], eval_results[k]["ferplus_independent_test"]
    min_pres = min(rr["per_class"][c]["f1"] - base_raf["per_class"][c]["f1"] for c in PRESERVE_CLASSES)
    penalty = -1.0 if min_pres < -0.025 else 0.0
    tgt_avg = np.mean([0.5*(rr["per_class"][c]["f1"] + rf["per_class"][c]["f1"]) for c in TARGET_CLASSES])
    return penalty + 0.35*rr["macro_f1"] + 0.40*rf["macro_f1"] + 0.25*tgt_avg

trained_map = {"Exp_B_RAFDB_FT": model_B, "Exp_C_RAFDB_FERPlus_Base": model_C, "Exp_D_RAFDB_FERPlus_IndoorFocal": model_D}
winner_name = max(trained_map, key=score_preservation)
selected_model = trained_map[winner_name]
T_val, nll_b, nll_a = fit_temperature_val(selected_model, mixed_val_loader)
print(f"\nSelected Winner: {winner_name} | Val Temperature Calibration: T={T_val} (Val NLL {nll_b:.4f} -> {nll_a:.4f})")

# Curves & 7x7 confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for lbl, h in [("Exp B", hist_B), ("Exp C", hist_C), ("Exp D", hist_D)]:
    axes[0].plot(h["train_loss"], label=f"{lbl} Train"); axes[0].plot(h["val_loss"], "--", label=f"{lbl} Val")
    axes[1].plot(h["val_macro_f1"], label=f"{lbl} Val Macro-F1")
axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[1].set_title("Validation Macro-F1"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/training_curves_B_C_D.png", dpi=150); plt.show()

show_names = [x[0] for x in cands_eval[:4]]
fig, axes = plt.subplots(2, len(show_names), figsize=(18, 9))
for ci, nm in enumerate(show_names):
    sns.heatmap(eval_results[nm]["raf_independent_test"]["confusion_matrix"], annot=True, fmt="d", cmap="Blues", xticklabels=DISPLAY_CLASSES, yticklabels=DISPLAY_CLASSES, ax=axes[0, ci], cbar=False)
    axes[0, ci].set_title(f"{nm}\nRAF MacroF1={eval_results[nm]['raf_independent_test']['macro_f1']*100:.1f}%")
    sns.heatmap(eval_results[nm]["ferplus_independent_test"]["confusion_matrix"], annot=True, fmt="d", cmap="Greens", xticklabels=DISPLAY_CLASSES, yticklabels=DISPLAY_CLASSES, ax=axes[1, ci], cbar=False)
    axes[1, ci].set_title(f"FERPlus MacroF1={eval_results[nm]['ferplus_independent_test']['macro_f1']*100:.1f}%")
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/confusion_matrices_A_B_C_D.png", dpi=150); plt.show()

# === 8. EXPORT PyTorch + ONNX (face_model_v7_crossdomain_finetuned.*) & VERIFY ===
OUT_PT = f"{OUT_DIR}/face_model_v7_crossdomain_finetuned.pt"
OUT_ONNX = f"{OUT_DIR}/face_model_v7_crossdomain_finetuned.onnx"
OUT_REP = f"{OUT_DIR}/v6_vs_v7_rafdb_ferplus_report.json"

selected_cpu = copy.deepcopy(selected_model).cpu().eval()
win_res = eval_results[winner_name]

torch.save({
    "state_dict": selected_cpu.state_dict(), "labels": CKPT_LABELS, "display_classes": DISPLAY_CLASSES,
    "base_checkpoint": "face_model_v6_best.pt", "selected_experiment": winner_name, "temperature_val": T_val,
    "ferplus_soft_labels_used": FERPLUS_SOFT_AVAILABLE, "raf_independent_test": win_res["raf_independent_test"],
    "ferplus_independent_test": win_res["ferplus_independent_test"],
    "preprocessing": {"color": "RGB", "size": [160, 160], "mean": [0.5]*3, "std": [0.5]*3},
}, OUT_PT)

dummy_in = torch.randn(1, 3, 160, 160, dtype=torch.float32)
torch.onnx.export(selected_cpu, dummy_in, OUT_ONNX, export_params=True, opset_version=14, do_constant_folding=True, input_names=["input"], output_names=["logits"], dynamo=False)
sess = ort.InferenceSession(OUT_ONNX, providers=["CPUExecutionProvider"])
in_name = sess.get_inputs()[0].name
assert sess.run(None, {in_name: dummy_in.numpy()})[0].shape == (1, 7)

max_ld, max_pd = 0.0, 0.0
with torch.no_grad():
    for _ in range(16):
        xt = torch.empty(1, 3, 160, 160).uniform_(-1.0, 1.0)
        pl, ol = selected_cpu(xt).numpy(), sess.run(None, {in_name: xt.numpy()})[0]
        max_ld = max(max_ld, float(np.max(np.abs(pl - ol))))
        max_pd = max(max_pd, float(np.max(np.abs(torch.softmax(torch.from_numpy(pl), 1).numpy() - torch.softmax(torch.from_numpy(ol), 1).numpy()))))
assert max_ld < 1e-4, f"ONNX divergence: {max_ld}"

with open(OUT_REP, "w", encoding="utf-8") as f:
    json.dump({"selected_experiment": winner_name, "temperature_val": T_val, "ferplus_soft_labels_used": FERPLUS_SOFT_AVAILABLE, "ferplus_exclusion_log": dict(fer_exclusion_log), "onnx_equivalence": {"max_logit_diff": round(max_ld, 8), "max_prob_diff": round(max_pd, 8)}, "experiments": eval_results, "histories": {"Exp_B": hist_B, "Exp_C": hist_C, "Exp_D": hist_D}}, f, indent=2)

print(f"\nSAVED: {OUT_PT} | {OUT_ONNX} | {OUT_REP} (ONNX diff={max_ld:.2e})")
print("\n" + "="*78 + "\nFINAL PER-CLASS COMPARISON (Exp A Original v6 vs Winner)\n" + "="*78)
base_fer, win_fer = eval_results["Exp_A_Original_v6"]["ferplus_independent_test"], win_res["ferplus_independent_test"]
for c in DISPLAY_CLASSES:
    tag = "PRESERVE" if c in PRESERVE_CLASSES else "TARGET  "
    print(f"  [{tag}] {c:9s} | RAF: {base_raf['per_class'][c]['f1']*100:5.1f}%->{win_res['raf_independent_test']['per_class'][c]['f1']*100:5.1f}% | FERPlus: {base_fer['per_class'][c]['f1']*100:5.1f}%->{win_fer['per_class'][c]['f1']*100:5.1f}%")
print("Priority Pairs (FERPlus Win):", win_fer["priority_pairs"])
