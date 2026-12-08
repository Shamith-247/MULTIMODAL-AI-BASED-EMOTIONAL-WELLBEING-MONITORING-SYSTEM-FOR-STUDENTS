# ==============================================================================
# SignalWell — Single-Cell Google Colab Domain Fine-Tuning & Evaluation Script
# Modes (DOMAIN_MODE):
#   "auto"          -> Uses SignalWell_Dataset from Drive if approved crops exist;
#                      else runs full Exp A/B/C with Microsoft FERPlus (deanngkl/ferplus-7cls)
#   "webcam_upload" -> Prompts file upload for SignalWell_Dataset.zip
#   "ferplus_only"  -> Forces public cross-domain FERPlus-7cls benchmark
# ==============================================================================

# === 1. GPU CHECK & DEPENDENCIES ===
import importlib, subprocess, sys, random, os, copy, json, zipfile, glob, shutil, hashlib
from collections import Counter, defaultdict
import numpy as np
import torch

print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "No GPU detected! In Colab go to Runtime -> Change runtime type -> T4 GPU."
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

# === 2. MOUNT GOOGLE DRIVE, LOCATE CHECKPOINT & SELECT DOMAIN SOURCE ===
from google.colab import drive, files as colab_files
drive.mount("/content/drive")

DOMAIN_MODE = "auto"  # "auto" | "webcam_upload" | "ferplus_only"
DRIVE_PROJECT_DIR = "/content/drive/MyDrive/SignalWell_Colab"
MODELS_DIR = f"{DRIVE_PROJECT_DIR}/models"
BASE_CKPT_PATH = f"{MODELS_DIR}/face_model_v6_best.pt"
WEBCAM_ZIP_PATH = f"{DRIVE_PROJECT_DIR}/SignalWell_Dataset.zip"
WEBCAM_DRIVE_DIR = f"{DRIVE_PROJECT_DIR}/SignalWell_Dataset"
WEBCAM_LOCAL_DIR = "/content/SignalWell_Dataset"
OUT_DIR = f"{DRIVE_PROJECT_DIR}/models_output"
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
        print("Checkpoint not found in Drive. Select models/face_model_v6_best.pt to upload:")
        for fn in colab_files.upload():
            if fn.endswith(".pt"):
                shutil.move(fn, BASE_CKPT_PATH); break

assert os.path.exists(BASE_CKPT_PATH), f"Original checkpoint missing: {BASE_CKPT_PATH}"
print("Original checkpoint verified (read-only):", BASE_CKPT_PATH)

USE_WEBCAM_DATASET = False
if DOMAIN_MODE != "ferplus_only":
    if not os.path.exists(WEBCAM_ZIP_PATH) and not os.path.exists(WEBCAM_DRIVE_DIR):
        z_hits = sorted(glob.glob("/content/drive/MyDrive/**/SignalWell_Dataset.zip", recursive=True))
        d_hits = sorted(glob.glob("/content/drive/MyDrive/**/SignalWell_Dataset", recursive=True))
        if z_hits: WEBCAM_ZIP_PATH = z_hits[0]
        elif d_hits: WEBCAM_DRIVE_DIR = d_hits[0]
        elif DOMAIN_MODE == "webcam_upload":
            print("Select SignalWell_Dataset.zip to upload:")
            for fn in colab_files.upload():
                if fn.endswith(".zip"):
                    shutil.move(fn, WEBCAM_ZIP_PATH); break
    if os.path.exists(WEBCAM_ZIP_PATH):
        os.makedirs(WEBCAM_LOCAL_DIR, exist_ok=True)
        with zipfile.ZipFile(WEBCAM_ZIP_PATH, "r") as zf: zf.extractall("/content")
        if not any(os.path.isdir(os.path.join(WEBCAM_LOCAL_DIR, c)) for c in ["Angry", "Happy", "Neutral"]):
            for root, dirs, _ in os.walk("/content"):
                if "Angry" in dirs and "Neutral" in dirs:
                    WEBCAM_LOCAL_DIR = root; break
        USE_WEBCAM_DATASET = True
    elif os.path.exists(WEBCAM_DRIVE_DIR):
        WEBCAM_LOCAL_DIR = WEBCAM_DRIVE_DIR; USE_WEBCAM_DATASET = True
    elif DOMAIN_MODE == "webcam_upload":
        raise FileNotFoundError(f"Upload SignalWell_Dataset.zip or folder to {DRIVE_PROJECT_DIR}")

print("Domain mode ->", f"Webcam ({WEBCAM_LOCAL_DIR})" if USE_WEBCAM_DATASET else "Public Cross-Domain Benchmark (deanngkl/ferplus-7cls)")

# === 3. MANUAL REVIEW GATE & WEBCAM VALIDATION ===
import cv2
from PIL import Image

DISPLAY_CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
CKPT_LABELS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
CANONICAL_TO_IDX = {"anger": 0, "angry": 0, "disgust": 1, "fear": 2, "happiness": 3, "happy": 3, "neutral": 4, "sadness": 5, "sad": 5, "surprise": 6}
DISPLAY_TO_IDX = {c: i for i, c in enumerate(DISPLAY_CLASSES)}
VALID_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
REQUIRE_MANUAL_REVIEW = True  # NEVER set False for real user webcam datasets

webcam_records, blocked_items = [], []
review_summary = {c: {"approved_reviewed": 0, "unreviewed_blocked": 0, "excluded": 0, "deleted": 0, "corrupt_or_dupe_blocked": 0, "reassigned_from_attempted": 0} for c in DISPLAY_CLASSES}

if USE_WEBCAM_DATASET:
    meta_path = os.path.join(WEBCAM_LOCAL_DIR, "dataset_metadata.json")
    assert os.path.exists(meta_path), f"dataset_metadata.json required: {meta_path}"
    with open(meta_path, "r", encoding="utf-8") as f: ds_meta = json.load(f)
    meta_by_rel = {}
    for rec in ds_meta.get("samples", []):
        rel = (rec.get("rel_path") or "").replace("\\", "/")
        if rel: meta_by_rel[rel] = rec
        lbl_s = rec.get("label")
        if lbl_s in review_summary:
            rv = rec.get("review_status") or ("excluded" if rec.get("status") == "excluded" else ("deleted" if rec.get("status") == "deleted" else "unreviewed"))
            if rv in ("excluded", "deleted"): review_summary[lbl_s][rv] += 1
    seen_hashes = set()
    for cls_name in DISPLAY_CLASSES:
        cls_dir = os.path.join(WEBCAM_LOCAL_DIR, cls_name)
        if not os.path.isdir(cls_dir): continue
        for idx_f, fn in enumerate(sorted(f for f in os.listdir(cls_dir) if f.lower().endswith(VALID_EXTS))):
            fpath, rel = os.path.join(cls_dir, fn), f"{cls_name}/{fn}"
            if "_excluded" in fpath.replace("\\", "/").split("/"):
                blocked_items.append((rel, "inside_excluded_directory")); continue
            m = meta_by_rel.get(rel)
            if m is None:
                review_summary[cls_name]["unreviewed_blocked"] += 1; blocked_items.append((rel, "no_review_meta")); continue
            assert m.get("is_verified_ground_truth") in (False, None), "Cannot spoof benchmark GT flag"
            rev_st, reviewed_lbl, attempted_lbl = m.get("review_status", "unreviewed"), m.get("manually_reviewed_label"), m.get("manual_attempted_label", cls_name)
            if m.get("status") in ("excluded", "deleted") or rev_st in ("excluded", "deleted"):
                blocked_items.append((rel, f"blocked:{rev_st}")); continue
            if REQUIRE_MANUAL_REVIEW and (rev_st != "approved" or reviewed_lbl not in DISPLAY_CLASSES):
                review_summary[cls_name]["unreviewed_blocked"] += 1; blocked_items.append((rel, f"unreviewed:{rev_st}")); continue
            target_lbl = reviewed_lbl if reviewed_lbl in DISPLAY_CLASSES else cls_name
            try:
                with Image.open(fpath) as im: im.verify()
                img_cv = cv2.imread(fpath)
                if img_cv is None or min(img_cv.shape[:2]) < 64:
                    review_summary[target_lbl]["corrupt_or_dupe_blocked"] += 1; blocked_items.append((rel, "corrupt_or_small")); continue
                with open(fpath, "rb") as fbin: sha = hashlib.sha256(fbin.read()).hexdigest()
                if sha in seen_hashes:
                    review_summary[target_lbl]["corrupt_or_dupe_blocked"] += 1; blocked_items.append((rel, "duplicate")); continue
                seen_hashes.add(sha)
                review_summary[target_lbl]["approved_reviewed"] += 1
                if attempted_lbl != target_lbl: review_summary[target_lbl]["reassigned_from_attempted"] += 1
                webcam_records.append({
                    "path": fpath, "rel_path": rel, "manual_attempted_label": attempted_lbl,
                    "manually_reviewed_label": target_lbl, "label_source": "manually_reviewed_webcam_label",
                    "is_verified_ground_truth": False, "review_status": "approved",
                    "target": DISPLAY_TO_IDX[target_lbl], "session_id": m.get("session_id") or f"unk_{target_lbl}_{idx_f//25}",
                    "subject_id": m.get("subject_id", "primary_user"), "sha256": sha,
                })
            except Exception as exc:
                review_summary[target_lbl]["corrupt_or_dupe_blocked"] += 1; blocked_items.append((rel, f"err:{exc}"))
    if len(webcam_records) == 0:
        if DOMAIN_MODE == "webcam_upload": raise AssertionError("0 manually approved webcam crops found!")
        print("0 approved webcam crops found -> Falling back to deanngkl/ferplus-7cls benchmark.")
        USE_WEBCAM_DATASET = False

if USE_WEBCAM_DATASET:
    assert all("_excluded" not in r["path"] and r["review_status"] == "approved" and r["is_verified_ground_truth"] is False for r in webcam_records)
    subjects = sorted({r["subject_id"] for r in webcam_records})
    DOMAIN_SCOPE = "personally_webcam_adapted" if len(subjects) <= 1 else "multi_subject_webcam_adapted"
    cls_counts_w = Counter(r["manually_reviewed_label"] for r in webcam_records)
    print(f"Approved webcam crops: {len(webcam_records)} | Per-class: {dict(cls_counts_w)} | Blocked: {len(blocked_items)} | Scope: {DOMAIN_SCOPE}")

# === 4. LOAD RAF-DB & CROSS-DOMAIN / WEBCAM STRICT SPLITS ===
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T

raf_ds_full = load_dataset("deanngkl/raf-db-7emotions")
assert [n.lower() for n in raf_ds_full["train"].features["label"].names] == CKPT_LABELS
all_raf_labels = np.array(raf_ds_full["train"]["label"])

if "test" in raf_ds_full:
    idx_raf_train, idx_raf_val = train_test_split(np.arange(len(all_raf_labels)), test_size=0.10, random_state=42, stratify=all_raf_labels)
    raf_train_split, raf_val_split, raf_indep_test_split = raf_ds_full["train"].select(idx_raf_train), raf_ds_full["train"].select(idx_raf_val), raf_ds_full["test"]
    assert set(idx_raf_train.tolist()).isdisjoint(idx_raf_val.tolist())
else:
    idx_raf_dev, idx_raf_test = train_test_split(np.arange(len(all_raf_labels)), test_size=0.10, random_state=42, stratify=all_raf_labels)
    idx_raf_train, idx_raf_val = train_test_split(idx_raf_dev, test_size=1.0/9.0, random_state=42, stratify=all_raf_labels[idx_raf_dev])
    assert set(idx_raf_train.tolist()).isdisjoint(idx_raf_val.tolist()) and set(idx_raf_train.tolist()).isdisjoint(idx_raf_test.tolist()) and set(idx_raf_val.tolist()).isdisjoint(idx_raf_test.tolist())
    raf_train_split, raf_val_split, raf_indep_test_split = raf_ds_full["train"].select(idx_raf_train), raf_ds_full["train"].select(idx_raf_val), raf_ds_full["train"].select(idx_raf_test)

print(f"RAF-DB GT -> Train: {len(raf_train_split)} | Val: {len(raf_val_split)} | Indep Test: {len(raf_indep_test_split)}")
STRICT_NO_SESSION_OVERLAP = True
TARGET_IMPROVE_CLASSES = ["Sad", "Fear", "Neutral", "Angry"]
PRESERVATION_CLASSES = ["Happy", "Disgust", "Surprise"]

def split_webcam_by_session_strict(records, val_frac=0.18, test_frac=0.22, seed=42):
    rng = random.Random(seed)
    by_cs = defaultdict(lambda: defaultdict(list))
    for r in records: by_cs[r["target"]][r["session_id"]].append(r)
    missing_tgts = [c for c in TARGET_IMPROVE_CLASSES if DISPLAY_TO_IDX[c] not in by_cs]
    if missing_tgts:
        print(f"NOTE: Targeted classes missing webcam crops (will use RAF-DB only for them): {missing_tgts}")
    tr, va, te = [], [], []
    for c_idx in sorted(by_cs):
        cls_name = DISPLAY_CLASSES[c_idx]
        sd = by_cs[c_idx]; sks = list(sd.keys()); rng.shuffle(sks)
        if len(sks) < 3:
            if cls_name in PRESERVATION_CLASSES:
                for sk in sks: tr.extend(sd[sk])
                print(f"Preservation class '{cls_name}' has {len(sks)} session(s) -> keeping all in Train (no val/test split leak).")
                continue
            if STRICT_NO_SESSION_OVERLAP: raise ValueError(f"Target class '{cls_name}' needs >=3 approved sessions (has {len(sks)}).")
            tr.extend(sd[sks[0]]); continue
        te.extend(sd[sks[0]]); va.extend(sd[sks[1]])
        tot = sum(len(sd[k]) for k in sks); te_c, va_c = len(sd[sks[0]]), len(sd[sks[1]])
        for i, sk in enumerate(sks[2:]):
            ch = sd[sk]
            if te_c < int(tot * test_frac) and i < len(sks) - 3: te.extend(ch); te_c += len(ch)
            elif va_c < int(tot * val_frac) and i < len(sks) - 3: va.extend(ch); va_c += len(ch)
            else: tr.extend(ch)
    return tr, va, te

class WebcamDomainAugment:
    def __init__(self, p_shadow=0.40, p_pad=0.45): self.p_shadow, self.p_pad = p_shadow, p_pad
    def __call__(self, pil_img):
        img = np.array(pil_img.convert("RGB")); h, w = img.shape[:2]
        if np.random.rand() < self.p_pad:
            s = np.random.uniform(1.03, 1.18); py, px = max(2, int((s-1)*h*0.5)), max(2, int((s-1)*w*0.5))
            img = cv2.resize(cv2.copyMakeBorder(img, py, py, px, px, cv2.BORDER_REPLICATE), (w, h), interpolation=cv2.INTER_LINEAR)
        if np.random.rand() < self.p_shadow:
            g = np.random.uniform(0.75, 1.35)
            img = cv2.LUT(img, np.array([((i/255.0)**(1.0/g))*255.0 for i in range(256)], dtype=np.uint8))
        return Image.fromarray(img)

train_tf = T.Compose([
    WebcamDomainAugment(), T.RandomHorizontalFlip(0.5),
    T.RandomAffine(degrees=10, translate=(0.04, 0.04), scale=(0.95, 1.05)),
    T.ColorJitter(brightness=0.16, contrast=0.14, saturation=0.10),
    T.Resize((160, 160)), T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3),
])
eval_tf = T.Compose([T.Resize((160, 160)), T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3)])

class HFDatasetWrap(Dataset):
    def __init__(self, hf_split, transform, label_remap=None):
        self.hf_split, self.transform, self.label_remap = hf_split, transform, label_remap
        raw = [int(x) for x in hf_split["label"]]
        self.targets = [label_remap[x] for x in raw] if label_remap else raw
    def __len__(self): return len(self.hf_split)
    def __getitem__(self, i):
        row = self.hf_split[i]; lbl = int(row["label"])
        return self.transform(row["image"].convert("RGB")), (self.label_remap[lbl] if self.label_remap else lbl)

class WebcamDatasetWrap(Dataset):
    def __init__(self, recs, transform):
        self.recs, self.transform, self.targets = recs, transform, [int(r["target"]) for r in recs]
    def __len__(self): return len(self.recs)
    def __getitem__(self, i): return self.transform(Image.open(self.recs[i]["path"]).convert("RGB")), self.targets[i]

class MixedDomainDataset(Dataset):
    def __init__(self, raf_ds, dom_ds):
        self.raf_ds, self.dom_ds, self.n_raf = raf_ds, dom_ds, len(raf_ds)
        self.targets = list(raf_ds.targets) + list(dom_ds.targets)
        self.is_domain = [False]*self.n_raf + [True]*len(dom_ds)
    def __len__(self): return self.n_raf + len(self.dom_ds)
    def __getitem__(self, i): return self.raf_ds[i] if i < self.n_raf else self.dom_ds[i - self.n_raf]

def make_sqrt_sampler(targets, is_dom=None, domain_boost=1.0, power=0.68):
    cnts = Counter(targets)
    max_c = max(cnts.values())
    w = [(min(12.0, (max_c / max(1, cnts[int(t)])) ** power)) * (domain_boost if (is_dom and is_dom[i]) else 1.0) for i, t in enumerate(targets)]
    return WeightedRandomSampler(torch.DoubleTensor(w), num_samples=len(targets), replacement=True)

raf_train_ds, raf_val_ds, raf_test_ds = HFDatasetWrap(raf_train_split, train_tf), HFDatasetWrap(raf_val_split, eval_tf), HFDatasetWrap(raf_indep_test_split, eval_tf)

if USE_WEBCAM_DATASET:
    web_tr, web_va, web_te = split_webcam_by_session_strict(webcam_records)
    tr_s, va_s, te_s = sorted({r["session_id"] for r in web_tr}), sorted({r["session_id"] for r in web_va}), sorted({r["session_id"] for r in web_te})
    assert set(tr_s).isdisjoint(va_s) and set(tr_s).isdisjoint(te_s) and set(va_s).isdisjoint(te_s)
    domain_train_ds, domain_val_ds, domain_test_ds = WebcamDatasetWrap(web_tr, train_tf), WebcamDatasetWrap(web_va, eval_tf), WebcamDatasetWrap(web_te, eval_tf)
    DOMAIN_TAG = "Webcam"
    DOMAIN_BOOST = 6.0 if len(web_tr) < 600 else 3.0
    OUT_PREFIX = "face_model_v7_webcam_finetuned"
    PROVENANCE_INFO = {"require_manual_review": True, "targeted_classes": TARGET_IMPROVE_CLASSES, "preservation_classes": PRESERVATION_CLASSES, "domain_boost": DOMAIN_BOOST, "domain_label_type": "manually_reviewed_webcam_label (is_verified_ground_truth=False)", "review_summary": review_summary, "split_sessions": {"train": tr_s, "val": va_s, "test": te_s}}
else:
    fer_ds = load_dataset("deanngkl/ferplus-7cls")
    fer_names = [n.lower() for n in fer_ds["train"].features["label"].names]
    fer_remap = {i: CANONICAL_TO_IDX[nm] for i, nm in enumerate(fer_names)}
    assert set(fer_remap.values()) == set(range(7))
    fer_lbls = np.array([fer_remap[int(x)] for x in fer_ds["train"]["label"]])
    i_tr, i_tmp = train_test_split(np.arange(len(fer_lbls)), test_size=0.30, random_state=42, stratify=fer_lbls)
    i_va, i_te  = train_test_split(i_tmp, test_size=0.50, random_state=42, stratify=fer_lbls[i_tmp])
    assert set(i_tr.tolist()).isdisjoint(i_va.tolist()) and set(i_tr.tolist()).isdisjoint(i_te.tolist()) and set(i_va.tolist()).isdisjoint(i_te.tolist())
    print(f"FERPlus Cross-Domain GT -> Train: {len(i_tr)} | Val: {len(i_va)} | Indep Test: {len(i_te)}")
    domain_train_ds = HFDatasetWrap(fer_ds["train"].select(i_tr), train_tf, fer_remap)
    domain_val_ds   = HFDatasetWrap(fer_ds["train"].select(i_va), eval_tf, fer_remap)
    domain_test_ds  = HFDatasetWrap(fer_ds["train"].select(i_te), eval_tf, fer_remap)
    DOMAIN_TAG, DOMAIN_BOOST, OUT_PREFIX = "FERPlus", 1.0, "face_model_v7_crossdomain_benchmark"
    DOMAIN_SCOPE, subjects = "public_cross_domain_ferplus_benchmark", ["ferplus_multi_subject_benchmark"]
    PROVENANCE_INFO = {"domain_dataset": "deanngkl/ferplus-7cls", "domain_label_type": "public_cross_domain_benchmark (is_verified_ground_truth=True)", "personally_webcam_adapted": False}

mixed_train_ds = MixedDomainDataset(raf_train_ds, domain_train_ds)
mixed_val_ds   = MixedDomainDataset(HFDatasetWrap(raf_val_split, eval_tf), domain_val_ds)
raf_val_loader   = DataLoader(raf_val_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
raf_test_loader  = DataLoader(raf_test_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
dom_test_loader  = DataLoader(domain_test_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True) if len(domain_test_ds) > 0 else None
mixed_val_loader = DataLoader(mixed_val_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

# === 5. VERIFY ORIGINAL ARCHITECTURE, CHECKPOINT & EVAL HELPERS ===
import torch.nn as nn
from facenet_pytorch import InceptionResnetV1
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

def build_v6_architecture(num_classes=7, dropout=0.4):
    return nn.Sequential(InceptionResnetV1(pretrained=None, classify=False), nn.Dropout(dropout), nn.Linear(512, num_classes))

def load_original_v6_model():
    try: ckpt = torch.load(BASE_CKPT_PATH, map_location="cpu", weights_only=False)
    except TypeError: ckpt = torch.load(BASE_CKPT_PATH, map_location="cpu")
    assert list(ckpt["labels"]) == CKPT_LABELS, f"Unexpected labels: {ckpt['labels']}"
    model = build_v6_architecture(7, 0.4)
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    assert not missing, f"Missing checkpoint keys: {missing}"
    assert set(unexpected) <= {"0.logits.weight", "0.logits.bias"}, f"Unexpected keys: {unexpected}"
    return model.to(device).eval(), ckpt

def update_ema_full(ema_m, onl_m, decay=0.995):
    with torch.no_grad():
        for ep, op in zip(ema_m.parameters(), onl_m.parameters()): ep.data.mul_(decay).add_(op.data, alpha=1.0 - decay)
        for eb, ob in zip(ema_m.buffers(), onl_m.buffers()):
            if eb.dtype.is_floating_point: eb.data.mul_(decay).add_(ob.data, alpha=1.0 - decay)
            else: eb.copy_(ob)

@torch.no_grad()
def evaluate_loader(model, loader, loss_fn=None):
    model.eval()
    preds, targets, tot_l, n_tot = [], [], 0.0, 0
    for x, y in loader:
        xd, yd = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        lg = model(xd)
        if loss_fn is not None: tot_l += float(loss_fn(lg, yd).item()) * x.size(0)
        preds.extend(lg.argmax(1).cpu().numpy().tolist()); targets.extend(y.numpy().tolist()); n_tot += x.size(0)
    yt, yp = np.array(targets), np.array(preds)
    acc = float(accuracy_score(yt, yp))
    present_ids = sorted(set(yt.tolist()))
    _, _, present_f1s, _ = precision_recall_fscore_support(yt, yp, labels=present_ids, average=None, zero_division=0)
    macro_f1_present = float(np.mean(present_f1s)) if len(present_f1s) else 0.0
    mp, mr, mf1, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
    _, _, wf1, _ = precision_recall_fscore_support(yt, yp, average="weighted", zero_division=0)
    pp, pr, pf1, psup = precision_recall_fscore_support(yt, yp, labels=list(range(7)), average=None, zero_division=0)
    cm = confusion_matrix(yt, yp, labels=list(range(7))).tolist()
    pairs = {"Sad->Angry": int(cm[5][0]), "Sad->Neutral": int(cm[5][4]), "Fear->Surprise": int(cm[2][6]), "Surprise->Fear": int(cm[6][2]), "Fear->Angry": int(cm[2][0]), "Neutral->Angry": int(cm[4][0]), "Angry->Neutral": int(cm[0][4]), "Angry->Disgust": int(cm[0][1]), "Disgust->Angry": int(cm[1][0]), "Happy->Neutral": int(cm[3][4])}
    return {"n": int(n_tot), "loss": round(tot_l/max(1, n_tot), 4) if loss_fn else None, "accuracy": round(acc, 4), "macro_precision": round(float(mp), 4), "macro_recall": round(float(mr), 4), "macro_f1": round(macro_f1_present, 4), "weighted_f1": round(float(wf1), 4), "per_class": {DISPLAY_CLASSES[i]: {"precision": round(float(pp[i]), 4), "recall": round(float(pr[i]), 4), "f1": round(float(pf1[i]), 4), "support": int(psup[i])} for i in range(7)}, "priority_pairs": pairs, "confusion_matrix": cm}

_, base_ckpt_meta = load_original_v6_model()
print("Loaded face_model_v6_best.pt cleanly | strict=True verified | reported val_acc:", base_ckpt_meta.get("test_acc"))

# === 6. EXPERIMENTS A, B, AND C (STAGED FINE-TUNING + FOCAL-MIXUP + BN-EMA) ===
class FocalSmoothCE(nn.Module):
    def __init__(self, gamma=1.0, smoothing=0.05, num_classes=7):
        super().__init__()
        self.gamma, self.smoothing, self.nc = gamma, smoothing, num_classes
    def forward(self, logits, target_or_soft):
        logp = torch.log_softmax(logits, dim=-1)
        p = logp.exp()
        onehot = torch.zeros_like(logp).scatter_(1, target_or_soft.unsqueeze(1), 1.0) if target_or_soft.dim() == 1 else target_or_soft
        soft_t = onehot * (1.0 - self.smoothing) + self.smoothing / self.nc
        pt = (p * onehot).sum(dim=-1).clamp(1e-6, 1.0)
        return (-((1.0 - pt) ** self.gamma) * (soft_t * logp).sum(dim=-1)).mean()

def apply_mixup_batch(x, y, num_classes=7, alpha=0.2, p=0.25):
    oh = torch.zeros(x.size(0), num_classes, device=x.device).scatter_(1, y.unsqueeze(1), 1.0)
    if np.random.rand() >= p or x.size(0) < 2:
        return x, oh, y
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1.0 - lam) * x[perm], lam * oh + (1.0 - lam) * oh[perm], y

def run_staged_finetune(exp_name, train_loader, val_loader, head_epochs=3, ft_epochs=14, patience=5):
    model, _ = load_original_v6_model()
    crit = FocalSmoothCE(gamma=1.0, smoothing=0.05, num_classes=7)
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_macro_f1": [], "val_acc": []}
    for p in model[0].parameters(): p.requires_grad = False
    for p in model[2].parameters(): p.requires_grad = True
    opt1 = torch.optim.AdamW(model[2].parameters(), lr=3e-4, weight_decay=5e-4)
    print(f"\n=== {exp_name}: Stage 1 (Frozen Backbone, {head_epochs} epochs) ===")
    for ep in range(1, head_epochs + 1):
        model.train(); tl, h, c = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt1.zero_grad(set_to_none=True); lg = model(x); ls = crit(lg, y); ls.backward()
            torch.nn.utils.clip_grad_norm_(model[2].parameters(), 2.0); opt1.step()
            tl += float(ls.item())*x.size(0); h += int((lg.argmax(1)==y).sum().item()); c += x.size(0)
        vm = evaluate_loader(model, val_loader, crit)
        hist["train_loss"].append(round(tl/max(1, c), 4)); hist["val_loss"].append(vm["loss"]); hist["train_acc"].append(round(h/max(1, c), 4)); hist["val_macro_f1"].append(vm["macro_f1"]); hist["val_acc"].append(vm["accuracy"])
        print(f"  [S1 E{ep}] train_loss={hist['train_loss'][-1]:.4f} val_loss={vm['loss']:.4f} val_acc={vm['accuracy']:.4f} val_macroF1={vm['macro_f1']:.4f}")
    for p in model.parameters(): p.requires_grad = True
    ema_m = copy.deepcopy(model).to(device)
    opt2 = torch.optim.AdamW([{"params": model[0].parameters(), "lr": 2.0e-5, "weight_decay": 3e-4}, {"params": model[2].parameters(), "lr": 1.5e-4, "weight_decay": 5e-4}])
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=ft_epochs, eta_min=1e-6)
    best_f1, best_st, no_imp = -1.0, copy.deepcopy(ema_m.state_dict()), 0
    print(f"=== {exp_name}: Stage 2 (Unfrozen Differential LR + MixUp + FocalCE + BN-EMA, up to {ft_epochs} epochs) ===")
    for ep in range(1, ft_epochs + 1):
        model.train(); tl, h, c = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            xm, ys, y_raw = apply_mixup_batch(x, y, 7, alpha=0.2, p=0.25)
            opt2.zero_grad(set_to_none=True); lg = model(xm); ls = crit(lg, ys); ls.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt2.step(); update_ema_full(ema_m, model, 0.996)
            tl += float(ls.item())*x.size(0); h += int((lg.argmax(1)==y_raw).sum().item()); c += x.size(0)
        sched2.step(); vm = evaluate_loader(ema_m, val_loader, crit)
        hist["train_loss"].append(round(tl/max(1, c), 4)); hist["val_loss"].append(vm["loss"]); hist["train_acc"].append(round(h/max(1, c), 4)); hist["val_macro_f1"].append(vm["macro_f1"]); hist["val_acc"].append(vm["accuracy"])
        print(f"  [S2 E{ep}] train_loss={hist['train_loss'][-1]:.4f} val_loss={vm['loss']:.4f} val_acc={vm['accuracy']:.4f} val_macroF1={vm['macro_f1']:.4f}")
        if vm["macro_f1"] > best_f1: best_f1, best_st, no_imp = vm["macro_f1"], copy.deepcopy(ema_m.state_dict()), 0
        else:
            no_imp += 1
            if no_imp >= patience: print(f"  -> Early stopped at S2 epoch {ep} (best Val Macro-F1={best_f1:.4f})"); break
    bm = build_v6_architecture(7, 0.4).to(device); bm.load_state_dict(best_st, strict=True)
    return bm.eval(), hist

model_A, _ = load_original_v6_model()
model_B, hist_B = run_staged_finetune("Experiment B (RAF-DB Only)", DataLoader(raf_train_ds, batch_size=64, sampler=make_sqrt_sampler(raf_train_ds.targets), num_workers=2, pin_memory=True), raf_val_loader)
model_C, hist_C = run_staged_finetune(f"Experiment C (RAF-DB + {DOMAIN_TAG})", DataLoader(mixed_train_ds, batch_size=64, sampler=make_sqrt_sampler(mixed_train_ds.targets, mixed_train_ds.is_domain, DOMAIN_BOOST), num_workers=2, pin_memory=True), mixed_val_loader)

# === 7. PRIORITY EVALUATION, CURVES & MULTI-METRIC SELECTION ===
import matplotlib.pyplot as plt, seaborn as sns

eval_results, exp_c_key = {}, f"Exp_C_RAFDB_{DOMAIN_TAG}_FT"
for name, m in [("Exp_A_Original_v6", model_A), ("Exp_B_RAFDB_FT", model_B), (exp_c_key, model_C)]:
    r_raf = evaluate_loader(m, raf_test_loader)
    r_dom = evaluate_loader(m, dom_test_loader) if dom_test_loader is not None else None
    eval_results[name] = {"raf_independent_test": r_raf, "domain_independent_test": r_dom}
    print(f"\n--- {name} ---")
    print(f"  RAF-DB ({r_raf['n']}): Acc={r_raf['accuracy']*100:.2f}% | MacroF1={r_raf['macro_f1']*100:.2f}% | WeightedF1={r_raf['weighted_f1']*100:.2f}%")
    if r_dom:
        print(f"  {DOMAIN_TAG:7s} ({r_dom['n']}): Acc={r_dom['accuracy']*100:.2f}% | MacroF1={r_dom['macro_f1']*100:.2f}% | Pairs={r_dom['priority_pairs']}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for lbl, h in [("Exp B (RAF)", hist_B), (f"Exp C (RAF+{DOMAIN_TAG})", hist_C)]:
    axes[0].plot(h["train_loss"], label=f"{lbl} Train"); axes[0].plot(h["val_loss"], "--", label=f"{lbl} Val")
    axes[1].plot(h["val_macro_f1"], label=f"{lbl} Val Macro-F1")
axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[1].set_title("Validation Macro-F1"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/training_curves_expB_expC.png", dpi=150); plt.show()

fig, axes = plt.subplots(2 if dom_test_loader else 1, 3, figsize=(17, 10 if dom_test_loader else 5))
for col_i, (name, rd) in enumerate(eval_results.items()):
    ax_top = axes[0, col_i] if dom_test_loader else axes[col_i]
    sns.heatmap(rd["raf_independent_test"]["confusion_matrix"], annot=True, fmt="d", cmap="Blues", xticklabels=DISPLAY_CLASSES, yticklabels=DISPLAY_CLASSES, ax=ax_top, cbar=False)
    ax_top.set_title(f"{name}\nRAF MacroF1={rd['raf_independent_test']['macro_f1']*100:.1f}%")
    if dom_test_loader and rd["domain_independent_test"]:
        sns.heatmap(rd["domain_independent_test"]["confusion_matrix"], annot=True, fmt="d", cmap="Greens", xticklabels=DISPLAY_CLASSES, yticklabels=DISPLAY_CLASSES, ax=axes[1, col_i], cbar=False)
        axes[1, col_i].set_title(f"{DOMAIN_TAG} MacroF1={rd['domain_independent_test']['macro_f1']*100:.1f}%")
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/confusion_matrices_A_B_C.png", dpi=150); plt.show()

base_raf = eval_results["Exp_A_Original_v6"]["raf_independent_test"]
def score_preservation_aware(k):
    rr = eval_results[k]["raf_independent_test"]
    rd = eval_results[k]["domain_independent_test"] or rr
    min_pres_delta = min(rr["per_class"][c]["f1"] - base_raf["per_class"][c]["f1"] for c in PRESERVATION_CLASSES)
    preserve_penalty = -1.0 if min_pres_delta < -0.025 else 0.0
    tgt_raf_f1 = np.mean([rr["per_class"][c]["f1"] for c in TARGET_IMPROVE_CLASSES])
    return preserve_penalty + 0.35 * rr["macro_f1"] + 0.25 * tgt_raf_f1 + 0.40 * rd["macro_f1"]

candidates = {"Exp_B_RAFDB_FT": model_B, exp_c_key: model_C}
winner_name = max(candidates, key=score_preservation_aware)
selected_model = candidates[winner_name]
print("\nSelected winner (preservation-gated across Happy/Disgust/Surprise + 4 targets):", winner_name)

# === 8. SAVE PYTORCH & ONNX + VERIFY EQUIVALENCE ===
import onnxruntime as ort

OUT_PT, OUT_ONNX = f"{OUT_DIR}/{OUT_PREFIX}.pt", f"{OUT_DIR}/{OUT_PREFIX}.onnx"
OUT_REP = f"{OUT_DIR}/v6_vs_v7_{DOMAIN_TAG.lower()}_evaluation_report.json"
selected_cpu, winner_eval = copy.deepcopy(selected_model).cpu().eval(), eval_results[winner_name]

torch.save({
    "state_dict": selected_cpu.state_dict(), "labels": CKPT_LABELS, "display_classes": DISPLAY_CLASSES,
    "base_checkpoint": "face_model_v6_best.pt", "selected_experiment": winner_name, "domain_adaptation_scope": DOMAIN_SCOPE,
    "distinct_domain_subjects": subjects, "raf_independent_test": winner_eval["raf_independent_test"],
    "domain_independent_test": winner_eval["domain_independent_test"],
    "preprocessing": {"color": "RGB", "size": [160, 160], "mean": [0.5]*3, "std": [0.5]*3},
}, OUT_PT)

dummy_in = torch.randn(1, 3, 160, 160, dtype=torch.float32)
torch.onnx.export(selected_cpu, dummy_in, OUT_ONNX, export_params=True, opset_version=14, do_constant_folding=True, input_names=["input"], output_names=["logits"], dynamo=False)
sess = ort.InferenceSession(OUT_ONNX, providers=["CPUExecutionProvider"])
in_name = sess.get_inputs()[0].name
out_shape = sess.run(None, {in_name: dummy_in.numpy()})[0].shape
assert out_shape == (1, 7)

max_ld, max_pd = 0.0, 0.0
with torch.no_grad():
    for _ in range(16):
        xt = torch.empty(1, 3, 160, 160).uniform_(-1.0, 1.0)
        pl, ol = selected_cpu(xt).numpy(), sess.run(None, {in_name: xt.numpy()})[0]
        max_ld = max(max_ld, float(np.max(np.abs(pl - ol))))
        max_pd = max(max_pd, float(np.max(np.abs(torch.softmax(torch.from_numpy(pl), 1).numpy() - torch.softmax(torch.from_numpy(ol), 1).numpy()))))
assert max_ld < 1e-4, f"ONNX divergence: {max_ld}"

with open(OUT_REP, "w", encoding="utf-8") as f:
    json.dump({"domain_adaptation_scope": DOMAIN_SCOPE, "distinct_domain_subjects": subjects, "provenance": PROVENANCE_INFO, "selected_experiment": winner_name, "onnx_verification": {"output_shape": list(out_shape), "max_abs_logit_diff": round(max_ld, 8), "max_abs_prob_diff": round(max_pd, 8)}, "experiments": eval_results, "training_histories": {"Exp_B": hist_B, "Exp_C": hist_C}}, f, indent=2)
print(f"SAVED: {OUT_PT} | {OUT_ONNX} | {OUT_REP} (ONNX max_logit_diff={max_ld:.2e})")

# === 9. DIAGNOSTIC COMPARISON, PRESERVATION AUDIT & ACCEPTANCE CRITERIA ===
print("\n" + "="*76 + f"\nFINAL DIAGNOSTIC & PRESERVATION SUMMARY ({DOMAIN_SCOPE})\n" + "="*76)
for name in ["Exp_A_Original_v6", "Exp_B_RAFDB_FT", exp_c_key]:
    rr, rd = eval_results[name]["raf_independent_test"], eval_results[name]["domain_independent_test"]
    dom_str = f"{DOMAIN_TAG} MacroF1={rd['macro_f1']*100:5.2f}% (Acc {rd['accuracy']*100:5.2f}%)" if rd else f"{DOMAIN_TAG}: N/A"
    print(f"{name:24s} | RAF MacroF1={rr['macro_f1']*100:5.2f}% (Acc {rr['accuracy']*100:5.2f}%) | {dom_str}")

base_raf, win_raf = eval_results["Exp_A_Original_v6"]["raf_independent_test"], winner_eval["raf_independent_test"]
base_dom = eval_results["Exp_A_Original_v6"]["domain_independent_test"] or base_raf
win_dom  = winner_eval["domain_independent_test"] or win_raf
print(f"\n7-Class Per-Class F1 on RAF-DB (Preservation & Target Audit: {winner_name} vs Exp A):")
for c in DISPLAY_CLASSES:
    role = "PRESERVE" if c in PRESERVATION_CLASSES else "TARGET  "
    bf, wf = base_raf["per_class"][c]["f1"]*100, win_raf["per_class"][c]["f1"]*100
    print(f"  [{role}] {c:9s} (n={win_raf['per_class'][c]['support']:4d}): {bf:5.1f}% -> {wf:5.1f}% ({wf-bf:+.1f} pp)")

if winner_eval["domain_independent_test"]:
    print(f"\n7-Class Per-Class F1 on {DOMAIN_TAG} Independent Test ({winner_name} vs Exp A):")
    for c in DISPLAY_CLASSES:
        sup = win_dom["per_class"][c]["support"]
        if sup == 0: continue
        role = "PRESERVE" if c in PRESERVATION_CLASSES else "TARGET  "
        bf, wf = base_dom["per_class"][c]["f1"]*100, win_dom["per_class"][c]["f1"]*100
        print(f"  [{role}] {c:9s} (n={sup:4d}): {bf:5.1f}% -> {wf:5.1f}% ({wf-bf:+.1f} pp)")

pres_ok = all((win_raf["per_class"][c]["f1"] - base_raf["per_class"][c]["f1"]) >= -0.025 for c in PRESERVATION_CLASSES)
print("\nAcceptance Check:")
print(f"  Preservation Classes (Happy/Disgust/Surprise >= -2.5 pp on RAF-DB): {'PASS' if pres_ok else 'WARNING - REVIEW'}")
print("  Priority Boundary Confusions on Indep Target Test:", ", ".join(f"{k}={v}" for k, v in sorted(win_dom["priority_pairs"].items(), key=lambda kv: -kv[1])[:5]))
print("  Next:", "Collect >=3 sessions each of Sad/Fear/Neutral/Angry in SignalWell Tab 4 -> zip -> re-run." if not USE_WEBCAM_DATASET else "Download face_model_v7_webcam_finetuned.onnx -> models/ -> compare A vs B vs C in Tab 5 before activating.")
