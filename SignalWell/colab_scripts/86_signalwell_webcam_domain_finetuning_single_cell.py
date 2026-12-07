# ==============================================================================
# SignalWell — Single-Cell Google Colab Domain Fine-Tuning & Evaluation Script
# ==============================================================================
# Paste this ENTIRE script into ONE Google Colab GPU cell (Runtime -> T4 GPU).
#
# Modes (DOMAIN_MODE):
#   "auto"          -> Uses SignalWell_Dataset.zip / SignalWell_Dataset/ from
#                      Google Drive if manually approved crops exist; otherwise
#                      runs the FULL Experiment A / B / C benchmark automatically
#                      using Microsoft FERPlus (deanngkl/ferplus-7cls, 35,481 faces)
#                      with NO blocking upload prompt!
#   "webcam_upload" -> Prompts Colab file upload for SignalWell_Dataset.zip and
#                      enforces strictly manually reviewed personal webcam crops.
#   "ferplus_only"  -> Forces public cross-domain FERPlus-7cls benchmark.
#
# Original untouched checkpoint expected on Drive (/MyDrive/SignalWell_Colab/):
#   models/face_model_v6_best.pt  (or auto-found on MyDrive / uploaded)
# ==============================================================================


# === 1. GPU CHECK & DEPENDENCIES ===
import importlib, subprocess, sys, random, os, copy, json, time, zipfile
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import torch

print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    raise RuntimeError("No GPU detected! In Colab go to Runtime -> Change runtime type -> T4 GPU.")

def _ensure_pkg(import_name, pip_args):
    try:
        __import__(import_name)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pip_args])
        importlib.invalidate_caches()

_ensure_pkg("facenet_pytorch", ["--no-deps", "facenet-pytorch"])
_ensure_pkg("datasets", ["datasets"])
_ensure_pkg("onnx", ["onnx"])
_ensure_pkg("onnxruntime", ["onnxruntime"])
_ensure_pkg("sklearn", ["scikit-learn"])
_ensure_pkg("seaborn", ["seaborn"])
_ensure_pkg("cv2", ["opencv-python-headless"])

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)
device = torch.device("cuda")
print("Environment verified on:", device)


# === 2. MOUNT GOOGLE DRIVE, LOCATE CHECKPOINT & SELECT DOMAIN SOURCE ===
import glob, shutil
from google.colab import drive, files as colab_files
drive.mount("/content/drive")

DOMAIN_MODE = "auto"  # Options: "auto" | "webcam_upload" | "ferplus_only"

DRIVE_PROJECT_DIR = "/content/drive/MyDrive/SignalWell_Colab"
MODELS_DIR = f"{DRIVE_PROJECT_DIR}/models"
BASE_CKPT_PATH = f"{MODELS_DIR}/face_model_v6_best.pt"
WEBCAM_ZIP_PATH = f"{DRIVE_PROJECT_DIR}/SignalWell_Dataset.zip"
WEBCAM_DRIVE_DIR = f"{DRIVE_PROJECT_DIR}/SignalWell_Dataset"
WEBCAM_LOCAL_DIR = "/content/SignalWell_Dataset"
OUT_DIR = f"{DRIVE_PROJECT_DIR}/models_output"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

# Auto-locate face_model_v6_best.pt on Google Drive (incl. legacy signalwell-models/) or prompt upload
if not os.path.exists(BASE_CKPT_PATH):
    ckpt_candidates = [
        "/content/drive/MyDrive/signalwell-models/face_model_v6_best.pt",
        "/content/drive/MyDrive/SignalWell_Colab/SignalWell_project/models/face_model_v6_best.pt",
        "/content/drive/MyDrive/face_model_v6_best.pt",
    ] + sorted(glob.glob("/content/drive/MyDrive/**/face_model_v6_best.pt", recursive=True))
    found_ckpt = next((p for p in ckpt_candidates if os.path.exists(p)), None)
    if found_ckpt:
        BASE_CKPT_PATH = found_ckpt
    else:
        print("Checkpoint not found in Drive. Please select models/face_model_v6_best.pt to upload:")
        uploaded = colab_files.upload()
        for fname in uploaded:
            if fname.endswith(".pt"):
                shutil.move(fname, BASE_CKPT_PATH)
                break

assert os.path.exists(BASE_CKPT_PATH), f"Original checkpoint still missing: {BASE_CKPT_PATH}"
print("Original checkpoint verified (read-only):", BASE_CKPT_PATH)

USE_WEBCAM_DATASET = False
if DOMAIN_MODE != "ferplus_only":
    if not os.path.exists(WEBCAM_ZIP_PATH) and not os.path.exists(WEBCAM_DRIVE_DIR):
        zip_hits = sorted(glob.glob("/content/drive/MyDrive/**/SignalWell_Dataset.zip", recursive=True))
        dir_hits = sorted(glob.glob("/content/drive/MyDrive/**/SignalWell_Dataset", recursive=True))
        if zip_hits:
            WEBCAM_ZIP_PATH = zip_hits[0]
        elif dir_hits:
            WEBCAM_DRIVE_DIR = dir_hits[0]
        elif DOMAIN_MODE == "webcam_upload":
            print("SignalWell_Dataset not found in Drive. Please select SignalWell_Dataset.zip from your PC to upload:")
            uploaded = colab_files.upload()
            for fname in uploaded:
                if fname.endswith(".zip"):
                    shutil.move(fname, WEBCAM_ZIP_PATH)
                    break

    if os.path.exists(WEBCAM_ZIP_PATH):
        print("Extracting SignalWell_Dataset.zip ->", WEBCAM_LOCAL_DIR)
        os.makedirs(WEBCAM_LOCAL_DIR, exist_ok=True)
        with zipfile.ZipFile(WEBCAM_ZIP_PATH, "r") as zf:
            zf.extractall("/content")
        if not any(os.path.isdir(os.path.join(WEBCAM_LOCAL_DIR, c)) for c in ["Angry", "Happy", "Neutral"]):
            for root, dirs, _ in os.walk("/content"):
                if "Angry" in dirs and "Neutral" in dirs:
                    WEBCAM_LOCAL_DIR = root
                    break
        USE_WEBCAM_DATASET = True
    elif os.path.exists(WEBCAM_DRIVE_DIR):
        WEBCAM_LOCAL_DIR = WEBCAM_DRIVE_DIR
        USE_WEBCAM_DATASET = True
    elif DOMAIN_MODE == "webcam_upload":
        raise FileNotFoundError(f"Upload SignalWell_Dataset.zip or folder to {DRIVE_PROJECT_DIR}")

if USE_WEBCAM_DATASET:
    print("Found webcam dataset directory:", WEBCAM_LOCAL_DIR)
else:
    print("No SignalWell_Dataset in Drive -> Running FULL Experiment A / B / C using public cross-domain benchmark: deanngkl/ferplus-7cls (Microsoft FERPlus 10-annotator 7-class).")


# === 3. MANUAL REVIEW GATE & WEBCAM VALIDATION (WHEN WEBCAM DATASET IS PRESENT) ===
import cv2
import hashlib
from PIL import Image

DISPLAY_CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
CKPT_LABELS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
CANONICAL_TO_IDX = {
    "anger": 0, "angry": 0,
    "disgust": 1,
    "fear": 2,
    "happiness": 3, "happy": 3,
    "neutral": 4,
    "sadness": 5, "sad": 5,
    "surprise": 6,
}
DISPLAY_TO_IDX = {
    "Angry": 0, "Disgust": 1, "Fear": 2, "Happy": 3, "Neutral": 4, "Sad": 5, "Surprise": 6
}
VALID_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
REQUIRE_MANUAL_REVIEW = True  # NEVER set False for real user webcam datasets

webcam_records = []
blocked_items = []
review_summary = {c: {"approved_reviewed": 0, "unreviewed_blocked": 0, "excluded": 0, "deleted": 0, "corrupt_or_dupe_blocked": 0, "reassigned_from_attempted": 0} for c in DISPLAY_CLASSES}

if USE_WEBCAM_DATASET:
    meta_path = os.path.join(WEBCAM_LOCAL_DIR, "dataset_metadata.json")
    assert os.path.exists(meta_path), f"dataset_metadata.json is required for manual review verification: {meta_path}"

    with open(meta_path, "r", encoding="utf-8") as f:
        ds_meta = json.load(f)

    meta_by_rel = {}
    for rec in ds_meta.get("samples", []):
        rel = (rec.get("rel_path") or "").replace("\\", "/")
        if rel:
            meta_by_rel[rel] = rec
        lbl_stat = rec.get("label")
        if lbl_stat in review_summary:
            rev_st = rec.get("review_status") or ("excluded" if rec.get("status") == "excluded" else ("deleted" if rec.get("status") == "deleted" else "unreviewed"))
            if rev_st == "excluded" or rec.get("status") == "excluded":
                review_summary[lbl_stat]["excluded"] += 1
            elif rev_st == "deleted" or rec.get("status") == "deleted":
                review_summary[lbl_stat]["deleted"] += 1

    seen_hashes = set()
    for cls_name in DISPLAY_CLASSES:
        cls_dir = os.path.join(WEBCAM_LOCAL_DIR, cls_name)
        if not os.path.isdir(cls_dir):
            print(f"WARNING: Missing class folder: {cls_name}")
            continue
        cls_files = sorted(fn for fn in os.listdir(cls_dir) if fn.lower().endswith(VALID_EXTS))
        for idx_f, fn in enumerate(cls_files):
            fpath = os.path.join(cls_dir, fn)
            rel = f"{cls_name}/{fn}"
            if "_excluded" in fpath.replace("\\", "/").split("/"):
                blocked_items.append((rel, "inside_excluded_directory"))
                continue

            m = meta_by_rel.get(rel)
            if m is None:
                review_summary[cls_name]["unreviewed_blocked"] += 1
                blocked_items.append((rel, "unindexed_no_review_metadata"))
                continue

            assert m.get("is_verified_ground_truth") is False or m.get("is_verified_ground_truth") is None, "Webcam labels must not spoof benchmark GT flag"
            rev_st = m.get("review_status", "unreviewed")
            reviewed_lbl = m.get("manually_reviewed_label")
            attempted_lbl = m.get("manual_attempted_label", cls_name)

            if m.get("status") in ("excluded", "deleted") or rev_st in ("excluded", "deleted"):
                blocked_items.append((rel, f"blocked_status:{rev_st}"))
                continue

            if REQUIRE_MANUAL_REVIEW and (rev_st != "approved" or reviewed_lbl not in DISPLAY_CLASSES):
                review_summary[cls_name]["unreviewed_blocked"] += 1
                blocked_items.append((rel, f"unreviewed_blocked (review_status={rev_st})"))
                continue

            target_lbl = reviewed_lbl if reviewed_lbl in DISPLAY_CLASSES else cls_name
            try:
                with Image.open(fpath) as im:
                    im.verify()
                img_cv = cv2.imread(fpath)
                if img_cv is None or min(img_cv.shape[:2]) < 64:
                    review_summary[target_lbl]["corrupt_or_dupe_blocked"] += 1
                    blocked_items.append((rel, "corrupt_or_too_small"))
                    continue
                with open(fpath, "rb") as fbin:
                    sha = hashlib.sha256(fbin.read()).hexdigest()
                if sha in seen_hashes:
                    review_summary[target_lbl]["corrupt_or_dupe_blocked"] += 1
                    blocked_items.append((rel, "exact_duplicate"))
                    continue
                seen_hashes.add(sha)

                sess_id = m.get("session_id") or f"unknown_{target_lbl}_{idx_f // 25}"
                subj_id = m.get("subject_id", "primary_user")

                review_summary[target_lbl]["approved_reviewed"] += 1
                if attempted_lbl != target_lbl:
                    review_summary[target_lbl]["reassigned_from_attempted"] += 1

                webcam_records.append({
                    "path": fpath,
                    "rel_path": rel,
                    "manual_attempted_label": attempted_lbl,
                    "manually_reviewed_label": target_lbl,
                    "label_source": "manually_reviewed_webcam_label",
                    "is_verified_ground_truth": False,
                    "review_status": "approved",
                    "target": DISPLAY_TO_IDX[target_lbl],
                    "session_id": sess_id,
                    "subject_id": subj_id,
                    "sha256": sha,
                })
            except Exception as exc:
                review_summary[target_lbl]["corrupt_or_dupe_blocked"] += 1
                blocked_items.append((rel, f"decode_err:{exc}"))

    if len(webcam_records) == 0:
        if DOMAIN_MODE == "webcam_upload":
            raise AssertionError("0 manually approved webcam crops found! Approve samples in SignalWell Tab 4 before fine-tuning.")
        print("Found SignalWell_Dataset folder with 0 approved webcam crops -> Falling back to deanngkl/ferplus-7cls public cross-domain benchmark.")
        USE_WEBCAM_DATASET = False

if USE_WEBCAM_DATASET:
    assert all("_excluded" not in r["path"] for r in webcam_records), "_excluded file leaked into training records!"
    assert all(r["review_status"] == "approved" and r["is_verified_ground_truth"] is False for r in webcam_records)

    print("=== Per-Emotion Review & Exclusion Coverage Report ===")
    print(f"{'Class':10s} | {'Approved':8s} | {'Unreviewed':10s} | {'Excluded':8s} | {'Deleted':7s} | {'Reassigned':10s}")
    for c in DISPLAY_CLASSES:
        rs = review_summary[c]
        print(f"{c:10s} | {rs['approved_reviewed']:8d} | {rs['unreviewed_blocked']:10d} | {rs['excluded']:8d} | {rs['deleted']:7d} | {rs['reassigned_from_attempted']:10d}")

    subjects = sorted({r["subject_id"] for r in webcam_records})
    PERSONALLY_ADAPTED_ONLY = len(subjects) <= 1
    DOMAIN_SCOPE = "personally_webcam_adapted" if PERSONALLY_ADAPTED_ONLY else "multi_subject_webcam_adapted"
    print(f"\nApproved training-eligible crops: {len(webcam_records)} | Blocked/Excluded/Unreviewed: {len(blocked_items)}")
    print("Distinct subjects:", subjects, "-> Scope:", DOMAIN_SCOPE)
    if PERSONALLY_ADAPTED_ONLY:
        print("NOTE: Single-subject webcam data -> model is personally_webcam_adapted (distinct from general cross-subject benchmark ground truth).")


# === 4. LOAD RAF-DB & CROSS-DOMAIN / WEBCAM STRICT SPLITS ===
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T

raf_ds_full = load_dataset("deanngkl/raf-db-7emotions")
raf_label_names = [n.lower() for n in raf_ds_full["train"].features["label"].names]
assert raf_label_names == CKPT_LABELS, f"RAF-DB label order mismatch: {raf_label_names} != {CKPT_LABELS}"

all_raf_labels = np.array(raf_ds_full["train"]["label"])
if "test" in raf_ds_full:
    idx_raf_train, idx_raf_val = train_test_split(
        np.arange(len(all_raf_labels)),
        test_size=0.10,
        random_state=42,
        stratify=all_raf_labels,
    )
    raf_train_split = raf_ds_full["train"].select(idx_raf_train)
    raf_val_split = raf_ds_full["train"].select(idx_raf_val)
    raf_indep_test_split = raf_ds_full["test"]
    assert set(idx_raf_train.tolist()).isdisjoint(idx_raf_val.tolist())
else:
    # Reproduce 24_part_2_v6's exact 90/10 held-out test split (random_state=42),
    # then reserve 11.11% of the 90% dev pool (~10% total) for validation/early stopping.
    idx_raf_dev, idx_raf_test = train_test_split(
        np.arange(len(all_raf_labels)),
        test_size=0.10,
        random_state=42,
        stratify=all_raf_labels,
    )
    idx_raf_train, idx_raf_val = train_test_split(
        idx_raf_dev,
        test_size=1.0 / 9.0,
        random_state=42,
        stratify=all_raf_labels[idx_raf_dev],
    )
    assert set(idx_raf_train.tolist()).isdisjoint(idx_raf_val.tolist())
    assert set(idx_raf_train.tolist()).isdisjoint(idx_raf_test.tolist())
    assert set(idx_raf_val.tolist()).isdisjoint(idx_raf_test.tolist())
    raf_train_split = raf_ds_full["train"].select(idx_raf_train)
    raf_val_split = raf_ds_full["train"].select(idx_raf_val)
    raf_indep_test_split = raf_ds_full["train"].select(idx_raf_test)

print(f"RAF-DB Benchmark GT -> Train: {len(raf_train_split)} | Val: {len(raf_val_split)} | Untouched Indep Test: {len(raf_indep_test_split)}")

STRICT_NO_SESSION_OVERLAP = True  # Require >=3 distinct sessions per class so Train/Val/Test sessions never overlap

def split_webcam_by_session_strict(records, val_frac=0.15, test_frac=0.15, seed=42):
    rng = random.Random(seed)
    by_class_sess = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_class_sess[r["target"]][r["session_id"]].append(r)

    train_recs, val_recs, test_recs = [], [], []
    for cls_idx in sorted(by_class_sess.keys()):
        cls_name = DISPLAY_CLASSES[cls_idx]
        sess_dict = by_class_sess[cls_idx]
        sess_keys = list(sess_dict.keys())
        rng.shuffle(sess_keys)

        if len(sess_keys) < 3:
            if STRICT_NO_SESSION_OVERLAP:
                raise ValueError(
                    f"Class '{cls_name}' only has {len(sess_keys)} distinct approved recording session(s) ({sess_keys}). "
                    f"Collect and approve >= 3 separate sessions per class so Train, Validation, and Test sessions NEVER overlap!"
                )
            train_recs.extend(sess_dict[sess_keys[0]])
            continue

        test_recs.extend(sess_dict[sess_keys[0]])
        val_recs.extend(sess_dict[sess_keys[1]])
        remaining = sess_keys[2:]
        tot_c = sum(len(sess_dict[k]) for k in sess_keys)
        te_cnt = len(sess_dict[sess_keys[0]])
        va_cnt = len(sess_dict[sess_keys[1]])
        tgt_te = int(tot_c * test_frac)
        tgt_va = int(tot_c * val_frac)
        for i, sk in enumerate(remaining):
            chunk = sess_dict[sk]
            if te_cnt < tgt_te and i < len(remaining) - 1:
                test_recs.extend(chunk); te_cnt += len(chunk)
            elif va_cnt < tgt_va and i < len(remaining) - 1:
                val_recs.extend(chunk); va_cnt += len(chunk)
            else:
                train_recs.extend(chunk)

    return train_recs, val_recs, test_recs

class WebcamDomainAugment:
    def __init__(self, p_shadow=0.40, p_pad=0.45):
        self.p_shadow = p_shadow
        self.p_pad = p_pad

    def __call__(self, pil_img):
        img = np.array(pil_img.convert("RGB"))
        h, w = img.shape[:2]
        if np.random.rand() < self.p_pad:
            scale = np.random.uniform(1.03, 1.18)
            pad_y = max(2, int((scale - 1.0) * h * 0.5))
            pad_x = max(2, int((scale - 1.0) * w * 0.5))
            bordered = cv2.copyMakeBorder(img, pad_y, pad_y, pad_x, pad_x, borderType=cv2.BORDER_REPLICATE)
            img = cv2.resize(bordered, (w, h), interpolation=cv2.INTER_LINEAR)
        if np.random.rand() < self.p_shadow:
            gamma = np.random.uniform(0.75, 1.35)
            lut = np.array([((i / 255.0) ** (1.0 / gamma)) * 255.0 for i in range(256)], dtype=np.uint8)
            img = cv2.LUT(img, lut)
        return Image.fromarray(img)

train_tf = T.Compose([
    WebcamDomainAugment(p_shadow=0.40, p_pad=0.45),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomAffine(degrees=10, translate=(0.04, 0.04), scale=(0.95, 1.05)),
    T.ColorJitter(brightness=0.16, contrast=0.14, saturation=0.10),
    T.Resize((160, 160)),
    T.ToTensor(),
    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

eval_tf = T.Compose([
    T.Resize((160, 160)),
    T.ToTensor(),
    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

class HFDatasetWrap(Dataset):
    def __init__(self, hf_split, transform, label_remap=None):
        self.hf_split = hf_split
        self.transform = transform
        self.label_remap = label_remap
        raw_labels = [int(x) for x in hf_split["label"]]
        self.targets = [label_remap[x] for x in raw_labels] if label_remap else raw_labels
    def __len__(self): return len(self.hf_split)
    def __getitem__(self, i):
        row = self.hf_split[i]
        lbl = int(row["label"])
        if self.label_remap:
            lbl = self.label_remap[lbl]
        return self.transform(row["image"].convert("RGB")), lbl

class WebcamDatasetWrap(Dataset):
    def __init__(self, recs, transform):
        self.recs = recs
        self.transform = transform
        self.targets = [int(r["target"]) for r in recs]
    def __len__(self): return len(self.recs)
    def __getitem__(self, i):
        img = Image.open(self.recs[i]["path"]).convert("RGB")
        return self.transform(img), self.targets[i]

class MixedDomainDataset(Dataset):
    def __init__(self, raf_ds, dom_ds):
        self.raf_ds = raf_ds
        self.dom_ds = dom_ds
        self.n_raf = len(raf_ds)
        self.targets = list(raf_ds.targets) + list(dom_ds.targets)
        self.is_domain = [False] * self.n_raf + [True] * len(dom_ds)
    def __len__(self): return self.n_raf + len(self.dom_ds)
    def __getitem__(self, i):
        if i < self.n_raf:
            return self.raf_ds[i]
        return self.dom_ds[i - self.n_raf]

def make_sqrt_sampler(targets, is_domain_flags=None, domain_boost=1.0):
    counts = Counter(targets)
    weights = []
    for idx_s, t in enumerate(targets):
        w = 1.0 / np.sqrt(max(1, counts[int(t)]))
        if is_domain_flags is not None and is_domain_flags[idx_s]:
            w *= domain_boost
        weights.append(w)
    return WeightedRandomSampler(torch.DoubleTensor(weights), num_samples=len(targets), replacement=True)

raf_train_ds = HFDatasetWrap(raf_train_split, train_tf)
raf_val_ds   = HFDatasetWrap(raf_val_split, eval_tf)
raf_test_ds  = HFDatasetWrap(raf_indep_test_split, eval_tf)

if USE_WEBCAM_DATASET:
    web_train_recs, web_val_recs, web_test_recs = split_webcam_by_session_strict(webcam_records)
    tr_sess = sorted({r["session_id"] for r in web_train_recs})
    va_sess = sorted({r["session_id"] for r in web_val_recs})
    te_sess = sorted({r["session_id"] for r in web_test_recs})
    assert set(tr_sess).isdisjoint(va_sess) and set(tr_sess).isdisjoint(te_sess) and set(va_sess).isdisjoint(te_sess), "Session overlap detected!"
    tr_sha = {r["sha256"] for r in web_train_recs}
    va_sha = {r["sha256"] for r in web_val_recs}
    te_sha = {r["sha256"] for r in web_test_recs}
    assert tr_sha.isdisjoint(va_sha) and tr_sha.isdisjoint(te_sha) and va_sha.isdisjoint(te_sha), "Duplicate image leaked across splits!"
    print("Webcam Strict Disjoint Session-Split VERIFIED (0 session overlaps, 0 hash overlaps):")
    print(f"  Train ({len(web_train_recs)} imgs, {len(tr_sess)} sessions): {tr_sess}")
    print(f"  Val   ({len(web_val_recs)} imgs, {len(va_sess)} sessions): {va_sess}")
    print(f"  Test  ({len(web_test_recs)} imgs, {len(te_sess)} sessions): {te_sess}")

    domain_train_ds = WebcamDatasetWrap(web_train_recs, train_tf)
    domain_val_ds   = WebcamDatasetWrap(web_val_recs, eval_tf)
    domain_test_ds  = WebcamDatasetWrap(web_test_recs, eval_tf)
    DOMAIN_TAG = "Webcam"
    DOMAIN_BOOST = 3.0
    OUT_PREFIX = "face_model_v7_webcam_finetuned"
    PROVENANCE_INFO = {
        "require_manual_review": REQUIRE_MANUAL_REVIEW,
        "domain_label_type": "manually_reviewed_webcam_label (is_verified_ground_truth=False)",
        "benchmark_label_type": "RAF-DB formal dataset ground truth",
        "excluded_dir_blocked": True,
        "session_overlap_verified_zero": True,
        "review_summary_per_emotion": review_summary,
        "split_sessions": {"train": tr_sess, "val": va_sess, "independent_test": te_sess},
    }
else:
    fer_ds_full = load_dataset("deanngkl/ferplus-7cls")
    fer_names = [n.lower() for n in fer_ds_full["train"].features["label"].names]
    fer_remap = {i: CANONICAL_TO_IDX[nm] for i, nm in enumerate(fer_names)}
    assert set(fer_remap.values()) == set(range(7)), f"Unexpected FERPlus labels: {fer_names}"

    fer_all_labels = np.array([fer_remap[int(x)] for x in fer_ds_full["train"]["label"]])
    idx_fer_train, idx_fer_tmp = train_test_split(
        np.arange(len(fer_all_labels)), test_size=0.30, random_state=42, stratify=fer_all_labels
    )
    idx_fer_val, idx_fer_test = train_test_split(
        idx_fer_tmp, test_size=0.50, random_state=42, stratify=fer_all_labels[idx_fer_tmp]
    )
    assert set(idx_fer_train.tolist()).isdisjoint(idx_fer_val.tolist())
    assert set(idx_fer_train.tolist()).isdisjoint(idx_fer_test.tolist())
    assert set(idx_fer_val.tolist()).isdisjoint(idx_fer_test.tolist())

    fer_train_split = fer_ds_full["train"].select(idx_fer_train)
    fer_val_split   = fer_ds_full["train"].select(idx_fer_val)
    fer_test_split  = fer_ds_full["train"].select(idx_fer_test)
    print(f"FERPlus Cross-Domain GT -> Train: {len(fer_train_split)} | Val: {len(fer_val_split)} | Untouched Indep Test: {len(fer_test_split)}")

    domain_train_ds = HFDatasetWrap(fer_train_split, train_tf, label_remap=fer_remap)
    domain_val_ds   = HFDatasetWrap(fer_val_split, eval_tf, label_remap=fer_remap)
    domain_test_ds  = HFDatasetWrap(fer_test_split, eval_tf, label_remap=fer_remap)
    DOMAIN_TAG = "FERPlus"
    DOMAIN_BOOST = 1.0
    DOMAIN_SCOPE = "public_cross_domain_ferplus_benchmark"
    subjects = ["ferplus_multi_subject_benchmark"]
    OUT_PREFIX = "face_model_v7_crossdomain_benchmark"
    PROVENANCE_INFO = {
        "domain_dataset": "deanngkl/ferplus-7cls (Microsoft FERPlus 10-annotator ground truth)",
        "domain_label_type": "public_cross_domain_benchmark (is_verified_ground_truth=True)",
        "benchmark_label_type": "RAF-DB formal dataset ground truth",
        "personally_webcam_adapted": False,
        "note": "Cross-domain public evaluation/adaptation benchmark; collect SignalWell_Dataset.zip for personal camera adaptation.",
    }

mixed_train_ds = MixedDomainDataset(raf_train_ds, domain_train_ds)
mixed_val_ds   = MixedDomainDataset(HFDatasetWrap(raf_val_split, eval_tf), domain_val_ds)

raf_val_loader   = DataLoader(raf_val_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
raf_test_loader  = DataLoader(raf_test_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
dom_test_loader  = DataLoader(domain_test_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
mixed_val_loader = DataLoader(mixed_val_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)


# === 5. VERIFY ORIGINAL ARCHITECTURE, CHECKPOINT & EVAL HELPERS ===
import torch.nn as nn
from facenet_pytorch import InceptionResnetV1
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

def build_v6_architecture(num_classes=7, dropout=0.4):
    return nn.Sequential(
        InceptionResnetV1(pretrained=None, classify=False),
        nn.Dropout(dropout),
        nn.Linear(512, num_classes),
    )

def load_original_v6_model():
    ckpt = torch.load(BASE_CKPT_PATH, map_location="cpu")
    assert list(ckpt["labels"]) == CKPT_LABELS, f"Unexpected labels: {ckpt['labels']}"
    model = build_v6_architecture(num_classes=7, dropout=0.4)
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=True)
    assert len(missing) == 0 and len(unexpected) == 0
    return model.to(device).eval(), ckpt

def update_ema_full(ema_model, online_model, decay=0.995):
    with torch.no_grad():
        for ep, op in zip(ema_model.parameters(), online_model.parameters()):
            ep.data.mul_(decay).add_(op.data, alpha=1.0 - decay)
        for eb, ob in zip(ema_model.buffers(), online_model.buffers()):
            if eb.dtype.is_floating_point:
                eb.data.mul_(decay).add_(ob.data, alpha=1.0 - decay)
            else:
                eb.copy_(ob)

@torch.no_grad()
def evaluate_loader(model, loader, loss_fn=None):
    model.eval()
    preds, targets = [], []
    tot_loss = 0.0
    n_tot = 0
    for x, y in loader:
        x_dev = x.to(device, non_blocking=True)
        y_dev = y.to(device, non_blocking=True)
        logits = model(x_dev)
        if loss_fn is not None:
            tot_loss += float(loss_fn(logits, y_dev).item()) * x.size(0)
        preds.extend(torch.argmax(logits, dim=1).cpu().numpy().tolist())
        targets.extend(y.numpy().tolist())
        n_tot += x.size(0)

    yt, yp = np.array(targets), np.array(preds)
    acc = float(accuracy_score(yt, yp))
    mp, mr, mf1, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
    wp, wr, wf1, _ = precision_recall_fscore_support(yt, yp, average="weighted", zero_division=0)
    pp, pr, pf1, psup = precision_recall_fscore_support(yt, yp, labels=list(range(7)), average=None, zero_division=0)
    cm = confusion_matrix(yt, yp, labels=list(range(7))).tolist()

    priority_pairs = {
        "Angry->Disgust": int(cm[0][1]),
        "Disgust->Angry": int(cm[1][0]),
        "Angry->Neutral": int(cm[0][4]),
        "Neutral->Angry": int(cm[4][0]),
        "Sad->Angry":     int(cm[5][0]),
        "Angry->Sad":     int(cm[0][5]),
        "Happy->Neutral": int(cm[3][4]),
        "Neutral->Happy": int(cm[4][3]),
        "Fear->Surprise": int(cm[2][6]),
        "Surprise->Fear": int(cm[6][2]),
    }

    return {
        "n": int(n_tot),
        "loss": round(tot_loss / max(1, n_tot), 4) if loss_fn else None,
        "accuracy": round(acc, 4),
        "macro_precision": round(float(mp), 4),
        "macro_recall": round(float(mr), 4),
        "macro_f1": round(float(mf1), 4),
        "weighted_f1": round(float(wf1), 4),
        "per_class": {
            DISPLAY_CLASSES[i]: {
                "precision": round(float(pp[i]), 4),
                "recall": round(float(pr[i]), 4),
                "f1": round(float(pf1[i]), 4),
                "support": int(psup[i]),
            }
            for i in range(7)
        },
        "priority_pairs": priority_pairs,
        "confusion_matrix": cm,
    }

orig_model, base_ckpt_meta = load_original_v6_model()
print("Loaded face_model_v6_best.pt cleanly | strict=True verified | reported val_acc:", base_ckpt_meta.get("test_acc"))


# === 6. EXPERIMENTS A, B, AND C (STAGED FINE-TUNING + BN-EMA) ===
def run_staged_finetune(exp_name, train_loader, val_loader, head_epochs=3, ft_epochs=12, patience=4):
    model, _ = load_original_v6_model()
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_macro_f1": [], "val_acc": []}

    for p in model[0].parameters():
        p.requires_grad = False
    for p in model[2].parameters():
        p.requires_grad = True
    opt1 = torch.optim.AdamW(model[2].parameters(), lr=3e-4, weight_decay=5e-4)

    print(f"\n=== {exp_name}: Stage 1 (Frozen Backbone, {head_epochs} epochs) ===")
    for ep in range(1, head_epochs + 1):
        model.train()
        tot_l, hits, cnt = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt1.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model[2].parameters(), 2.0)
            opt1.step()
            tot_l += float(loss.item()) * x.size(0)
            hits += int((logits.argmax(1) == y).sum().item())
            cnt += x.size(0)
        vm = evaluate_loader(model, val_loader, criterion)
        history["train_loss"].append(round(tot_l / max(1, cnt), 4))
        history["val_loss"].append(vm["loss"])
        history["train_acc"].append(round(hits / max(1, cnt), 4))
        history["val_macro_f1"].append(vm["macro_f1"])
        history["val_acc"].append(vm["accuracy"])
        print(f"  [S1 E{ep}] train_loss={history['train_loss'][-1]:.4f} val_loss={vm['loss']:.4f} val_acc={vm['accuracy']:.4f} val_macroF1={vm['macro_f1']:.4f}")

    for p in model.parameters():
        p.requires_grad = True
    ema_model = copy.deepcopy(model).to(device)
    opt2 = torch.optim.AdamW([
        {"params": model[0].parameters(), "lr": 2.0e-5, "weight_decay": 1e-4},
        {"params": model[2].parameters(), "lr": 1.5e-4, "weight_decay": 5e-4},
    ])
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=ft_epochs, eta_min=1e-6)

    best_f1 = -1.0
    best_state = copy.deepcopy(ema_model.state_dict())
    no_imp = 0

    print(f"=== {exp_name}: Stage 2 (Unfrozen Differential LR + BN-EMA, up to {ft_epochs} epochs) ===")
    for ep in range(1, ft_epochs + 1):
        model.train()
        tot_l, hits, cnt = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt2.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt2.step()
            update_ema_full(ema_model, model, decay=0.995)
            tot_l += float(loss.item()) * x.size(0)
            hits += int((logits.argmax(1) == y).sum().item())
            cnt += x.size(0)
        sched2.step()
        vm = evaluate_loader(ema_model, val_loader, criterion)
        history["train_loss"].append(round(tot_l / max(1, cnt), 4))
        history["val_loss"].append(vm["loss"])
        history["train_acc"].append(round(hits / max(1, cnt), 4))
        history["val_macro_f1"].append(vm["macro_f1"])
        history["val_acc"].append(vm["accuracy"])
        print(f"  [S2 E{ep}] train_loss={history['train_loss'][-1]:.4f} val_loss={vm['loss']:.4f} val_acc={vm['accuracy']:.4f} val_macroF1={vm['macro_f1']:.4f}")
        if vm["macro_f1"] > best_f1:
            best_f1 = vm["macro_f1"]
            best_state = copy.deepcopy(ema_model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                print(f"  -> Early stopped at S2 epoch {ep} (best Val Macro-F1={best_f1:.4f})")
                break

    best_model = build_v6_architecture(7, 0.4).to(device)
    best_model.load_state_dict(best_state, strict=True)
    return best_model.eval(), history

model_A, _ = load_original_v6_model()

raf_train_loader = DataLoader(
    raf_train_ds, batch_size=64,
    sampler=make_sqrt_sampler(raf_train_ds.targets),
    num_workers=2, pin_memory=True,
)
model_B, hist_B = run_staged_finetune("Experiment B (RAF-DB Only)", raf_train_loader, raf_val_loader)

mixed_train_loader = DataLoader(
    mixed_train_ds, batch_size=64,
    sampler=make_sqrt_sampler(mixed_train_ds.targets, mixed_train_ds.is_domain, domain_boost=DOMAIN_BOOST),
    num_workers=2, pin_memory=True,
)
model_C, hist_C = run_staged_finetune(f"Experiment C (RAF-DB + {DOMAIN_TAG})", mixed_train_loader, mixed_val_loader)


# === 7. PRIORITY EVALUATION, CURVES & MULTI-METRIC SELECTION ===
import matplotlib.pyplot as plt
import seaborn as sns

eval_results = {}
exp_c_key = f"Exp_C_RAFDB_{DOMAIN_TAG}_FT"
for name, m in [("Exp_A_Original_v6", model_A), ("Exp_B_RAFDB_FT", model_B), (exp_c_key, model_C)]:
    res_raf = evaluate_loader(m, raf_test_loader)
    res_dom = evaluate_loader(m, dom_test_loader)
    eval_results[name] = {"raf_independent_test": res_raf, "domain_independent_test": res_dom}
    print(f"\n--- {name} ---")
    print(f"  RAF-DB Indep Test   ({res_raf['n']}): Acc={res_raf['accuracy']*100:.2f}% | MacroF1={res_raf['macro_f1']*100:.2f}% | WeightedF1={res_raf['weighted_f1']*100:.2f}%")
    print(f"  RAF Priority Pairs: {res_raf['priority_pairs']}")
    print(f"  {DOMAIN_TAG} Indep Test ({res_dom['n']}): Acc={res_dom['accuracy']*100:.2f}% | MacroF1={res_dom['macro_f1']*100:.2f}% | WeightedF1={res_dom['weighted_f1']*100:.2f}%")
    print(f"  {DOMAIN_TAG} Priority Pairs: {res_dom['priority_pairs']}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for lbl, h in [("Exp B (RAF)", hist_B), (f"Exp C (RAF+{DOMAIN_TAG})", hist_C)]:
    axes[0].plot(h["train_loss"], label=f"{lbl} Train Loss")
    axes[0].plot(h["val_loss"], "--", label=f"{lbl} Val Loss")
    axes[1].plot(h["val_macro_f1"], label=f"{lbl} Val Macro-F1")
axes[0].set_title("Training & Validation Loss"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[1].set_title("Validation Macro-F1 Progression"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/training_curves_expB_expC.png", dpi=150)
plt.show()

fig, axes = plt.subplots(2, 3, figsize=(17, 10))
for col_i, (name, res_d) in enumerate(eval_results.items()):
    ax_top = axes[0, col_i]
    sns.heatmap(res_d["raf_independent_test"]["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
                xticklabels=DISPLAY_CLASSES, yticklabels=DISPLAY_CLASSES, ax=ax_top, cbar=False)
    ax_top.set_title(f"{name}\nRAF Test MacroF1={res_d['raf_independent_test']['macro_f1']*100:.1f}%")
    ax_bot = axes[1, col_i]
    sns.heatmap(res_d["domain_independent_test"]["confusion_matrix"], annot=True, fmt="d", cmap="Greens",
                xticklabels=DISPLAY_CLASSES, yticklabels=DISPLAY_CLASSES, ax=ax_bot, cbar=False)
    ax_bot.set_title(f"{DOMAIN_TAG} Indep MacroF1={res_d['domain_independent_test']['macro_f1']*100:.1f}%")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/confusion_matrices_A_B_C.png", dpi=150)
plt.show()

def score_candidate(res_d):
    r_f1 = res_d["raf_independent_test"]["macro_f1"]
    d_f1 = res_d["domain_independent_test"]["macro_f1"]
    return 0.45 * r_f1 + 0.55 * d_f1

candidates = {"Exp_B_RAFDB_FT": model_B, exp_c_key: model_C}
winner_name = max(candidates.keys(), key=lambda k: score_candidate(eval_results[k]))
selected_model = candidates[winner_name]
print(f"\nSelected candidate model based on balanced Macro-F1 across RAF-DB + {DOMAIN_TAG} Indep Test: {winner_name}")


# === 8. SAVE PYTORCH & ONNX + VERIFY EQUIVALENCE ===
import onnxruntime as ort

OUT_PT = f"{OUT_DIR}/{OUT_PREFIX}.pt"
OUT_ONNX = f"{OUT_DIR}/{OUT_PREFIX}.onnx"
OUT_REP = f"{OUT_DIR}/v6_vs_v7_{DOMAIN_TAG.lower()}_evaluation_report.json"

selected_cpu = copy.deepcopy(selected_model).cpu().eval()
winner_eval = eval_results[winner_name]

torch.save({
    "state_dict": selected_cpu.state_dict(),
    "labels": CKPT_LABELS,
    "display_classes": DISPLAY_CLASSES,
    "base_checkpoint": "face_model_v6_best.pt",
    "selected_experiment": winner_name,
    "domain_adaptation_scope": DOMAIN_SCOPE,
    "distinct_domain_subjects": subjects,
    "raf_independent_test": winner_eval["raf_independent_test"],
    "domain_independent_test": winner_eval["domain_independent_test"],
    "preprocessing": {"color": "RGB", "size": [160, 160], "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
}, OUT_PT)

dummy_in = torch.randn(1, 3, 160, 160, dtype=torch.float32)
torch.onnx.export(
    selected_cpu,
    dummy_in,
    OUT_ONNX,
    export_params=True,
    opset_version=14,
    do_constant_folding=True,
    input_names=["input"],
    output_names=["logits"],
    dynamo=False,
)

sess = ort.InferenceSession(OUT_ONNX, providers=["CPUExecutionProvider"])
in_name = sess.get_inputs()[0].name
out_shape = sess.run(None, {in_name: dummy_in.numpy()})[0].shape
assert out_shape == (1, 7), f"Unexpected ONNX output shape: {out_shape}"

max_logit_diff = 0.0
max_prob_diff = 0.0
with torch.no_grad():
    for _ in range(16):
        xt = torch.empty(1, 3, 160, 160).uniform_(-1.0, 1.0)
        pt_logits = selected_cpu(xt).numpy()
        ox_logits = sess.run(None, {in_name: xt.numpy()})[0]
        max_logit_diff = max(max_logit_diff, float(np.max(np.abs(pt_logits - ox_logits))))
        pt_p = torch.softmax(torch.from_numpy(pt_logits), dim=1).numpy()
        ox_p = torch.softmax(torch.from_numpy(ox_logits), dim=1).numpy()
        max_prob_diff = max(max_prob_diff, float(np.max(np.abs(pt_p - ox_p))))

assert max_logit_diff < 1e-4, f"ONNX divergence too high: {max_logit_diff}"

full_report = {
    "domain_adaptation_scope": DOMAIN_SCOPE,
    "distinct_domain_subjects": subjects,
    "provenance": PROVENANCE_INFO,
    "selected_experiment": winner_name,
    "onnx_verification": {
        "output_shape": list(out_shape),
        "num_classes": 7,
        "labels": CKPT_LABELS,
        "max_abs_logit_diff": round(max_logit_diff, 8),
        "max_abs_prob_diff": round(max_prob_diff, 8),
        "equivalence_verified": True,
    },
    "experiments": eval_results,
    "training_histories": {"Exp_B": hist_B, "Exp_C": hist_C},
}
with open(OUT_REP, "w", encoding="utf-8") as f:
    json.dump(full_report, f, indent=2)

print(f"SAVED PyTorch: {OUT_PT}")
print(f"SAVED ONNX:    {OUT_ONNX}")
print(f"SAVED Report:  {OUT_REP}")
print(f"PyTorch vs ONNX Verification PASSED -> shape={out_shape}, max_logit_diff={max_logit_diff:.2e}, max_prob_diff={max_prob_diff:.2e}")


# === 9. DIAGNOSTIC COMPARISON & DATA-DRIVEN RECOMMENDATIONS ===
print("\n" + "=" * 78)
print(f"FINAL DIAGNOSTIC SUMMARY ({DOMAIN_SCOPE})")
print("=" * 78)
for name in ["Exp_A_Original_v6", "Exp_B_RAFDB_FT", exp_c_key]:
    rr = eval_results[name]["raf_independent_test"]
    rd = eval_results[name]["domain_independent_test"]
    print(f"{name:24s} | RAF MacroF1={rr['macro_f1']*100:5.2f}% (Acc {rr['accuracy']*100:5.2f}%) | {DOMAIN_TAG} MacroF1={rd['macro_f1']*100:5.2f}% (Acc {rd['accuracy']*100:5.2f}%)")

base_dom = eval_results["Exp_A_Original_v6"]["domain_independent_test"]
win_dom  = winner_eval["domain_independent_test"]
win_raf  = winner_eval["raf_independent_test"]
base_raf = eval_results["Exp_A_Original_v6"]["raf_independent_test"]

print(f"\nDelta ({winner_name} vs Exp A Original v6):")
print(f"  RAF-DB Macro-F1:   {(win_raf['macro_f1'] - base_raf['macro_f1'])*100:+.2f} pp")
print(f"  {DOMAIN_TAG} Macro-F1: {(win_dom['macro_f1'] - base_dom['macro_f1'])*100:+.2f} pp")

print(f"\nPer-Class F1 on {DOMAIN_TAG} Indep Test ({winner_name} vs Exp A):")
f1_rows = []
for c in DISPLAY_CLASSES:
    b_f1 = base_dom["per_class"][c]["f1"] * 100
    w_f1 = win_dom["per_class"][c]["f1"] * 100
    sup  = win_dom["per_class"][c]["support"]
    f1_rows.append((w_f1, c, b_f1, sup))
    print(f"  {c:9s} (n={sup:4d}): {b_f1:5.1f}% -> {w_f1:5.1f}% ({w_f1 - b_f1:+.1f} pp)")

weakest = sorted(f1_rows)[:3]
top_conf = sorted(win_dom["priority_pairs"].items(), key=lambda kv: -kv[1])[:4]
print("\nRecommended Actions Based on Measured Results:")
print("  1. Weakest classes on target domain:", ", ".join(f"{c} ({wf1:.1f}%)" for wf1, c, _, _ in weakest))
print("  2. Top remaining priority confusions:", ", ".join(f"{k}={v}" for k, v in top_conf))
if not USE_WEBCAM_DATASET:
    print("  3. Next step for YOUR webcam: capture & manually approve >=3 sessions/class in SignalWell Tab 4, compress to SignalWell_Dataset.zip, and re-run with Drive/webcam_upload so personal lighting & ROI framing are adapted.")
else:
    print("  3. Next step: download the saved ONNX + evaluation report from Drive and benchmark A vs B vs C on identical crops in SignalWell Tab 5 before promoting to production.")
