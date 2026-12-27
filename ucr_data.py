"""
Official UCR Time Series Classification Archive 2018 (Dau et al., 2019)
30-Dataset Multi-Domain Flagship Downloader, SHA-256 Manifest Builder, and
Strictly Test-Label-Blind Loader.

Downloads ALL 30 official locked train/test datasets directly from
https://www.timeseriesclassification.com/aeon-toolkit/<NAME>.zip,
verifying 100% locked official splits, zero NaN leaks, and pinning exact
SHA-256 digests of every official .zip and parsed split file.

Domains Covered (30 Datasets):
  - ECG / Medical (4): ECG200, ECG5000, TwoLeadECG, NonInvasiveFetalECGThorax1
  - Industrial / Device (6): Wafer, FordA, FordB, ElectricDevices,
                             RefrigerationDevices, ChlorineConcentration
  - Motion / Sensor (6): GunPoint, CricketX, UWaveGestureLibraryX, Trace,
                         Earthquakes, Worms
  - Spectrography (4): Beef, Coffee, OliveOil, Strawberry
  - Image / Contour / Acoustic / Simulated (10): Adiac, Fish, MedicalImages,
                         SwedishLeaf, ShapesAll, PhalangesOutlinesCorrect,
                         Yoga, SyntheticControl, FaceAll, CBF
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ZIPS_DIR = DATA_DIR / "zips"
EXTRACTED_DIR = DATA_DIR / "extracted"
MANIFEST_PATH = DATA_DIR / "manifest_ucr30_sha256.json"

UCR_30_DOMAINS: Dict[str, str] = {
    # ECG / Medical (4)
    "ECG200": "ECG_Medical",
    "ECG5000": "ECG_Medical",
    "TwoLeadECG": "ECG_Medical",
    "NonInvasiveFetalECGThorax1": "ECG_Medical",
    # Industrial / Device (6)
    "Wafer": "Industrial_Device",
    "FordA": "Industrial_Device",
    "FordB": "Industrial_Device",
    "ElectricDevices": "Industrial_Device",
    "RefrigerationDevices": "Industrial_Device",
    "ChlorineConcentration": "Industrial_Device",
    # Motion / Sensor (6)
    "GunPoint": "Motion_Sensor",
    "CricketX": "Motion_Sensor",
    "UWaveGestureLibraryX": "Motion_Sensor",
    "Trace": "Motion_Sensor",
    "Earthquakes": "Motion_Sensor",
    "Worms": "Motion_Sensor",
    # Spectrography (4)
    "Beef": "Spectrography",
    "Coffee": "Spectrography",
    "OliveOil": "Spectrography",
    "Strawberry": "Spectrography",
    # Image / Contour / Acoustic / Simulated (10)
    "Adiac": "Image_Contour",
    "Fish": "Image_Contour",
    "MedicalImages": "Image_Contour",
    "SwedishLeaf": "Image_Contour",
    "ShapesAll": "Image_Contour",
    "PhalangesOutlinesCorrect": "Image_Contour",
    "Yoga": "Image_Contour",
    "SyntheticControl": "Simulated_Control",
    "FaceAll": "Image_Contour",
    "CBF": "Simulated_Control",
}

UCR_30_NAMES: List[str] = list(UCR_30_DOMAINS.keys())
AEON_BASE_URL = "https://www.timeseriesclassification.com/aeon-toolkit"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_zip(name: str, dest: Path) -> str:
    url = f"{AEON_BASE_URL}/{name}.zip"
    req = urllib.request.Request(url, headers={"User-Agent": "BW-UCR-TSC-PRISM/1.0"})
    with urllib.request.urlopen(req, timeout=90) as resp, open(dest, "wb") as out:
        out.write(resp.read())
    return url


def _parse_ts_file(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Parse official UCR/aeon .ts univariate file -> (X [N, L], raw_labels [N])."""
    xs: List[np.ndarray] = []
    ys: List[str] = []
    in_data = False
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if not in_data:
                if s.lower() == "@data":
                    in_data = True
                continue
            # Univariate .ts format: v1,v2,...,vL:label
            idx = s.rfind(":")
            if idx < 0:
                continue
            vals_str = s[:idx].strip()
            lbl = s[idx + 1 :].strip()
            parts = vals_str.split(",")
            arr = np.empty(len(parts), dtype=np.float64)
            for k, p in enumerate(parts):
                ps = p.strip()
                if ps == "?" or ps == "" or ps.lower() == "nan":
                    arr[k] = np.nan
                else:
                    arr[k] = float(ps)
            xs.append(arr)
            ys.append(lbl)

    max_len = max(len(a) for a in xs)
    X = np.zeros((len(xs), max_len), dtype=np.float64)
    for i, a in enumerate(xs):
        L = len(a)
        if np.isnan(a).any():
            fin = np.where(np.isfinite(a))[0]
            if len(fin) == 0:
                a = np.zeros(L, dtype=np.float64)
            else:
                a[: fin[0]] = a[fin[0]]
                for k in range(fin[0] + 1, L):
                    if not np.isfinite(a[k]):
                        a[k] = a[k - 1]
        X[i, :L] = a
        if L < max_len:
            X[i, L:] = a[-1]
    return np.ascontiguousarray(X, dtype=np.float64), np.asarray(ys, dtype=object)


def _parse_txt_file(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Fallback parser for official UCR _TRAIN.txt/_TEST.txt (col 0 = label)."""
    rows = []
    ys = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            toks = s.replace(",", " ").split()
            ys.append(toks[0])
            arr = np.array([np.nan if t == "?" else float(t) for t in toks[1:]], dtype=np.float64)
            if np.isnan(arr).any():
                fin = np.where(np.isfinite(arr))[0]
                if len(fin) > 0:
                    arr[: fin[0]] = arr[fin[0]]
                    for k in range(fin[0] + 1, len(arr)):
                        if not np.isfinite(arr[k]):
                            arr[k] = arr[k - 1]
                else:
                    arr = np.zeros_like(arr)
            rows.append(arr)
    return np.ascontiguousarray(np.vstack(rows), dtype=np.float64), np.asarray(ys, dtype=object)


def _find_split_files(ds_dir: Path, name: str) -> Tuple[Path, Path, str]:
    """Locate official _TRAIN and _TEST files (.ts preferred, else .txt)."""
    for ext in [".ts", ".txt"]:
        tr_cands = list(ds_dir.rglob(f"{name}_TRAIN{ext}"))
        te_cands = list(ds_dir.rglob(f"{name}_TEST{ext}"))
        if tr_cands and te_cands:
            return tr_cands[0], te_cands[0], ext
    raise FileNotFoundError(f"Could not find official TRAIN/TEST files for {name} in {ds_dir}")


def download_and_pin_ucr30(force: bool = False) -> Dict:
    ZIPS_DIR.mkdir(parents=True, exist_ok=True)
    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)

    manifest: Dict = {
        "source": AEON_BASE_URL,
        "n_datasets": len(UCR_30_NAMES),
        "datasets": {},
    }

    tot_train = 0
    tot_test = 0
    for idx, name in enumerate(UCR_30_NAMES, start=1):
        zpath = ZIPS_DIR / f"{name}.zip"
        ds_dir = EXTRACTED_DIR / name
        url = f"{AEON_BASE_URL}/{name}.zip"
        if force or not zpath.exists() or zpath.stat().st_size == 0:
            _download_zip(name, zpath)
        if force or not ds_dir.exists() or not any(ds_dir.rglob(f"{name}_TRAIN.*")):
            ds_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(ds_dir)

        tr_p, te_p, ext = _find_split_files(ds_dir, name)
        parser = _parse_ts_file if ext == ".ts" else _parse_txt_file
        X_tr, y_tr_raw = parser(tr_p)
        X_te, y_te_raw = parser(te_p)
        assert X_tr.shape[1] == X_te.shape[1], f"Length mismatch on {name}: {X_tr.shape} vs {X_te.shape}"
        assert not np.isnan(X_tr).any() and not np.isnan(X_te).any()
        classes = sorted(set(y_tr_raw.tolist()))
        assert set(y_te_raw.tolist()).issubset(set(classes)), f"Unseen test class in {name}"

        tot_train += int(X_tr.shape[0])
        tot_test += int(X_te.shape[0])
        manifest["datasets"][name] = {
            "domain": UCR_30_DOMAINS[name],
            "url": url,
            "zip_bytes": zpath.stat().st_size,
            "zip_sha256": sha256_file(zpath),
            "train_file": str(tr_p.relative_to(DATA_DIR)).replace("\\", "/"),
            "train_sha256": sha256_file(tr_p),
            "test_file": str(te_p.relative_to(DATA_DIR)).replace("\\", "/"),
            "test_sha256": sha256_file(te_p),
            "n_train": int(X_tr.shape[0]),
            "n_test": int(X_te.shape[0]),
            "length": int(X_tr.shape[1]),
            "n_classes": int(len(classes)),
            "classes": classes,
        }
        print(
            f"[ucr_data] {idx:2d}/30 {name:28s} ({UCR_30_DOMAINS[name]:17s}) "
            f"tr={X_tr.shape[0]:4d} te={X_te.shape[0]:4d} L={X_tr.shape[1]:4d} C={len(classes):2d} "
            f"sha={manifest['datasets'][name]['zip_sha256'][:10]}...",
            flush=True,
        )

    manifest["total_train_series"] = tot_train
    manifest["total_test_series"] = tot_test
    manifest["total_series"] = tot_train + tot_test
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(
        f"[ucr_data] READY: 30/30 official UCR 2018 datasets pinned! "
        f"(train={tot_train:,}, test={tot_test:,}, total={tot_train+tot_test:,})",
        flush=True,
    )
    return manifest


def load_ucr_dataset_blind(name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Strictly test-label-blind loader returning (X_train, y_train_idx, X_test, classes).
    NEVER returns y_test!
    """
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        m = json.load(f)
    info = m["datasets"][name]
    tr_p = DATA_DIR / info["train_file"]
    te_p = DATA_DIR / info["test_file"]
    parser = _parse_ts_file if tr_p.suffix == ".ts" else _parse_txt_file
    X_tr, y_tr_raw = parser(tr_p)
    X_te, _ = parser(te_p)
    classes = list(info["classes"])
    c2i = {c: i for i, c in enumerate(classes)}
    y_tr = np.array([c2i[v] for v in y_tr_raw], dtype=np.int32)
    return X_tr, y_tr, X_te, classes


def load_ucr_test_labels(name: str) -> np.ndarray:
    """Evaluation-only loader returning locked official y_test integer class indices."""
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        m = json.load(f)
    info = m["datasets"][name]
    te_p = DATA_DIR / info["test_file"]
    parser = _parse_ts_file if te_p.suffix == ".ts" else _parse_txt_file
    _, y_te_raw = parser(te_p)
    c2i = {c: i for i, c in enumerate(info["classes"])}
    return np.array([c2i[v] for v in y_te_raw], dtype=np.int32)


if __name__ == "__main__":
    download_and_pin_ucr30(force=False)
