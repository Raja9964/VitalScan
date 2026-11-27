"""Download and clean the four public datasets. Run: python -m vitalscan.data"""
import hashlib
import io
import os
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, TABULAR
from .schema import TABULAR_SCHEMAS, feature_names

UCI = "https://archive.ics.uci.edu/static/public"
SOURCES = {
    "heart": (f"{UCI}/45/heart+disease.zip", "processed.cleveland.data"),
    "kidney": (f"{UCI}/336/chronic+kidney+disease.zip", "chronic_kidney_disease_full.arff"),
    "retinopathy": (f"{UCI}/329/diabetic+retinopathy+debrecen.zip", "messidor_features.arff"),
}
# same file the medmnist package fetches (MedMNIST v2, 28x28)
PNEUMONIA_URL = "https://zenodo.org/records/10519652/files/pneumoniamnist.npz?download=1"
PNEUMONIA_MD5 = "28209eda62fecd6e6a2d98b1501bb15f"
PNEUMONIA_FILE = "pneumoniamnist.npz"

KIDNEY_CODES = {"normal": 0, "abnormal": 1, "notpresent": 0, "present": 1, "no": 0, "yes": 1,
                "good": 0, "poor": 1, "notckd": 0, "ckd": 1}


def _arff_rows(text):
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip().lower() == "@data") + 1
    return [line for line in lines[start:] if line.strip() and not line.startswith("%")]


def parse_heart(text):
    cols = feature_names("heart") + ["target"]
    rows = [line.split(",") for line in text.splitlines() if line.strip()]
    df = pd.DataFrame(rows, columns=cols).replace("?", np.nan).apply(pd.to_numeric)
    df["target"] = (df["target"] > 0).astype(int)  # 1-4 are severity levels
    return df


def parse_kidney(text):
    cols = feature_names("kidney") + ["target"]
    nominal = [f["name"] for f in TABULAR_SCHEMAS["kidney"]["features"]
               if f["input"] == "select" and f["kind"] == "bin"] + ["target"]
    rows = []
    for line in _arff_rows(text):
        fields = [v.strip() for v in line.split(",")]  # strips the stray tabs
        if len(fields) > len(cols):
            fields = [v for v in fields if v]  # a few rows have a doubled comma
        if len(fields) != len(cols):
            raise ValueError(f"bad kidney row: {line!r}")
        rows.append(fields)

    df = pd.DataFrame(rows, columns=cols).replace(["?", ""], np.nan)
    for col in cols:
        if col in nominal:
            values = df[col].str.lower()
            unknown = set(values.dropna()) - set(KIDNEY_CODES)
            if unknown:
                raise ValueError(f"unexpected values in {col}: {unknown}")
            df[col] = values.map(KIDNEY_CODES)
        else:
            df[col] = pd.to_numeric(df[col])
    df["target"] = df["target"].astype(int)
    return df


def parse_retinopathy(text):
    cols = feature_names("retinopathy") + ["target"]
    rows = [line.split(",") for line in _arff_rows(text)]
    df = pd.DataFrame(rows, columns=cols).apply(pd.to_numeric)
    df["target"] = df["target"].astype(int)
    return df


PARSERS = {"heart": parse_heart, "kidney": parse_kidney, "retinopathy": parse_retinopathy}


def load_tabular(name, data_dir=DATA_DIR):
    text = (Path(data_dir) / SOURCES[name][1]).read_text(encoding="utf-8", errors="replace")
    df = PARSERS[name](text)
    return df[feature_names(name)], df["target"]


def load_pneumonia(data_dir=DATA_DIR):
    with np.load(Path(data_dir) / PNEUMONIA_FILE) as npz:
        return {k: npz[k] for k in npz.files}


def _fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "vitalscan-data"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def _unrar(blob, member, dest):
    # the kidney zip wraps a .rar; bsdtar (Windows tar.exe, macOS tar) can read it
    tools = [str(Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32" / "tar.exe"),
             "bsdtar", "tar"]
    with tempfile.TemporaryDirectory() as tmp:
        rar = Path(tmp) / "ckd.rar"
        rar.write_bytes(blob)
        for tool in tools:
            if not shutil.which(tool):
                continue
            subprocess.run([tool, "-xf", str(rar), "-C", tmp], capture_output=True)
            found = list(Path(tmp).rglob(member))
            if found:
                shutil.copy(found[0], dest)
                return
    raise RuntimeError("could not unpack the kidney .rar, install bsdtar (libarchive-tools)")


def download(data_dir=DATA_DIR):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    for name, (url, member) in SOURCES.items():
        dest = data_dir / member
        if dest.exists():
            continue
        print(f"downloading {name} ...")
        with zipfile.ZipFile(io.BytesIO(_fetch(url))) as zf:
            inner = zf.read(member if member in zf.namelist() else zf.namelist()[0])
        if name == "kidney":
            _unrar(inner, member, dest)
        else:
            dest.write_bytes(inner)

    dest = data_dir / PNEUMONIA_FILE
    if not dest.exists():
        print("downloading PneumoniaMNIST ...")
        blob = _fetch(PNEUMONIA_URL)
        if hashlib.md5(blob).hexdigest() != PNEUMONIA_MD5:
            raise RuntimeError("PneumoniaMNIST checksum mismatch, try again")
        dest.write_bytes(blob)

    for name in TABULAR:
        X, y = load_tabular(name, data_dir)
        print(f"{name:12s} rows={len(X):4d} features={X.shape[1]:2d} "
              f"positive={int(y.sum()):4d} missing cells={int(X.isna().sum().sum())}")
    pn = load_pneumonia(data_dir)
    for split in ("train", "val", "test"):
        labels = pn[f"{split}_labels"].ravel()
        print(f"pneumonia {split:5s} images={len(labels):4d} pneumonia={int(labels.sum())}")


if __name__ == "__main__":
    download()
