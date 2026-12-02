"""Shared feature engineering + dataset builders for the HMPI ML module."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from hpi import STANDARDS, calculate  # noqa: E402  (project's own HPI formula)

METALS = list(STANDARDS)                      # as cd cr cu fe pb mn ni zn hg
CLASSES = ["Excellent", "Good", "Moderate", "Poor", "Very Poor / Critical"]


# ───────────────────────── Task A: heavy-metal HPI ─────────────────────────
def metal_features(df):
    """Concentration (mg/L) -> log10(C / standard). NaN (metal not measured) stays NaN."""
    out = pd.DataFrame(index=df.index)
    for m in METALS:
        c = pd.to_numeric(df.get(m), errors="coerce") if m in df else np.nan
        out[m] = np.log10(c / STANDARDS[m][0] + 1e-4)
    return out[METALS]


def build_metal_dataset(n=4000, seed=42):
    """Real hmpix samples + synthetic samples labelled with the project's own HPI formula.
    Each metal is missing with p=0.2 (like real lab data); label uses the metals that were measured."""
    rng = np.random.default_rng(seed)
    rows = []
    real = pd.read_csv(ROOT / "data" / "sample_water_samples.csv")
    for _, r in real.iterrows():
        rows.append({**{m: r[m] for m in METALS}, "source": "real"})
    for _ in range(n):
        level = 10 ** rng.uniform(-2.0, 0.55)             # 0.01x .. 3.5x of the standard
        rec = {}
        for m in METALS:
            s, ideal = STANDARDS[m]
            c = max(0.0, s * level * np.exp(rng.normal(0, 0.7)))
            rec[m] = round(max(c, ideal * 0.5), 6)
        keep = rng.random(len(METALS)) > 0.2
        if keep.sum() < 3:
            keep[rng.choice(len(METALS), 3, replace=False)] = True
        for m, k in zip(METALS, keep):
            if not k:
                rec[m] = np.nan
        rec["source"] = "synthetic"
        rows.append(rec)
    df = pd.DataFrame(rows)
    res = [calculate({m: v for m, v in r.items() if m in METALS and pd.notna(v)}) for r in df.to_dict("records")]
    df["hpi"] = [x["hpi"] for x in res]
    df["hpi_class"] = [x["hpi_class"] for x in res]
    return df


# ─────────────────── Task B: real Telangana groundwater data ───────────────────
TG_STD = {"tds": 500, "cl": 250, "f": 1.0, "no3": 45, "so4": 200, "th": 300}  # WHO / BIS limits (mg/L)
TG_FEATURES = ["ph", "ec", "co3", "hco3", "na", "k", "ca", "mg", "gwl", "lat", "lon"]
TG_CLASSES = ["Low", "Moderate", "High"]


def load_telangana():
    """Combine 2018-2020 post-monsoon files, fix the inconsistent headers, handle missing values."""
    frames = []
    for y in (2018, 2019, 2020):
        d = pd.read_csv(ROOT / "data" / "telangana" / f"ground_water_quality_{y}_post.csv")
        d.columns = [str(c).strip().lower() for c in d.columns]
        ren = {}
        for c in d.columns:
            k = c.replace(" ", "")
            if k in ("e.c", "ec"): ren[c] = "ec"
            elif k.startswith("co"): ren[c] = "co3"
            elif k.startswith("hco"): ren[c] = "hco3"
            elif k.startswith("cl"): ren[c] = "cl"
            elif k.startswith("f"): ren[c] = "f"
            elif k.startswith("no3"): ren[c] = "no3"
            elif k.startswith("so4"): ren[c] = "so4"
            elif k.startswith("na"): ren[c] = "na"
            elif k.startswith("k") : ren[c] = "k"
            elif k.startswith("ca"): ren[c] = "ca"
            elif k.startswith("mg"): ren[c] = "mg"
            elif k == "t.h": ren[c] = "th"
            elif k == "lat_gis": ren[c] = "lat"
            elif k == "long_gis": ren[c] = "lon"
        d = d.rename(columns=ren)
        d = d.loc[:, ~d.columns.duplicated()]
        d["year"] = y
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    cols = ["ph", "ec", "tds", "co3", "hco3", "cl", "f", "no3", "so4", "na", "k", "ca", "mg", "th", "gwl", "lat", "lon"]
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["lat", "lon", "tds", "cl", "f", "no3", "so4", "th"]).reset_index(drop=True)
    df["co3"] = df["co3"].fillna(0)                    # blank carbonate = none detected
    # Groundwater Pollution Index: mean of 100*C/limit over the six measured contaminants
    df["gpi"] = np.mean([100 * df[k] / v for k, v in TG_STD.items()], axis=0)
    df["gpi_class"] = pd.cut(df["gpi"], [-np.inf, 100, 150, np.inf], labels=TG_CLASSES).astype(str)
    return df[["district", "mandal", "village", "year"] + cols + ["gpi", "gpi_class"]]


def safe_expm1(x):
    """Inverse of log1p with clipping, so one wild ANN output cannot explode into e^x."""
    return np.expm1(np.clip(x, -5, 8))


def tg_features(df):
    """Telangana features: log1p on skewed ion/level columns so extreme samples do not dominate."""
    X = df[TG_FEATURES].copy()
    for c in ("ec", "co3", "hco3", "na", "k", "ca", "mg", "gwl"):
        X[c] = np.log1p(X[c].clip(lower=0))
    return X
