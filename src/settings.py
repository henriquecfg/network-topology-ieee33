"""Shared run paths and reproducibility settings."""

import os
from functools import cache
from pathlib import Path

import numpy as np

PROFILE = os.getenv("PROFILE", "study")
if PROFILE not in {"pilot", "study"}:
    raise ValueError("PROFILE must be pilot or study")
PILOT = PROFILE == "pilot"
SCALE = float(os.getenv("TIE_SCALE", "1"))
FOLD = int(os.getenv("FOLD", "0"))
if FOLD not in (0, 1, 2):
    raise ValueError("FOLD must be 0, 1 or 2")
DEVICE = os.getenv("DEVICE", "auto").lower()
if DEVICE not in {"auto", "cpu", "gpu", "cuda"}:
    raise ValueError("DEVICE must be auto, cpu, gpu or cuda")
RUN_DIR = Path("runs") / PROFILE
if FOLD:
    RUN_DIR /= f"fold-{FOLD}"
ROOT = RUN_DIR / f"ties-{SCALE:g}"
DATA = ROOT / "data"
PREDICTIONS = ROOT / "predictions"
METRICS = ROOT / "metrics"
FIGURES = ROOT / "figures"
BOOST_MODELS = ROOT / "models" / "xgboost"
NEURAL_MODELS = ROOT / "models" / "pi-gmae"
AUDIT = ROOT / "audit"
SEEDS = [11] if PILOT or FOLD else [11, 23, 37, 53, 71]


@cache
def torch_device():
    import torch

    if DEVICE == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if DEVICE in {"gpu", "cuda"}:
        raise RuntimeError(
            "DEVICE=gpu requested, but PyTorch cannot access CUDA. "
            "Run 'make setup DEVICE=gpu' to install CUDA wheels."
        )
    return "cpu"


@cache
def xgb_device():
    if torch_device() == "cpu":
        return "cpu"
    import xgboost

    if xgboost.build_info().get("USE_CUDA"):
        return "cuda"
    if DEVICE in {"gpu", "cuda"}:
        raise RuntimeError(
            "DEVICE=gpu requested, but XGBoost CUDA support is unavailable. "
            "Run 'make setup DEVICE=gpu' to install CUDA wheels."
        )
    return "cpu"


def xgb_workers():
    default = "1" if xgb_device() == "cuda" else "2"
    return int(os.getenv("XGB_CONTROL_WORKERS", default))


def archive_path(name):
    folder = PREDICTIONS if name in {"neural", "boosting"} else DATA
    return folder / f"{name}.npz"


def save(name, **arrays):
    path = archive_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as output:
        np.savez(output, **arrays)
    tmp.replace(path)


def load(name):
    with np.load(archive_path(name)) as archive:
        return dict(archive)
