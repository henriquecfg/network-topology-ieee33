"""Check executable backends and invalidate cached fits on a device change."""

import argparse
from pathlib import Path

from settings import torch_device, xgb_device


def check():
    import numpy as np
    import pandapower  # noqa: F401
    import reportlab  # noqa: F401
    import torch
    from xgboost import XGBClassifier

    from boosting.backend import as_input, checked_device

    # Exercise both libraries. A driver listing or CUDA build flag alone is insufficient.
    device = torch_device()
    sample = torch.ones((2, 2), device=device)
    if (sample @ sample).sum().item() != 8:
        raise RuntimeError("PyTorch device check failed")
    values = as_input(np.arange(12, dtype="f4").reshape(6, 2))
    labels = as_input(np.arange(6) % 3)
    tree = XGBClassifier(
        n_estimators=1, tree_method="hist", device=xgb_device(), n_jobs=1
    )
    tree.fit(values, labels)
    actual = checked_device(tree)
    if not np.isfinite(tree.predict_proba(values)).all():
        raise RuntimeError("XGBoost device check failed")
    gpu = f" ({torch.cuda.get_device_name()})" if device == "cuda" else ""
    print(f"PyTorch device: {sample.device}{gpu} | XGBoost device: {actual}")


def update_stamp(path):
    # Preserve the timestamp when auto and an explicit option select the same hardware.
    selected = f"PI-GMAE={torch_device()} XGBoost={xgb_device()}\n"
    if path.exists() and path.read_text() == selected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(selected)
    print(f"Training devices for {path.parent.parent}: {selected.strip()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stamp", type=Path)
    args = parser.parse_args()
    if args.stamp:
        update_stamp(args.stamp)
    else:
        check()
