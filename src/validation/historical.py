"""Reproduce the reviewers' retrospective diagnostics without changing legacy files."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from boosting.backend import as_input, load_classifier
from boosting.features import features
from settings import SEEDS

BASE = Path(os.getenv("HISTORY_ROOT", "runs/pre-review/study"))
DEST = Path("results/history")


def main():
    root = BASE / "ties-1"
    DEST.mkdir(parents=True, exist_ok=True)
    catalog = dict(np.load(root / "data/catalog.npz"))
    pi = np.load(root / "predictions/neural.npz")
    ids = pi["indices"]
    rows = np.load(root / "data/manifest.npz")
    state, mid, n, pattern, noise, split = rows["rows"][ids].T
    assert (split == 2).all()
    centers = rows["centers"][mid] + 1
    results = []
    for scale in ["1", "0.5", "1.5"]:
        data = BASE / f"ties-{scale}" / "data"
        for k in ("rows", "masks"):
            np.testing.assert_array_equal(np.load(data / "manifest.npz")[k], rows[k])
        states = np.load(data / "states.npz")
        truth = states["metadata"][state, 3]
        x = (
            states["values"][state]
            + noise[:, None, None].astype("f4")
            * np.load(data / "noise.npz")["error"][state]
        )
        x[rows["masks"][mid] & (mid >= 0)[:, None]] = np.nan
        frozen = features(x, catalog)
        updated = np.load(data / "features.npz")["x"][ids]
        if scale == "1":
            np.testing.assert_allclose(frozen, updated, atol=1e-6)
            endpoints = []
            for first, bus in [(14, 18), (30, 33)]:
                sel = (
                    (pattern == 2)
                    & (n == 7)
                    & np.isnan(x[:, first - 1 : bus, 0]).all(axis=1)
                )
                vm = pi["voltage"][0, sel, bus - 1]
                voltage = states["values"][state[sel], bus - 1, 0].astype(float)
                endpoints.append(
                    [
                        11,
                        7,
                        first,
                        bus,
                        len(vm),
                        voltage.std(),
                        vm.astype(float).std(),
                        np.sqrt(np.mean((voltage - vm) ** 2)),
                    ]
                )
                print(
                    "Legacy bus",
                    bus,
                    len(vm),
                    "unique outputs",
                    np.unique(vm),
                    flush=True,
                )
            pd.DataFrame(
                endpoints,
                columns=[
                    "seed",
                    "missing",
                    "first_bus",
                    "end_bus",
                    "cases",
                    "true_sd_pu",
                    "estimated_sd_pu",
                    "rmse_pu",
                ],
            ).to_csv(DEST / "endpoints.csv", index=False)
        for i, seed in enumerate(SEEDS):
            model = load_classifier(root / f"models/xgboost/xgboost-{seed}.ubj")
            pred = model.predict(as_input(frozen))
            if scale == "1":
                np.testing.assert_array_equal(
                    pred,
                    np.load(root / "predictions/boosting.npz")["probabilities"][
                        i
                    ].argmax(1),
                )
            for code in (1, 2):
                sel = (n == 7) & (pattern == code)
                results.append(
                    [
                        scale,
                        seed,
                        code,
                        (pred[sel] == truth[sel]).mean(),
                        (model.predict(as_input(updated[sel])) == truth[sel]).mean(),
                    ]
                )
        if scale == "1":
            baseline = frozen[:, -12::2].argmin(1)
            diagnostic = []
            for size in (7, 10, 16):
                sel = (pattern == 2) & (n == size) & (centers <= 18)
                diagnostic.append(
                    [size, sel.sum(), (baseline[sel] == truth[sel]).mean()]
                )
            print(diagnostic, flush=True)
            pd.DataFrame(
                diagnostic, columns=["missing", "main_cases", "min_mismatch_accuracy"]
            ).to_csv(DEST / "physical.csv", index=False)
    df = pd.DataFrame(
        results,
        columns=["scale", "seed", "pattern", "nominal_catalog", "updated_catalog"],
    )
    original = pd.read_csv(root / "metrics/sensitivity.csv")
    original["scale"] = original.tie_scale.map(lambda s: f"{s:g}")
    merged = df.merge(
        original.pivot(
            index=["scale", "seed", "pattern"], columns="model", values="accuracy"
        ).reset_index(),
        validate="1:1",
    )
    assert len(merged) == len(df)
    np.testing.assert_allclose(merged["updated_catalog"], merged["XGBoost"])
    merged.drop(columns="XGBoost").to_csv(DEST / "impedance.csv", index=False)
    print(merged.groupby(["scale", "pattern"]).mean())


if __name__ == "__main__":
    main()
