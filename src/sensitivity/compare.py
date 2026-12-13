"""Change the simulated feeder independently of the estimator's assumed parameters."""

import numpy as np
import pandas as pd
import torch

from boosting.backend import as_input, load_classifier
from boosting.features import features
from graph_model.network import GraphEstimator
from settings import (
    BOOST_MODELS,
    METRICS,
    NEURAL_MODELS,
    RUN_DIR,
    SCALE,
    SEEDS,
    load,
    torch_device,
)
from validation.audit import replay_neural

SCALES = (0.5, 0.75, 1, 1.25, 1.5)


def evaluate(scale, nominal, manifest, device):
    data = RUN_DIR / f"ties-{scale:g}" / "data"
    actual = dict(np.load(data / "catalog.npz"))
    states = dict(np.load(data / "states.npz"))
    for key, array in manifest.items():
        np.testing.assert_array_equal(np.load(data / "manifest.npz")[key], array)
    for key, array in load("profiles").items():
        np.testing.assert_array_equal(np.load(data / "profiles.npz")[key], array)
    noise = np.load(data / "noise.npz")["error"]
    np.testing.assert_array_equal(noise, load("noise")["error"])
    np.testing.assert_array_equal(states["metadata"], load("states")["metadata"])
    for key in ["states", "edges", "nominal", "base"]:
        np.testing.assert_array_equal(actual[key], nominal[key])

    rows = manifest["rows"]
    ids = np.flatnonzero((rows[:, 5] == 2) & (rows[:, 2] >= 7))
    sid, mid, n, pattern, _, _ = rows[ids].T
    truth = states["metadata"][sid, 3]
    x = states["values"][sid] + noise[sid]
    x[manifest["masks"][mid]] = np.nan
    assumed = features(x, nominal)
    updated = features(x, actual) if scale != 1 else assumed
    np.testing.assert_allclose(assumed[:, :-12], updated[:, :-12], equal_nan=True)
    results = []

    def score(model, seed, regime, pred):
        for size in (7, 10, 16):
            for code in (1, 2):
                sel = (pattern == code) & (n == size)
                errors = (pred[sel] != truth[sel]).sum()
                results.append(
                    [
                        scale,
                        1 if regime == "unknown" else scale,
                        regime,
                        seed,
                        model,
                        code,
                        size,
                        sel.sum(),
                        errors,
                        1 - errors / sel.sum(),
                    ]
                )

    model = GraphEstimator(nominal)
    for regime, inputs in [("unknown", assumed), ("known", updated)]:
        score("Minimum voltage mismatch", 0, regime, inputs[:, -12::2].argmin(1))
    for i, seed in enumerate(SEEDS):
        tree = load_classifier(BOOST_MODELS / f"xgboost-{seed}.ubj")
        weights = torch.load(NEURAL_MODELS / f"pi-gmae-{seed}.pt", map_location="cpu")
        # The topology head only consumes normalized observations and fixed edges.
        # Updating the radial state solver changes V, not the predicted tree.
        prob, *_ = replay_neural(model, weights, x, np.arange(len(x)), device)
        prediction = prob.argmax(1)
        for regime, inputs in [("unknown", assumed), ("known", updated)]:
            boosted = tree.predict(as_input(inputs))
            score("XGBoost", seed, regime, boosted)
            score("PI-GMAE", seed, regime, prediction)
            if scale == 1:
                for archive, pred in [("boosting", boosted), ("neural", prediction)]:
                    saved = load(archive)
                    offsets = np.searchsorted(saved["indices"], ids)
                    np.testing.assert_array_equal(saved["indices"][offsets], ids)
                    np.testing.assert_array_equal(
                        saved["probabilities"][i, offsets].argmax(1), pred
                    )
    return results


def main():
    if SCALE != 1:
        raise ValueError("Use nominal checkpoints for sensitivity")
    torch.set_num_threads(3)
    device = torch_device()
    nominal, manifest = load("catalog"), load("manifest")
    records = []
    for scale in SCALES:
        records.extend(evaluate(scale, nominal, manifest, device))
        print("Matched frozen sensitivity", scale, flush=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        records,
        columns=[
            "tie_scale",
            "assumed_scale",
            "regime",
            "seed",
            "model",
            "pattern",
            "missing",
            "observations",
            "errors",
            "accuracy",
        ],
    ).to_csv(METRICS / "sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
