"""Lower the same held-out net injections to probe dependence on low voltages."""

import numpy as np
import pandas as pd
import torch

from boosting.backend import as_input, load_classifier
from boosting.features import features
from graph_model.network import GraphEstimator
from powerflow.simulate import solve
from settings import (
    BOOST_MODELS,
    METRICS,
    NEURAL_MODELS,
    SEEDS,
    load,
    torch_device,
)
from validation.audit import replay_neural


def main():
    torch.set_num_threads(3)
    device = torch_device()
    grid, states, manifest = load("catalog"), load("states"), load("manifest")
    rows = manifest["rows"]
    ids = np.flatnonzero((rows[:, 5] == 2) & (rows[:, 2] >= 7))
    sid, mid, n, pattern, _, _ = rows[ids].T
    unique, inverse = np.unique(sid, return_inverse=True)
    labels = states["metadata"][unique, 3]
    source = states["values"][unique]
    noise = load("noise")["error"][sid]
    model = GraphEstimator(grid)
    results = []
    for factor in [1.0, 0.7, 0.4]:
        # Apply the scale before solving. Slack injections and voltages must be
        # recomputed, not scaled. Keep the nominal estimator and meter noise.
        clean = np.empty_like(source)
        for k, y in enumerate(grid["ybus"]):
            use = labels == k
            v, s = solve(
                y,
                factor
                * (
                    source[use, :, 1].astype(float)
                    + 1j * source[use, :, 2].astype(float)
                ),
            )
            clean[use] = np.stack([abs(v), s.real, s.imag], axis=2)
        if factor == 1:
            np.testing.assert_allclose(clean, source, atol=1e-6)
            clean = source
        minima = clean[:, :, 0].min(1)
        x = clean[inverse] + noise
        x[manifest["masks"][mid]] = np.nan
        features_x = features(x, grid)
        predictions = [("Minimum voltage mismatch", 0, features_x[:, -12::2].argmin(1))]
        for seed in SEEDS:
            tree = load_classifier(BOOST_MODELS / f"xgboost-{seed}.ubj")
            weights = torch.load(
                NEURAL_MODELS / f"pi-gmae-{seed}.pt", map_location="cpu"
            )
            prob, *_ = replay_neural(model, weights, x, np.arange(len(x)), device)
            predictions += [
                ("PI-GMAE", seed, prob.argmax(1)),
                ("XGBoost", seed, tree.predict(as_input(features_x))),
            ]
        for name, seed, pred in predictions:
            for count in (7, 10, 16):
                for code in (1, 2):
                    take = (n == count) & (pattern == code)
                    assert take.sum() == len(unique)
                    results.append(
                        (
                            factor,
                            minima.min(),
                            (minima < 0.90).mean(),
                            name,
                            seed,
                            count,
                            code,
                            take.sum(),
                            (pred[take] == labels[inverse[take]]).mean(),
                        )
                    )
        print("Loading stress test", factor, flush=True)
    pd.DataFrame(
        results,
        columns=[
            "factor",
            "min_pu",
            "below_090_share",
            "model",
            "seed",
            "missing",
            "pattern",
            "count",
            "accuracy",
        ],
    ).to_csv(METRICS / "loading.csv", index=False)


if __name__ == "__main__":
    main()
