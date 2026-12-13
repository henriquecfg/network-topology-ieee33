"""Use clean telemetry as a control and five independent paired outage/noise draws."""

import networkx as nx
import numpy as np
import pandas as pd
import torch

from boosting.backend import as_input, load_classifier
from boosting.features import features
from graph_model.network import GraphEstimator
from missing_data.generate import TEST, mask_pair
from settings import (
    AUDIT,
    BOOST_MODELS,
    NEURAL_MODELS,
    SEEDS,
    load,
    torch_device,
)
from validation.audit import replay_neural


def main():
    grid, states, manifest = load("catalog"), load("states"), load("manifest")
    rows = manifest["rows"]
    test = np.unique(rows[rows[:, 5] == 2, 0])
    meta = states["metadata"][test]
    times, group = np.unique(meta[:, :2], axis=0, return_inverse=True)
    graph = nx.from_edgelist(grid["edges"][grid["states"][0]])
    graph.remove_node(0)
    sigma = load("noise")["sigma"]
    truth = meta[:, 3]
    device = torch_device()
    model = GraphEstimator(grid)
    torch.set_num_threads(3)
    results = []
    models = {}
    for seed in SEEDS:
        tree = load_classifier(BOOST_MODELS / f"xgboost-{seed}.ubj")
        weights = torch.load(NEURAL_MODELS / f"pi-gmae-{seed}.pt", map_location="cpu")
        models[seed] = (tree, weights)
    for draw in range(6):
        rng = np.random.default_rng([936, draw])
        measured = states["values"][test]
        if draw:
            measured = measured + (rng.normal(size=measured.shape) * sigma).astype("f4")
        for n in [7, 10, 16]:
            if draw:
                pairs = [
                    mask_pair(graph, n, rng, int(rng.choice(sorted(TEST))))
                    for _ in times
                ]
            for code in (1, 2):
                x = measured.copy()
                if draw:
                    absent = np.array([pair[code - 1] for pair in pairs])[group]
                    x[np.arange(len(x))[:, None], absent] = np.nan
                else:
                    take = rows[
                        (rows[:, 5] == 2) & (rows[:, 2] == n) & (rows[:, 3] == code)
                    ]
                    np.testing.assert_array_equal(take[:, 0], test)
                    x[manifest["masks"][take[:, 1]]] = np.nan
                inputs = features(x)

                def record(name, seed, pred, truth=truth, draw=draw, n=n, code=code):
                    miss = pred != truth
                    results.append(
                        [
                            draw,
                            "fresh" if draw else "clean",
                            seed,
                            code,
                            n,
                            name,
                            len(miss),
                            miss.sum(),
                            1 - miss.mean(),
                        ]
                    )

                record("Minimum voltage mismatch", 0, inputs[:, -12::2].argmin(1))
                for seed, (tree, weights) in models.items():
                    prob, *_ = replay_neural(
                        model, weights, x, np.arange(len(x)), device
                    )
                    record("XGBoost", seed, tree.predict(as_input(inputs)))
                    record("PI-GMAE", seed, prob.argmax(1))
        print("Verified draw", draw, flush=True)
    AUDIT.mkdir(exist_ok=True)
    pd.DataFrame(
        results,
        columns=[
            "draw",
            "control",
            "seed",
            "pattern",
            "missing",
            "model",
            "count",
            "errors",
            "accuracy",
        ],
    ).to_csv(AUDIT / "fresh-masks.csv", index=False)


if __name__ == "__main__":
    main()
