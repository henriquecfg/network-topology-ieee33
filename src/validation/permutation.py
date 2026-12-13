"""Negative control with independent permutations for fitting and early stopping."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from boosting.backend import as_input, checked_device
from boosting.train import classifier
from settings import AUDIT, PILOT, SEEDS, load, xgb_workers


def main():
    sid, _, n, pattern, _, split = load("manifest")["rows"].T
    labels = load("states")["metadata"][sid, 3]
    features = load("features")["x"]
    train, valid, test = (split == k for k in range(3))
    x, val, held = (as_input(features[idx]) for idx in (train, valid, test))
    truth = labels[test]
    groups = [(-1, -1, np.ones(len(truth), dtype=bool))]
    for code in (1, 2):
        for count in (7, 10, 16):
            selected = (pattern[test] == code) & (n[test] == count)
            groups.append((code, count, selected))
    for _, _, selected in groups:
        assert len(set(np.bincount(truth[selected], minlength=6))) == 1

    def run(draw):
        seed = SEEDS[draw % len(SEEDS)]
        # Fixed settings and permuted validation prevent real validation labels
        # from influencing the stopping round in this supplementary check.
        model = classifier(seed, depth=5, rate=0.08, child=1)
        y, v = (
            np.random.default_rng([833, draw, i]).permutation(labels[idx])
            for i, idx in enumerate((train, valid))
        )
        model.fit(x, as_input(y), eval_set=[(val, as_input(v))], verbose=False)
        checked_device(model)
        correct = model.predict(held) == truth
        print("Label permutation", draw, seed, float(correct.mean()), flush=True)
        return [
            (
                draw,
                seed,
                model.best_iteration + 1,
                code,
                count,
                selected.sum(),
                correct[selected].mean(),
            )
            for code, count, selected in groups
        ]

    with ThreadPoolExecutor(max_workers=xgb_workers()) as pool:
        results = [
            row for rows in pool.map(run, range(2 if PILOT else 10)) for row in rows
        ]
    AUDIT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        results,
        columns=["draw", "seed", "rounds", "pattern", "missing", "count", "accuracy"],
    ).to_csv(AUDIT / "permutation.csv", index=False)


if __name__ == "__main__":
    main()
