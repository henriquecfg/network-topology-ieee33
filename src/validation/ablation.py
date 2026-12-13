"""Remove feature groups holding the selected full-model settings fixed."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from boosting.backend import as_input, checked_device
from boosting.train import classifier
from missing_data.generate import SIZES, ZONES
from settings import AUDIT, BOOST_MODELS, SEEDS, load, xgb_workers


def main():
    rows = load("manifest")
    sid, mid, missing, pattern, _, split = rows["rows"].T
    labels = load("states")["metadata"][sid, 3]
    tr, va, te = (split == i for i in range(3))
    x = load("features")["x"]
    raw_size = 3 * len(load("catalog")["nominal"])
    fit_start = raw_size + len(load("catalog")["edges"])
    assert x.shape[1] == fit_start + 12
    trials = json.loads((BOOST_MODELS / "boosting-search.json").read_text())
    results = []
    original = load("boosting")
    np.testing.assert_array_equal(original["indices"], np.flatnonzero(te))
    center = rows["centers"][mid[te]] + 1

    def record(method, pred, seed, rounds=0):
        for code in [1, 2]:
            areas = {"all": np.ones(len(pred), bool)}
            if code == 2:
                areas.update(
                    {
                        k: np.isin(center, v)
                        for k, v in ZONES.items()
                        if k != "validation"
                    }
                )
            for size in SIZES:
                for area, region in areas.items():
                    chosen = (pattern[te] == code) & (missing[te] == size) & region
                    if chosen.any():
                        wrong = pred[chosen] != labels[te][chosen]
                        results.append(
                            [
                                method,
                                code,
                                size,
                                area,
                                seed,
                                rounds,
                                len(wrong),
                                wrong.sum(),
                                1 - wrong.mean(),
                            ]
                        )

    def fit_variant(task):
        method, width, shuffle, seed, params = task
        model = classifier(seed, params["depth"], params["rate"], params["child"])
        target = labels[tr]
        if shuffle:
            target = np.random.default_rng(832).permutation(target)
        model.fit(
            as_input(x[tr, :width]),
            as_input(target),
            eval_set=[(as_input(x[va, :width]), as_input(labels[va]))],
            verbose=False,
        )
        checked_device(model)
        print(method, seed, model.best_iteration + 1, flush=True)
        return (
            method,
            model.predict(as_input(x[te, :width])),
            seed,
            model.best_iteration + 1,
        )

    tasks = []
    # This deterministic rule has no training seed.
    record("Minimum voltage mismatch", x[te, fit_start::2].argmin(1), 0)
    for i, seed in enumerate(SEEDS):
        params = max(
            (t for t in trials if t["seed"] == seed),
            key=lambda t: (-t["loss"], t["accuracy"]),
        )
        record(
            "Full XGBoost",
            original["probabilities"][i].argmax(1),
            seed,
            params["rounds"],
        )
        for method, width, shuffle in [
            ("Meters only", raw_size, False),
            ("Meters and voltage differences", fit_start, False),
            ("Shuffled training labels", x.shape[1], True),
        ]:
            if shuffle and i:
                continue
            tasks.append((method, width, shuffle, seed, params))

    # Each booster has four CPU threads. Inputs are read-only. Commit results
    # in task order so the CSV is reproducible regardless of completion order.
    workers = xgb_workers()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(fit_variant, tasks):
            record(*row)
    AUDIT.mkdir(exist_ok=True)
    pd.DataFrame(
        results,
        columns=[
            "method",
            "pattern",
            "missing",
            "region",
            "seed",
            "rounds",
            "count",
            "errors",
            "accuracy",
        ],
    ).to_csv(AUDIT / "ablation.csv", index=False)


if __name__ == "__main__":
    main()
