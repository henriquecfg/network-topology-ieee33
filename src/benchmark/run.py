"""Measure warm, synchronous topology requests against saved test predictions."""

import os
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch

from benchmark.inference import GraphClassifier, TreeClassifier, TreeInputs
from boosting.features import features
from observations.dataset import dataset
from settings import DEVICE, ROOT, SEEDS, load, torch_device, xgb_device

DRAW = 2026
WARMUP = 50
SCOPES = ("end_to_end", "model_only")


def test_sample(limit):
    rows = load("manifest")["rows"]
    test = np.flatnonzero(rows[:, -1] == 2)
    states = np.unique(rows[test, 0])
    rng = np.random.default_rng(DRAW)
    selected = rng.choice(states, min(limit, len(states)), replace=False)
    # Keep all nine views of each state paired across devices, seeds and methods.
    offsets = rng.permutation(np.flatnonzero(np.isin(rows[test, 0], selected)))
    ids = test[offsets]
    if len(ids) != 9 * len(selected):
        raise ValueError("Expected nine test views per state")
    reference = {}
    for key, name in [("neural", "PI-GMAE"), ("boosting", "XGBoost")]:
        archive = load(key)
        np.testing.assert_array_equal(archive["indices"], test)
        reference[name] = archive["probabilities"][:, offsets]
    return ids, rows[ids], dataset()[0][ids], reference


def measure(models, observations, device, seed, reference):
    cuda = device == "cuda"
    results = []
    # Swap the first model and scope to distribute order and cache effects.
    orders = (models, models[::-1])
    for index in range(-WARMUP, len(observations)):
        obs = observations[index % len(observations)]
        for scope in SCOPES if index % 2 else SCOPES[::-1]:
            for position, model in enumerate(orders[(index // 2) % 2]):
                if scope == "model_only":
                    ready = model.prepare(obs)
                if cuda:
                    torch.cuda.synchronize()
                start = perf_counter_ns()
                if scope == "end_to_end":
                    ready = model.prepare(obs)
                p = model.predict(ready)
                label = int(p.argmax())
                if cuda:
                    torch.cuda.synchronize()
                elapsed = perf_counter_ns() - start
                if index >= 0:
                    target = reference[model.name][index]
                    if label != target.argmax() or not np.allclose(
                        p, target, atol=2e-5
                    ):
                        raise ValueError(
                            f"Prediction mismatch for {model.name}, {device}, seed {seed}, sample {index}"
                        )
                    results.append(
                        (device, scope, model.name, seed, index, position, elapsed)
                    )
    return results


@torch.inference_mode()
def main():
    from benchmark.report import write_report

    limit = int(os.getenv("BENCH_STATES", "200"))
    if limit < 1:
        raise ValueError("BENCH_STATES must be positive")
    if not all(
        (ROOT / "predictions" / f"{m}.npz").is_file() for m in ("neural", "boosting")
    ):
        raise SystemExit(
            f"No saved predictions in {ROOT}. Train with 'make xgboost neural' first."
        )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    devices = ["cpu"] if DEVICE in {"auto", "cpu"} else []
    if torch_device() == xgb_device() == "cuda":
        devices.append("cuda")
    grid = load("catalog")
    ids, rows, observations, reference = test_sample(limit)
    inputs = TreeInputs(grid)
    # Validate the optimized single-observation transform outside the timer.
    np.testing.assert_allclose(
        np.concatenate([inputs(obs) for obs in observations]),
        features(observations, grid),
        atol=1e-6,
        equal_nan=True,
    )
    records = []
    for device in devices:
        for i, seed in enumerate(SEEDS):
            models = [
                TreeClassifier(inputs, seed, device),
                GraphClassifier(grid, seed, device),
            ]
            expected = {key: p[i] for key, p in reference.items()}
            records.extend(measure(models, observations, device, seed, expected))
            print(
                f"{device} seed {seed}: {len(ids)} paired requests per method and scope verified",
                flush=True,
            )
    df = pd.DataFrame(
        records,
        columns=["device", "scope", "model", "seed", "sample", "order", "latency_ns"],
    )
    df["row"] = ids[df["sample"]]
    df[["state", "missing", "pattern"]] = rows[df["sample"]][:, [0, 2, 3]]
    write_report(df, ROOT / "benchmark", DRAW, WARMUP)


if __name__ == "__main__":
    main()
