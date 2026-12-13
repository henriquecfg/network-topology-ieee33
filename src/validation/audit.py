"""Reconstruct the inputs, check leakage and replay both sets of saved checkpoints."""

import json
from itertools import combinations

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss

from boosting.backend import as_input, load_classifier
from boosting.features import features
from graph_model.network import GraphEstimator
from missing_data.generate import SIZES
from observations.dataset import dataset
from settings import (
    AUDIT,
    BOOST_MODELS,
    DEVICE,
    NEURAL_MODELS,
    PILOT,
    SEEDS,
    load,
    torch_device,
)


def check_physics(grid, states):
    """Check generation on the solved injections, not just the nameplate capacity."""
    profiles = load("profiles")
    day, hour, regime, topology = states["metadata"].T
    slots = np.searchsorted(profiles["hours"], hour)
    np.testing.assert_array_equal(profiles["hours"][slots], hour)
    solar = profiles["solar"][day, slots] * (regime & 1)[:, None]
    cuts = np.where((regime & 2)[:, None], profiles["cuts"][day, slots], 1)
    demand = profiles["demand"][day, slots] * cuts[:, :, None]
    observed = states["values"][:, :, 1:] * grid["base"]
    np.testing.assert_allclose(
        observed[:, 1:, 0] + demand[:, 1:, 0], solar[:, 1:], atol=1e-6
    )
    np.testing.assert_allclose(observed[:, 1:, 1], -demand[:, 1:, 1], atol=1e-6)
    np.testing.assert_array_equal(np.flatnonzero(solar.max(0) > 1e-9), [5, 20, 30])
    if not PILOT:
        assert np.all((profiles["cuts"] < 1).sum(axis=(1, 2)) == 12)
    voltage = states["values"][:, :, 0]
    phasor = voltage.astype(float) * np.exp(1j * states["angles"].astype(float))
    ranges = []
    for k, ybus in enumerate(grid["ybus"]):
        chosen = topology == k
        v = phasor[chosen]
        injection = v * (v @ ybus.T).conj()
        recorded = observed[chosen] / grid["base"]
        residual = np.abs(
            injection - (recorded[:, :, 0] + 1j * recorded[:, :, 1])
        ).max()
        # The state archive stores float32 values, including phase angles.
        assert residual < 1e-4, residual
        minimum = voltage[chosen].min(1)
        ranges.append(
            (
                chr(65 + k),
                len(v),
                minimum.min(),
                minimum.max(),
                (minimum < 0.9).sum(),
                residual,
            )
        )
    pd.DataFrame(
        ranges,
        columns=[
            "tree",
            "states",
            "lowest_pu",
            "highest_minimum_pu",
            "below_0.90",
            "max_balance_error_pu",
        ],
    ).to_csv(AUDIT / "physics.csv", index=False)
    generated = solar.sum(1) > 1e-6  # MW, excluding floating-point roundoff at sunset.
    active_cuts = (cuts < 1).any(1)
    return generated, active_cuts, solar


def check_partitions(rows, x, meta, generated, active_cuts, solar):
    state, mid, n, pattern, noise, split = rows.T
    day = meta[:, 0]
    expected = np.searchsorted([3, 4] if PILOT else [60, 80], day, side="right")
    np.testing.assert_array_equal(split, expected)
    assert np.isfinite(x[:, 0]).all()
    np.testing.assert_array_equal(np.isnan(x).all(2).sum(1), n)
    np.testing.assert_array_equal(np.isnan(x).any(2), np.isnan(x).all(2))
    # Equality on the actual meter vectors, with all missing readings canonicalized.
    fingerprints = pd.util.hash_pandas_object(
        pd.DataFrame(x.reshape(len(x), -1)), index=False
    ).to_numpy()
    partitions = []
    hashes = []
    for i, name in enumerate(("train", "validation", "test")):
        sel = split == i
        states = np.unique(state[sel])
        days = np.unique(day[sel])
        counts = np.bincount(meta[sel, 3], minlength=6)
        assert counts.min() == counts.max()
        hashes.append(set(fingerprints[sel]))
        assert generated[states].any()
        assert len(hashes[-1]) == sel.sum(), "Repeated noisy observations"
        partitions.append(
            (
                name,
                days.min(),
                days.max(),
                len(days),
                len(states),
                sel.sum(),
                len(hashes[-1]),
                counts[0],
                generated[states].sum(),
                active_cuts[states].sum(),
                solar[states].sum(1).max() * 1000,
            )
        )
    for a, b in combinations(hashes, 2):
        assert a.isdisjoint(b), "Duplicate measurement vector across data partitions"
    coverage = []
    for size in SIZES:
        for code in [1, 2]:
            sel = (pattern == code) & (n == size)
            np.testing.assert_array_equal(state[sel], np.arange(len(generated)))
            training_masks = set()
            for i, name in enumerate(("train", "validation", "test")):
                take = sel & (split == i)
                masks = {tuple(mask) for mask in np.isnan(x[take, :, 0])}
                if i == 0:
                    training_masks = masks
                coverage.append(
                    (
                        name,
                        code,
                        size,
                        take.sum(),
                        len(set(fingerprints[take])),
                        len(masks),
                        len(masks & training_masks),
                    )
                )
    pd.DataFrame(
        coverage,
        columns=[
            "split",
            "pattern",
            "missing",
            "rows",
            "unique_inputs",
            "distinct_masks",
            "also_in_training",
        ],
    ).to_csv(AUDIT / "mask-coverage.csv", index=False)
    # Exclude the class label and require equal support across all six classes.
    groups = pd.DataFrame(
        {
            "day": day,
            "hour": meta[:, 1],
            "regime": meta[:, 2],
            "mask": mid,
            "noise": noise,
            "target": meta[:, 3],
        }
    )
    support = groups.groupby(
        ["day", "hour", "regime", "mask", "noise"]
    ).target.nunique()
    assert (support == 6).all()
    pd.DataFrame(
        partitions,
        columns=[
            "split",
            "first_day",
            "last_day",
            "days",
            "states",
            "observations",
            "unique_inputs",
            "rows_per_tree",
            "pv_active_states",
            "curtailed_states",
            "peak_pv_kw",
        ],
    ).to_csv(AUDIT / "splits.csv", index=False)


def replay_neural(model, weights, x, ids, device):
    model.load_state_dict(weights["model"])
    model.to(device).eval()
    normalized = np.nan_to_num(
        (x[ids] - weights["mean"].numpy()) / weights["std"].numpy()
    )
    missing = np.isnan(x[ids, :, 0])
    probabilities, voltages, angles, branches = [], [], [], []
    with torch.inference_mode():
        for start in range(0, len(ids), 1152):
            part = slice(start, start + 1152)
            logits, vm, phase = model(
                torch.as_tensor(normalized[part], device=device),
                torch.as_tensor(missing[part], device=device),
            )
            probabilities.append(model.scores(logits).softmax(1).cpu().numpy())
            voltages.append(vm.cpu().numpy())
            angles.append(phase.cpu().numpy())
            branches.append(logits.cpu().numpy())
    return tuple(np.concatenate(a) for a in (probabilities, voltages, angles, branches))


def replay_models(grid, x, meta, split, rows, generated, active_cuts):
    train, valid, test = (np.flatnonzero(split == i) for i in range(3))
    ground = meta[:, 3]
    raw_features = load("features")["x"]
    # Recompute every feature solely from visible inputs, including validation and test.
    np.testing.assert_allclose(features(x), raw_features, atol=1e-6, equal_nan=True)
    mu = np.nanmean(x[train], axis=0)
    sd = np.nanstd(x[train], axis=0).clip(0.002)
    boosting, neural = load("boosting"), load("neural")
    for archive in [boosting, neural]:
        np.testing.assert_array_equal(test, archive["indices"])
    trials = json.loads((BOOST_MODELS / "boosting-search.json").read_text())
    history = json.loads((NEURAL_MODELS / "neural-history.json").read_text())
    for seed in SEEDS:
        epochs = [h for h in history if h["seed"] == seed]
        assert epochs and [h["epoch"] for h in epochs] == list(
            range(1, len(epochs) + 1)
        )
        assert all(
            h["train_rows_seen"] == len(train) and h["validation_rows"] == len(valid)
            for h in epochs
        )
    model = GraphEstimator(grid)
    requested = torch_device()
    torch.set_num_threads(3)
    training, conditions = [], []
    sid, _, missing, pattern, noise, _ = rows[test].T
    for i, seed in enumerate(SEEDS):
        trees = load_classifier(BOOST_MODELS / f"xgboost-{seed}.ubj")
        # Auto replay respects the original backend of an in-flight or older
        # fit. CPU/CUDA rounding can otherwise break the strict logit check.
        location = None if DEVICE == "auto" and requested == "cuda" else "cpu"
        weights = torch.load(
            NEURAL_MODELS / f"pi-gmae-{seed}.pt", map_location=location
        )
        device = weights["model"]["mean"].device.type if location is None else requested
        np.testing.assert_allclose(weights["mean"].numpy(), mu, atol=1e-6)
        np.testing.assert_allclose(weights["std"].numpy(), sd, atol=1e-6)
        val_probs, _, _, validation_branches = replay_neural(
            model, weights, x, valid, device
        )
        test_probs, vm, angles, logits = replay_neural(model, weights, x, test, device)
        np.testing.assert_allclose(vm, neural["voltage"][i], atol=2e-5)
        np.testing.assert_allclose(angles, neural["angles"][i], atol=2e-5)
        np.testing.assert_allclose(logits, neural["branch_logits"][i], atol=2e-5)
        np.testing.assert_allclose(
            weights["model"]["mean"].cpu().numpy(), mu, atol=1e-6
        )
        np.testing.assert_allclose(weights["model"]["std"].cpu().numpy(), sd, atol=1e-6)
        for name, archive, records, validation, validation_probs, probabilities in [
            (
                "XGBoost",
                boosting,
                trials,
                valid,
                trees.predict_proba(as_input(raw_features[valid])),
                trees.predict_proba(as_input(raw_features[test])),
            ),
            ("PI-GMAE", neural, history, valid, val_probs, test_probs),
        ]:
            selected = max(
                (entry for entry in records if entry["seed"] == seed),
                key=lambda e: (-e["loss"], e["accuracy"]),
            )
            acc = (validation_probs.argmax(1) == ground[validation]).mean()
            np.testing.assert_allclose(acc, selected["accuracy"], atol=1e-7)
            # XGBoost uses sklearn's clipped probabilities. The graph model
            # selects untruncated cross-entropy, so use its unrounded scores.
            if name == "XGBoost":
                replay_loss = log_loss(ground[validation], validation_probs)
            else:
                codes = model.codes.cpu()
                logits = torch.from_numpy(validation_branches) @ codes.T
                replay_loss = float(
                    torch.nn.functional.cross_entropy(
                        logits, torch.from_numpy(ground[validation]).long()
                    )
                )
            np.testing.assert_allclose(
                replay_loss, selected["loss"], atol=2e-6, rtol=1e-4
            )
            np.testing.assert_allclose(
                probabilities, archive["probabilities"][i], atol=2e-5
            )
            correct = probabilities.argmax(1) == ground[test]
            training.append(
                (
                    name,
                    seed,
                    selected.get("rounds", selected.get("epoch")),
                    selected.get("train_rows_seen")
                    if name == "PI-GMAE"
                    else len(train),
                    len(validation),
                    acc,
                    replay_loss,
                    len(test),
                    (~correct).sum(),
                    correct.mean(),
                )
            )
            for size in SIZES:
                for code in [1, 2]:
                    chosen = (missing == size) & (pattern == code)
                    for condition, include in [
                        ("all", np.ones(len(test), bool)),
                        ("active solar", generated[sid]),
                        ("no solar output", ~generated[sid]),
                        ("active cut", active_cuts[sid]),
                        ("clean", noise == 0),
                        ("noisy", noise == 1),
                    ]:
                        mask = chosen & include
                        if mask.any():
                            conditions.append(
                                (
                                    name,
                                    seed,
                                    code,
                                    size,
                                    condition,
                                    mask.sum(),
                                    (~correct[mask]).sum(),
                                    correct[mask].mean(),
                                )
                            )
    pd.DataFrame(
        training,
        columns=[
            "model",
            "seed",
            "best_round_or_epoch",
            "training_pool_seen",
            "validation_rows",
            "validation_accuracy",
            "validation_log_loss",
            "test_rows",
            "test_errors",
            "test_accuracy",
        ],
    ).to_csv(AUDIT / "checkpoints.csv", index=False)
    pd.DataFrame(
        conditions,
        columns=[
            "model",
            "seed",
            "pattern",
            "missing",
            "condition",
            "count",
            "errors",
            "accuracy",
        ],
    ).to_csv(AUDIT / "operating-conditions.csv", index=False)


def main():
    AUDIT.mkdir(parents=True, exist_ok=True)
    grid, states = load("catalog"), load("states")
    rows = load("manifest")["rows"]
    x, _, meta, split = dataset()
    generated, active_cuts, solar = check_physics(grid, states)
    check_partitions(rows, x, meta, generated, active_cuts, solar)
    replay_models(grid, x, meta, split, rows, generated, active_cuts)
    print(
        "Verified active generation, AC balance, split isolation, feature reconstruction and checkpoint replay."
    )


if __name__ == "__main__":
    main()
