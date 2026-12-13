"""Single-request topology classifiers with a common host input and output."""

import json

import numpy as np
import torch
from xgboost import Booster

from graph_model.network import GraphEstimator
from settings import BOOST_MODELS, NEURAL_MODELS


class TreeInputs:
    """Evaluate all candidate voltage mismatches together for one observation."""

    def __init__(self, grid):
        self.i, self.j = grid["edges"].T
        self.nominal = -grid["nominal"] / grid["base"]
        self.slack = grid["ybus"][:, 1:, 0]
        self.inverse = np.linalg.inv(grid["ybus"][:, 1:, 1:])

    def __call__(self, observation):
        # Same four iterations and column order as boosting.features. Only
        # quantities fixed by the candidate catalog are cached between calls.
        vm, pq = observation[:, 0], observation[:, 1:]
        injection = np.where(np.isfinite(pq), pq, self.nominal)
        s = (injection[:, 0] + 1j * injection[:, 1])[1:]
        v = np.ones_like(s)
        for _ in range(4):
            current = np.conj(s / v) - self.slack
            v = (current[:, None, :] @ self.inverse)[:, 0, :]
        residual = abs(abs(v) - vm[1:])
        stats = np.column_stack(
            [np.nanmean(residual, axis=1), np.nanmax(residual, axis=1)]
        )
        return np.concatenate(
            [observation.ravel(), vm[self.i] - vm[self.j], stats.ravel()], dtype="f4"
        )[None]


class TreeClassifier:
    name = "XGBoost"

    def __init__(self, inputs, seed, device):
        self.inputs = inputs
        self.model = Booster()
        self.model.load_model(BOOST_MODELS / f"xgboost-{seed}.ubj")
        self.model.set_param({"device": device, "nthread": 1})
        config = json.loads(self.model.save_config())
        actual = config["learner"]["generic_param"]["device"]
        if actual.split(":")[0] != device:
            raise RuntimeError(f"XGBoost selected {actual}, expected {device}")
        # Native inplace_predict needs the early-stopping boundary explicitly.
        self.rounds = (0, self.model.best_iteration + 1)
        self.array = np.asarray
        self.host = np.asarray
        if device == "cuda":
            import cupy

            self.array, self.host = cupy.asarray, cupy.asnumpy

    def prepare(self, observation):
        return self.array(self.inputs(observation))

    def predict(self, ready):
        p = self.model.inplace_predict(ready, iteration_range=self.rounds)
        return self.host(p)[0]


class GraphClassifier:
    name = "PI-GMAE"

    def __init__(self, grid, seed, device):
        weights = torch.load(NEURAL_MODELS / f"pi-gmae-{seed}.pt", map_location="cpu")
        self.model = GraphEstimator(grid)
        self.model.load_state_dict(weights["model"])
        self.model.to(device).eval()
        self.device = device
        self.mean = weights["mean"].numpy()
        self.std = weights["std"].numpy()

    def prepare(self, observation):
        normalized = np.nan_to_num((observation - self.mean) / self.std)
        missing = np.isnan(observation[:, 0])
        return (
            torch.as_tensor(normalized[None], device=self.device),
            torch.as_tensor(missing[None], device=self.device),
        )

    def predict(self, ready):
        # The state decoder does not contribute to topology classification.
        _, branch = self.model.encode(*ready)
        return self.model.scores(branch).softmax(1).cpu().numpy()[0]
