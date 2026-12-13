"""Keep XGBoost inputs, fitted trees and restored trees on the selected device."""

import json

from xgboost import XGBClassifier

from settings import xgb_device


def as_input(array):
    if xgb_device() == "cpu":
        return array
    import cupy

    return cupy.asarray(array)


def checked_device(model):
    """Catch a silent CPU fallback before using or reporting a fitted booster."""
    config = json.loads(model.get_booster().save_config())
    actual = config["learner"]["generic_param"]["device"]
    expected = xgb_device()
    if actual.split(":")[0] != expected:
        raise RuntimeError(f"XGBoost selected {actual}, expected {expected}.")
    return actual


def load_classifier(path):
    model = XGBClassifier()
    model.load_model(path)
    # Loading a UBJ file can reset the device passed to the constructor.
    model.set_params(device=xgb_device(), n_jobs=4)
    checked_device(model)
    return model
