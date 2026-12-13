"""Select boosted-tree parameters by held-out day log loss, with early stopping."""

import json

import numpy as np
from sklearn.metrics import accuracy_score, log_loss
from xgboost import XGBClassifier

from boosting.backend import as_input, checked_device
from settings import BOOST_MODELS, PILOT, SEEDS, load, save, xgb_device


def classifier(seed, depth, rate, child):
    return XGBClassifier(
        n_estimators=450 if PILOT else 900,
        max_depth=depth,
        learning_rate=rate,
        min_child_weight=child,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.5,
        tree_method="hist",
        device=xgb_device(),
        max_bin=128,
        n_jobs=4,
        random_state=seed,
        early_stopping_rounds=30,
        eval_metric="mlogloss",
    )


def main():
    BOOST_MODELS.mkdir(parents=True, exist_ok=True)
    x = load("features")["x"]
    rows = load("manifest")["rows"]
    y = load("states")["metadata"][rows[:, 0], 3]
    tr, va, te = (rows[:, -1] == s for s in range(3))
    train_x, train_y = as_input(x[tr]), as_input(y[tr])
    valid_x, valid_y = as_input(x[va]), as_input(y[va])
    test_x = as_input(x[te])
    trials = [(3, 0.12, 2), (5, 0.08, 1), (7, 0.06, 3), (4, 0.04, 1)]
    history, predictions = [], []
    for seed in SEEDS:
        best, winner = (-np.inf, -1), None
        for depth, rate, child in trials:
            model = classifier(seed, depth, rate, child)
            model.fit(train_x, train_y, eval_set=[(valid_x, valid_y)], verbose=False)
            device = checked_device(model)
            probs = model.predict_proba(valid_x)
            score = (-log_loss(y[va], probs), accuracy_score(y[va], probs.argmax(1)))
            history.append(
                dict(
                    seed=seed,
                    device=device,
                    depth=depth,
                    rate=rate,
                    child=child,
                    rounds=model.best_iteration + 1,
                    accuracy=score[1],
                    loss=-score[0],
                )
            )
            if score > best:
                best, winner = score, model
        winner.save_model(BOOST_MODELS / f"xgboost-{seed}.ubj")
        trials = [(winner.max_depth, winner.learning_rate, winner.min_child_weight)]
        predictions.append(winner.predict_proba(test_x))
        print("XGBoost", checked_device(winner), seed, best, flush=True)
    (BOOST_MODELS / "boosting-search.json").write_text(json.dumps(history, indent=2))
    save("boosting", probabilities=predictions, indices=np.flatnonzero(te))


if __name__ == "__main__":
    main()
