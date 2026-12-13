"""Train on grouped days and checkpoint by full validation log loss."""

import json
import os

import numpy as np
import torch
from torch.nn import functional as F

from graph_model.network import GraphEstimator
from observations.dataset import dataset
from settings import NEURAL_MODELS, PILOT, SEEDS, load, save, torch_device


def train(physics=True):
    directory = NEURAL_MODELS if physics else NEURAL_MODELS.parent / "no-residual"
    directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    device = torch_device()
    x, _, meta, split = dataset()
    mu, sd = (
        np.nanmean(x[split == 0], axis=0),
        np.nanstd(x[split == 0], axis=0).clip(0.002),
    )

    def tensor(a):
        return torch.as_tensor(a, device=device)

    arrays = (
        tensor(np.nan_to_num((x - mu) / sd)),
        tensor(np.isnan(x[:, :, 0])),
        tensor(np.nan_to_num(x)),
    )
    truth = tensor(meta[:, 3])
    training = np.flatnonzero(split == 0)
    valid = np.flatnonzero(split == 1)
    batch = 96 if PILOT else 1152
    test = np.flatnonzero(split == 2)
    probability, voltage, angles, branches, history = [], [], [], [], []
    grid = load("catalog")
    # Scale by nominal apparent power, using a floor for small loads and
    # a separate scale at the substation. The loss is dimensionless.
    scale = np.linalg.norm(grid["nominal"] / grid["base"], axis=1).clip(0.002)
    scale[0] = scale[1:].sum()
    power_scale = tensor(scale.astype("f4"))[None, :, None]
    for seed in SEEDS if physics else SEEDS[:1]:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = GraphEstimator(grid).to(device)
        model.mean.copy_(tensor(mu))
        model.std.copy_(tensor(sd))
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        best = (-float("inf"), float("-inf"))
        reference = -float("inf")
        stale = 0
        checkpoint = directory / f"pi-gmae-{seed}.pt"

        def predict(indices, model=model, topology_only=False):
            model.eval()
            raw, volts, phase = [], [], []
            with torch.no_grad():
                for ids in tensor(indices).split(1152):
                    if topology_only:
                        raw.append(model.encode(arrays[0][ids], arrays[1][ids])[1])
                        continue
                    branch, vm, theta = model(arrays[0][ids], arrays[1][ids])
                    raw.append(branch)
                    phase.append(theta)
                    volts.append(vm)
            branch = torch.cat(raw)
            if topology_only:
                return model.scores(branch).cpu()
            return (
                model.scores(branch).cpu(),
                torch.cat(volts).cpu(),
                torch.cat(phase).cpu(),
                branch.cpu(),
            )

        for epoch in range(int(os.getenv("MAX_EPOCHS", "140"))):
            model.train()
            epoch_ids = rng.permutation(training)
            epoch_loss = torch.zeros(5, device=device)
            visited = []
            for ids in tensor(epoch_ids).split(batch):
                visited.append(ids)
                features, missing, obs = [a[ids] for a in arrays]
                # Fresh artificial holdouts have noisy measurement targets.
                hidden = (~missing) & (torch.rand_like(obs[:, :, 0]) < 0.12)
                hidden[:, 0] = False
                visible = ~(missing | hidden)
                branch, vm, angle = model(features, ~visible)
                power = model.injections(branch, vm, angle)
                voltage_err = ((vm - obs[:, :, 0]) / 0.05).square()
                phy = F.smooth_l1_loss(
                    torch.view_as_real(power) / power_scale,
                    obs[:, :, 1:] / power_scale,
                    reduction="none",
                ).mean(-1)
                phy = (phy * visible).sum() / visible.sum()
                recon = (voltage_err * hidden).sum() / hidden.sum().clamp_min(1)
                terms = torch.stack(
                    [
                        F.binary_cross_entropy_with_logits(
                            branch, model.codes[truth[ids]]
                        ),
                        F.cross_entropy(model.scores(branch), truth[ids]),
                        recon,
                        0.3 * (voltage_err * visible).sum() / visible.sum(),
                        (0.1 if physics else 0.0) * phy,
                    ]
                )
                loss = terms.sum()
                opt.zero_grad()
                epoch_loss += terms.detach() * len(ids)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            # Require exactly one visit per training row, including a partial batch.
            used = torch.cat(visited).cpu().numpy()
            np.testing.assert_array_equal(np.sort(used), training)
            logits = predict(valid, topology_only=True)
            labels = torch.tensor(meta[valid, 3])
            score = (
                -float(F.cross_entropy(logits, labels)),
                float((logits.argmax(1) == labels).float().mean()),
            )
            history.append(
                dict(
                    seed=seed,
                    device=str(model.identity.device),
                    epoch=epoch + 1,
                    accuracy=score[1],
                    loss=-score[0],
                    terms=dict(
                        zip(
                            (
                                "bce",
                                "ce",
                                "hidden_v",
                                "weighted_visible_v",
                                "weighted_power",
                            ),
                            (epoch_loss / len(used)).tolist(),
                            strict=True,
                        )
                    ),
                    train_joint_loss=float(epoch_loss.sum()) / len(epoch_ids),
                    train_rows_seen=len(used),
                    validation_rows=len(valid),
                    learning_rate=opt.param_groups[0]["lr"],
                )
            )
            if not np.isfinite([*score, history[-1]["train_joint_loss"]]).all():
                raise ValueError(
                    f"Non-finite training or validation result at epoch {epoch + 1}"
                )
            print(
                f"Seed {seed} epoch {epoch + 1} full validation accuracy {score[1]:.6f} CE {-score[0]:.6f}",
                flush=True,
            )
            if score > best:
                best = score
                torch.save(
                    dict(
                        model=model.state_dict(),
                        mean=torch.tensor(mu),
                        std=torch.tensor(sd),
                    ),
                    checkpoint,
                )
            # Restore the exact best loss, but do not let negligible improvements
            # in a saturated validation fold keep resetting patience indefinitely.
            if score[0] > reference + 0.00025:
                reference, stale = score[0], 0
            else:
                stale += 1
                if stale == 6:
                    opt.param_groups[0]["lr"] *= 0.5
                if stale >= 12:
                    break
        model.load_state_dict(torch.load(checkpoint, map_location=device)["model"])
        scores, vm, theta, raw = predict(test)
        angles.append(theta.numpy())
        branches.append(raw.numpy())
        probability.append(scores.softmax(1).numpy())
        voltage.append(vm.numpy())
        print("PI-GMAE", device, seed, epoch + 1, best, flush=True)
        (directory / "neural-history.json").write_text(json.dumps(history, indent=2))
    save(
        "neural" if physics else "no-residual",
        probabilities=probability,
        voltage=voltage,
        angles=angles,
        branch_logits=branches,
        indices=test,
    )


if __name__ == "__main__":
    train()
