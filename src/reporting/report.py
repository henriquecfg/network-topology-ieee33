"""Render a traceable, English comparison using matched observations only."""

from importlib.metadata import PackageNotFoundError, version

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from missing_data.generate import ZONES
from settings import (
    AUDIT,
    BOOST_MODELS,
    DATA,
    FIGURES,
    FOLD,
    METRICS,
    NEURAL_MODELS,
    PILOT,
    PREDICTIONS,
    ROOT,
    SCALE,
    SEEDS,
)

NAMES = {0: "Complete", 1: "Dispersed", 2: "Clustered"}
METHODS = {
    "physical": "Minimum voltage mismatch",
    "pi_gmae": "Adapted PI-GMAE",
    "xgboost": "XGBoost",
}
COLORS = ["#52667d", "#b04e22", "#007d68"]


def _installed(package):
    try:
        version(package)
        return True
    except PackageNotFoundError:
        return False


def training_devices(history):
    if "device" not in history:
        return "unrecorded"
    return ", ".join(sorted(history.device.unique()))


def table(df, digits=3):
    # Keep integer counts intact when all other columns are floats.
    return df.astype(object).to_markdown(index=False, floatfmt=f"z.{digits}f")


def current(path):
    return path.exists() and path.stat().st_mtime_ns >= max(
        (PREDICTIONS / f"{k}.npz").stat().st_mtime_ns for k in ["boosting", "neural"]
    )


def plot(data, regional):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, layout="constrained")
    for i, ax in enumerate(axes, 1):
        sub = data[data.pattern.isin([0, i])].sort_values("missing")
        for (key, name), color, marker in zip(
            METHODS.items(), COLORS, ["s", "^", "o"], strict=True
        ):
            ax.plot(sub.missing, sub[key], label=name, color=color, marker=marker, ms=6)
        ax.set(title=NAMES[i], xticks=[0, 3, 7, 10, 16], xlabel="Unavailable meters")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Exact tree recovery (%)")
    axes[0].legend(loc="lower left", framealpha=0.9)
    fig.savefig(FIGURES / "accuracy.png", dpi=160)
    plt.close(fig)

    tab = regional[regional.missing >= 7].sort_values(["missing", "region"]).copy()
    tab.index = [f"{a}  /  {b}" for a, b in zip(tab.region, tab.missing, strict=True)]
    ax = (
        (100 - tab[list(METHODS)])
        .rename(columns=METHODS)
        .plot.barh(color=COLORS, figsize=(10, 5.2), width=0.8)
    )
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f%%", padding=3, fontsize=8)
    ax.set_xlim(0, max(1, ax.get_xlim()[1] * 1.16))
    ax.set_xlabel("Incorrect tree (%)   ·   all clustered masks")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False)
    ax.figure.tight_layout()
    ax.figure.savefig(FIGURES / "regional-accuracy.png", dpi=160)
    plt.close(ax.figure)


def supplementary():
    extra = []
    ablation = AUDIT / "ablation.csv"
    if (
        ablation.exists()
        and ablation.stat().st_mtime_ns
        >= (PREDICTIONS / "boosting.npz").stat().st_mtime_ns
    ):
        ab = pd.read_csv(ablation).query("region == 'all' and missing >= 7")
        view = 100 * ab.pivot_table(
            index=["missing", "pattern"], columns="method", values="accuracy"
        )
        extra.extend(
            [
                "## Feature ablation (%)",
                "Reduced models reuse the full XGBoost settings and select their own stopping rounds. The shuffled-label control uses the first seed only. The physical rule requires no training.",
                table(view.reset_index()),
                "[By seed and starting region](audit/ablation.csv)",
            ]
        )
    perm = AUDIT / "permutation.csv"
    if (
        perm.exists()
        and perm.stat().st_mtime_ns >= (DATA / "features.npz").stat().st_mtime_ns
    ):
        shuffle = pd.read_csv(perm)
        view = 100 * shuffle.groupby(["pattern", "missing"]).accuracy.agg(
            ["mean", "min", "max"]
        )
        extra.extend(
            [
                "## Independently shuffled training and validation labels (%)",
                f"The feature ablation shuffles only training labels and retains true validation labels for stopping. Here, {shuffle.draw.nunique()} runs independently permute both sets of labels. The test labels stay intact. We fix depth 5, rate 0.08 and child weight 1. Uniform guessing averages 16.67% across six balanced classes. The range describes these draws and is not a confidence interval. The row marked −1 covers all nine views.",
                table(view.reset_index()),
                "[Negative control by draw](audit/permutation.csv)",
            ]
        )
    if current(AUDIT / "fresh-masks.csv"):
        fresh = pd.read_csv(AUDIT / "fresh-masks.csv")
        view = 100 * fresh.pivot_table(
            index=["control", "missing", "pattern"], columns="model", values="accuracy"
        )
        extra.extend(
            [
                "## Instrument error and mask resampling (%)",
                "Clean uses the original masks without instrument noise. Fresh averages five paired draws of noise and masks, keeping the same electrical states, regions and checkpoints.",
                table(view.reset_index()),
                "[Per draw](audit/fresh-masks.csv)",
            ]
        )
    if current(METRICS / "sensitivity.csv"):
        sens = pd.read_csv(METRICS / "sensitivity.csv")
        view = 100 * sens.pivot_table(
            index=["missing", "pattern", "tie_scale", "regime"],
            columns="model",
            values="accuracy",
        )
        extra.extend(
            [
                "## Frozen models under impedance changes (%)",
                "Unknown means that actual impedances change while the estimators retain the nominal catalog. Known means that the physical rule and the XGBoost residuals use the new catalog. The neural topology head does not use impedance at inference, so its classification is unchanged between these two regimes. No weights are refitted. At scale 1 both regimes must reproduce the main test.",
                f"For 10 clustered outages at 1.5×, XGBoost recovered {view.loc[(10, 2, 1.5, 'unknown'), 'XGBoost']:.2f}% using nominal impedances and {view.loc[(10, 2, 1.5, 'known'), 'XGBoost']:.2f}% after updating the residuals. Adapted PI-GMAE recovered {view.loc[(10, 2, 1.5, 'unknown'), 'PI-GMAE']:.2f}% in both conditions.",
                table(view.reset_index()),
                "[Accuracy by seed and scenario](metrics/sensitivity.csv)",
            ]
        )
    if current(METRICS / "loading.csv"):
        loading = pd.read_csv(METRICS / "loading.csv")
        view = 100 * loading.pivot_table(
            index=["factor", "missing", "pattern"], columns="model", values="accuracy"
        )
        extra.extend(
            [
                "## Lower-load transfer control (%)",
                "Each factor scales net P and Q, including solar, before a new AC solve. Meter noise, missingness, trained weights and nominal imputation stay fixed. These are synthetic transfer tests. No operating standard is assumed.",
                table(
                    loading[["factor", "min_pu", "below_090_share"]].drop_duplicates(),
                    4,
                ),
                table(view.reset_index()),
                f"At 40% net injection with 10 clustered outages, the frozen XGBoost and adapted PI-GMAE scores were {view.loc[(0.4, 10, 2), 'XGBoost']:.2f}% and {view.loc[(0.4, 10, 2), 'PI-GMAE']:.2f}%. This changes the signal size relative to noise as well as the distance from the training distribution. It cannot isolate a causal effect of undervoltage.",
                "[Loading sweep](metrics/loading.csv)",
            ]
        )
    if current(AUDIT / "residual-control.csv"):
        control = pd.read_csv(AUDIT / "residual-control.csv")
        ten = control.query("missing == 10 and pattern == 2").set_index("variant")
        extra.extend(
            [
                "## Removing the power penalty (seed 11)",
                "This controlled refit retains both the state solver and the voltage objectives. Accuracy is a fraction. The RMSE columns cover hidden meters. A single seed cannot isolate an average effect across training runs.",
                f"At ten clustered outages, exact recovery was {ten.loc['full', 'accuracy']:.2%} with the penalty and {ten.loc['no residual penalty', 'accuracy']:.2%} without it. The auxiliary fit was excluded from model selection.",
                table(control, 6),
                "[Residual ablation](audit/residual-control.csv)",
            ]
        )
    refits = ROOT.parent / "spatial-refits.csv"
    if FOLD == 0 and current(refits):
        refit = pd.read_csv(refits)
        extra.extend(
            [
                "## Spatial refits (seed 11)",
                "Clustered exact accuracy as a fraction. Each split refits on the same dates with different reserved regions and mask draws. The main, spur and lateral centers are buses 14–18, 19–22 and 29–33 respectively. Observations are counted once per method. Rows overlap across splits and are not independent replicates.",
                table(refit[refit.missing >= 7], 5),
            ]
        )
    latency = ROOT / "benchmark" / "report.md"
    if current(latency):
        extra.extend(
            [
                "#"
                + latency.read_text()
                .strip()
                .replace("](latency.png)", "](benchmark/latency.png)"),
                "[Latency summary](benchmark/summary.csv) · "
                "[By seed](benchmark/by-seed.csv) · "
                "[By meter pattern](benchmark/by-outage.csv)",
            ]
        )
    return extra


def main():
    paired = pd.read_csv(METRICS / "paired.csv")
    paired[list(METHODS)] *= 100
    data = paired.query("region == 'all' and missing >= 0").copy()
    regional = paired.query("region != 'all'").copy()
    plot(data, regional)
    data["pattern"] = data.pattern.map(NAMES)
    focus = paired.query("region == 'all' and missing == 16").set_index("pattern")
    ten = paired.query("region == 'all' and missing == 10 and pattern == 2").iloc[0]
    physics = pd.read_csv(AUDIT / "physics.csv")
    splits = pd.read_csv(AUDIT / "splits.csv")
    checks = pd.read_csv(AUDIT / "checkpoints.csv")
    pq = pd.read_csv(AUDIT / "loads.csv")
    spatial = pd.read_csv(AUDIT / "spatial.csv")
    active = pd.read_csv(AUDIT / "operating-conditions.csv").query(
        "missing >= 7 and condition in ['active solar','active cut','no solar output']"
    )
    cond = (
        active.pivot_table(
            index=["missing", "pattern", "condition", "count"],
            columns="model",
            values="accuracy",
        )
        * 100
    )
    cde = pd.read_csv(METRICS / "cde.csv")
    hard = 100 * cde[cde.missing >= 7].pivot_table(
        index=["missing", "pattern", "center_region"], columns="model", values="mean"
    )
    state = (
        pd.read_csv(METRICS / "state.csv")
        .groupby(["missing", "pattern", "region"])
        .mean(numeric_only=True)
        .reset_index()
    )
    endpoints = (
        pd.read_csv(METRICS / "endpoints.csv")
        .groupby(["missing", "first_bus", "end_bus", "cases"], as_index=False)[
            ["true_sd_pu", "estimated_sd_pu", "rmse_pu"]
        ]
        .mean()
    )
    branches = (
        pd.read_csv(METRICS / "branch.csv")
        .groupby(["missing", "pattern"])
        .mean(numeric_only=True)
        .reset_index()
    )
    hist = pd.read_json(NEURAL_MODELS / "neural-history.json")
    epochs = hist.groupby("seed").epoch.max()
    trials = pd.read_json(BOOST_MODELS / "boosting-search.json")
    best = (
        trials[trials.seed == SEEDS[0]]
        .sort_values(["loss", "accuracy"], ascending=[True, False])
        .iloc[0]
    )
    regions = ", ".join(
        f"{key} ({', '.join(map(str, zone))})" for key, zone in ZONES.items()
    )
    contrasts = pd.read_csv(METRICS / "contrasts.csv").dropna(axis=1, how="all")
    interval_note = ""
    if len(SEEDS) > 1:
        sixteen = focus.loc[2]
        interval_note = (
            f" For clusters, the crossed 95% intervals for XGBoost minus adapted PI-GMAE are "
            f"[{ten.crossed_low_pp:+.2f}, {ten.crossed_high_pp:+.2f}] pp at 10 and "
            f"[{sixteen.crossed_low_pp:+.2f}, {sixteen.crossed_high_pp:+.2f}] pp at 16."
        )
        if sixteen.crossed_low_pp <= 0 <= sixteen.crossed_high_pp:
            interval_note += (
                " At 16, the data are compatible with either method leading."
            )
    confusion = pd.read_csv(METRICS / "confusion.csv")
    wrong = confusion[confusion.truth != confusion.prediction]
    difficult = wrong[wrong.truth.isin([2, 3, 4]) & wrong.prediction.isin([2, 3, 4])]
    within = int(difficult.iloc[:, -1].sum())
    total = int(wrong.iloc[:, -1].sum())
    section = [
        "# Topology identification under spatial meter loss",
        (
            "**Pilot only.** One held-out day and one training run are insufficient for inference."
            if PILOT
            else "**Exploratory simulation.** We evaluated the same noisy states across all outage counts. The 10- and 16-meter comparisons follow the earlier seven-meter ceiling effect."
        ),
        f"At 10 clustered outages, the physical rule recovered **{ten.physical:.2f}%** of trees, XGBoost **{ten.xgboost:.2f}%** and adapted PI-GMAE **{ten.pi_gmae:.2f}%**.",
        f"At 16 missing meters, XGBoost minus adapted PI-GMAE was **{focus.loc[1, 'gap_pp']:+.3f} pp** for dispersed outages and **{focus.loc[2, 'gap_pp']:+.3f} pp** for clusters. These comparisons concern the full pipelines on this feeder."
        + interval_note,
        "## Exact tree recovery (%)",
        "Each method chooses among six radial candidates with all switch states hidden. The deterministic control selects the smallest mean absolute voltage mismatch after four AC iterations per candidate with nominal injections at hidden meters.",
        table(data[["pattern", "missing", "observations", *METHODS, "gap_pp"]]),
        "Scores of 100% describe this test only. Resampling observations with no recorded errors cannot recover the risk of unseen errors.",
        "![Accuracy](figures/accuracy.png)",
        "## Cluster centers and all mask geometries (%)",
        f"Geographic split {FOLD}. Bus labels for each set of centers are {regions}. Only clustered outages have reserved regions. The test clusters are connected on reference tree A. All components in the actual energized tree are retained.",
        table(regional[["missing", "region", "observations", *METHODS, "gap_pp"]]),
        "![Regional errors](figures/regional-accuracy.png)",
        "[Results by number of connected components](metrics/concentrated-regions.csv) · [Per-mask results](metrics/regions.csv)",
        "## Uncertainty and training variability",
        "Counts refer to test observations before repeating training. Error totals sum decisions across runs. Gaps and sample SDs are percentage points. Pattern 1 is dispersed, 2 is clustered.",
        table(
            data[
                ["pattern", "missing", "xgb_errors", "pi_errors"]
                + (
                    []
                    if PILOT
                    else ["gap_pp", "low_pp", "high_pp"]
                    if FOLD
                    else [
                        "xgb_sd_pp",
                        "pi_sd_pp",
                        "gap_pp",
                        "low_pp",
                        "high_pp",
                        "crossed_low_pp",
                        "crossed_high_pp",
                    ]
                )
            ]
        ),
        "The first interval resamples whole days conditional on the fitted models. The crossed interval resamples the same days for both methods and independent training runs per method, keeping each run intact across days. Both display 95% percentile intervals from 2,000 draws. Five runs and two fixed regions limit inference. The intervals are exploratory and unadjusted for multiple comparisons. Neither interval accounts for new feeders, model selection or alternative training datasets."
        if not PILOT and not FOLD
        else "Intervals are omitted in the pilot."
        if PILOT
        else "The interval resamples whole test days for a single training run. Training variability cannot be estimated here.",
        "The outage penalty is dispersed minus clustered accuracy on the same states. A positive excess penalty means the adapted PI-GMAE lost more accuracy under clustering than XGBoost did.",
        table(contrasts),
        "[Paired results](metrics/paired.csv) · [Seed results](metrics/seeds.csv) · [Spatial penalties](metrics/contrasts.csv)",
        "## Physical scope and difficult classes",
        table(physics, 6),
        "The last two columns count states whose minimum voltage is below 0.90 p.u. and report the simulator balance residual. Convergence alone does not establish operational plausibility. The voltage ranges can separate some classes easily.",
        f"Across both learned methods, {within:,} of {total:,} incorrect decisions confused two of C, D and E. These totals include repeated decisions across fits.",
        "Exact accuracy (%) conditional on true class C, D or E. All six predictions remain available. A low score alone cannot establish loss of observability.",
        table(hard.reset_index()),
        "[Class confusions](metrics/confusion.csv) · [C/D/E by seed](metrics/cde.csv)",
        "## Adapted PI-GMAE state estimates",
        "Local graph attention uses 27 permanent branches and self-loops. The injection decoder combines local and global features to impute hidden P and Q. It solves each tree separately and returns the phasors of the predicted tree. This adaptation includes branch supervision and six-class cross-entropy.",
        "Mean of seed-level errors against the clean solved states, excluding the substation. P and Q errors use the predicted tree and estimated phasors. Visible powers enter the radial solver directly, so the visible residual is a consistency check.",
        table(
            state[
                [
                    "missing",
                    "pattern",
                    "region",
                    "mae_vm_pu",
                    "rmse_vm_pu",
                    "rmse_angle_rad",
                    "angle_r2",
                    "mae_p_pu",
                    "mae_q_pu",
                ]
            ],
            6,
        ),
        "Angle R² measures improvement over a constant reference equal to the mean true angle in that subset. A low R² can coexist with a small absolute error if the true angles have a narrow range.",
        "[Per-seed state metrics](metrics/state.csv) · [Voltage including the reference](metrics/voltage.csv)",
        "For clusters that hide an entire endpoint component, the following standard deviations are computed at its last bus over test cases, separately in each run, then averaged. Variation alone does not imply low reconstruction error.",
        table(endpoints, 6)
        if not endpoints.empty
        else "No complete endpoint component was hidden repeatedly.",
        "[Fully hidden endpoints by seed](metrics/endpoints.csv)",
        "## Switch metrics",
        table(pd.read_csv(METRICS / "metrics.csv"), 6),
        "Projected Switch F1 equals per-switch accuracy here because each six-tree prediction and target closes five of ten switches. The neural raw F1 thresholds each branch logit at zero before projection and is a diagnostic only.",
        table(branches.drop(columns="seed"), 6),
        "[Switch F1 by seed](metrics/branch.csv) · [Two observed switches](metrics/switch-telemetry.csv)",
        "## Split and measurement audit",
        table(
            splits[
                [
                    "split",
                    "days",
                    "states",
                    "observations",
                    "unique_inputs",
                    "pv_active_states",
                    "curtailed_states",
                ]
            ]
        ),
        "Every simulated state has complete telemetry plus dispersed and clustered outages at 3, 7, 10 and 16 meters. Each pair shares the noise realization and number of hidden solar buses. No day or exact noisy vector crosses splits.",
        f"Added ties have R = X = {2 * SCALE:g} ohms. Solar capacity is 400 kW per installation at buses 6, 21 and 31. Independent pre-cut demand factors are clipped to 80–120%. Bus P/Q correlations range from {pq.pq_correlation.min():.3f} to {pq.pq_correlation.max():.3f}. The lowest load power factor is {pq.pf_min.min():.3f}. These are synthetic stress conditions.",
        "Distinct clustered masks by partition.",
        table(
            spatial.pivot(index="missing", columns="split", values="distinct_masks")[
                ["train", "validation", "test"]
            ].reset_index()
        ),
        "[Masks](audit/spatial.csv) · [Both patterns](audit/mask-coverage.csv) · [Power factors](audit/loads.csv) · [Days](audit/splits.csv)",
        "## Operating conditions (%)",
        "The solar and curtailment flags below reflect actual production and active cuts. These groups can overlap. Counts are per run.",
        table(cond.reset_index()),
        "[Per-seed conditions](audit/operating-conditions.csv) · [Scheduled regimes](metrics/conditions.csv)",
        "## Training and checkpoint replay",
        f"Training devices recorded during fitting — PI-GMAE `{training_devices(hist)}`, "
        f"XGBoost `{training_devices(trials)}`.",
        f"Each neural epoch uses every training row once. Runs lasted {epochs.min()}–{epochs.max()} epochs. Both pipelines minimize topology log loss on the complete validation set. XGBoost used depth {best.depth:g}, rate {best.rate:g} and minimum child weight {best.child:g} selected on the first seed. The state metrics did not guide checkpoint selection.",
        table(checks, 6),
        "[Neural loss terms](models/pi-gmae/neural-history.json) · [Tree search](models/xgboost/boosting-search.json) · [Predictions](predictions/predictions.csv.gz)",
        *supplementary(),
        "## Reference and example masks",
        "![Reference feeder](figures/topology.png)",
        "![Dispersed](figures/distributed.png)",
        "![Clustered](figures/concentrated.png)",
        "[Liu et al., Electronics Letters](https://doi.org/10.1049/ell2.70637). The simulated profiles, solver and supervised catalog projection are local choices. These are not a replication of the paper's F1 values.",
        ", ".join(
            f"{p} {version(p)}"
            for p in (
                "pandapower",
                "torch",
                next(name for name in ("xgboost", "xgboost-cpu") if _installed(name)),
                "scikit-learn",
            )
        ),
    ]
    (ROOT / "report.md").write_text("\n\n".join(section) + "\n")


if __name__ == "__main__":
    main()
