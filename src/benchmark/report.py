"""Write pooled request percentiles, seed-level results and execution context."""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import xgboost

from benchmark.plot import plot_latency


def summarize(df, extra=()):
    keys = ["device", "scope", "model", *extra]
    return (
        df.assign(ms=df.latency_ns / 1e6)
        .groupby(keys)
        .ms.agg(
            requests="size",
            mean_ms="mean",
            p50_ms="median",
            p95_ms=lambda x: x.quantile(0.95),
            p99_ms=lambda x: x.quantile(0.99),
            max_ms="max",
        )
        .reset_index()
    )


def hardware(cuda):
    cpu = next(
        (
            s.split(":", 1)[1].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        ),
        "CPU model unavailable",
    )
    if cuda:
        import cupy

        return f"{cpu} and {torch.cuda.get_device_name()} (CUDA {torch.version.cuda}, CuPy {cupy.__version__})"
    return cpu


def write_report(df, directory, draw, warmup):
    summary = summarize(df)
    per_seed = summarize(df, ["seed"])
    keys = ["device", "scope", "model", "seed"]
    if (
        len(per_seed) != df.device.nunique() * 2 * 2 * df.seed.nunique()
        or df.duplicated([*keys, "row"]).any()
        or not (per_seed.requests == df.row.nunique()).all()
        or df.latency_ns.min() <= 0
    ):
        raise ValueError("Unbalanced or invalid timing records")
    directory.mkdir(exist_ok=True)
    df.to_csv(directory / "timings.csv.gz", index=False)
    per_seed.to_csv(directory / "by-seed.csv", index=False)
    summarize(df, ["pattern", "missing"]).to_csv(
        directory / "by-outage.csv", index=False
    )
    summary.to_csv(directory / "summary.csv", index=False)
    plot_latency(df, directory / "latency.png")
    overall = summary.loc[summary.scope == "end_to_end"]
    fastest = overall.loc[overall.p95_ms.idxmin()]
    text = [
        "# Post-training topology inference latency",
        (
            f"The lowest measured end-to-end p95 was **{fastest.p95_ms:.3f} ms** "
            f"for **{fastest.model}** on **{fastest.device.upper()}**. "
            "This describes local sequential requests on the tested hardware. "
            "It does not guarantee a deadline under load."
        ),
        summary.to_markdown(index=False, floatfmt=".4f"),
        "![Cumulative request latency by model and device](latency.png)",
        "The dots mark p95. Curves farther left reach the same fraction of completed requests sooner.",
        (
            f"One request contains the 33-bus observation for one instant. Each fit saw "
            f"{df.state.nunique()} held-out states × nine meter patterns in the same shuffled order "
            f"(sampling seed {draw}). Each method and scope had {warmup} untimed warm-up calls per fit. "
            f"Percentiles pool individual calls across {df.seed.nunique()} training seed(s). "
            "Each request uses one fitted model. Method and scope order alternate."
        ),
        (
            "End-to-end starts with masked, noisy V/P/Q readings in host memory and ends with "
            "six probabilities and the selected topology on the host. It includes XGBoost's "
            "148 features with four voltage iterations per candidate, or PI-GMAE normalization "
            "and mask construction, plus transfers. Fixed feeder matrices and models are resident. "
            "Model-only starts with inputs ready on the inference device. Both modes exclude "
            "state estimation, training, loading, queueing, communications and disk I/O."
        ),
        (
            "Wall time uses perf_counter_ns with CUDA synchronization before and after each timed call. "
            "All measured labels matched the saved predictions and probabilities passed the replay check. "
            "The single-request XGBoost feature transform also matched the batch implementation."
        ),
        (
            f"Measured {datetime.now(UTC).isoformat(timespec='seconds')} on {hardware('cuda' in set(df.device))}. "
            f"One host compute thread per model, batch size 1. PyTorch {torch.__version__}, "
            f"XGBoost {xgboost.__version__}, NumPy {np.__version__}."
        ),
    ]
    (directory / "report.md").write_text("\n\n".join(text) + "\n")
    print(summary.to_string(index=False, float_format="{:.4f}".format))
    print(f"Latency report: {directory / 'report.md'}")
