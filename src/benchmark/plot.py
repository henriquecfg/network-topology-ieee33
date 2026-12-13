"""Empirical warm-request latency distributions for the two timing boundaries."""

import numpy as np


def plot_latency(df, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, StrMethodFormatter

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True, sharey=True)
    colors = {"PI-GMAE": "#007d68", "XGBoost": "#b04e22"}
    for ax, scope, title in zip(
        axes,
        ["end_to_end", "model_only"],
        ["From meter readings", "From prepared inputs"],
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=12)
        ax.set_xscale("log")
        ax.set_ylim(0, 103)
        ax.set_yticks([0, 25, 50, 75, 95, 100])
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.minorticks_off()
        ax.set_xlabel("Response time (ms, log scale)", labelpad=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
        ax.axhline(95, color="#52667d", lw=1, ls=":")
        for (device, model), rows in df.loc[df.scope == scope].groupby(
            ["device", "model"]
        ):
            ms = np.sort(rows.latency_ns.to_numpy() / 1e6)
            percent = 100 * np.arange(1, len(ms) + 1) / len(ms)
            ax.step(
                ms,
                percent,
                where="post",
                color=colors[model],
                lw=2,
                ls="-" if device == "cpu" else "--",
                label=f"{model} / {device.upper()}",
            )
            ax.scatter(np.quantile(ms, 0.95), 95, color=colors[model], s=28, zorder=4)
    axes[0].set_ylabel("Requests completed (%)", labelpad=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(handles), frameon=False)
    fig.subplots_adjust(left=0.085, bottom=0.25, right=0.98, top=0.86, wspace=0.10)
    fig.savefig(path, dpi=160)
    plt.close(fig)
