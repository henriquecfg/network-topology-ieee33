"""Build an English research briefing from the verified study artifacts."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from settings import AUDIT, METRICS, NEURAL_MODELS, PILOT, ROOT, SCALE, load

OUTPUT = Path("output/pdf/ieee33-topology.pdf")
W, H = 960, 540
INK, MUTED, LINE = "#11334B", "#456177", "#CAD9DF"
TEAL, RUST, GOLD = "#00786E", "#AC421E", "#B9790A"
PAPER = "#FFFFFF"


def number(value, precision=2):
    return f"{value:,.{precision}f}"


def pct(fraction):
    return number(100 * fraction, 3) + "%"


class Briefing:
    def __init__(self, path):
        path.parent.mkdir(exist_ok=True, parents=True)
        self.pdf = Canvas(str(path), pagesize=(W, H))
        self.pdf.setTitle(
            "Topology identification under meter outages | IEEE 33-bus feeder"
        )
        for name, suffix in (("Sans", ""), ("Bold", "-Bold")):
            font = (
                Path(matplotlib.get_data_path())
                / "fonts/ttf"
                / f"DejaVuSans{suffix}.ttf"
            )
            pdfmetrics.registerFont(TTFont(name, str(font)))

    def text(self, x, y, text, size=15, color=INK, bold=False, align="left"):
        font = "Bold" if bold else "Sans"
        width = pdfmetrics.stringWidth(text, font, size)
        x -= {"left": 0, "center": width / 2, "right": width}[align]
        assert 0 <= x and x + width <= W, text
        self.pdf.setFillColor(HexColor(color))
        self.pdf.setFont(font, size)
        self.pdf.drawString(x, H - y, text)

    def paragraph(self, x, y, content, width, size=15, color=INK):
        lines = []
        line = ""
        for word in content.split():
            new = (line + " " + word).strip()
            if pdfmetrics.stringWidth(new, "Sans", size) > width:
                lines.append(line)
                line = word
            else:
                line = new
        lines.append(line)
        for i, line in enumerate(lines):
            self.text(x, y + i * size * 1.42, line, size, color)

    def line(self, x, y, end, bottom, color=LINE, width=1):
        self.pdf.setStrokeColor(HexColor(color))
        self.pdf.setLineWidth(width)
        self.pdf.line(x, H - y, end, H - bottom)

    def dot(self, x, y, r, color):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.circle(x, H - y, r, fill=1, stroke=0)

    def page(self, n, section, title):
        if n > 1:
            self.pdf.showPage()
        self.text(
            46, 37, "IEEE 33-BUS FEEDER    /    " + section.upper(), 12, TEAL, True
        )
        self.text(915, 37, f"{n:02}   /   08", 12, MUTED, True, "right")
        self.text(44, 85, title, 28, INK, True)
        self.line(46, 496, 914, 496)
        self.text(
            46,
            518,
            "Exploratory study   /   Six radial topologies   /   Synthetic measurements",
            11,
            MUTED,
        )
        self.text(914, 518, "Adapted PI-GMAE   ×   XGBoost", 11, MUTED, True, "right")

    def feeder(self, graph, y, color, label, x=66, step=48):
        pos = {i: (x + (i - 1) * step, y) for i in range(1, 19)}
        for first, last, anchor, offset in [
            (19, 22, 2, -50),
            (23, 25, 3, 50),
            (26, 33, 6, 50),
        ]:
            for i in range(first, last + 1):
                pos[i] = (x + (anchor - 1 + (i - first) + 0.55) * step, y + offset)
        for a, b in graph["edges"][graph["states"][0]] + 1:
            self.line(*pos[a], *pos[b], "#829CA8", 2)
        for i, (bx, by) in pos.items():
            if i in (6, 21, 31):
                self.dot(bx, by, 18, GOLD)
                self.dot(bx, by, 16, PAPER)
            self.dot(bx, by, 13, color(i))
            self.text(bx, by + 4, str(i), 11, PAPER, True, "center")
        self.text(910, y - 45, label, 13, MUTED, True, "right")

    def table(self, y, coords, headings, rows, height=37):
        for j, row in enumerate([headings] + rows):
            top = y + j * height
            self.line(46, top + height, 914, top + height)
            for col, (x, value) in enumerate(zip(coords, row, strict=True)):
                hue = (TEAL if col == 2 else RUST if col == 3 else INK) if j else MUTED
                self.text(
                    x,
                    top + height * 0.68,
                    value,
                    14 if j else 12,
                    hue,
                    j == 0 or col in (2, 3),
                    "right" if col else "left",
                )


def build(path=OUTPUT):
    s = Briefing(path)
    paired = pd.read_csv(METRICS / "paired.csv")
    data = paired[paired.region == "all"].set_index(["pattern", "missing"])
    if PILOT or len(data) != 10 or data.crossed_low_pp.isna().any():
        raise ValueError(
            "The briefing needs all nine test patterns and crossed intervals."
        )
    overall = data.loc[-1, -1]
    catalog, manifest = load("catalog"), load("manifest")
    splits = pd.read_csv(AUDIT / "splits.csv").set_index("split")
    metrics = pd.read_csv(AUDIT / "loads.csv")
    history = pd.read_json(NEURAL_MODELS / "neural-history.json")
    checks = pd.read_csv(AUDIT / "checkpoints.csv")
    spatial = (
        pd.read_csv(AUDIT / "spatial.csv").query("split == 'test'").set_index("missing")
    )
    test = splits.loc["test"]
    s.page(1, "Research question", "Which feeder topology is active?")
    s.paragraph(
        46,
        130,
        "Can we identify the active topology when meters fail together in a feeder section that had no clustered outages during training?",
        854,
        21,
    )
    s.feeder(
        catalog,
        254,
        lambda i: TEAL if i in range(14, 19) or i in range(29, 34) else INK,
        "Reference topology A",
    )
    s.text(
        46,
        346,
        "Teal marks the two regions reserved for clustered test outages. Gold rings indicate solar generation.",
        14,
        MUTED,
    )
    for x, title, value, color in [
        (46, "XGBoost", pct(overall.xgboost), TEAL),
        (318, "Adapted PI-GMAE", pct(overall.pi_gmae), RUST),
        (628, "Test observations", number(test.observations, 0), INK),
    ]:
        s.text(x, 393, title, 15, color, True)
        s.text(x, 436, value, 33, color, True)
    s.text(
        46,
        475,
        "Mean exact topology accuracy across five training seeds, including complete, dispersed and clustered observations.",
        13,
        MUTED,
    )

    s.page(2, "Power flow simulation", "Active and reactive demand vary independently")
    s.text(46, 131, "Bus 6 demand before curtailment", 17, INK, True)
    demand = load("profiles")["demand"][:, :, 5].reshape(-1, 2) / catalog["nominal"][5]
    for i in range(5):
        v = 80 + 10 * i
        x, y = 99 + 78 * i, 409 - 57 * i
        s.line(x, 181, x, 409)
        s.line(99, y, 411, y)
        s.text(x, 430, str(v), 11, MUTED, False, "center")
        s.text(86, y + 4, str(v), 11, MUTED, False, "right")
    s.text(54, 162, "Q (% of nominal)", 12, MUTED)
    s.text(411, 453, "P (% of nominal)", 12, MUTED, False, "right")
    s.pdf.saveState()
    for p, q in demand:
        s.dot(99 + (p - 0.8) * 780, 409 - (q - 0.8) * 570, 1.35, TEAL)
    s.pdf.restoreState()
    s.line(99, 409, 411, 181, RUST, 1.7)
    s.text(46, 476, "The orange line shows equal scaling of P and Q.", 12, RUST)
    s.text(475, 133, "100 simulated days", 17, INK, True)
    s.paragraph(
        475,
        165,
        "At each load bus, P and Q vary independently between 80% and 120% of nominal demand. The phase of the daily Q profile varies by bus and day.",
        428,
    )
    s.paragraph(
        475,
        260,
        f"Across 32 load buses, pre-curtailment P and Q correlations ranged from {number(metrics.pq_correlation.min(), 3)} to {number(metrics.pq_correlation.max(), 3)}.",
        428,
    )
    s.text(475, 327, "Four operating conditions per hour", 17, INK, True)
    s.paragraph(
        475,
        359,
        "We simulated all combinations of solar generation and scheduled curtailment. Curtailment reduces P and Q by 20% at six buses for two hours each day.",
        428,
    )
    s.paragraph(
        475,
        443,
        "Solar capacity is 400 kW each at buses 6, 21 and 31. Noise SD is 0.002 p.u. for V and 1% of nominal P and Q.",
        428,
        14,
        MUTED,
    )

    s.page(3, "Experimental design", "Two regions held out for clustered outages")
    s.paragraph(
        46,
        120,
        "Validation clusters start at buses 13, 22, 25 or 28. Training and validation clusters exclude buses 14–18 and 29–33. Test clusters start in these two regions. Dispersed losses can affect any load bus.",
        864,
        15,
    )
    rows = manifest["rows"]
    pair = rows[(rows[:, 5] == 2) & (rows[:, 2] == 10)][:2]
    assert pair[0, 0] == pair[1, 0] and list(pair[:, 3]) == [1, 2]
    for row, y, label in zip(
        pair, [231, 378], ["Ten dispersed outages", "Ten clustered outages"]
    ):
        missing = set(np.flatnonzero(manifest["masks"][row[1]]) + 1)
        s.feeder(
            catalog, y, lambda i, missing=missing: RUST if i in missing else INK, label
        )
    s.paragraph(
        46,
        465,
        f"Orange marks unavailable meters for the same test state. The test set contains {spatial.loc[10, 'distinct_masks']} distinct ten-meter clusters. Each cluster can extend beyond its starting region to adjacent buses on the reference feeder.",
        870,
        13,
        MUTED,
    )

    s.page(4, "Training", "PI-GMAE sees every training row each epoch")
    for i, (key, title) in enumerate(
        [("train", "Training"), ("validation", "Validation"), ("test", "Test")]
    ):
        x = 46 + i * 296
        r = splits.loc[key]
        s.text(x, 140, title.upper(), 13, TEAL, True)
        s.text(x, 182, number(r.observations, 0), 30, INK, True)
        s.text(
            x,
            211,
            f"{int(r.days)} days   /   {number(r.states, 0)} AC states",
            14,
            MUTED,
        )
    s.line(46, 236, 914, 236)
    epochs = history.groupby("seed").epoch.max()
    s.text(46, 276, "Adapted PI-GMAE", 19, RUST, True)
    s.paragraph(
        46,
        308,
        "Local and global graph features predict missing P and Q. A radial solver returns voltage and angle on the selected tree. Training includes branch and topology labels.",
        404,
    )
    s.paragraph(
        46,
        406,
        f"The five runs lasted {epochs.min()} to {epochs.max()} full epochs. We selected weights by log loss on the full validation set.",
        404,
        14,
        MUTED,
    )
    s.text(506, 276, "XGBoost with physics-based features", 18, TEAL, True)
    s.paragraph(
        506,
        308,
        "The boosted trees use meter readings, voltage differences across line endpoints and voltage residuals computed for each candidate topology.",
        402,
    )
    s.paragraph(
        506,
        406,
        "The first run compares four configurations. All runs use the selected settings and choose the boosting round by validation log loss.",
        402,
        14,
        MUTED,
    )
    assert (checks.validation_rows == splits.loc["validation", "observations"]).all()
    assert (checks.training_pool_seen == splits.loc["train", "observations"]).all()

    s.page(5, "Paired results", "Accuracy by outage size and spatial pattern")
    s.text(
        46,
        120,
        "All methods use identical masks and states. The gap is XGBoost minus adapted PI-GMAE in percentage points (pp).",
        13,
        MUTED,
    )
    table = []
    for code, n in [
        (0, 0),
        (1, 3),
        (1, 7),
        (1, 10),
        (1, 16),
        (2, 3),
        (2, 7),
        (2, 10),
        (2, 16),
    ]:
        r = data.loc[code, n]
        label = ["Complete", "Dispersed", "Clustered"][code]
        table.append(
            [
                label + (f"  /  {n}" if n else ""),
                pct(r.physical),
                pct(r.xgboost),
                pct(r.pi_gmae),
                number(r.gap_pp, 3),
                f"[{number(r.crossed_low_pp, 3)} to {number(r.crossed_high_pp, 3)}]",
            ]
        )
    s.table(
        139,
        [46, 314, 447, 574, 697, 912],
        [
            "Pattern / meters lost",
            "AC rule",
            "XGBoost",
            "PI-GMAE",
            "Gap (pp)",
            "95% CI (pp)",
        ],
        table,
        30,
    )
    s.paragraph(
        46,
        464,
        "The AC rule picks the smallest mean voltage mismatch. Intervals use 2,000 draws of paired days and independently sampled runs per model. With five runs and two test regions, treat small gaps cautiously.",
        865,
        13,
        MUTED,
    )

    gap = data.loc[2, 16].gap_pp
    dist = data.loc[1, 16].gap_pp
    s.page(6, "Discussion", "How does outage location affect accuracy?")
    table = []
    for n in [10, 16]:
        for zone, label in [
            ("main", "Main feeder 14–18"),
            ("lateral", "Lateral 29–33"),
        ]:
            r = paired[(paired.region == zone) & (paired.missing == n)].iloc[0]
            table.append(
                [
                    label,
                    str(n),
                    pct(r.xgboost),
                    pct(r.pi_gmae),
                    number(r.gap_pp, 2),
                    pct(r.physical),
                ]
            )
    s.table(
        105,
        [46, 315, 448, 583, 745, 910],
        ["Cluster center", "Meters lost", "XGBoost", "PI-GMAE", "Gap (pp)", "AC rule"],
        table,
        32,
    )

    for x, label, code, value in [
        (46, "dispersed", 1, dist),
        (505, "clustered", 2, gap),
    ]:
        row = data.loc[code, 16]
        s.text(x, 291, f"16 {label} outages", 14, INK, True)
        s.text(
            x,
            313,
            f"Gap {value:+.3f} pp   /   95% CI [{row.crossed_low_pp:+.3f}, {row.crossed_high_pp:+.3f}]",
            14,
            MUTED,
            True,
        )
    s.text(46, 351, "Scope and limitations", 16, INK, True)
    s.paragraph(
        46,
        376,
        "The main comparison uses two regions. The methods use different physical features, and some trees have distinctive voltage profiles.",
        402,
        14,
    )
    extra = ROOT.parent / "spatial-refits.csv"
    title = "Proposed follow-up"
    detail = "Test additional feeders and calibrated operating profiles, then rotate the reserved regions on independent days."
    if (
        extra.exists()
        and extra.stat().st_mtime_ns >= (METRICS / "paired.csv").stat().st_mtime_ns
    ):
        refits = pd.read_csv(extra).query("missing == 16 and fold > 0")
        scores = refits.loc[
            refits.center_region == "main", ["XGBoost", "PI-GMAE"]
        ].iloc[0]
        title = "Geographic refits with seed 11"
        detail = f"With the main feeder and buses 19–22 held out, main-feeder accuracy was {scores['XGBoost']:.1%} for XGBoost and {scores['PI-GMAE']:.1%} for PI-GMAE at 16 outages. The same days were reused."
    s.text(505, 351, title, 16, INK, True)
    s.paragraph(
        505,
        376,
        detail,
        407,
        14,
    )
    s.text(
        46,
        460,
        "These are local adaptations with six known trees. The original PI-GMAE paper uses a different evaluation protocol.",
        13,
        MUTED,
    )
    s.page(7, "Parameter uncertainty", "What if the assumed impedance is wrong?")
    sens = pd.read_csv(METRICS / "sensitivity.csv")
    rows = []
    for n in (10, 16):
        for scale in (0.5, 1.0, 1.5):
            scope = sens[
                (sens.missing == n) & (sens.tie_scale == scale) & (sens.pattern == 2)
            ]
            values = scope.pivot_table(
                index="model", columns="regime", values="accuracy"
            )
            rows.append(
                [
                    f"{scale:g}x",
                    str(n),
                    pct(values.loc["XGBoost", "unknown"]),
                    pct(values.loc["PI-GMAE", "unknown"]),
                    pct(values.loc["XGBoost", "known"]),
                    pct(values.loc["Minimum voltage mismatch", "unknown"]),
                ]
            )
    s.paragraph(
        46,
        122,
        "Clustered meter outages with frozen weights. Each tie has nominal R = X = 2 ohms. We changed both values together while holding load, generation, outages and noise fixed.",
        860,
        15,
    )
    s.table(
        165,
        [46, 212, 407, 542, 755, 914],
        [
            "Tie scale",
            "Lost meters",
            "XGB nominal",
            "PI-GMAE",
            "XGB updated",
            "AC nominal",
        ],
        rows,
        32,
    )
    s.paragraph(
        46,
        424,
        "Nominal uses the original network parameters even when the feeder changes. Updated gives XGBoost the new impedances for its voltage residuals. The neural topology head does not use tie impedances at inference.",
        864,
        14,
        MUTED,
    )
    s.page(8, "State estimation and scope", "What can the measurements support?")
    state = pd.read_csv(METRICS / "state.csv").query("region=='hidden' and missing>=7")
    errors = state.groupby(["missing", "pattern"]).mean(numeric_only=True)
    summary = []
    for (n, pattern), r in errors.iterrows():
        summary.append(
            [
                "Dispersed" if pattern == 1 else "Clustered",
                str(n),
                number(r.rmse_vm_pu, 5),
                number(r.rmse_angle_rad, 5),
                number(r.mae_p_pu, 5),
                number(r.mae_q_pu, 5),
            ]
        )
    s.table(
        106,
        [46, 232, 419, 601, 753, 912],
        [
            "Hidden meters",
            "Count",
            "V RMSE (p.u.)",
            "Angle RMSE (rad)",
            "P MAE (p.u.)",
            "Q MAE (p.u.)",
        ],
        summary,
        29,
    )
    s.text(
        46,
        339,
        "Adapted PI-GMAE against clean AC states. Values are means across five training runs.",
        13,
        MUTED,
    )
    ph = pd.read_csv(AUDIT / "physics.csv")
    below = int(ph.loc[ph.tree.isin(list("CDEF")), "below_0.90"].sum())
    s.paragraph(
        46,
        377,
        f"Across configurations C to F, {below:,} simulated states have a minimum voltage below 0.90 p.u. The lowest is {ph.lowest_pu.min():.3f} p.u. This synthetic stress test does not establish performance on a typical operating feeder.",
        861,
        15,
    )
    s.text(
        46,
        457,
        "Methodological reference   /   Liu et al., Electronics Letters (2026)   /   DOI 10.1049/ell2.70637",
        12,
        TEAL,
        True,
    )
    s.pdf.linkURL("https://doi.org/10.1049/ell2.70637", (46, 79, 880, 99))
    s.text(
        46,
        478,
        "Study data   /   results/study/metrics/paired.csv   ·   audit/spatial.csv   ·   audit/checkpoints.csv",
        11,
        MUTED,
    )
    s.pdf.save()


if __name__ == "__main__":
    if PILOT or SCALE != 1:
        raise ValueError("The briefing requires the nominal study.")
    build()
