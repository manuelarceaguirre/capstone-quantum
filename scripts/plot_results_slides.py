"""
Figures for the revised results slides (see paper/results_slides_revision.md).

    python scripts/plot_results_slides.py

Writes to results/figures/:
    slide11_difficulty.png         quantum gain vs classical difficulty
    slide12_learners_by_family.png dot plot, coloured by expected / surprise / other
    slide13_highlighted_pairs.png  dot plot with classical reservoir, best SU(2) pairs highlighted

Ratio = RMSE on a quantum track / RMSE of the same learner on Track B, over shared folds, per
target and horizon (same as notebooks/03_plot_results.ipynb). Dot plots show the geometric mean
over the 12 target x horizon cells.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPO = Path(__file__).resolve().parents[1]
RAW, FIG = REPO / "results" / "raw", REPO / "results" / "figures"

LEARNERS = ["linear_svm", "linear_readout", "adaboost", "decision_tree", "xgboost",
            "sig_kernel", "lstm", "random_forest", "rnn", "gru"]
LABEL = {"linear_svm": "Linear SVR", "linear_readout": "Ridge readout", "adaboost": "AdaBoost",
         "decision_tree": "Decision tree", "xgboost": "XGBoost", "sig_kernel": "Signature kernel",
         "lstm": "LSTM", "random_forest": "Random forest", "rnn": "RNN", "gru": "GRU"}
QUANTUM = ["Q_su_pce", "Q_su_pauli", "Q_su_bitstring", "Q_su_single_bit", "Q_heisenberg_pce",
           "Q_heisenberg_pauli", "Q_heisenberg_single_bit", "Q_zz_pauli", "Q_zz_pce", "Q_zz_single_bit",
           "MCR_su_z", "MCR_su_pce", "MCR_su_pauli", "MCR_heisenberg_z", "MCR_heisenberg_pce",
           "MCR_heisenberg_pauli", "QRC_su_pce", "QRC_su_pauli", "QRC_su_single_bit",
           "QRC_heisenberg_pce", "QRC_heisenberg_pauli", "QRC_heisenberg_single_bit"]
TARGETS = ["CPIAUCSL", "INDPRO", "S&P 500", "PAYEMS"]          # easiest -> hardest
TARGET_LABEL = {"CPIAUCSL": "Consumer prices", "INDPRO": "Industrial production",
                "S&P 500": "S&P 500", "PAYEMS": "Nonfarm payrolls"}
KEYS = ["target", "horizon", "fold_id"]

# Colours. Target set checked under protan/deutan/tritan simulation: worst pair dE 10.8 (OKLab x100).
INK, INK2, MUTED, GRID = "#1a1a1a", "#4d4d4d", "#8a8a8a", "#e3e3e3"
TARGET_COLOR = {"CPIAUCSL": "#257de0", "INDPRO": "#00b894", "S&P 500": "#a0168a", "PAYEMS": "#f47230"}
HORIZON_MARKER = {1: "o", 3: "s", 6: "^"}
EXPECTED, SURPRISE, OTHER = "#257de0", "#f47230", "#b0b0b0"
HIGHLIGHT, FADED, RESERVOIR = "#257de0", "#d2d2d2", "#b8860b"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 13,
    "axes.edgecolor": "#9a9a9a", "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK, "text.color": INK,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.facecolor": "white",
})
gmean = lambda s: float(np.exp(np.log(s).mean()))


# ------------------------------------------------------------------ data
def load(model, track):
    d = pd.read_parquet(RAW / model / f"{track}.parquet",
                        columns=[*KEYS, "test_start", "error", "mse", "y_true"])
    return d[d["error"].isna()].drop(columns="error")


def build_cells():
    """One row per (model, track, target, horizon): rmse_q, rmse_b, ratio, difficulty."""
    rows = []
    for m in LEARNERS:
        b = load(m, "B").set_index(KEYS)
        b["y"] = b["y_true"].str[0]
        for t in [*QUANTUM, "CRC"]:
            q = load(m, t).set_index(KEYS)[["mse"]]
            j = q.join(b[["mse", "y"]], rsuffix="_b", how="inner").reset_index()
            g = j.groupby(["target", "horizon"]).agg(mse=("mse", "mean"), mse_b=("mse_b", "mean"), y_sd=("y", "std"))
            g = g.reset_index().assign(model=m, track=t)
            rows.append(g)
    c = pd.concat(rows, ignore_index=True)
    c["ratio"] = np.sqrt(c.mse / c.mse_b)
    c["difficulty"] = np.sqrt(c.mse_b) / c.y_sd        # classical RMSE / target std over the same months
    return c


# ------------------------------------------------------------------ slide 11
def slide11(c):
    q = c[c.track != "CRC"]
    cell = q.groupby(["model", "target", "horizon"]).agg(med=("ratio", "median"), difficulty=("difficulty", "first")).reset_index()

    fig = plt.figure(figsize=(14, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], wspace=0.32)
    ax = fig.add_subplot(gs[0])

    xlo, xhi, ylo, yhi = 0.74, 1.5, 0.64, 1.12
    ax.add_patch(plt.Rectangle((1, ylo), xhi - 1, 1 - ylo, color="#eef4fc", zorder=0, lw=0))
    ax.axhline(1, color=INK2, lw=1, zorder=1)
    ax.axvline(1, color=MUTED, lw=0.8, ls="--", zorder=1)
    for t in TARGETS:
        for h, mk in HORIZON_MARKER.items():
            s = cell[(cell.target == t) & (cell.horizon == h)]
            ax.scatter(s.difficulty, s.med, s=62, marker=mk, color=TARGET_COLOR[t], edgecolor="white", lw=0.9, zorder=3)
    ax.text(xhi - 0.01, ylo + 0.012, "Hard for classical models,\nhelped by quantum features", ha="right", va="bottom",
            fontsize=12, color="#1e5aa8", style="italic")
    ax.set(xlim=(xlo, xhi), ylim=(ylo, yhi))
    ax.set_xlabel("Classical difficulty: classical RMSE / target standard deviation\n(above 1 = worse than forecasting the average)")
    ax.set_ylabel("RMSE with quantum features / classical RMSE\n(median of 22 feature sets; below 1 = lower error)")
    ax.grid(color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)

    target_h = [Line2D([], [], marker="o", ls="", color=TARGET_COLOR[t], markersize=9, label=TARGET_LABEL[t]) for t in TARGETS]
    hor_h = [Line2D([], [], marker=mk, ls="", color=INK2, markerfacecolor="white", markersize=8, label=f"{h}-month")
             for h, mk in HORIZON_MARKER.items()]
    leg1 = ax.legend(handles=target_h, loc="upper left", bbox_to_anchor=(0.0, 0.32), fontsize=11, title="Target",
                     title_fontsize=11, alignment="left")
    ax.add_artist(leg1)
    ax.legend(handles=hor_h, loc="upper left", bbox_to_anchor=(0.34, 0.32), fontsize=11, title="Horizon",
              title_fontsize=11, alignment="left")
    ax.text(0, 1.03, "Each point: one learner, target and horizon (120 points)", transform=ax.transAxes,
            fontsize=11, color=INK2)

    # right: grouped bars
    axb = fig.add_subplot(gs[1])
    cell["quartile"] = pd.qcut(cell.difficulty, 4, labels=["Easiest 25%", "2nd quarter", "3rd quarter", "Hardest 25%"])
    groups = [("By classical difficulty", "quartile", list(cell.quartile.cat.categories), lambda k: INK2, str),
              ("By target", "target", TARGETS, lambda k: TARGET_COLOR[k], lambda k: TARGET_LABEL[k]),
              ("By horizon", "horizon", [1, 3, 6], lambda k: INK2, lambda k: f"{k}-month")]
    y, yt, yl = 0, [], []
    for title, col, keys, colr, lab in groups:
        axb.text(0.835, y - 0.15, title, fontsize=12, weight="bold", va="bottom", color=INK)
        y += 0.75
        for k in keys:
            s = cell[cell[col] == k].med
            v, n_imp = gmean(s), int((s < 1).sum())
            axb.barh(y, v - 1, left=1, height=0.62, color=colr(k), zorder=2)
            axb.text(max(v, 1) + 0.004, y, f"{v:.3f}   {n_imp}/{len(s)} improved", va="center", fontsize=10.5, color=INK2)
            yt.append(y); yl.append(lab(k)); y += 0.8
        y += 0.55
    axb.axvline(1, color=INK2, lw=1, zorder=3)
    axb.set_yticks(yt, yl, fontsize=11.5)
    axb.tick_params(axis="y", length=0)
    axb.set_ylim(y - 0.4, -0.6)
    axb.set_xlim(0.835, 1.115)
    axb.set_xlabel("Geometric mean of the point values\n(below 1 = quantum features lower error)")
    axb.spines["left"].set_visible(False)
    axb.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    axb.set_axisbelow(True)

    fig.savefig(FIG / "slide11_difficulty.png", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ dot plots
def learner_table(c):
    return c.groupby(["model", "track"]).ratio.apply(gmean).unstack()


def jitter(n, seed):
    r = np.random.default_rng(seed)
    return r.uniform(-0.2, 0.2, n)


def dot_axes(ax, order, xlim, xlabel):
    ax.set_yticks(range(len(order)), [LABEL[m] for m in order], fontsize=14)
    ax.set_ylim(len(order) - 0.5, -0.7)
    ax.set_xlim(*xlim)
    ax.axvline(1, color=INK2, lw=1.1, zorder=1)
    ax.grid(axis="x", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel, fontsize=14)


def clip_note(ax, i, vals, xmax):
    n = int((vals > xmax).sum())
    if n:
        ax.text(xmax + 0.002, i, f"{n} beyond {xmax:.2f}", va="center", fontsize=11, color=INK2, clip_on=False)


def slide12(lt):
    order = lt.loc[:, QUANTUM].median(axis=1).sort_values().index.tolist()
    family = {"linear_svm": EXPECTED, "linear_readout": EXPECTED, "adaboost": SURPRISE,
              "decision_tree": SURPRISE, "xgboost": SURPRISE}
    xmax = 1.10
    fig, ax = plt.subplots(figsize=(12.5, 6.6))
    for i, m in enumerate(order):
        v = lt.loc[m, QUANTUM].to_numpy()
        col = family.get(m, OTHER)
        ax.scatter(np.minimum(v, xmax), i + jitter(len(v), i), s=44, color=col, edgecolor="white", lw=0.7, zorder=3, clip_on=False)
        med = np.median(v)
        ax.plot([med, med], [i - 0.3, i + 0.3], color=INK, lw=3, zorder=4, solid_capstyle="butt")
        clip_note(ax, i, v, xmax)
    dot_axes(ax, order, (0.88, xmax), "RMSE relative to the same learner on classical predictors (below 1 = lower error)")

    # family brackets in the left margin
    for rows, text, col in [((0, 1), "Expected", EXPECTED), ((2, 4), "Surprise", SURPRISE)]:
        ax.annotate("", xy=(-0.205, rows[0] - 0.3), xytext=(-0.205, rows[1] + 0.3), xycoords=("axes fraction", "data"),
                    arrowprops=dict(arrowstyle="-", color=col, lw=2.5), annotation_clip=False)
        ax.text(-0.225, (rows[0] + rows[1]) / 2, text, transform=ax.get_yaxis_transform(), rotation=90,
                ha="right", va="center", fontsize=13, color=INK, weight="bold")

    handles = [Line2D([], [], marker="o", ls="", color=EXPECTED, markersize=9, label="Expected: linear readouts"),
               Line2D([], [], marker="o", ls="", color=SURPRISE, markersize=9, label="Surprise: tree models"),
               Line2D([], [], marker="o", ls="", color=OTHER, markersize=9, label="Other learners"),
               Line2D([], [], marker="|", ls="", color=INK, markersize=16, markeredgewidth=3, label="Median")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=12,
              title="Each dot: one of 22 quantum feature sets", title_fontsize=12)
    fig.savefig(FIG / "slide12_learners_by_family.png", bbox_inches="tight")
    plt.close(fig)


def slide13(lt):
    order = lt.loc[:, QUANTUM].median(axis=1).sort_values().index.tolist()
    lead = {"MCR_su_z": ("*", 230), "Q_su_pce": ("^", 95)}
    good = ["QRC_su_single_bit", "MCR_su_pce", "MCR_su_pauli"]
    xmax = 1.10
    fig, ax = plt.subplots(figsize=(12.5, 6.8))
    for i, m in enumerate(order):
        v = lt.loc[m, QUANTUM]
        jit = pd.Series(jitter(len(v), i), index=v.index)
        rest = [t for t in QUANTUM if t not in lead and t not in good]
        ax.scatter(np.minimum(v[rest], xmax), i + jit[rest], s=38, color=FADED, edgecolor="white", lw=0.6, zorder=2, clip_on=False)
        ax.scatter(np.minimum(v[good], xmax), i + jit[good], s=50, color=HIGHLIGHT, edgecolor="white", lw=0.8, zorder=4)
        for t, (mk, sz) in lead.items():
            ax.scatter(min(v[t], xmax), i + jit[t], s=sz, marker=mk, color=HIGHLIGHT, edgecolor=INK, lw=0.8, zorder=5, clip_on=False)
        med = np.median(v)
        ax.plot([med, med], [i - 0.3, i + 0.3], color=INK, lw=3, zorder=3, solid_capstyle="butt")
        ax.scatter(lt.loc[m, "CRC"], i, s=110, marker="D", color=RESERVOIR, edgecolor="white", lw=0.9, zorder=6)
        clip_note(ax, i, v.to_numpy(), xmax)
    dot_axes(ax, order, (0.87, xmax), "RMSE relative to the same learner on Track B (below 1 = lower error)")

    handles = [Line2D([], [], marker="*", ls="", color=HIGHLIGHT, markeredgecolor=INK, markersize=15,
                      label="SU(2), multi-circuit reservoir, computational basis"),
               Line2D([], [], marker="^", ls="", color=HIGHLIGHT, markeredgecolor=INK, markersize=10,
                      label="SU(2), no reservoir, PCE"),
               Line2D([], [], marker="o", ls="", color=HIGHLIGHT, markersize=9, label="Other SU(2) pairs improving 45%+ of problems"),
               Line2D([], [], marker="o", ls="", color=FADED, markersize=9, label="Other quantum feature sets"),
               Line2D([], [], marker="|", ls="", color=INK, markersize=16, markeredgewidth=3, label="Quantum median"),
               Line2D([], [], marker="D", ls="", color=RESERVOIR, markersize=9, label="Classical reservoir")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=11.5,
              columnspacing=1.4, handletextpad=0.4)
    fig.savefig(FIG / "slide13_highlighted_pairs.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    cells = build_cells()
    slide11(cells)
    lt = learner_table(cells)
    slide12(lt)
    slide13(lt)
    print("Wrote", *(FIG / f for f in ["slide11_difficulty.png", "slide12_learners_by_family.png",
                                      "slide13_highlighted_pairs.png"]), sep="\n  ")
