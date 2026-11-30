"""Figures and table bodies of the paper's results section, from the committed run data (G06.3, G06.5, G06.9; S-10, S-14).

    python tools/make_paper_figures.py            # reads experiments/nova_2026-11-28_gap33, writes paper/figures, paper/tables

Source: the GAP-33 round (plan docs/plans/GAP-33_shared_sensor_attention_agent.md), final checkpoints,
seeds 1, 2, 3, 100 evaluation episodes per fleet size and airspace. Reporting rules of D-035: safety metrics
and return per agent side by side; QMIX = the model trained at the evaluated size for n in {3, 6, 9} and the
n = 9 model for n in {10, 20, 50}; all three QMIX models in the appendix table. Every value is the mean and
the sample standard deviation over the three seeds of the per-seed episode means. Run IDs: runs_index.csv.

Writes
    paper/figures/learning_curves.pdf     in-training evaluation at n = 3, 6, 9 (return, conflict-free rate, LoS rate)
    paper/figures/zero_shot_scaling.pdf   final checkpoints against the evaluation fleet size, both airspaces
    paper/figures/training_loss.pdf       TD loss during training
    paper/figures/architecture.pdf        diagram of the agent network and the mixer (no data)
    paper/tables/tab_*.tex                tabular environments that the paper \\input s
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EVAL_N = (3, 6, 9, 10, 20, 50)
TRAIN_N = (3, 6, 9)
# folder -> (label, colour, marker, line style). Colour follows the method; marker and line style repeat it.
METHODS = {
    "ATT-QMIX": ("GNN-QMIX (proposed)", "#2a78d6", "o", "-"),
    "QMIX": ("QMIX", "#eb6834", "s", "--"),
    "VDN": ("VDN", "#1baf7a", "^", "-."),
    "IQL": ("IQL", "#eda100", "D", ":"),
    "ATT-VDN": ("Attention agent + VDN sum", "#e87ba4", "v", (0, (5, 1))),
}
ORDER = ("ATT-QMIX", "ATT-VDN", "VDN", "IQL", "QMIX")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
HIGHER_IS_BETTER = {"ep_return_per_agent": True, "conflict_free": True, "min_sep_nm": True, "los_rate": False,
                    "los_events_per_agent": False, "mean_abs_drift_deg": False}


def load(exp: Path):
    zs, curves = [], []
    for sub in ("run_data", "reference_nov27_gcn"):
        for cfg in sorted(glob.glob(str(exp / sub / "*" / "*" / "config.json"))):
            run = Path(cfg).parent
            folder = run.parent.name
            z = pd.read_csv(run / "eval_zero_shot.csv")
            assert (z["status"] == "ok").all(), run
            z["folder"], z["train_n"] = folder, z["train_n"].astype(str)
            zs.append(z)
            m = pd.read_csv(run / "metrics.csv")
            m["folder"], m["seed"], m["train_n"] = folder, int(z["seed"].iloc[0]), str(z["train_n"].iloc[0])
            curves.append(m)
    return pd.concat(zs, ignore_index=True), pd.concat(curves, ignore_index=True)


def aggregate(z: pd.DataFrame) -> pd.DataFrame:
    """mean and sd over seeds of the per-seed episode means; index (folder, train_n, airspace, eval_n)."""
    metrics = [c for c in z.columns if c in HIGHER_IS_BETTER or c == "ep_length"]
    per_seed = z.groupby(["folder", "train_n", "airspace", "eval_n", "seed"])[metrics].mean()
    assert (per_seed.groupby(level=[0, 1, 2, 3]).size() == 3).all(), "every cell needs seeds 1, 2, 3"
    return per_seed.groupby(level=[0, 1, 2, 3]).agg(["mean", "std"])


def cell(agg, folder, airspace, n, metric, qmix_model=None):
    """(mean, sd) with the D-035 rule for QMIX unless a model is named."""
    if folder == "QMIX":
        train_n = str(qmix_model or (n if n in TRAIN_N else 9))
    else:
        train_n = "3-6-9"
    row = agg.loc[(folder, train_n, airspace, n)]
    return float(row[(metric, "mean")]), float(row[(metric, "std")])


# ------------------------------------------------------------------ figures

def style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=7, length=2)


def legend(fig, handles, ncol=5, y=1.0):
    fig.legend(handles=handles, loc="upper center", ncol=ncol, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, y), handlelength=2.6, columnspacing=1.4)


def learning_curves(curves, out: Path, smooth: int = 5):
    rows = (("ep_return_per_agent", "Return per agent"), ("conflict_free", "Conflict-free episode rate"),
            ("los_rate", r"LoS rate ($\times 10^{-3}$)"))
    ev = curves[curves["split"] == "eval"]
    fig, axes = plt.subplots(len(rows), 3, figsize=(6.5, 5.4), sharex=True)
    handles = []
    for r, (metric, ylabel) in enumerate(rows):
        for c, n in enumerate(TRAIN_N):
            ax = axes[r, c]
            for folder in ORDER:
                label, color, marker, ls = METHODS[folder]
                d = ev[(ev["folder"] == folder) & (ev["metric"] == metric) & (ev["n_agents"] == n)]
                if folder == "QMIX":
                    d = d[d["train_n"] == str(n)]
                wide = d.pivot_table(index="step", columns="seed", values="value").sort_index()
                assert wide.shape[1] == 3, (folder, n, wide.shape)
                wide = wide.rolling(smooth, min_periods=1).mean() * (1e3 if metric == "los_rate" else 1.0)
                mean, sd = wide.mean(axis=1), wide.std(axis=1)
                x = wide.index / 1e6
                ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.15, linewidth=0)
                (line,) = ax.plot(x, mean, color=color, linestyle=ls, linewidth=1.4, label=label,
                                  marker=marker, markevery=20, markersize=3.5)
                if r == 0 and c == 0:
                    handles.append(line)
            style(ax)
            if r == 0:
                ax.set_title(f"$n = {n}$", fontsize=8.5, color=INK)
                ax.set_ylim(-12, 0)
            if metric == "conflict_free":
                ax.set_ylim(0, 1.02)
            if metric == "los_rate":
                ax.set_ylim(0, 8)
            if c == 0:
                ax.set_ylabel(ylabel, fontsize=7.5, color=INK)
    fig.supxlabel("Environment steps per fleet size (millions)", fontsize=7.5, color=INK, y=0.01)
    legend(fig, handles, ncol=3, y=1.0)
    fig.tight_layout(rect=(0, 0.015, 1, 0.93), h_pad=0.6, w_pad=0.8)
    fig.savefig(out)
    plt.close(fig)


def zero_shot(agg, out: Path):
    cols = (("ep_return_per_agent", "Return per agent"), ("conflict_free", "Conflict-free episode rate"),
            ("los_rate", r"LoS rate ($\times 10^{-3}$)"))
    air = (("fixed", "Fixed airspace (density rises with $n$)"), ("density", "Constant-density airspace"))
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.3))
    handles = []
    xs = np.arange(len(EVAL_N))
    for r, (airspace, title) in enumerate(air):
        for c, (metric, ylabel) in enumerate(cols):
            ax = axes[r, c]
            ax.axvspan(-0.3, 2.3, color="#f1f0ec", linewidth=0)
            scale = 1e3 if metric == "los_rate" else 1.0
            for folder in ORDER:
                label, color, marker, ls = METHODS[folder]
                vals = [cell(agg, folder, airspace, n, metric) for n in EVAL_N]
                mean = np.array([v[0] for v in vals]) * scale
                sd = np.array([v[1] for v in vals]) * scale
                h = ax.errorbar(xs, mean, yerr=sd, color=color, linestyle=ls, linewidth=1.4, marker=marker,
                                markersize=4.5, markeredgecolor="white", markeredgewidth=0.6, capsize=2,
                                elinewidth=0.8, label=label)
                if r == 0 and c == 0:
                    handles.append(h)
            style(ax)
            ax.set_xticks(xs)
            ax.set_xticklabels([str(n) for n in EVAL_N])
            if metric == "ep_return_per_agent":
                ax.set_yscale("symlog", linthresh=1)  # returns span -0.5 to -100
                ax.set_ylim(-150, -0.3)
                ax.set_yticks([-100, -30, -10, -3, -1])
                ax.set_yticklabels(["\u2212100", "\u221230", "\u221210", "\u22123", "\u22121"])
                ax.minorticks_off()
            ax.set_ylabel(ylabel, fontsize=7.5, color=INK)
            if c == 1:
                ax.set_title(title, fontsize=8.5, color=INK)
            if r == 1:
                ax.set_xlabel("Evaluation fleet size $n$", fontsize=7.5, color=INK)
            if r == 0 and c == 0:
                ax.text(1.0, 0.04, "training sizes", transform=ax.get_xaxis_transform(), ha="center",
                        fontsize=6.5, color=MUTED)
    legend(fig, handles, ncol=3, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=0.8, w_pad=0.8)
    fig.savefig(out)
    plt.close(fig)


def training_loss(curves, out: Path, smooth: int = 25):
    d = curves[(curves["split"] == "train") & (curves["metric"] == "loss")]
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    handles = []
    for folder in ORDER:
        label, color, marker, ls = METHODS[folder]
        x = d[d["folder"] == folder]
        if folder == "QMIX":
            x = x[x["train_n"] == "9"]
            label = "QMIX (model trained at $n = 9$)"
        wide = x.pivot_table(index="step", columns="seed", values="value").sort_index()
        assert wide.shape[1] == 3, (folder, wide.shape)
        wide = wide.rolling(smooth, min_periods=1).mean()
        mean = wide.mean(axis=1)
        ax.fill_between(wide.index / 1e6, wide.min(axis=1), wide.max(axis=1), color=color, alpha=0.15, linewidth=0)
        (line,) = ax.plot(wide.index / 1e6, mean, color=color, linestyle=ls, linewidth=1.4, label=label)
        handles.append(line)
    ax.set_yscale("log")
    style(ax)
    ax.set_xlabel("Environment steps per fleet size (millions)", fontsize=7.5, color=INK)
    ax.set_ylabel("TD loss", fontsize=7.5, color=INK)
    ax.legend(handles=handles, frameon=False, fontsize=6.8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# ------------------------------------------------------------------ architecture diagram

def architecture(out: Path):
    """Fig. architecture: (a) attention agent on the sensor-radius observation graph, (b) GAT mixer, training only.

    Follows algorithms/gnn_qmix/networks.py (AttentionAgent, GATMixer) and train.py (_td_terms): the agent
    embedding reaches the mixer without gradient, and the mixer is not used at execution.
    """
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

    blue, grey, soft, edge = "#2a78d6", "#8a8985", "#f1f0ec", "#52514e"
    fig, ax = plt.subplots(figsize=(6.5, 3.75))
    ax.set_xlim(0, 130)
    ax.set_ylim(0, 75)
    ax.set_aspect("equal")
    ax.axis("off")

    def box(x, y, w, h, text, fc="white", fs=6.4, bold_first=True):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.2", linewidth=0.8,
                                    edgecolor=edge, facecolor=fc))
        lines = text.split("\n")
        n = len(lines)
        for k, line in enumerate(lines):
            ax.text(x + w / 2, y + h / 2 + (n - 1) * 1.55 - k * 3.1, line, ha="center", va="center", fontsize=fs,
                    color=INK, fontweight="bold" if (bold_first and k == 0) else "normal")

    def arrow(p0, p1, color=edge, ls="-", rad=0.0):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7, linewidth=0.9, color=color,
                                     linestyle=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))

    # panel backgrounds
    ax.add_patch(FancyBboxPatch((1, 41), 128, 32, boxstyle="round,pad=0.2,rounding_size=1.5", linewidth=0,
                                facecolor=soft))
    ax.add_patch(FancyBboxPatch((1, 1), 128, 35, boxstyle="round,pad=0.2,rounding_size=1.5", linewidth=0,
                                facecolor=soft))
    ax.text(3, 70.3, "(a) Agent network: shared by all vehicles, runs on each vehicle's own observation graph",
            fontsize=7, fontweight="bold", color=INK, va="center")
    ax.text(3, 33.2, "(b) Mixer: used in training only; no layer depends on the number of vehicles $n$",
            fontsize=7, fontweight="bold", color=INK, va="center")

    # (a) observation graph
    cx, cy, rad = 15, 54.5, 10.5
    ax.add_patch(Circle((cx, cy), rad, fill=False, linestyle=(0, (3, 2)), linewidth=0.8, edgecolor=edge))
    inside = [(8.5, 59.5), (20.5, 61), (22, 51), (10, 48.5), (15.5, 46.5)]
    outside = [(28.5, 63.5), (3.5, 64.5), (29, 46)]
    for (x, y) in inside:
        ax.plot([cx, x], [cy, y], color=grey, linewidth=0.9, zorder=1)
        ax.add_patch(Circle((x, y), 1.25, facecolor=grey, edgecolor="white", linewidth=0.6, zorder=2))
    for (x, y) in outside:
        ax.add_patch(Circle((x, y), 1.25, facecolor="white", edgecolor=grey, linewidth=0.8, zorder=2))
    ax.add_patch(Circle((cx, cy), 1.6, facecolor=blue, edgecolor="white", linewidth=0.6, zorder=3))
    ax.text(cx + 2.2, cy + 1.6, "$i$", fontsize=7, color=INK)
    ax.text(cx + 6.2, cy + rad - 0.4, r"$r_{\mathrm{detect}}$", fontsize=6.4, color=edge)
    ax.text(cx + 1.5, 42.4, r"graph $G_i$: every vehicle in range", fontsize=6, color=edge, ha="center")

    box(33, 49, 21, 12, "Embed\nown $s_i \\rightarrow x_i$\nsensed $r_{ij} \\rightarrow x_{ij}$")
    box(59, 49, 24, 12, "Attention\nlearned weights $\\alpha_{ij}$,\n$c_i=\\sum_{j}\\alpha_{ij}W_v x_{ij}$")
    box(88, 49, 20, 12, "Combine\n$h_i = \\mathrm{ReLU}($\n$W_o[x_i \\Vert c_i])$")
    box(113, 51, 13, 8, "$\\mathrm{MLP}_Q$", bold_first=False, fs=7)
    arrow((27, 55), (33, 55))
    arrow((54, 55), (59, 55))
    arrow((83, 55), (88, 55))
    arrow((108, 55), (113, 55))
    ax.text(119.5, 66.3, "$Q_i(o_i,\\cdot)$", fontsize=7, color=INK, ha="center")
    arrow((119.5, 59.2), (119.5, 64.6))
    ax.text(117, 44.6, "execution: $a_i=\\mathrm{argmax}_a\\, Q_i(o_i,a)$", fontsize=6, color=edge, ha="right")

    # (b) mixer
    box(3, 18.5, 19.5, 8, "State $\\mathbf{S}$\none row per vehicle", fc="white")
    box(27, 15, 24, 14, "GAT over the\nagent graph\nnodes $[\\mathbf{S}_i \\Vert h_i] \\rightarrow g_i$")
    box(57, 20.5, 27, 9.5, "Weight row per vehicle\n$\\mathbf{W}_{1,i} = |\\mathrm{Linear}(g_i)|$")
    box(57, 5, 27, 12, "Fixed-size readout\n$p=[\\mathrm{mean}_i\\, g_i \\Vert \\max_i g_i]$\n$\\mathbf{b}_1,\\ \\mathbf{W}_2=|\\cdot|,\\ b_2$")
    box(90, 9, 26, 18, "Monotonic mixing\n$Q_{\\mathrm{tot}}=\\mathrm{ELU}(\\mathrm{mean}_i\\,Q_i\\mathbf{W}_{1,i}$\n$+\\,\\mathbf{b}_1)\\cdot\\mathbf{W}_2+b_2$")
    box(120.5, 14, 8, 8, "TD\nloss", fs=6.4)
    arrow((22.7, 22.5), (27, 22.5))
    arrow((51, 25), (57, 25))
    arrow((51, 18.5), (57, 13.5))
    arrow((84, 25), (90, 22))
    arrow((84, 11), (90, 14))
    arrow((116, 18), (120.5, 18))
    # h_i from the agent to the mixer (no gradient), Q_i of the chosen action to the mixing function
    ax.plot([98, 98], [49, 38.6], color=blue, linewidth=0.9, linestyle=(0, (3, 2)))
    ax.plot([98, 39], [38.6, 38.6], color=blue, linewidth=0.9, linestyle=(0, (3, 2)))
    arrow((39, 38.6), (39, 29.3), color=blue, ls=(0, (3, 2)))
    ax.text(68, 39.7, "$h_1,\\dots,h_n$ (no gradient)", fontsize=6.2, color=blue, ha="center")
    ax.plot([119.5, 119.5], [51, 38.6], color=edge, linewidth=0.9)
    ax.plot([119.5, 106], [38.6, 38.6], color=edge, linewidth=0.9)
    arrow((106, 38.6), (106, 27.3))
    ax.text(107.3, 30.2, "chosen $Q_i(o_i,a_i)$, all $i$", fontsize=6.2, color=INK, ha="left")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    fig.savefig(out)
    plt.close(fig)


# ------------------------------------------------------------------ tables

FMT = {"ep_return_per_agent": (1.0, 2), "conflict_free": (1.0, 2), "los_rate": (1e3, 2),
       "los_events_per_agent": (1.0, 2), "min_sep_nm": (1.0, 2), "mean_abs_drift_deg": (1.0, 1), "ep_length": (1.0, 0)}


def fmt(mean, sd, metric, bold=False):
    scale, dec = FMT[metric]
    body = f"${mean * scale:.{dec}f} \\pm {sd * scale:.{dec}f}$"
    return f"\\boldmath{body}" if bold else body


def best_of(values, metric):
    scale, dec = FMT[metric]
    rounded = [round(v[0] * scale, dec) for v in values]
    target = max(rounded) if HIGHER_IS_BETTER[metric] else min(rounded)
    return [r == target for r in rounded]


HEADER = "% Generated by tools/make_paper_figures.py from experiments/nova_2026-11-28_gap33 (run IDs: runs_index.csv). Do not edit.\n"


def tab_main(agg) -> str:
    metrics = ("ep_return_per_agent", "conflict_free", "los_rate", "min_sep_nm", "mean_abs_drift_deg")
    names = {"ATT-QMIX": "GNN-QMIX", "ATT-VDN": "Attn. + VDN", "VDN": "VDN", "IQL": "IQL", "QMIX": "QMIX"}
    rows_of = ("ATT-QMIX", "QMIX", "VDN", "IQL")
    out = [HEADER, "\\begin{tabular}{llccccc}", "\\hline",
           "$n$ & Method & Return per agent & Conflict-free rate & LoS rate, $10^{-3}$ & Min. separation, NM & Mean abs. drift, deg \\\\",
           "\\hline"]
    for n in TRAIN_N:
        vals = {m: [cell(agg, f, "fixed", n, m) for f in rows_of] for m in metrics}
        best = {m: best_of(vals[m], m) for m in metrics}
        for i, f in enumerate(rows_of):
            cells = " & ".join(fmt(*vals[m][i], m, best[m][i]) for m in metrics)
            out.append(f"{n} & {names[f]} & {cells} \\\\")
        out.append("\\hline")
    out.append("\\end{tabular}")
    return "\n".join(out) + "\n"


def tab_zero_shot(agg, airspace) -> str:
    metrics = (("ep_return_per_agent", "Return per agent"), ("conflict_free", "Conflict-free rate"),
               ("los_rate", "LoS rate, $10^{-3}$"), ("los_events_per_agent", "LoS events per agent"),
               ("mean_abs_drift_deg", "Mean abs. drift, deg"))
    rows_of = (("ATT-QMIX", "GNN-QMIX"), ("QMIX", "QMIX"), ("VDN", "VDN"), ("IQL", "IQL"))
    out = [HEADER, "\\begin{tabular}{llcccccc}", "\\hline",
           " & & \\multicolumn{3}{c}{Training sizes} & \\multicolumn{3}{c}{Unseen sizes} \\\\",
           "Metric & Method & $n=3$ & $n=6$ & $n=9$ & $n=10$ & $n=20$ & $n=50$ \\\\", "\\hline"]
    for metric, label in metrics:
        vals = {f: [cell(agg, f, airspace, n, metric) for n in EVAL_N] for f, _ in rows_of}
        best = [best_of([vals[f][j] for f, _ in rows_of], metric) for j in range(len(EVAL_N))]
        for i, (f, name) in enumerate(rows_of):
            cells = " & ".join(fmt(*vals[f][j], metric, best[j][i]) for j in range(len(EVAL_N)))
            out.append(f"{label if i == 0 else ''} & {name} & {cells} \\\\")
        out.append("\\hline")
    out.append("\\end{tabular}")
    return "\n".join(out) + "\n"


def tab_ablation(agg) -> str:
    rows_of = (("ATT-QMIX", "Attention + GAT mixer"), ("ATT-VDN", "Attention + VDN sum"),
               ("GNNQMIX-B", "GCN + GAT mixer"), ("ABL-VDN-GCN", "GCN + VDN sum"))
    cols = [(9, "ep_return_per_agent"), (9, "conflict_free"), (9, "los_rate"), (20, "ep_return_per_agent"),
            (20, "los_rate"), (50, "ep_return_per_agent"), (50, "los_rate")]
    out = [HEADER, "\\begin{tabular}{lccccccc}", "\\hline",
           " & \\multicolumn{3}{c}{$n=9$ (training size)} & \\multicolumn{2}{c}{$n=20$ (unseen)} & \\multicolumn{2}{c}{$n=50$ (unseen)} \\\\",
           "Agent + mixer & Return & Conf.-free & LoS & Return & LoS & Return & LoS \\\\",
           "\\hline"]
    vals = {f: [cell(agg, f, "fixed", n, m) for n, m in cols] for f, _ in rows_of}
    best = [best_of([vals[f][j] for f, _ in rows_of], cols[j][1]) for j in range(len(cols))]
    for i, (f, name) in enumerate(rows_of):
        out.append(f"{name} & " + " & ".join(fmt(*vals[f][j], cols[j][1], best[j][i]) for j in range(len(cols))) + " \\\\")
    out += ["\\hline", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def tab_qmix_all(agg) -> str:
    metrics = (("ep_return_per_agent", "Return per agent"), ("conflict_free", "Conflict-free rate"),
               ("los_rate", "LoS rate, $10^{-3}$"))
    out = [HEADER, "\\begin{tabular}{llcccccc}", "\\hline",
           "Metric & QMIX model & $n=3$ & $n=6$ & $n=9$ & $n=10$ & $n=20$ & $n=50$ \\\\", "\\hline"]
    for metric, label in metrics:
        for i, model in enumerate(TRAIN_N):
            cells = " & ".join(fmt(*cell(agg, "QMIX", "fixed", n, metric, qmix_model=model), metric) for n in EVAL_N)
            out.append(f"{label if i == 0 else ''} & trained at $n={model}$ & {cells} \\\\")
        out.append("\\hline")
    out.append("\\end{tabular}")
    return "\n".join(out) + "\n"


def tab_episode(agg) -> str:
    metrics = (("ep_length", "Episode length, steps"), ("mean_abs_drift_deg", "Mean abs. drift, deg"))
    rows_of = (("ATT-QMIX", "GNN-QMIX"), ("ATT-VDN", "Attention agent + VDN sum"), ("QMIX", "QMIX"), ("VDN", "VDN"), ("IQL", "IQL"))
    out = [HEADER, "\\begin{tabular}{llcccccc}", "\\hline",
           "Metric & Method & $n=3$ & $n=6$ & $n=9$ & $n=10$ & $n=20$ & $n=50$ \\\\", "\\hline"]
    for metric, label in metrics:
        for i, (f, name) in enumerate(rows_of):
            cells = " & ".join(fmt(*cell(agg, f, "fixed", n, metric), metric) for n in EVAL_N)
            out.append(f"{label if i == 0 else ''} & {name} & {cells} \\\\")
        out.append("\\hline")
    out.append("\\end{tabular}")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default=str(ROOT / "experiments" / "nova_2026-11-28_gap33"))
    ap.add_argument("--figures", default=str(ROOT / "paper" / "figures"))
    ap.add_argument("--tables", default=str(ROOT / "paper" / "tables"))
    ap.add_argument("--png", default="", help="also write PNG copies of the figures to this directory")
    a = ap.parse_args()
    z, curves = load(Path(a.exp))
    agg = aggregate(z)
    figs, tabs = Path(a.figures), Path(a.tables)
    figs.mkdir(parents=True, exist_ok=True)
    tabs.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.linewidth": 0.6, "text.color": INK,
                         "font.family": "serif", "mathtext.fontset": "dejavuserif"})
    targets = [figs] + ([Path(a.png)] if a.png else [])
    for d in targets:
        ext = "pdf" if d == figs else "png"
        if ext == "png":
            plt.rcParams["savefig.dpi"] = 170
        learning_curves(curves, d / f"learning_curves.{ext}")
        zero_shot(agg, d / f"zero_shot_scaling.{ext}")
        training_loss(curves, d / f"training_loss.{ext}")
        architecture(d / f"architecture.{ext}")
    for name, text in (("tab_main", tab_main(agg)), ("tab_zero_shot_fixed", tab_zero_shot(agg, "fixed")),
                       ("tab_zero_shot_density", tab_zero_shot(agg, "density")), ("tab_ablation", tab_ablation(agg)),
                       ("tab_qmix_all", tab_qmix_all(agg)), ("tab_episode", tab_episode(agg))):
        (tabs / f"{name}.tex").write_text(text)
    print(f"wrote 4 figures to {figs} and 6 tables to {tabs}")


if __name__ == "__main__":
    main()
