# ============================================================
# generate_plots_final.py
# Draws six result figures of the thesis (Chapter 7) in their final style.
# The data are exactly those of generate_plots_v2.py --readout last_real:
# the same result files are read, nothing is recomputed.
#
#   Figure 4   fig7_1_val_loss_v3      validation loss, one row per architecture
#   Figure 5   fig7_2_lr_decay_v5      learning rate, three panels side by side
#   Figure 7   fig7_4_roc_curves_v3    ROC curves of all scorers
#   Figure 8   fig7_5_pr_curves_v3     precision-recall curves of all scorers
#   Figure 10  fig7_7_alpha_beta_v3    composite weight alpha
#   Figure 11  fig7_8_latency_v4       inference latency of the single models
#
# Figures 6 and 9 of the thesis (fig7_3_pred_performance_v2 and
# fig7_6_per_type_auc_v2) come from generate_plots_v2.py --readout last_real.
#
# usage: python generate_plots_final.py
#        reads results/last_real/ and writes PDF and PNG files to
#        results/last_real/figures/
#        optional: python generate_plots_final.py <results folder> <output folder>
# The text font is Liberation Sans, Arial or Helvetica, whichever is installed.
# ============================================================
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib import font_manager
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
MET = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results", "last_real")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(MET, "figures")
os.makedirs(OUT, exist_ok=True)
RAW = os.path.join(MET, "raw_scores.npz")
LABELS = os.path.join(MET, "event_labels.npz")

W = 6.15
_installed = {f.name for f in font_manager.fontManager.ttflist}
SANS = next((f for f in ("Liberation Sans", "Arial", "Helvetica") if f in _installed), "DejaVu Sans")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [SANS, "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": SANS,
    "mathtext.it": f"{SANS}:italic",
    "mathtext.bf": f"{SANS}:bold",
    "mathtext.sf": SANS,
    "mathtext.cal": SANS,
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "axes.titleweight": "normal",
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.title_fontsize": 9,
    "legend.framealpha": 0.95,
    "legend.edgecolor": "#cccccc",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
    "axes.linewidth": 0.7,
    "lines.linewidth": 1.4,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42,
})

# architecture colors, unchanged from the other figures of the thesis
COL = {"lstm": "#1565C0", "gru": "#2E7D32", "transformer": "#E65100",
       "autoencoder": "#6A1B9A", "joint": "#212121", "base": "#9E9E9E"}
# three clearly different colors for the three runs (Okabe-Ito palette)
RUNC = ["#0072B2", "#D55E00", "#009E73"]
DISP = {"lstm": "LSTM", "gru": "GRU", "transformer": "Transformer"}
MODELS = ["lstm", "gru", "transformer"]
EPOCH_TICKS = np.arange(0, 251, 25)


def load(name):
    with open(os.path.join(MET, name)) as f:
        return json.load(f)


def save(fig, stem, version="v3"):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{stem}_{version}.{ext}"))
    plt.close(fig)
    print(f"  saved {stem}_{version}")


def panel_name(ax, text):
    ax.text(0.99, 0.93, text, transform=ax.transAxes, ha="right", va="top",
            fontsize=10, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", lw=0.6))


# ------------------------------------------------------------ Figure 4
# One row per architecture with a shared epoch axis (ticks every 25 epochs).
def fig_val_loss():
    fig, axes = plt.subplots(3, 1, figsize=(W, 5.1), sharex=True, sharey=True)
    for ax, m in zip(axes, MODELS):
        runs = load(f"{m}_train_history.json")
        curves = [np.array(r["history"]["val_loss"]) for r in runs]
        for i, (r, v) in enumerate(zip(runs, curves)):
            ax.plot(np.arange(1, len(v) + 1), v, color=RUNC[i], lw=0.9, alpha=0.95)
            b = r["best_epoch"]
            ax.plot(b, v[b - 1], "o", ms=4.2, color=RUNC[i],
                    markeredgecolor="black", markeredgewidth=0.5, zorder=5)
        common = min(len(v) for v in curves)
        stack = np.vstack([v[:common] for v in curves])
        ax.plot(np.arange(1, common + 1), stack.mean(0), color="black", lw=1.2, zorder=4)
        panel_name(ax, DISP[m])
        ax.set_ylim(0.37, 0.55)
        ax.set_xlim(0, 250)
        ax.set_xticks(EPOCH_TICKS)
        ax.set_yticks([0.38, 0.42, 0.46, 0.50, 0.54])
    axes[-1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation loss")
    handles = [Line2D([], [], color=RUNC[0], lw=1.4, label="Run 1"),
               Line2D([], [], color=RUNC[1], lw=1.4, label="Run 2"),
               Line2D([], [], color=RUNC[2], lw=1.4, label="Run 3"),
               Line2D([], [], color="black", lw=1.4, label="Mean of the active runs"),
               Line2D([], [], ls="none", marker="o", ms=4.5, color="#BDBDBD",
                      markeredgecolor="black", markeredgewidth=0.5, label="Best epoch")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5,
               frameon=False, handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(h_pad=0.6)
    save(fig, "fig7_1_val_loss", "v3")


# ------------------------------------------------------------ Figure 5
# Three panels side by side. Each panel is as wide as its epoch range, so 25
# epochs have the same length in every panel and the tick labels every 25
# epochs do not overlap. All three lines have the same width and the same
# colors as in Figure 4: run 1 is a solid line, run 3 a lighter (faded) line
# on top of it, and run 2 a dotted line on top of both. Where runs overlap,
# the lines below stay visible through the faded line and between the dots.
LR_LW = 1.8
LR_STYLES = {0: dict(color=RUNC[0], ls="-", lw=LR_LW),
             1: dict(color=RUNC[1], ls=(0, (1, 1.6)), lw=LR_LW + 0.4, dash_capstyle="round"),
             2: dict(color=RUNC[2], ls="-", lw=LR_LW, alpha=0.45)}
LR_ORDER = [0, 2, 1]   # drawing order from bottom to top


def side_by_side(height):
    lengths = {}
    for m in MODELS:
        runs = load(f"{m}_train_history.json")
        lengths[m] = max(len(r["history"]["val_loss"]) for r in runs) + 4
    fig = plt.figure(figsize=(W, height))
    gs = fig.add_gridspec(1, 3, width_ratios=[lengths[m] for m in MODELS], wspace=0.09)
    axes = []
    for k, m in enumerate(MODELS):
        ax = fig.add_subplot(gs[0, k], sharey=axes[0] if axes else None)
        ax.set_xlim(0, lengths[m])
        ax.set_xticks(np.arange(0, lengths[m] + 1, 25))
        ax.tick_params(axis="x", labelsize=8.5)
        for lab in ax.get_xticklabels():
            lab.set_rotation(45)
            lab.set_ha("right")
            lab.set_rotation_mode("anchor")
        ax.set_title(DISP[m], fontweight="bold")
        ax.set_xlabel("Epoch")
        if k > 0:
            plt.setp(ax.get_yticklabels(), visible=False)
        axes.append(ax)
    return fig, axes


def fig_lr_decay():
    fig, axes = side_by_side(2.6)
    for ax, m in zip(axes, MODELS):
        runs = load(f"{m}_train_history.json")
        for z, i in enumerate(LR_ORDER):
            lr = runs[i]["history"]["learning_rates"]
            ax.step(np.arange(1, len(lr) + 1), lr, where="post", zorder=2 + z, **LR_STYLES[i])
        ax.set_yscale("log")
        ax.set_ylim(6e-6, 1.7e-3)
        ax.set_yticks([1e-5, 1e-4, 1e-3])
        ax.yaxis.set_major_formatter(mticker.LogFormatterMathtext())
        ax.yaxis.set_minor_locator(mticker.NullLocator())
    axes[0].set_ylabel("Learning rate")
    handles = [Line2D([], [], label=f"Run {i + 1}", **LR_STYLES[i]) for i in range(3)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=3,
               frameon=False, handlelength=2.6, columnspacing=1.8)
    save(fig, "fig7_2_lr_decay", "v5")


# ------------------------------------------------------------ Figures 7 and 8
def detection_scores():
    raw = np.load(RAW)
    sc = {"true_binary": np.load(LABELS)["event_labels"]}
    for m in MODELS:
        sc[f"{m}_confidence"] = raw[f"test_conf_{m}"].mean(0)
        sc[f"{m}_joint_recon"] = raw[f"test_err_{m}"].mean(0)
    sc["autoencoder"] = raw["test_ae"].mean(0)
    return sc


def curve_entries(sc):
    e = [("lstm_confidence", "LSTM confidence", COL["lstm"], (0, (6, 2)), 1.3),
         ("gru_confidence", "GRU confidence", COL["gru"], (0, (1.2, 1.4)), 1.7),
         ("transformer_confidence", "Transformer confidence", COL["transformer"], (0, (6, 2, 1.2, 2)), 1.3),
         ("transformer_joint_recon", "Transformer joint reconstruction", COL["joint"], "-", 1.4),
         ("autoencoder", "Dedicated autoencoder", COL["autoencoder"], "-", 2.1)]
    return [(sc[k], lab, c, ls, lw) for k, lab, c, ls, lw in e]


def unit_square(ax):
    ticks = np.round(np.arange(0, 1.0001, 0.1), 1)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_aspect("equal")


def fig_roc(sc):
    y = sc["true_binary"]
    fig, ax = plt.subplots(figsize=(W, 3.75))
    ax.plot([0, 1], [0, 1], "-", color=COL["base"], lw=0.9, label="Random (0.50)")
    for s, lab, c, ls, lw in curve_entries(sc):
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, ls=ls, color=c, lw=lw, label=f"{lab} ({auc(fpr, tpr):.4f})")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    unit_square(ax)
    ax.legend(loc="center left", bbox_to_anchor=(1.03, 0.5), title="ROC-AUC",
              handlelength=3.0)
    save(fig, "fig7_4_roc_curves")


def fig_pr(sc):
    y = sc["true_binary"]
    base = float(y.mean())
    fig, ax = plt.subplots(figsize=(W, 3.75))
    ax.axhline(base, ls="-", color=COL["base"], lw=0.9, label=f"Random ({base:.4f})")
    for s, lab, c, ls, lw in curve_entries(sc):
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, ls=ls, color=c, lw=lw,
                label=f"{lab} ({average_precision_score(y, s):.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    unit_square(ax)
    ax.legend(loc="center left", bbox_to_anchor=(1.03, 0.5), title="AUPRC",
              handlelength=3.0)
    save(fig, "fig7_5_pr_curves")


# ------------------------------------------------------------ Figure 10
def fig_alpha_beta():
    comp = load("event_level_results.json")["composite"]
    fig, ax = plt.subplots(figsize=(W, 2.9))
    for m in MODELS:
        g = comp[m]["grid_roc_auc"]
        a = sorted(float(k) for k in g)
        v = [g[str(x)] for x in a]
        ax.plot(a, v, "o-", color=COL[m], ms=3.5, lw=1.2, label=DISP[m])
        best = int(np.argmax(v))
        ax.plot(a[best], v[best], "*", ms=11, color=COL[m], markeredgecolor="black",
                markeredgewidth=0.5, zorder=5)
    star = Line2D([], [], ls="none", marker="*", ms=11, color="#BDBDBD",
                  markeredgecolor="black", markeredgewidth=0.5, label=r"Best $\alpha$ of each model")
    h, l = ax.get_legend_handles_labels()
    ax.legend(handles=h + [star], loc="upper right")
    ax.set_xlabel(r"$\alpha$ (weight of the confidence score, $\beta = 1-\alpha$)")
    ax.set_ylabel("ROC-AUC of composite score")
    ax.set_xticks([round(x, 1) for x in np.arange(0, 1.01, 0.1)])
    fig.tight_layout()
    save(fig, "fig7_7_alpha_beta")


# ------------------------------------------------------------ Figure 11
def fig_latency():
    lat = load("final_evaluation.json")["latency"]
    pred = load("final_evaluation.json")["prediction"]
    names = ["lstm", "gru", "transformer", "autoencoder"]
    labels = [f"LSTM\n({pred['lstm']['test_acc_mean']:.2f}% acc.)",
              f"GRU\n({pred['gru']['test_acc_mean']:.2f}% acc.)",
              f"Transformer\n({pred['transformer']['test_acc_mean']:.2f}% acc.)",
              f"Autoencoder\n(AUPRC {load('event_level_results.json')['scorers']['autoencoder']['auprc']:.3f})"]
    colors = [COL["lstm"], COL["gru"], COL["transformer"], COL["autoencoder"]]
    means = [lat[n]["latency_mean_ms"] for n in names]
    p95 = [lat[n]["latency_p95_ms"] for n in names]
    yy = np.arange(len(names))[::-1].astype(float)
    fig, ax = plt.subplots(figsize=(W, 3.0))
    ax.barh(yy, means, color=colors, alpha=0.85, height=0.42)
    ax.scatter(p95, yy, marker="|", s=110, color="black", lw=1.3, zorder=4)
    for yv, mv, pv, n in zip(yy, means, p95, names):
        ax.annotate(f"mean {mv:.2f} ms, p95 {pv:.2f} ms, "
                    f"{lat[n]['throughput_events_per_sec']:,.0f} events/s",
                    (0.05, yv - 0.36), fontsize=8, va="center", color="#333333")
    ax.axvline(10, color="#C62828", ls="--", lw=1.0)
    ax.annotate("10 ms bound (DR4)", (10, yy[0] + 0.35), xytext=(-3, 0),
                textcoords="offset points", ha="right", va="center", fontsize=8.5,
                color="#C62828")
    ax.set_yticks(yy)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_ylim(-0.75, len(names) - 0.4)
    ax.set_xlim(0, 10.5)
    # The bar length is the mean latency (stated in the axis label), the black
    # tick the 95th percentile (the only legend entry).
    ax.set_xlabel("Mean inference latency (ms per event, prefix of 26 events, CPU only)")
    ax.grid(axis="y", visible=False)
    handles = [Line2D([], [], ls="none", marker="|", ms=11, mew=1.3, color="black",
                      label="95th percentile")]
    ax.legend(handles=handles, loc="center right", fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig7_8_latency", "v4")


def main():
    sc = detection_scores()
    fig_val_loss()
    fig_lr_decay()
    fig_roc(sc)
    fig_pr(sc)
    fig_alpha_beta()
    fig_latency()
    print(f"Figures written to {OUT}")


if __name__ == "__main__":
    main()
