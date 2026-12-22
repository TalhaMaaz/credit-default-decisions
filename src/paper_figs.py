"""Paper figures in one consistent style (IEEE: 8 pt Times New Roman, single-column width, words on axes).

Reads the saved result files (and the cached CV predictions for the reliability curves); fits nothing.
Run:   cd src && ../.venv/bin/python paper_figs.py
Out:   paper/figures/fig_{leakage,calibration,cost,fairness}.pdf (+ .png previews in figures/)
"""
import json

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import FIG, RES, ROOT  # noqa: E402
from datasets import load  # noqa: E402
from study_ext import make_folds  # noqa: E402

PAPER = ROOT / "paper" / "figures"
COL_W = 3.45                       # IEEE single-column width (inches)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1-3 (dataviz palette)
GREY, DARK = "#9a9a9a", "#4d4d4d"
plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e3e3e3",
    "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.fontset": "stix", "figure.dpi": 150, "lines.linewidth": 1.4, "lines.markersize": 4,
})
J = lambda f: json.load(open(RES / f))  # noqa: E731


def save(fig, name):
    PAPER.mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- RQ1 leakage
def fig_leakage():
    tw, ge = J("A1_protocols.json")["results"], J("E1_german.json")["leakage"]["results"]
    models = sorted(tw["no_oversampling"], key=lambda m: tw["no_oversampling"][m]["roc_auc"]["mean"])
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.40), sharey=True)
    for ax, (ttl, R) in zip(axes, [("Taiwan (30,000 clients)", tw), ("German (1,000 applicants)", ge)]):
        ys = np.arange(len(models))
        clean = [R["no_oversampling"][m]["roc_auc"]["mean"] for m in models]
        leaky = [R["as_described"][m]["roc_auc"]["mean"] for m in models]
        ax.hlines(ys, clean, leaky, color="#c9c9c9", lw=1.6, zorder=1)
        ax.scatter(clean, ys, s=16, color=BLUE, zorder=3, label="Split first (leakage-free)")
        ax.scatter(leaky, ys, s=16, color=ORANGE, marker="s", zorder=3, label="Over-sample first (leaky)")
        ax.set_yticks(ys, models)
        ax.set_xlim(0.55, 1.0)
        ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
        ax.set_title(ttl, pad=3)
        ax.set_xlabel("Test AUC")
        ax.grid(axis="y", visible=False)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.07), handletextpad=0.2, columnspacing=1.2)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_leakage")


# ------------------------------------------------------------------------------------------- RQ3 calibration
def reliability(p, y, bins=10, min_n=30):
    idx = np.clip((p * bins).astype(int), 0, bins - 1)
    keep = [b for b in range(bins) if (idx == b).sum() >= min_n]
    return [p[idx == b].mean() for b in keep], [y[idx == b].mean() for b in keep]


def fig_calibration():
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.38), sharey=True)
    for ax, dname, cache, min_n in [(axes[0], "taiwan", "A_cv_preds.joblib", 50),
                                    (axes[1], "german", "E_cv_german.joblib", 20)]:
        d = load(dname)
        y, F = d["y"], make_folds(d)
        P = joblib.load(RES / cache)
        yy = np.concatenate([y[F[f][1]] for f in range(len(F))])
        for key, cal, col, mk, lab in [("GB", "raw", BLUE, "o", "Real class balance"),
                                       ("GB+ROS", "raw", ORANGE, "s", "Over-sampled"),
                                       ("GB+ROS", "isotonic", AQUA, "^", "Over-sampled + isotonic")]:
            pp = np.concatenate([P[(f, key)][0][cal] for f in range(len(F))])
            x_, y_ = reliability(pp, yy, min_n=min_n)
            ax.plot(x_, y_, marker=mk, ms=3, color=col, label=lab, lw=1.2)
        ax.plot([0, 1], [0, 1], color=DARK, ls=(0, (3, 2)), lw=0.7, label="Perfect calibration")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted probability of default",
               title="Taiwan" if dname == "taiwan" else "German")
        ax.set_aspect("equal")
    axes[0].set_ylabel("Observed default rate")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.0), handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.79))
    save(fig, "fig_calibration")


# --------------------------------------------------------------------------------------------- RQ4 decisions
def fig_cost():
    tw, ge = J("A3_cost.json")["GB"], J("E1_german.json")["cost"]["GB"]
    KS = ["1", "2", "3", "5", "10"]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.26), sharey=True)
    rules = [("thr_0.5", "Fixed threshold 0.5", GREY, "o"), ("F1_threshold_from_train", "F1-optimal threshold", ORANGE, "s"),
             ("paper_threshold", "Published threshold 0.27", BLUE, "D")]
    for ax, (ttl, R) in zip(axes, [("Taiwan", tw), ("German", ge)]):
        base = np.array([R[k]["bayes_1/(1+k)_on_isotonic"]["cost_per_1000"]["mean"] for k in KS])
        xs = np.arange(len(KS))
        for rn, lab, col, mk in rules:
            if rn not in R[KS[0]]:
                continue
            c = np.array([R[k][rn]["cost_per_1000"]["mean"] for k in KS])
            ax.plot(xs, 100 * (c / base - 1), marker=mk, ms=3, color=col, label=lab, lw=1.2)
        ax.axhline(0, color=DARK, lw=0.7)
        ax.set_xticks(xs, KS)
        ax.set(xlabel="Cost ratio k", title=ttl)
    axes[0].set_ylabel("Extra cost (%)")
    axes[0].set_yticks([0, 50, 100, 150])
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.0), handletextpad=0.3, columnspacing=0.9)
    fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.9))
    save(fig, "fig_cost")


# ---------------------------------------------------------------------------------------------- RQ5 fairness
def fig_fairness():
    """Cost-EOD frontier for age below 25 (D30): CFT and B7 curves over eps = 0.01..0.10, other rules as points."""
    R1, R7 = J("R1_review_checks.json")["R1_permutation"], J("R7_b7_frontier.json")["frontier"]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.40))
    for ax, (ttl, ds) in zip(axes, [("Taiwan, age below 25", "taiwan"), ("German, age below 25", "german")]):
        r1, fr = R1[ds]["AGE<25"], R7[ds]["AGE<25"]
        ax.axvspan(0, r1["B5"]["null_p95"], color="#e6e6e6", lw=0, zorder=0, label="Below noise floor")
        for name, lab, col, mk in (("B7", r"B7, $\varepsilon$ = 0.01 to 0.10", ORANGE, "^"),
                                   ("CFT", r"CFT, $\varepsilon$ = 0.01 to 0.10", BLUE, "o")):
            e = sorted(fr[name], key=float)          # one marker per budget; no line (test EOD is not monotone)
            ax.scatter([fr[name][x]["EOD"] for x in e], [fr[name][x]["extra_cost_vs_B5"] for x in e], s=9,
                       color=col, marker=mk, label=lab, zorder=2, linewidth=0)
        for key, lab, col, mk in (("Aware", "Aware, one threshold", GREY, "o"),
                                  ("B5", "Unaware, one threshold", DARK, "s"),
                                  ("Fairlearn", "B6: Fairlearn", AQUA, "D")):
            ax.scatter(r1[key]["EOD"], r1[key]["extra_cost_vs_B5"], s=22, color=col, marker=mk, label=lab, zorder=3,
                       edgecolor="white", linewidth=0.5)
        ax.set(xlabel="Equalised-odds difference", title=ttl)
        ax.set_xlim(0, None)
    axes[0].set_ylabel("Extra cost per 1,000")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.0), handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.79))
    save(fig, "fig_fairness")


if __name__ == "__main__":
    fig_leakage()
    fig_calibration()
    fig_cost()
    fig_fairness()
    print("figures written to", PAPER)
