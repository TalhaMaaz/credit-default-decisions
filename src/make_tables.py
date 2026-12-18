"""LaTeX tables generated from the result files, so the paper cannot drift from the numbers.

Run:   cd src && ../.venv/bin/python make_tables.py
Out:   paper/tables/ablation.tex   (ablation study: components of the decision pipeline + preprocessing steps)
"""
import json

from common import RES, ROOT

OUT = ROOT / "paper" / "tables"
FULL = "bayes_1/(1+k)_on_isotonic"          # the proposed rule: 1/(1+k) on isotonic-calibrated PDs
J = lambda f: json.load(open(RES / f))  # noqa: E731

# Component ablation of the proposed decision pipeline. Each entry is (row label, model, rule key in the cost
# results). The rule key names the variant that replaces the full pipeline's rule FULL for that model; the table
# reports its extra cost per 1,000 clients relative to FULL for the same model, at k = 5 and k = 10, on both data
# sets. Available rule keys: "thr_0.5", "F1_threshold_from_train", "bayes_1/(1+k)_on_raw",
# "ROS_then_bayes_1/(1+k)", "ROS_isotonic_then_bayes" (German also: "bayes_1/(1+k)_on_platt", "refuse_all").
# Models with cost results on both data sets: "GB", "LGBM", "LR", "EBM" (EBM has no ROS variants).
COMPONENT_ABLATION = [
    # calibration removed: only visible for miscalibrated models (GB is already calibrated)
    (r"$-$ calibration (raw PDs)", "LR", "bayes_1/(1+k)_on_raw"),
    (r"$-$ calibration (raw PDs)", "LGBM", "bayes_1/(1+k)_on_raw"),
    # cost-based rule replaced by the usual alternatives
    (r"$-$ cost rule: F1 threshold", "GB", "F1_threshold_from_train"),
    (r"$-$ cost rule: threshold 0.5", "GB", "thr_0.5"),
    # resampling added (the usual imbalance remedy), without and with calibration
    (r"$+$ ROS, no calibration", "GB", "ROS_then_bayes_1/(1+k)"),
    (r"$+$ ROS, then isotonic", "GB", "ROS_isotonic_then_bayes"),
]


def sgn(x, nd):
    """Signed number with a typographic minus; values that round to zero print without a sign."""
    v = round(x, nd)
    if v == 0:
        return f"{0:.{nd}f}"
    return f"{v:+.{nd}f}".replace("-", "$-$").replace("+", "$+$")


def cost(R, m, rule, k):
    return R[m][k][rule]["cost_per_1000"]["mean"]


def component_rows():
    tw, ge = J("A3_cost.json"), J("E1_german.json")["cost"]
    rows, models = [], []
    for label, m, rule in COMPONENT_ABLATION:
        cells = []
        for R in (tw, ge):
            for k in ("5", "10"):
                if m in R and rule in R[m][k]:
                    cells.append(sgn(cost(R, m, rule, k) - cost(R, m, FULL, k), 1))
                else:
                    cells.append("--")
        rows.append(f"{label} & {m} & " + " & ".join(cells) + r" \\")
        models.append(m)
    full = []
    for m in dict.fromkeys(models):            # reference row(s): absolute cost of the full pipeline per model
        cells = [f"{cost(R, m, FULL, k):.1f}" for R in (tw, ge) for k in ("5", "10")]
        full.append(rf"\textit{{Full pipeline (cost)}} & {m} & " + " & ".join(cells) + r" \\")
    return full, rows


def preprocessing_rows():
    E = J("E4_preproc_ablation.json")
    lab = {"no_scaling": "No standardization", "raw_codes": "Undocumented codes kept"}
    rows = []
    for v in ("no_scaling", "raw_codes"):
        for m in ("LR", "KNN", "MLP", "GB"):
            if v == "raw_codes" and m == "LR":         # same result as GB (no change); one row is enough
                continue
            cells = []
            for ds in ("taiwan", "german"):
                r = E[ds].get(v, {}).get(m)
                if r is None:
                    cells += ["--", "--"]
                    continue
                star = "*" if r["t52_auc"]["p"] < 0.05 else ""
                cells += [sgn(r["delta_AUC"], 3) + star, sgn(r["delta_cost_k5"], 1)]
            if cells.count("--") < 4:
                rows.append(f"{lab[v]} & {m} & " + " & ".join(cells) + r" \\")
    return rows


def ablation_table():
    full, comp = component_rows()
    pre = preprocessing_rows()
    L = [r"\begin{table}[t]",
         r"\caption{Ablation study. Top: extra cost per 1{,}000 clients when one component is removed or replaced "
         r"(reference: the full pipeline, same model). Bottom: change in AUC and in cost at $k=5$ when a "
         r"preprocessing step is removed (* 5x2cv $p<0.05$).}",
         r"\label{tab:ablation}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.6pt}",
         r"\begin{tabular}{llrrrr}", r"\toprule",
         r" & & \multicolumn{2}{c}{Taiwan} & \multicolumn{2}{c}{German} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}"]
    if comp:
        L += [r"Variant & Model & $k=5$ & $k=10$ & $k=5$ & $k=10$ \\", r"\midrule"] + comp + [r"\midrule"]
    L += [r"Preprocessing removed & Model & $\Delta$AUC & $\Delta C_{5}$ & $\Delta$AUC & $\Delta C_{5}$ \\",
          r"\midrule"] + pre + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ablation.tex").write_text("\n".join(L) + "\n")
    print("wrote", OUT / "ablation.tex", f"({len(comp)} component rows, {len(pre)} preprocessing rows)")


if __name__ == "__main__":
    ablation_table()
