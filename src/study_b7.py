"""B7 and the cost-EOD frontier, requested by the external review (DECISIONS.md D30). Cached predictions only.

Run:   cd src && ../.venv/bin/python study_b7.py      (a few minutes; needs results/A_cv_preds.joblib, E_cv_german.joblib
                                                       and results/R1_review_checks.json for the B5 noise floor)
Output: results/R7_b7_frontier.json

B7 cost-weighted randomized equalized odds: Hardt et al.'s post-processing LP with the lender's cost as the objective.
   For each group the candidate points are the same thresholds CFT searches (41 quantiles + 1/(1+k), plus "refuse all"
   and "accept all"); the LP mixes them, w_aj >= 0 with sum_j w_aj = 1, and minimises sum_a sum_j w_aj (k FN_aj + FP_aj)
   on the OOF predictions subject to |TPR_a - TPR_b| <= eps and |FPR_a - FPR_b| <= eps. Because every deterministic
   rule on this grid is a feasible point of the LP, its training cost is a lower bound for CFT's. On the test fold a
   client of group a is refused with probability sum_j w_aj 1[p >= t_aj] (sampled, random_state SEED + f, as for
   Fairlearn).
Frontier: CFT and B7 for eps = 0.01, ..., 0.10 at k = 5, every protected attribute, unaware GB with isotonic PDs.
Permutation test (as R1) for B7 at eps = 0.05 and 0.02.
"""
import itertools

import joblib
import numpy as np
from scipy.optimize import linprog

import decide as D
from common import RES, SEED, save_json
from datasets import load
from study_rev import CACHE, K, compare, folds, perm_test

EPS_GRID = [round(0.01 * i, 2) for i in range(1, 11)]


def group_points(p, y, g, k, n_grid=41):
    """Per group: thresholds, cost counts (k FN + FP), TPR and FPR; same grid as decide.fair_cost_thresholds
    plus the two trivial rules (refuse all: t = -inf, accept all: t = +inf)."""
    out = {}
    for gr in sorted(np.unique(g)):
        m = g == gr
        pg, yg = p[m], y[m]
        ts = np.concatenate([[-np.inf], D._grid(pg, n_grid, extra=[D.bayes_threshold(k)]), [np.inf]])
        flag = pg[None, :] >= ts[:, None]
        pos, neg = max((yg == 1).sum(), 1), max((yg == 0).sum(), 1)
        fn, fp = (~flag & (yg == 1)).sum(1), (flag & (yg == 0)).sum(1)
        out[gr] = (ts, k * fn + fp, 1 - fn / pos, fp / neg)
    return out


def b7_fit(p, y, g, k, eps):
    """Solve the LP; returns ({group: (thresholds, weights)}, training cost per 1,000)."""
    pts = group_points(p, y, g, k)
    groups = list(pts)
    sizes = [len(pts[gr][0]) for gr in groups]
    off = np.concatenate([[0], np.cumsum(sizes)])
    nv = off[-1]
    c = np.concatenate([pts[gr][1] for gr in groups]).astype(float)
    A_eq = np.zeros((len(groups), nv))
    for j in range(len(groups)):
        A_eq[j, off[j]:off[j + 1]] = 1
    rows = []
    for a, b in itertools.permutations(range(len(groups)), 2):
        for r in (2, 3):                                       # TPR, FPR
            row = np.zeros(nv)
            row[off[a]:off[a + 1]] = pts[groups[a]][r]
            row[off[b]:off[b + 1]] -= pts[groups[b]][r]
            rows.append(row)
    res = linprog(c, A_ub=np.array(rows), b_ub=np.full(len(rows), eps), A_eq=A_eq, b_eq=np.ones(len(groups)),
                  bounds=(0, None), method="highs")
    assert res.status == 0, res.message
    w = np.clip(res.x, 0, None)
    sol = {gr: (pts[gr][0], w[off[j]:off[j + 1]] / w[off[j]:off[j + 1]].sum()) for j, gr in enumerate(groups)}
    return sol, 1000.0 * float(res.fun) / len(y)


def b7_apply(p, g, sol, rng):
    prob = np.zeros(len(p))
    for gr, (ts, w) in sol.items():
        m = g == gr
        prob[m] = ((p[m][:, None] >= ts[None, :]) * w[None, :]).sum(1)
    return rng.random(len(p)) < prob


def main():
    R1 = __import__("json").load(open(RES / "R1_review_checks.json"))["R1_permutation"]
    res = {"what": __doc__.strip().splitlines()[0], "eps_grid": EPS_GRID, "frontier": {}, "b7_permutation": {},
           "price_of_determinism": {}, "lp_bound_check": {}, "fairlearn_matched": {}}
    rng_perm = np.random.default_rng(SEED + 7)
    for ds in ("taiwan", "german"):
        d = load(ds)
        y, S, F = d["y"], d["sensitive"], folds(d)
        P = joblib.load(RES / CACHE[ds])
        tes = [te for _, te in F]
        cost = lambda fl, te: D.decision_stats(fl.astype(float), y[te], 0.5, K)["cost_per_1000"]  # noqa: E731
        B5 = []
        for f, (tr, te) in enumerate(F):
            pn, on = P[(f, "GB-nodemo")][0]["isotonic"], P[(f, "GB-nodemo")][1]["isotonic"]
            B5.append(pn >= D.cost_opt_threshold(on, y[tr], K))
        c_b5 = [cost(fl, te) for fl, te in zip(B5, tes)]
        for key in ("frontier", "b7_permutation", "price_of_determinism", "lp_bound_check", "fairlearn_matched"):
            res[key][ds] = {}
        for a in S:
            fr = {"CFT": {}, "B7": {}}
            dec_b7, worst = {}, 0.0
            for eps in EPS_GRID:
                fl_c, fl_b, tc, tb = [], [], [], []
                for f, (tr, te) in enumerate(F):
                    pn, on = P[(f, "GB-nodemo")][0]["isotonic"], P[(f, "GB-nodemo")][1]["isotonic"]
                    th, info = D.fair_cost_thresholds(on, y[tr], S[a][tr], K, eps)
                    fl_c.append(D.apply_group_thresholds(pn, S[a][te], th))
                    sol, lp_cost = b7_fit(on, y[tr], S[a][tr], K, eps)
                    fl_b.append(b7_apply(pn, S[a][te], sol, np.random.default_rng(SEED + f)))
                    tc.append(info["train_cost_per_1000"] if info["feasible"] else np.nan)
                    tb.append(lp_cost)
                    if info["feasible"]:
                        worst = max(worst, lp_cost - info["train_cost_per_1000"])
                for name, fls in (("CFT", fl_c), ("B7", fl_b)):
                    cs = [cost(fl, te) for fl, te in zip(fls, tes)]
                    fr[name][str(eps)] = {
                        "EOD": float(np.mean([D.eo_gap(fl, y[te], S[a][te]) for fl, te in zip(fls, tes)])),
                        "extra_cost_vs_B5": float(np.mean(cs) - np.mean(c_b5)), "cost_folds": cs,
                        "train_cost": float(np.nanmean(tc if name == "CFT" else tb))}
                if eps in (0.05, 0.02):
                    dec_b7[f"B7_{eps}"] = fl_b
                    res["price_of_determinism"][ds].setdefault(a, {})[str(eps)] = compare(
                        fr["CFT"][str(eps)]["cost_folds"], fr["B7"][str(eps)]["cost_folds"])
            res["frontier"][ds][a] = fr
            res["lp_bound_check"][ds][a] = {"max_lp_minus_cft_train_cost": worst}   # must be <= 0 (up to 1e-9)
            gs = [S[a][te] for te in tes]
            res["b7_permutation"][ds][a] = perm_test(dec_b7, y, gs, tes, rng_perm)
            # CFT at Fairlearn's EOD: linear interpolation of the CFT frontier (sorted by test EOD)
            fl = R1[ds][a]["Fairlearn"]
            pts = sorted((v["EOD"], v["extra_cost_vs_B5"]) for v in fr["CFT"].values())
            xs, ys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
            inside = xs.min() <= fl["EOD"] <= xs.max()
            res["fairlearn_matched"][ds][a] = {
                "fairlearn_EOD": fl["EOD"], "fairlearn_extra_cost": fl["extra_cost_vs_B5"],
                "cft_extra_cost_at_same_EOD": float(np.interp(fl["EOD"], xs, ys)) if inside else None,
                "cft_eod_range": [float(xs.min()), float(xs.max())]}
            print(ds, a, "B7", {e: (round(fr["B7"][e]["EOD"], 3), round(fr["B7"][e]["extra_cost_vs_B5"], 1))
                                for e in ("0.05", "0.02")},
                  "CFT", {e: (round(fr["CFT"][e]["EOD"], 3), round(fr["CFT"][e]["extra_cost_vs_B5"], 1))
                          for e in ("0.05", "0.02")}, "bound", round(worst, 6), flush=True)
    save_json(res, "R7_b7_frontier.json")
    print("wrote results/R7_b7_frontier.json")


if __name__ == "__main__":
    main()
