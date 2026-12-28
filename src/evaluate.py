"""Every number in the report. Writes results/results.json."""
import json, os
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC
import data, features
from select_homes import bh, grouped_p, p_values
z = np.load(os.path.join(data.ROOT, "results", "scores.npz")); f, y = z["fold"], z["y"]; X, _, g, days = data.load()
NAMES = ["logreg", "forest", "gbm_gaps", "gbm_use", "gbm_blind", "gbm_all", "cnn", "cnn_blind", "blend", "blend_blind"]; QS = [.05, .1, .2, .3, .4, .5]
r1 = lambda v: round(100 * float(v), 1); R = {"n": len(y), "theft": int(y.sum())}
def map_at(yy, s, n):
    t = yy[np.argsort(-s, kind="stable")][:n]; h = np.cumsum(t); return float((h / np.arange(1, n + 1))[t == 1].mean())
def msd(v): return [round(float(np.mean(v)), 3), round(float(np.std(v)), 3)]
R["models"] = {n: {m: msd([fn(y[f == k], z[n][k, f == k]) for k in range(5)]) for m, fn in (("auc", AUC), ("ap", AP), ("map100", lambda a, b: map_at(a, b, 100)), ("map200", lambda a, b: map_at(a, b, 200)))} for n in NAMES}

gap = np.isnan(X).mean(1); late = np.isnan(X[:, 730:]).mean(1); Z = np.nan_to_num(X); mean = Z.sum(1) / np.maximum((~np.isnan(X)).sum(1), 1)
kind = np.where(late > .05, 2, np.where(gap > .3, 1, 0)); KIND = ["few gaps", "gaps before 2016", "gaps in 2016"]        # kinds of homes, from the record only
use = np.digitize(mean, np.quantile(mean, [1/3, 2/3])); USE = ["low use", "medium use", "high use"]
R["kinds"] = {KIND[k]: dict(homes=int((kind == k).sum()), theft=r1(y[kind == k].mean())) for k in range(3)}; R["uses"] = {USE[k]: dict(homes=int((use == k).sum()), theft=r1(y[use == k].mean())) for k in range(3)}

def flags(name, q, how="limit"):
    out = np.zeros(len(y), bool)
    for k in range(5):
        te, ca = f == k, (f == (k + 1) % 5) & (y == 0); s = z[name][k]
        if how == "limit": p = p_values(s[ca], s[te])
        elif how == "kind": p = grouped_p(s[ca], kind[ca], s[te], kind[te])
        elif how == "half": out[te] = s[te] >= 0; continue                    # usual rule: probability of at least 0.5
        if how == "limit": out[te] = bh(p, q)
        else:
            t = np.zeros(te.sum(), bool)
            for c in range(3): m = kind[te] == c; t[m] = bh(p[m], q)            # the limit holds inside each kind
            out[te] = t
    return out
def report(fl):
    per = [(fl & (f == k) & (y == 0)).sum() / max((fl & (f == k)).sum(), 1) for k in range(5)]
    d = dict(listed=int(fl.sum()), honest=int((fl & (y == 0)).sum()), wrong=r1((fl & (y == 0)).sum() / max(fl.sum(), 1)), found=r1((fl & (y == 1)).sum() / y.sum()), runs=[r1(v) for v in per])
    d["by_kind"] = {KIND[k]: dict(listed=int((fl & (kind == k)).sum()), wrong=r1((fl & (y == 0) & (kind == k)).sum() / max((fl & (kind == k)).sum(), 1)), honest_hit=round(1000 * float((fl & (y == 0) & (kind == k)).sum() / ((y == 0) & (kind == k)).sum()), 2)) for k in range(3)}
    d["by_use"] = {USE[k]: dict(listed=int((fl & (use == k)).sum()), wrong=r1((fl & (y == 0) & (use == k)).sum() / max((fl & (use == k)).sum(), 1)), honest_hit=round(1000 * float((fl & (y == 0) & (use == k)).sum() / ((y == 0) & (use == k)).sum()), 2)) for k in range(3)}
    return d
R["half"] = {n: report(flags(n, 0, "half")) for n in ("gbm_all", "gbm_blind", "gbm_gaps")}
R["limit"] = {n: {str(q): report(flags(n, q)) for q in QS} for n in ("gbm_all", "gbm_blind", "gbm_gaps", "cnn", "blend", "blend_blind")}
R["limit_kind"] = {n: {str(q): report(flags(n, q, "kind")) for q in QS} for n in ("gbm_all", "blend", "blend_blind")}

# is the limit kept? 200 random re-splits of the homes each model has not seen
rng = np.random.default_rng(0); sw = {n: {q: ([], []) for q in QS} for n in ("gbm_all", "gbm_blind")}
for n in sw:
    for k in range(5):
        ev = np.where(np.isin(f, [k, (k + 1) % 5]))[0]; s = z[n][k]; ug = np.unique(g[ev])
        for _ in range(40):
            a = np.isin(g[ev], rng.permutation(ug)[: len(ug) // 2]); ca, te = ev[a], ev[~a]; p = p_values(s[ca][y[ca] == 0], s[te])
            for q in QS: l = bh(p, q); sw[n][q][0].append((y[te][l] == 0).mean() if l.any() else 0.); sw[n][q][1].append(y[te][l].sum() / y[te].sum())
R["resplit"] = {n: {str(q): dict(wrong=r1(np.mean(a)), p90=r1(np.quantile(a, .9)), found=r1(np.mean(b))) for q, (a, b) in d.items()} for n, d in sw.items()}
# inspections against thefts found
R["visits"] = {n: {v: int(sum(y[f == k][np.argsort(-z[n][k, f == k], kind="stable")[: v // 5]].sum() for k in range(5))) for v in (500, 1000, 2000, 4000)} for n in ("blend", "blend_blind", "gbm_all", "logreg")}
json.dump(R, open(os.path.join(data.ROOT, "results", "results.json"), "w"), indent=1)
if __name__ == "__main__":
    for n, d in R["models"].items(): print(n, d)
    print(R["kinds"], R["uses"])
    for n, d in R["half"].items(): print("half", n, d)
    for t in ("limit", "limit_kind"):
        for n, d in R[t].items():
            for q in ("0.1", "0.2", "0.3", "0.5"): print(t, n, q, {a: d[q][a] for a in ("listed", "wrong", "found", "runs")}, {a: (b["listed"], b["wrong"], b["honest_hit"]) for a, b in d[q]["by_kind"].items()})
    print(R["resplit"]); print(R["visits"])
