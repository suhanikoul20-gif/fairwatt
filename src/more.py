"""Three further questions: what drives the scores, how much history is needed, and how fast tampering is noticed. Writes results/more.json."""
import json, os
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC
import data, features, tamper as TP
from select_homes import bh, p_values
X, y, g, days = data.load(); f = data.folds(y, g); T = X.shape[1]; out = {"history": {}, "delay": {}, "drivers": {}, "calibration": {}}
_, _, N0 = features.build(X, days); acc = {}; drv = {k: [] for k in ("theft on the list", "honest on the list", "all homes")}
def group(n):
    if n.startswith("gap") or n == "first_day": return "gaps in the readings"
    if n in ("mean_use", "max_ratio", "variation"): return "level and spread of use"
    if n.startswith(("month", "summer", "winter", "like")): return "yearly shape"
    if n.startswith(("drop", "rise", "yoy", "end")): return "falls, rises and yearly change"
    if n.startswith(("zero", "low")): return "zero and very low days"
    return "day-to-day rhythm"
for k in range(5):
    c = (k + 1) % 5; tr, ca, te = ~np.isin(f, [k, c]), f == c, f == k; prof = np.nanmean(N0[tr], 0); D = TP.table(X, days, prof); m = lgb.train(TP.P, lgb.Dataset(D[tr], y[tr]), 300)
    s, hon = m.predict(D[te]), m.predict(D[ca & (y == 0)]); on = bh(p_values(hon, s), .2); C = np.abs(m.predict(D[te], pred_contrib=True)[:, :-1]); G = np.array([group(n) for n in D.columns]); sh = pd.DataFrame({q: C[:, G == q].sum(1) for q in np.unique(G)}); sh = sh.div(sh.sum(1), axis=0); yt = y[te]
    drv["theft on the list"].append(sh[on & (yt == 1)].mean()); drv["honest on the list"].append(sh[on & (yt == 0)].mean()); drv["all homes"].append(sh.mean())
    for mo in (3, 6, 12, 24, 34):                          # keep only the last months of every record
        Z = X.copy(); Z[:, : max(0, int(T - mo * 30.44))] = np.nan; Dz = TP.table(Z, days, prof); q = lgb.train(TP.P, lgb.Dataset(Dz[tr], y[tr]), 300).predict(Dz[te]); acc.setdefault(("h", mo), []).append((AUC(y[te], q), AP(y[te], q)))
    w = TP.fit(X, y, days, tr, prof); hw = w.predict(D[ca & (y == 0)]); live = np.nan_to_num(X[:, 365:]).sum(1) > 30; H = np.random.default_rng(k).choice(np.where(te & (y == 0) & live)[0], 1500, replace=False)
    for d in (15, 30, 60, 90, 180, 305):
        for cut in (.5, .9): acc.setdefault(("d", d, cut), []).append(np.mean([(p_values(hw, w.predict(TP.table(TP.tamper(X[H], np.random.default_rng(9 + k), kd, cut, T - d), days, prof))) <= .05).mean() for kd in TP.KINDS]))
    print("run", k + 1, flush=True)
for mo in (3, 6, 12, 24, 34): v = np.mean(acc[("h", mo)], 0); out["history"][mo] = [round(float(v[0]), 3), round(float(v[1]), 3)]
for d in (15, 30, 60, 90, 180, 305): out["delay"][d] = {str(int(100 * c)): round(100 * float(np.mean(acc[("d", d, c)])), 1) for c in (.5, .9)}
out["drivers"] = {k: {a: round(100 * float(b), 1) for a, b in pd.concat(v, axis=1).mean(axis=1).items()} for k, v in drv.items()}
z = np.load(os.path.join(data.ROOT, "results", "scores.npz"))["gbm_all"]; rng = np.random.default_rng(4)
for n in (100, 300, 1000, 3000, 7000):                     # honest homes used to set the limit
    a = []; b = []
    for k in range(5):
        ch, te = np.where((f == (k + 1) % 5) & (y == 0))[0], np.where(f == k)[0]
        for _ in range(40): l = bh(p_values(z[k][rng.choice(ch, n, replace=False)], z[k][te]), .2); a.append((y[te][l] == 0).mean() if l.any() else 0.); b.append(y[te][l].sum() / y[te].sum())
    out["calibration"][n] = dict(wrong=round(100 * float(np.mean(a)), 1), p90=round(100 * float(np.quantile(a, .9)), 1), found=round(100 * float(np.mean(b)), 1), empty=round(100 * float(np.mean(np.array(b) == 0)), 1))
json.dump(out, open(os.path.join(data.ROOT, "results", "more.json"), "w"), indent=1); print(json.dumps(out, indent=0))
