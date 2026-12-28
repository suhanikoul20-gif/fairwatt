"""Tamper test. Do detectors react when an honest home starts hiding electricity? And does training on simulated tampering help?"""
import json, os
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score as AUC
import data, features, models as M
from select_homes import p_values
KINDS = ["scale", "cap", "zero days", "subtract"]
def tamper(X, rng, kind=None, cut=None, start=None):
    """Hide part of the recorded use from a chosen day on. Never adds or removes readings, so gaps stay as they were."""
    Y = X.copy(); n, T = X.shape
    for i in range(n):
        k = KINDS[rng.integers(4)] if kind is None else kind; c = rng.uniform(.3, .9) if cut is None else cut; s = rng.integers(365, 915) if start is None else start; z = Y[i, s:]; m = np.nanmean(z) if (~np.isnan(z)).any() else 0
        if k == "scale": z = z * (1 - c)
        elif k == "cap": z = np.minimum(z, m * (1 - c) * 1.2)
        elif k == "zero days": z = np.where((rng.random(len(z)) < c) & ~np.isnan(z), 0, z)
        else: z = np.maximum(z - c * m, 0)
        Y[i, s:] = z
    return Y
P = dict(M.GBM, num_threads=1, deterministic=True, force_row_wise=True, num_leaves=15, learning_rate=0.05)
def table(X, days, prof): a, b, _ = features.build(X, days, prof); return pd.concat([a, b], axis=1)
def fit(X, y, days, tr, prof, rounds=300):
    """Honest homes against tampered copies of OTHER honest homes. No confirmed theft case is used."""
    rng = np.random.default_rng(11); h = rng.permutation(np.where(tr & (y == 0) & (np.nan_to_num(X[:, 365:]).sum(1) > 30))[0]); a, b = h[: len(h) // 2], h[len(h) // 2:]
    D = pd.concat([table(X[a], days, prof), table(tamper(X[b], rng), days, prof)]); return lgb.train(P, lgb.Dataset(D, np.r_[np.zeros(len(a)), np.ones(len(b))]), rounds)
if __name__ == "__main__":
    X, y, g, days = data.load(); f = data.folds(y, g); _, _, N = features.build(X, days); R = {m: {} for m in ("trained on past cases", "trained on tampering")}; acc = {}; real = {m: [] for m in R}
    for k in range(5):
        c = (k + 1) % 5; tr, ca, te = ~np.isin(f, [k, c]), f == c, f == k; prof = np.nanmean(N[tr], 0); D = table(X, days, prof); live = np.nan_to_num(X[:, 365:]).sum(1) > 30
        ms = {"trained on past cases": lgb.train(P, lgb.Dataset(D[tr], y[tr]), 300), "trained on tampering": fit(X, y, days, tr, prof)}
        rng = np.random.default_rng(k); H = rng.choice(np.where(te & (y == 0) & live)[0], 1500, replace=False)
        for nm, m in ms.items():
            hon = m.predict(D[ca & (y == 0)], raw_score=True); real[nm].append(((p_values(hon, m.predict(D[te & (y == 1)], raw_score=True)) <= .05).mean(), AUC(y[te], m.predict(D[te]))))
            s0 = m.predict(D.iloc[H], raw_score=True); acc.setdefault((nm, "none", 0), []).append((p_values(hon, s0) <= .05).mean())
            for kd in KINDS:
                for cut in (.3, .5, .7, .9):
                    s = m.predict(table(tamper(X[H], np.random.default_rng(100 + k), kd, cut, 730), days, prof), raw_score=True); acc.setdefault((nm, kd, cut), []).append((p_values(hon, s) <= .05).mean()); acc.setdefault((nm, kd, cut, "up"), []).append((s > s0).mean())
        print("run", k + 1, flush=True)
    r = lambda v: round(100 * float(np.mean(v)), 1); out = {}
    for nm in R: out[nm] = dict(untouched=r(acc[(nm, "none", 0)]), caught={kd: {str(int(100 * c)): r(acc[(nm, kd, c)]) for c in (.3, .5, .7, .9)} for kd in KINDS}, score_up={kd: {str(int(100 * c)): r(acc[(nm, kd, c, "up")]) for c in (.3, .5, .7, .9)} for kd in KINDS}, confirmed_caught=r([a for a, _ in real[nm]]), confirmed_auc=round(float(np.mean([b for _, b in real[nm]])), 3))
    json.dump(out, open(os.path.join(data.ROOT, "results", "tamper.json"), "w"), indent=1); print(json.dumps(out, indent=0))
