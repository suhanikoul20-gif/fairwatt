"""Train the web model (run 1) and write docs/data.json: trees, honest scores, the 8,000 test homes and sample curves."""
import json, os
import numpy as np, pandas as pd, lightgbm as lgb
import data, features, models as M
from select_homes import p_values
import tamper
X, y, g, days = data.load(); f = data.folds(y, g); tr, ca, te = ~np.isin(f, [0, 1]), f == 1, f == 0
_, G, N = features.build(X, days); prof = np.nanmean(N[tr], 0); F, G, _ = features.build(X, days, prof); D = pd.concat([F, G], axis=1)
P = dict(M.GBM, num_threads=1, deterministic=True, force_row_wise=True, num_leaves=15, learning_rate=0.05)
m = lgb.train(P, lgb.Dataset(D[tr], y[tr]), 300); s = m.predict(D, raw_score=True); hon = np.sort(s[ca & (y == 0)])
def flat(m):                                             # flat arrays: feature, threshold, NaN goes left?, children, node value
    trees = []
    for t in m.dump_model()["tree_info"]:
        n = []
        def walk(q):
            i = len(n); n.append(None)
            if "leaf_value" in q: n[i] = [-1, 0, 0, 0, 0, q["leaf_value"]]
            else: a = walk(q["left_child"]); b = walk(q["right_child"]); n[i] = [q["split_feature"], q["threshold"], int(q["default_left"]) if q["missing_type"] == "NaN" else 2, a, b, q["internal_value"]]
            return i
        walk(t["tree_structure"]); trees.append([[float(f"{v:.7g}") for v in c] for c in zip(*n)])
    return trees
m2 = tamper.fit(X, y, days, tr, prof); hon2 = np.sort(m2.predict(D[ca & (y == 0)], raw_score=True))
idx = np.where(te)[0]; pv = p_values(hon, s[te]); rng = np.random.default_rng(5); o = idx[np.argsort(-s[idx], kind="stable")]
def pick(pool, n): return list(rng.choice(pool, n, replace=False))
full = np.isnan(X).mean(1) < .15; top, mid = o[:400], o[400:2000]
L = pick(top[(y[top] == 1) & full[top]], 8) + pick(top[(y[top] == 0)], 6) + pick(mid[(y[mid] == 1)], 5) + pick(o[3000:][(y[o[3000:]] == 0) & full[o[3000:]]], 10) + pick(o[4000:][y[o[4000:]] == 1], 3)
homes = [dict(id=i + 1, y=int(y[h]), x=[None if np.isnan(v) else float(f"{v:.4g}") for v in X[h]]) for i, h in enumerate(rng.permutation(L))]
J = dict(names=list(D.columns), trees=flat(m), trees2=flat(m2), honest2=[round(float(v), 4) for v in hon2], honest=[round(float(v), 4) for v in hon], profile=[float(f"{v:.8g}") for v in prof], p=[round(float(v), 6) for v in pv], y=y[te].tolist(), usual=int((s[te] >= 0).sum()), usual_wrong=int(((s[te] >= 0) & (y[te] == 0)).sum()), homes=homes)
os.makedirs(os.path.join(data.ROOT, "docs"), exist_ok=True); json.dump(J, open(os.path.join(data.ROOT, "docs", "data.json"), "w"), separators=(",", ":"))
if __name__ == "__main__":
    from sklearn.metrics import roc_auc_score as A, average_precision_score as Q
    print("web model AUC", round(A(y[te], s[te]), 4), "AP", round(Q(y[te], s[te]), 4), "size", os.path.getsize(os.path.join(data.ROOT, "docs", "data.json")) // 1024, "KB")
    XR = np.array([[np.nan if v is None else v for v in h["x"]] for h in homes], np.float32); a, b, _ = features.build(XR, days, prof); json.dump(dict(f=np.nan_to_num(pd.concat([a, b], axis=1).to_numpy(np.float64), nan=-999).tolist(), s=m.predict(pd.concat([a, b], axis=1), raw_score=True).tolist(), s2=m2.predict(pd.concat([a, b], axis=1), raw_score=True).tolist()), open("/tmp/parity.json", "w"))
