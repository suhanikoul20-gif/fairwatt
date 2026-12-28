"""Five runs. In run k, fold k is the test set, fold k+1 sets the accusation limits, the other three train the models."""
import os, time
import numpy as np, pandas as pd
import data, features, models as M
X, y, g, days = data.load(); f = data.folds(y, g); OUT = os.path.join(data.ROOT, "results"); os.makedirs(OUT, exist_ok=True)
_, G, N = features.build(X, days); XF = M.fill(X); _, _, NF = features.build(XF, days)
names = ["logreg", "forest", "gbm_gaps", "gbm_use", "gbm_blind", "gbm_all", "cnn", "cnn_blind", "blend", "blend_blind"]
S = {n: np.full((5, len(y)), np.nan, np.float32) for n in names}; logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
CK = os.path.join(OUT, "part_{}.npz")                                  # finished runs are kept, so a stopped job can continue
for k in range(5):
    if os.path.exists(CK.format(k)):
        for n in names: S[n][k] = np.load(CK.format(k))[n]
        continue
    t0 = time.time(); c = (k + 1) % 5; tr, ev = ~np.isin(f, [k, c]), np.isin(f, [k, c])
    F = features.build(X, days, np.nanmean(N[tr], 0))[0]; B = features.build(XF, days, np.nanmean(NF[tr], 0))[0]; D = pd.concat([F, G], axis=1)
    S["gbm_all"][k, ev] = logit(M.gbm(D[tr], y[tr]).predict(D[ev])); S["gbm_use"][k, ev] = logit(M.gbm(F[tr], y[tr]).predict(F[ev]))
    S["gbm_gaps"][k, ev] = logit(M.gbm(G[tr], y[tr]).predict(G[ev])); S["gbm_blind"][k, ev] = logit(M.gbm(B[tr], y[tr]).predict(B[ev]))
    S["logreg"][k, ev] = logit(M.logreg(D[tr], y[tr]).predict_proba(D[ev])[:, 1]); S["forest"][k, ev] = logit(M.forest(D[tr], y[tr]).predict_proba(D[ev])[:, 1])
    print(f"run {k+1} tables {time.time()-t0:.0f}s", flush=True)
    S["cnn"][k, ev] = M.cnn(X[tr], y[tr])(X[ev]); S["cnn_blind"][k, ev] = M.cnn(XF[tr], y[tr], mask=False)(XF[ev])
    z = lambda s: (s[k] - np.nanmean(s[k][f == c])) / np.nanstd(s[k][f == c])          # same scale, using calibration homes only
    S["blend"][k, ev] = (z(S["gbm_all"]) + z(S["cnn"]))[ev]; S["blend_blind"][k, ev] = (z(S["gbm_blind"]) + z(S["cnn_blind"]))[ev]
    from sklearn.metrics import roc_auc_score as A, average_precision_score as P
    print({n: (round(A(y[f == k], S[n][k, f == k]), 3), round(P(y[f == k], S[n][k, f == k]), 3)) for n in names}, f"{time.time()-t0:.0f}s", flush=True)
    np.savez(CK.format(k), **{n: S[n][k] for n in names})
np.savez_compressed(os.path.join(OUT, "scores.npz"), fold=f, y=y, **S)
