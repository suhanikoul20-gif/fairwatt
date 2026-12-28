"""How much a common mistake inflates the score: copying or blending theft cases BEFORE splitting the data."""
import json, os
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import accuracy_score, average_precision_score as AP, f1_score, roc_auc_score as AUC
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
import data, features, models as M
X, y, g, days = data.load(); F, G, _ = features.build(X, days); D = pd.concat([F, G], axis=1); D = D.fillna(D.median()).to_numpy(); rng = np.random.default_rng(0)
def smote(A, n):
    S = (A - A.mean(0)) / (A.std(0) + 1e-6); nb = NearestNeighbors(n_neighbors=6, n_jobs=2).fit(S).kneighbors(S)[1][:, 1:]
    i = rng.integers(0, len(A), n); j = nb[i, rng.integers(0, 5, n)]; return A[i] + rng.random((n, 1)) * (A[j] - A[i])
def score(m, a, b): p = m.predict(a); return dict(accuracy=round(100 * accuracy_score(b, p > .5), 1), f1=round(f1_score(b, p > .5), 3), auc=round(AUC(b, p), 3), ap=round(AP(b, p), 3))
out = {}; n = int((y == 0).sum() - y.sum()); A = np.r_[D, smote(D[y == 1], n)]; B = np.r_[y, np.ones(n)]
a, b, c, d = train_test_split(A, B, test_size=.2, random_state=0, stratify=B); out["before the split"] = score(M.gbm(a, c), b, d)
f = data.folds(y, g); tr, te = f != 0, f == 0; k = int((y[tr] == 0).sum() - y[tr].sum()); m = M.gbm(np.r_[D[tr], smote(D[tr][y[tr] == 1], k)], np.r_[y[tr], np.ones(k)])
out["inside training only"] = score(m, D[te], y[te]); out["no oversampling"] = score(M.gbm(D[tr], y[tr]), D[te], y[te])
json.dump(out, open(os.path.join(data.ROOT, "results", "leak.json"), "w"), indent=1); print(out)
