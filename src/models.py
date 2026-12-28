"""The compared models. Every model is trained on three folds only."""
import numpy as np, lightgbm as lgb, torch, torch.nn as nn, torch.nn.functional as TF
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.impute import SimpleImputer

GBM = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=40, feature_fraction=0.4, bagging_fraction=0.8,
           bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=2, seed=0)
def gbm(D, y, rounds=600): return lgb.train(GBM, lgb.Dataset(D, y), rounds)
def logreg(D, y): return make_pipeline(SimpleImputer(strategy="median"), QuantileTransformer(output_distribution="normal", random_state=0), LogisticRegression(C=0.05, max_iter=500)).fit(D, y)
def forest(D, y): return make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(400, min_samples_leaf=3, n_jobs=2, random_state=0)).fit(D, y)

def fill(X):
    """Join the two readings around a gap with a straight line, so the gap itself becomes invisible."""
    Y = X.copy(); t = np.arange(X.shape[1])
    for i in np.where(np.isnan(X).any(1))[0]:
        ok = ~np.isnan(X[i]); Y[i, ~ok] = np.interp(t[~ok], t[ok], X[i, ok])
    return Y

def grid(X, mask=True):
    """Homes as pictures: 148 weeks by 7 days. Channel 1: use relative to the home's mean. Channel 2: reading present."""
    m = ~np.isnan(X); Z = np.where(m, X, 0); mu = Z.sum(1, keepdims=True) / np.maximum(m.sum(1, keepdims=True), 1)
    a = np.where(m, np.log1p(Z / (mu + 0.01)) - 0.6, 0)
    a = np.stack([a, m - 0.5] if mask else [a], 1)[:, :, :1036]; a = np.pad(a, ((0, 0), (0, 0), (0, 1036 - a.shape[2])))
    return a.reshape(len(X), a.shape[1], 148, 7).astype(np.float32), np.log1p(mu).astype(np.float32)

class WideDeep(nn.Module):
    """After Zheng et al. (2018): a convolutional part for weekly patterns and a wide part for the whole curve."""
    def __init__(s, ch=2):
        super().__init__()
        def b(i, o, p): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(p))
        s.deep = nn.Sequential(b(ch, 8, (2, 1)), b(8, 24, (2, 1)), b(24, 48, (2, 7))); s.wide = nn.Sequential(nn.Linear(ch * 148 + 1, 48), nn.ReLU())
        s.out = nn.Sequential(nn.Dropout(0.4), nn.Linear(96 + 48, 48), nn.ReLU(), nn.Dropout(0.3), nn.Linear(48, 1))
    def forward(s, x, u):
        h = s.deep(x).flatten(2); return s.out(torch.cat([h.mean(2), h.amax(2), s.wide(torch.cat([x.mean(3).flatten(1), u], 1))], 1))[:, 0]

def cnn(X, y, epochs=8, seed=0, mask=True):
    torch.manual_seed(seed); torch.set_num_threads(2); rng = np.random.default_rng(seed); A, U = map(torch.from_numpy, grid(X, mask)); t = torch.from_numpy(y.astype(np.float32))
    net = WideDeep(A.shape[1]); n = len(y); bs = 256; opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * (n // bs))
    for _ in range(epochs):
        net.train(); o = torch.from_numpy(rng.permutation(n))
        for k in range(0, n - bs + 1, bs):
            i = o[k:k + bs]; loss = TF.binary_cross_entropy_with_logits(net(A[i], U[i]), t[i], pos_weight=torch.tensor(3.0)); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval()
    def predict(Xn):
        a, u = map(torch.from_numpy, grid(Xn, mask))
        with torch.no_grad(): return torch.cat([net(a[k:k + 1000], u[k:k + 1000]) for k in range(0, len(a), 1000)]).numpy()
    return predict
