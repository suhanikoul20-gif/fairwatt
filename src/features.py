"""About 120 readable numbers per home. The same steps are repeated in the web page (docs/index.html)."""
import numpy as np, pandas as pd

def _run(b):
    """Longest run of True in each row."""
    best = np.zeros(len(b), np.int32); cur = best.copy()
    for j in range(b.shape[1]): cur = np.where(b[:, j], cur + 1, 0); best = np.maximum(best, cur)
    return best

def build(X, days, profile=None):
    X = X.astype(np.float64); n, T = X.shape; miss = np.isnan(X); has = ~miss; Z = np.where(miss, 0, X); F = {}
    cnt = has.sum(1); mean = Z.sum(1) / np.maximum(cnt, 1); eps = 0.01 + 0.02 * mean
    def avg(a, b):                                       # mean over days a..b, NaN when fewer than 5 readings
        c = has[:, a:b].sum(1); return np.where(c >= 5, Z[:, a:b].sum(1) / np.maximum(c, 1), np.nan)
    mo = (days.year - 2014) * 12 + days.month - 1; M = np.stack([avg(np.argmax(mo == k), T - np.argmax(mo[::-1] == k)) for k in range(34)], 1)
    N = M / (mean + eps)[:, None]
    F["mean_use"] = np.log1p(mean); sd = np.sqrt(np.maximum((np.where(miss, 0, (Z - mean[:, None]) ** 2)).sum(1) / np.maximum(cnt, 1), 0)); F["variation"] = sd / (mean + eps)
    F["max_ratio"] = np.log1p(Z.max(1) / (mean + eps))
    for k in range(34): F[f"month_{k:02d}"] = N[:, k]
    zero = has & (Z == 0); F["zero_share"] = zero.sum(1) / np.maximum(cnt, 1); F["zero_run"] = _run(zero)
    for q in range(12):
        a, b = q * T // 12, (q + 1) * T // 12; F[f"zero_q{q}"] = np.where(has[:, a:b].sum(1) >= 5, zero[:, a:b].sum(1) / np.maximum(has[:, a:b].sum(1), 1), np.nan)
    low = has & (Z < 0.1 * mean[:, None]); F["low_share"] = low.sum(1) / np.maximum(cnt, 1); F["low_run"] = _run(low)
    # largest fall between two neighbouring windows, and when it happened
    C, K = np.cumsum(np.pad(Z, ((0, 0), (1, 0))), 1), np.cumsum(np.pad(has, ((0, 0), (1, 0))), 1)
    for w in (30, 90, 180):
        t = np.arange(w, T - w + 1, 5); cb, ca = K[:, t] - K[:, t - w], K[:, t + w] - K[:, t]; ok = (cb >= w // 3) & (ca >= w // 3)
        B, A = (C[:, t] - C[:, t - w]) / np.maximum(cb, 1), (C[:, t + w] - C[:, t]) / np.maximum(ca, 1)
        D = np.where(ok, (B - A) / (mean + eps)[:, None], -9.0); i = D.argmax(1); r = np.arange(n); none = ~ok.any(1)
        F[f"drop_{w}"] = np.where(none, np.nan, D[r, i]); F[f"drop_{w}_when"] = np.where(none, np.nan, t[i]); F[f"drop_{w}_left"] = np.where(none, np.nan, A[r, i] / (B[r, i] + eps))
        D = np.where(ok, (A - B) / (mean + eps)[:, None], -9.0); F[f"rise_{w}"] = np.where(none, np.nan, D.max(1))
    for s in (3, 6, 12):                                 # recent use against the same months one year before
        F[f"yoy_{s}"] = np.log((_nm(M[:, 34 - s:34]) + eps) / (_nm(M[:, 22 - s:22]) + eps))
    F["yoy_prev"] = np.log((_nm(M[:, 12:22]) + eps) / (_nm(M[:, 0:10]) + eps)); F["end_vs_all"] = _nm(M[:, 31:34]) / (mean + eps)
    d1 = has[:, 1:] & has[:, :-1]; F["day_change"] = np.where(d1, np.abs(Z[:, 1:] - Z[:, :-1]), 0).sum(1) / np.maximum(d1.sum(1), 1) / (mean + eps)
    same = d1 & (Z[:, 1:] == Z[:, :-1]) & (Z[:, 1:] > 0); F["repeat_share"] = same.sum(1) / np.maximum(cnt, 1)
    we = np.asarray(days.dayofweek >= 5); a = Z[:, we].sum(1) / np.maximum(has[:, we].sum(1), 1); b = Z[:, ~we].sum(1) / np.maximum(has[:, ~we].sum(1), 1); F["weekend"] = a / (b + eps)
    R = np.where(miss, 0, Z - mean[:, None]); v = (R ** 2).sum(1) + 1e-9
    for l in (1, 7, 30): F[f"rhythm_{l}"] = (R[:, l:] * R[:, :-l]).sum(1) / v
    F["summer"] = _nm(M[:, [6, 7, 18, 19, 30, 31]]) / (mean + eps); F["winter"] = _nm(M[:, [0, 1, 12, 13, 24, 25]]) / (mean + eps)
    if profile is not None:                              # agreement with the typical yearly shape of training homes
        P = np.where(np.isnan(N), 0, N - 1); q = np.where(np.isnan(N), 0, profile - profile.mean())
        F["like_others"] = (P * q).sum(1) / (np.sqrt((P ** 2).sum(1) * (q ** 2).sum(1)) + 1e-9)
    G = {"gap_share": miss.mean(1), "gap_run": _run(miss), "first_day": np.where(has.any(1), has.argmax(1), T), "gap_count": (miss[:, 1:] & has[:, :-1]).sum(1)}
    for q in range(12): G[f"gap_q{q}"] = miss[:, q * T // 12:(q + 1) * T // 12].mean(1)
    return pd.DataFrame(F).astype(np.float32), pd.DataFrame(G).astype(np.float32), N

def _nm(A):
    c = (~np.isnan(A)).sum(1); return np.where(c > 0, np.nan_to_num(A).sum(1) / np.maximum(c, 1), np.nan)
