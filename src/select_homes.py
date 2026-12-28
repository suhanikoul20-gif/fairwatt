"""Choose homes to inspect while limiting the share of honest homes on the list (false discovery rate)."""
import numpy as np

def p_values(cal_honest, scores):
    """How unusual is each score among honest calibration homes? Small = hard to explain as honest."""
    c = np.sort(cal_honest); return (1 + len(c) - np.searchsorted(c, scores, side="left")) / (len(c) + 1)

def bh(p, q):
    """Benjamini-Hochberg: the longest list whose expected share of honest homes is at most q."""
    o = np.argsort(p, kind="stable"); ok = np.where(p[o] <= q * np.arange(1, len(p) + 1) / len(p))[0]
    out = np.zeros(len(p), bool); out[o[: ok[-1] + 1 if len(ok) else 0]] = True; return out

def grouped_p(cal_honest, cal_group, scores, group):
    """Compare each home only with honest homes of its own kind, so no kind is accused more easily."""
    p = np.ones(len(scores))
    for k in np.unique(group): p[group == k] = p_values(cal_honest[cal_group == k], scores[group == k])
    return p
