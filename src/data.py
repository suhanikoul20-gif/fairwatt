"""Load the SGCC electricity readings, clean them and make the five folds.
The data comes as a split zip that many unzip tools cannot open, so the parts are joined here."""
import os, struct, urllib.request, zlib
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW, CACHE = os.path.join(ROOT, "data", "sgcc.csv"), os.path.join(ROOT, "data", "sgcc.npz")
URL = "https://raw.githubusercontent.com/henryRDlab/ElectricityTheftDetection/master/data."

def download():
    b = b"".join(urllib.request.urlopen(URL + e).read() for e in ("z01", "z02", "zip"))
    n, x = struct.unpack("<HH", b[4 + 26:4 + 30])                # local header starts after a 4-byte marker
    out = zlib.decompressobj(-15).decompress(b[4 + 30 + n + x:])
    e = b.rfind(b"PK\x01\x02")
    assert zlib.crc32(out) == struct.unpack("<I", b[e + 16:e + 20])[0], "download damaged"
    os.makedirs(os.path.dirname(RAW), exist_ok=True); open(RAW, "wb").write(out)

def load():
    """X: homes x days (NaN = no reading), y: 1 = theft found by inspectors, g: id shared by identical rows."""
    if not os.path.exists(CACHE):
        if not os.path.exists(RAW): download()
        d = pd.read_csv(RAW); cols = [c for c in d.columns if c[0].isdigit()]; t = pd.to_datetime(cols)
        days = pd.date_range(t.min(), t.max()); X = np.full((len(d), len(days)), np.nan, np.float32)
        X[:, days.get_indexer(t)] = d[cols].to_numpy(np.float32)      # one day (2016-09-18) is absent in the source
        y = d.FLAG.to_numpy(); used = np.nansum(X, 1) > 0             # homes with no recorded use carry no signal
        X, y = X[used], y[used]
        h = pd.util.hash_array(np.array([r.tobytes() for r in np.nan_to_num(X, nan=-1)], dtype=object))
        g = np.unique(h, return_inverse=True)[1]
        np.savez(CACHE, X=X, y=y, g=g, days=days.astype(str).to_numpy(str), dropped=(~used).sum(), dropped_theft=d.FLAG.to_numpy()[~used].sum())
    z = np.load(CACHE); return z["X"], z["y"], z["g"], pd.to_datetime(z["days"])

def folds(y, g, k=5, seed=0):
    """Balanced folds. Identical rows always share a fold."""
    rng = np.random.default_rng(seed); f = np.zeros(len(y), int); ug, first = np.unique(g, return_index=True)
    for c in (0, 1):
        idx = ug[y[first] == c]; idx = rng.permutation(idx); m = np.zeros(g.max() + 1, int) - 1
        m[idx] = np.arange(len(idx)) % k; f = np.where(m[g] >= 0, m[g], f)
    return f
