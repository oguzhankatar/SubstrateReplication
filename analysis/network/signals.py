import sys, io, pickle, h5py, numpy as np, pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
import sys

sys.path.insert(0, "tools")
from array_reader import *

f = h5py.File("data/laboratory_A/data.h5", "r")["df"]
o = {}
for b in (0, 1):
    for i, c in enumerate(f[f"block{b}_items"][()]):
        o[c.decode()] = f[f"block{b}_values"][:, i]
it = [x.decode() for x in f["block2_items"][()]]
a = np.asarray(U(io.BytesIO(np.asarray(f["block2_values"][0], dtype="u1").tobytes())).load(), dtype=object)
a = a.T if a.shape[0] == len(it) else a
CH = ["ND", "LP725", "LP780", "SP775"]
n = np.array([len(x) for x in a[:, it.index("ND")]])
X = np.full((len(a), 4, n.max()), np.nan, "f4")
for j, c in enumerate(CH):
    for i, v in enumerate(a[:, it.index(c)]):
        assert len(v) == n[i]
        X[i, j, : n[i]] = v
d = pd.DataFrame(o)
d["expID"] = a[:, it.index("expID")]
d["patchID"] = a[:, it.index("patchID")].astype(int)
d["n"] = n
d["film"] = d.date.astype(int).astype(str) + "_" + d.expID
d["coupon"] = d.film + "_" + (d.patchID // 10).astype(str)
np.savez_compressed("analysis/network/signals.npz", X=X, n=n)
d.to_csv("analysis/network/meta.csv", index=False)
print(X.shape, d.shape, list(d))
g = d[d.PCE_backward.notna()]
print(
    "cells with PCE",
    len(g),
    "films",
    g.film.nunique(),
    "days",
    g.date.nunique(),
    "| without",
    d.PCE_backward.isna().sum(),
)
print(
    g.groupby(["molarity", "ratio", "evac_duration"])
    .agg(cells=("film", "size"), films=("film", "nunique"), days=("date", "nunique"), mean=("PCE_backward", "mean"))
    .round(2)
)
print(
    d.groupby(["molarity", "ratio", "evac_duration", "n"]).agg(
        cells=("film", "size"), films=("film", "nunique"), days=("date", "nunique")
    )
)
print(
    "finite",
    np.isfinite(X[:, :, :269]).mean((0, 2)),
    "range",
    np.nanpercentile(X, [0, 1, 50, 99, 100], axis=(0, 2)).round(1).tolist(),
)
