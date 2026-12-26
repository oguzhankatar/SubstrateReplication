import numpy as np, pandas as pd

O = "analysis/network/"
Z = np.load(O + "signals.npz")
X, n = Z["X"], Z["n"]
T, B = 714, 7
d = pd.read_csv(O + "meta.csv")
r = pd.read_csv(O + "channel_order.csv").groupby("film")["shift"].max()
good = np.load(O + "restored.npz")["L"]
out = np.full_like(good, np.nan)
for f, k in d.groupby("film", sort=False):
    i = k.index.values
    if int(n[i].min()) < T:
        continue
    G = np.log(np.maximum(X[i][:, :, :T].astype("f8"), 1.0))
    W = np.stack([np.roll(G, q, 2) for q in range(-2, 3)])
    W[:2, :, :, -2:] = np.nan
    W[3:, :, :, :2] = np.nan
    out[i] = np.nanmean(np.nanmedian(W, 0).reshape(len(i), 4, T // B, B), 3)
s = d.film.map(r).to_numpy() == 0
q = s & np.isfinite(good).all((1, 2))
print(
    "cells of films without a change",
    int(q.sum()),
    "largest difference from restored.npz",
    float(np.abs(out[q] - good[q]).max()),
)
c = ~s & np.isfinite(good).all((1, 2))
print(
    "cells of films with a change",
    int(c.sum()),
    "mean absolute difference",
    float(np.nanmean(np.abs(out[c] - good[c]))),
)
print(
    "empty", int((~np.isfinite(out)).any((1, 2)).sum()), "and with repair", int((~np.isfinite(good)).any((1, 2)).sum())
)
np.savez_compressed(O + "raw.npz", L=out)
