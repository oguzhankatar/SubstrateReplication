import sys, numpy as np, pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
O = "analysis/network/"
ORD = np.stack([np.roll(np.arange(4), s) for s in range(4)])
JUMP = np.log(1.8)
Z = np.load(O + "signals.npz")
X, n = Z["X"], Z["n"]
d = pd.read_csv(O + "meta.csv")
REF = np.log(np.nanmedian(X[:, :, :3], (0, 2)))
pos = lambda x: np.maximum(x, 0)


def path(S, vac):
    m = S.shape[1]
    E = S[ORD]
    lev = (
        0.3 * pos(E[:, 1:].max(1) - E[:, 0])
        + 0.3 * pos(E[:, 2] - E[:, 1])
        + 0.1 * pos(E[:, 1] - E[:, 3]) * (np.arange(m) < vac)
    )
    J = np.r_[0, np.abs(np.diff(S, axis=1)).max(0)]
    C = np.abs(E[:, :, 0] - REF).sum(1)
    back = np.zeros((m, 4), int)
    for t in range(1, m):
        W = (
            C[:, None]
            + np.minimum(np.abs(E[None, :, :, t] - E[:, None, :, t - 1]), 1.5).sum(2)
            + (0.6 if J[t] > JUMP else 9.0) * (1 - np.eye(4))
        )
        back[t] = W.argmin(0)
        C = W.min(0) + lev[:, t]
    s = np.zeros(m, int)
    s[-1] = C.argmin()
    for t in range(m - 1, 0, -1):
        s[t - 1] = back[t, s[t]]
    return s


rows, T, B = [], 714, 7
out = np.full((len(d), 4, T // B), np.nan, "f4")
worst = {}
for f, k in d.groupby("film", sort=False):
    i = k.index.values
    m = int(n[i].min())
    Y = X[i][:, :, :m].astype("f8")
    S = pd.DataFrame(np.log(np.maximum(np.nanmedian(Y, 0), 1.0)).T).ffill().bfill().values.T
    s = path(S, int(k.evac_duration.iloc[0] - 180))
    c = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    rows += [(f, int(a), int(s[a])) for a in c]
    R = np.stack([Y[:, ORD[s, q], np.arange(m)] for q in range(4)], 1)
    L = np.log(np.maximum(R, 1.0))
    for a in c[1:]:
        L[:, :, max(1, a - 1) : a + 1] = np.nan
    if m >= T:
        G = L[:, :, :T]
        W = np.stack([np.roll(G, q, 2) for q in range(-2, 3)])
        W[:2, :, :, -2:] = np.nan
        W[3:, :, :, :2] = np.nan
        out[i] = np.nanmean(np.nanmedian(W, 0).reshape(len(i), 4, T // B, B), 3)
r = pd.DataFrame(rows, columns=["film", "frame", "shift"])
r.to_csv(O + "channel_order.csv", index=False)
np.savez_compressed(O + "restored.npz", L=out)
sh = r.groupby("film")["shift"].max() > 0
ev = d.groupby("film").first()
base = (ev.evac_duration == 720) & (ev.molarity.round(3) == 0.67) & (ev.ratio == 1) & (ev.date != 20230425)
pce = d.PCE_forward.notna().groupby(d.film).any()
st = r["shift"].diff()[r.frame > 0] % 4
print(
    "films",
    len(sh),
    "shifted",
    int(sh.sum()),
    "| baseline without 25 April",
    int(base.sum()),
    int((base & sh).sum()),
    "| with PCE",
    int((base & pce).sum()),
    int((base & pce & sh).sum()),
)
print("size of the changes", st.value_counts().to_dict())
j = np.flatnonzero(d.film.map(base & pce).to_numpy())
q = np.isnan(out[j]).any((1, 2))
print("baseline cells", len(j), "with empty blocks", int(q.sum()))
print(
    "largest step between blocks after 40 s, film medians",
    np.round(
        max(
            np.abs(np.diff(np.median(out[g.index], 0)[: 3 + 1, 18:], axis=1)).max() for _, g in d.loc[j].groupby("film")
        ),
        3,
    ),
)
