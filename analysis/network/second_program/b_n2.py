from common import *
import warnings

warnings.filterwarnings("ignore")
from common import meta

m = meta()
z = np.load(D + "signals.npz")
X = z["X"]
n = z["n"]
film = m.film.values
date = m.date.values
A3 = X[:, :, :3].astype("f8")


def ref(keep):
    return np.array([np.log(np.nanmedian(A3[keep, c].ravel())) for c in range(4)])


R0 = ref(np.ones(len(m), bool))
print("REF", R0)
orders = pd.read_csv(D + "channel_order.csv")


def stor(E):
    return np.maximum(E, 0)


def one(f):
    i = np.where(film == f)[0]
    T = int(n[i].min())
    S = np.log(np.maximum(np.nanmedian(X[i][:, :, :T].astype("f8"), 0), 1.0))
    S = pd.DataFrame(S.T).ffill().bfill().values
    vac = int(m.evac_duration.values[i[0]] - 180)
    P = np.stack([S[:, [(c - s) % 4 for c in range(4)]] for s in range(4)])
    nd, l25, l80, s75 = P[..., 0], P[..., 1], P[..., 2], P[..., 3]
    lev = 0.3 * stor(np.maximum(np.maximum(l25, l80), s75) - nd) + 0.3 * stor(l80 - l25)
    lev[:, :vac] += 0.1 * stor(l25 - s75)[:, :vac]
    G = np.zeros(4)
    nxt = np.zeros((T, 4), int)
    for t in range(T - 1, 0, -1):
        big = np.abs(S[t] - S[t - 1]).max() > np.log(1.8)
        W = np.zeros((4, 4))
        for a in range(4):
            for b in range(4):
                W[a, b] = (
                    np.minimum(np.abs(P[b, t] - P[a, t - 1]), 1.5).sum()
                    + (0 if a == b else (0.6 if big else 9.0))
                    + lev[b, t]
                    + G[b]
                )
        nxt[t] = W.argmin(1)
        G = W.min(1)
    return G, P[:, 0], nxt, T


films = pd.unique(film)
GG = np.zeros((len(films), 4))
P0 = np.zeros((len(films), 4, 4))
NX = []
for j, f in enumerate(films):
    GG[j], P0[j], q, T = one(f)
    NX.append((q, T))


def start(R):
    return GG + (np.abs(P0 - R).sum(2) if R is not None else 0)


def full(j, s):
    q, T = NX[j]
    o = [s]
    for t in range(1, T):
        s = q[t][s]
        o.append(s)
    return np.array(o)


C = start(R0)
s0 = C.argmin(1)
o = np.sort(C, 1)
M = o[:, 1] - o[:, 0]
bad = 0
for j, f in enumerate(films):
    k = orders[orders.film == f].sort_values("frame")
    p = full(j, s0[j])
    a = np.zeros(len(p), int)
    for fr, sh in zip(k.frame, k["shift"]):
        a[fr:] = sh
    bad += (a != p).any()
print("films", len(films), "films whose order differs from channel_order.csv", bad)
ok = set(m[m.ok].film)
an = set(m[m.main].film)
sets = {
    "128": np.array([f in an for f in films]),
    "132": np.array([f in ok for f in films]),
    "348": np.ones(len(films), bool),
}
print({k: v.sum() for k, v in sets.items()})
out = []


def add(kind, name, R):
    s = start(R).argmin(1)
    ch = np.array([s[j] != s0[j] and (full(j, s[j]) != full(j, s0[j])).any() for j in range(len(films))])
    b = 2 * np.abs(R - R0).sum() if R is not None else np.nan
    out.append(
        dict(
            kind=kind,
            left=name,
            bound=b,
            **{f"changed_{k}": int(ch[v].sum()) for k, v in sets.items()},
            **{f"not_certified_{k}": int((M[v] <= b).sum()) if R is not None else -1 for k, v in sets.items()},
        )
    )
    return ch, s


for d in np.unique(date):
    add("day", str(d), ref(date != d))
for r in range(3):
    t = pd.read_csv(D + f"run1/scores_centred_{r}.csv.gz")
    t = t[(t.label == "real") & (t.split == "b")]
    g = t.assign(film=film[t.row.values]).groupby("fold").film.unique()
    print("repeat", r, "films per fold", g.map(len).to_dict())
    for k, v in g.items():
        add("fold", f"{r}_{k}", ref(~np.isin(film, v)))
ch, s = add("no reference", "C0=0", None)
print("changed without reference:")
for j in np.where(ch)[0]:
    p, q = full(j, s0[j]), full(j, s[j])
    print(
        films[j],
        [k for k, v in sets.items() if v[j]],
        "frames different",
        (p != q).sum(),
        "of",
        len(p),
        "M",
        round(M[j], 3),
    )
o = pd.DataFrame(out)
o.to_csv(O + "u_n2.csv", index=False)
pd.DataFrame(dict(film=films, margin=M, start=s0, **{f"f{k}": v for k, v in sets.items()})).to_csv(
    O + "u_n2_film.csv", index=False
)
print(o.to_string())
print("days", len(np.unique(date)))
for k, v in sets.items():
    print(k, "smallest margin", M[v].min(), films[v][M[v].argmin()])
print(o.groupby("kind").bound.max())
