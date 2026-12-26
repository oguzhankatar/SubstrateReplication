from job_lists import *

ORD = np.stack([np.roll(np.arange(4), s) for s in range(4)])
JUMP = np.log(1.8)
pos = lambda x: np.maximum(x, 0)
z = np.load(O + "signals.npz")
X, n = z["X"], z["n"]
d = pd.read_csv(O + "meta.csv")
film, day = d.film.to_numpy(), d.date.to_numpy()


def ref(keep):
    return np.log(np.nanmedian(X[keep][:, :, :3], (0, 2)))


def starts(S, vac):
    m = S.shape[1]
    E = S[ORD]
    lev = (
        0.3 * pos(E[:, 1:].max(1) - E[:, 0])
        + 0.3 * pos(E[:, 2] - E[:, 1])
        + 0.1 * pos(E[:, 1] - E[:, 3]) * (np.arange(m) < vac)
    )
    J = np.r_[0, np.abs(np.diff(S, axis=1)).max(0)]
    C = np.where(np.eye(4) > 0, 0.0, np.inf)
    back = np.zeros((m, 4, 4), int)
    for t in range(1, m):
        step = np.minimum(np.abs(E[None, :, :, t] - E[:, None, :, t - 1]), 1.5).sum(2) + (
            0.6 if J[t] > JUMP else 9.0
        ) * (1 - np.eye(4))
        W = C[:, :, None] + step[None]
        back[t] = W.argmin(1)
        C = W.min(1) + lev[:, t]
    P = np.zeros((4, m), int)
    for a in range(4):
        P[a, -1] = C[a].argmin()
        for t in range(m - 1, 0, -1):
            P[a, t - 1] = back[t, a, P[a, t]]
        assert P[a, 0] == a
    return C.min(1), P, E[:, :, 0]


k0 = pd.read_csv(O + "channel_order.csv")
R0 = ref(np.ones(len(d), bool))
V = {}
for f, k in d.groupby("film", sort=False):
    i = k.index.values
    m = int(n[i].min())
    S = pd.DataFrame(np.log(np.maximum(np.nanmedian(X[i][:, :, :m].astype("f8"), 0), 1.0)).T).ffill().bfill().values.T
    V[f] = starts(S, int(k.evac_duration.iloc[0] - 180))
films = list(V)
base = {}
cost = lambda f, R: V[f][0] + (np.abs(V[f][2] - R).sum(1) if R is not None else 0.0)
for f in films:
    a = int(cost(f, R0).argmin())
    base[f] = a
    p = V[f][1][a]
    c = np.r_[0, np.flatnonzero(np.diff(p)) + 1]
    q = k0[k0.film == f]
    assert (q.frame.to_numpy() == c).all() and (q["shift"].to_numpy() == p[c]).all(), f
D, _ = data()
A, _ = primary(D, np.zeros((len(D), 4, 102), "f4"))
G = {"128": set(A.film), "132": set(D.film), "348": set(films)}
mar = {f: np.diff(np.sort(cost(f, R0))[:2])[0] for f in films}
variants = [(f"day {q}", ref(day != q)) for q in np.unique(day)]
for r in range(3):
    dd = jobs(r)[0]
    fo = folds(dd.film.to_numpy(), dd.date.to_numpy(), 100 + r)
    variants += [
        (f"repeat {r} fold {k}", ref(~np.isin(film, np.unique(dd.film.to_numpy()[fo == k])))) for k in range(5)
    ]
rows = []
for name, R in variants + [("no reference", None)]:
    ch = {f for f in films if int(cost(f, R).argmin()) != base[f]}
    bound = 2 * np.abs(R - R0).sum() if R is not None else np.nan
    rows.append(
        (
            name,
            bound,
            *[len(ch & G[g]) for g in G],
            *[sum(mar[f] <= bound for f in G[g]) if R is not None else np.nan for g in G],
        )
    )
o = pd.DataFrame(rows, columns=["variant", "bound"] + ["changed_" + g for g in G] + ["uncertified_" + g for g in G])
o.to_csv(OUT + "ref.csv", index=False, float_format="%.6f")
print(o.to_string())
print(
    "films",
    {g: len(G[g]) for g in G},
    "smallest margin",
    {g: round(min(mar[f] for f in G[g]), 3) for g in G},
    "largest bound",
    round(o.bound.max(), 4),
    "REF",
    R0.round(3),
)
