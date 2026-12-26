from network import *
from input_reference import input_abs
from itertools import combinations
from scipy.stats import t as tq

nr = int(sys.argv[1])
dev = "dev" in sys.argv
tag = "_dev" * dev
d, X = primary(*data(dev))
g, fi = d.date.to_numpy(), d.film.to_numpy()
films = np.unique(fi)
fday = pd.Series(g).groupby(fi).first()[films].to_numpy()
days = np.unique(g)
nd = len(days)
size = pd.Series(fi).value_counts()[films].to_numpy()
Z = [dict(np.load(OUT + f"attributions_{r}{tag}.npz")) for r in range(nr)]
[z.update(input=input_abs(X, z["fold"])) for z in Z]
FM = lambda v: pd.DataFrame(v.reshape(len(v), -1)).groupby(fi).mean().to_numpy()
rows = []
QU = [f"{m}_{k}" for m in ("eg", "occ", "hrc") for k in ("trained", "random", "shuffled")] + ["input"]


def jack(F, fn=lambda v: v.mean(0)):
    a = fn(F)
    J = np.stack([fn(F[fday != q]) for q in days])
    return a, np.sqrt((nd - 1) / nd * ((J - J.mean(0)) ** 2).sum(0))


def share(v):
    v = v.reshape(len(v), -1)
    m = pd.DataFrame(v).groupby(fi).mean().to_numpy()
    w = ((v - pd.DataFrame(v).groupby(fi).transform("mean").to_numpy()) ** 2).sum(0) / (len(v) - len(films))
    b = np.maximum(m.var(0, ddof=1) - w * (1 / size).mean(), 0)
    return b / (b + w)


exp = pd.concat([pd.read_csv(OUT + f"expected_{p}{tag}.csv") for p in range(4)])
pr = list(combinations(range(20), 2))
cp4 = list(combinations(range(4), 2))
wp = list(combinations(range(1, NW), 2))
for q in QU:
    R = [np.abs(z[q].astype("f8")) for z in (Z if q != "input" else Z[:1])]
    ch = R[0].ndim == 3
    M = np.stack([FM(r) for r in R])
    a, sd_ = jack(M.mean(0))
    sr = M.mean(1).std(0, ddof=1) if len(R) > 1 else np.zeros_like(a)
    sr2 = sr / np.sqrt(len(R))
    sf = M.mean(0).std(0, ddof=1) / np.sqrt(len(films))
    C = np.mean(R, 0).reshape(len(d), -1)
    sc = C.std(0, ddof=1) / np.sqrt(len(d))
    for j in range(len(a)):
        c, w = divmod(j, NW) if ch else (-1, j)
        rows.append(
            (
                q,
                CH[c] if ch else "all",
                w + 1,
                a[j],
                a[j] / SEC[w],
                sc[j],
                sf[j],
                sd_[j],
                sr[j],
                sr2[j],
                tq.ppf(0.975, nd - 1) * np.hypot(sd_[j], sr2[j]),
            )
        )
    if ch:
        S1, S2, E = [], [], []
        for r in R:
            c = r.sum(2)
            w = r.sum(1) / SEC
            S1.append(share(np.stack([c[:, i] - c[:, j] for i, j in cp4], 1)))
            S2.append(share(np.stack([w[:, i] - w[:, j] for i, j in wp], 1)))
        for nm, S in (("channels", S1), ("windows", S2)):
            print(
                q,
                nm,
                "film share of the difference",
                np.mean(S).round(3),
                "range",
                np.mean(S, 0).round(2),
                "expected coverage",
                {
                    int(k): round(float(np.mean([np.interp(S, h.share, h.cells)])), 3)
                    for k, h in exp.sort_values("share").groupby("films")
                },
            )
        V = np.stack([(r / SEC)[..., 1:].reshape(len(d), -1) for r in R])
        D = np.stack([V[..., i] - V[..., j] for i, j in pr], -1)
        o = {}
        for u, f in (
            ("cells", lambda v: v),
            ("films", lambda v: FM(v)),
            ("days", lambda v: pd.DataFrame(FM(v)).groupby(fday).mean().to_numpy()),
        ):
            o[u] = np.mean(
                [
                    (np.abs(x.mean(0)) > tq.ppf(0.975, len(x) - 1) * x.std(0, ddof=1) / np.sqrt(len(x))).mean()
                    for x in (f(v) for v in D)
                ]
            )
        print(q, "share of the 190 pairs with a decided order", {k: round(float(v), 3) for k, v in o.items()})
o = pd.DataFrame(
    rows,
    columns="quantity channel window value per_second se_cells se_films se_days sd_refits se_refits half95".split(),
)
o.to_csv(OUT + f"importance{tag}.csv", index=False, float_format="%.6f")
print(o[o.quantity.isin(["eg_trained", "occ_trained", "hrc_trained"])].round(4).to_string())
