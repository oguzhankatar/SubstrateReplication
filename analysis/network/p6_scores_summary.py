from network import *
from scipy.stats import t as tq

dev = "dev" in sys.argv
s = pd.concat(
    [
        pd.read_csv(OUT + f'scores_{f}_{r}{"_dev" * dev}.csv.gz').assign(rep=r)
        for f in ("centred", "uncentred")
        for r in range(int(sys.argv[1]))
    ]
)
m = pd.read_csv(O + "meta.csv")
s["date"] = m.date.to_numpy()[s.row]
s["film"] = m.film.to_numpy()[s.row]
s["pos"] = m.patchID.to_numpy()[s.row]
d0, _ = data(dev)
dm = d0.groupby("date").y.mean()
s["yc"] = s.y - np.where(s.form == "centred", s.date.map(dm), 0.0)


def parts(q, ref, ok):
    u, v, sst = q.yc - ref, q.p - ref, ((q.yc - ref) ** 2).sum()
    gu, gv = u.groupby(q.film).transform("mean"), v.groupby(q.film).transform("mean")
    a, b = u - gu, v - gv
    c, e = a - a.groupby(q.pos).transform("mean"), b - b.groupby(q.pos).transform("mean")
    return (
        ((gu**2).sum() - ((gu - gv) ** 2).sum()) / sst,
        ((a**2).sum() - ((a - b) ** 2).sum()) / sst,
        np.corrcoef(a, b)[0, 1] if ok else np.nan,
        np.corrcoef(c, e)[0, 1] if ok else np.nan,
    )


def stat(k):
    o = {}
    for (sp, r), q in k.groupby(["split", "rep"]):
        ref = q.yc.mean() if q.form.iloc[0] == "uncentred" else 0.0
        f = q.groupby(["date", "film"])[["yc", "p"]].mean()
        f = f - f.groupby("date").transform("mean")
        ok = f.p.std() > 1e-9
        o.setdefault(sp, []).append(
            (
                1 - ((q.yc - q.p) ** 2).sum() / ((q.yc - ref) ** 2).sum(),
                (q.yc - q.p).abs().mean(),
                np.corrcoef(f.yc, f.p)[0, 1] if ok else np.nan,
                *parts(q, ref, ok),
            )
        )
    a = {q: np.mean(v, 0) for q, v in o.items()}
    a["a-b"] = a["a"] - a["b"]
    a["b-c"] = a["b"] - a["c"]
    return a


out = []
for key, k in s.groupby(["form", "label", "model"]):
    a = stat(k)
    days = np.unique(k.date)
    J = [stat(k[k.date != q]) for q in days]
    n = len(days)
    for sp in a:
        v = np.stack([j[sp] for j in J])
        se = np.sqrt((n - 1) / n * ((v - v.mean(0)) ** 2).sum(0))
        h = tq.ppf(0.975, n - 1) * se
        out.append((*key, sp, *sum(([a[sp][i], a[sp][i] - h[i], a[sp][i] + h[i]] for i in range(7)), [])))
o = pd.DataFrame(
    out,
    columns="form label model split R2 R2_lo R2_hi MAE MAE_lo MAE_hi r_film r_lo r_hi R2_films Rf_lo Rf_hi R2_within Rw_lo Rw_hi r_within rw_lo rw_hi r_within_pos rp_lo rp_hi".split(),
)
o.to_csv(OUT + f'scores_summary{"_dev" * dev}.csv', index=False, float_format="%.5f")
print(o[(o.label == "real") | (o.model == "network")].round(3).to_string())
