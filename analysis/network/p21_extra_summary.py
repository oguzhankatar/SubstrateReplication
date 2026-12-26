import glob
from network import *
from scipy.stats import t as tq

m = pd.read_csv(O + "meta.csv")
D, _ = data()
K = O + "run1/"


def read(pat, keep=None):
    s = pd.concat([pd.read_csv(pat.format(r)).assign(rep=r) for r in range(3)])
    s = s[s.label == "real"] if "label" in s else s
    s["date"] = m.date.to_numpy()[s.row]
    return s


def jack(f, days):
    J = np.array([f(k) for k in days], float)
    n = len(days)
    a = f(None)
    h = tq.ppf(0.975, n - 1) * np.sqrt((n - 1) / n * ((J - J.mean(0)) ** 2).sum(0))
    return a, a - h, a + h


U, C, W = (
    read(OUT + "same_cells_{}.csv.gz"),
    read(K + "scores_centred_{}.csv.gz"),
    read(K + "scores_uncentred_{}.csv.gz"),
)
rows = []


def table(s):
    s = s.copy()
    b = s[s.model == "mean"].set_index(["split", "rep", "row"]).p.rename("base")
    return s[s.model != "mean"].join(b, on=["split", "rep", "row"])


U, C, W = table(U), table(C), table(W)


def scores(q):
    e = q.y - q.p
    g = q.groupby("date")
    ed, yd = g.y.transform("mean") - g.p.transform("mean"), q.y - g.y.transform("mean")
    s = (e**2).sum()
    return np.array(
        [
            1 - s / ((q.y - q.base) ** 2).sum(),
            1 - s / ((q.y - q.y.mean()) ** 2).sum(),
            1 - ((e - ed) ** 2).sum() / (yd**2).sum(),
            (ed**2).sum() / s,
        ]
    )


def mean(s, k):
    s = s if k is None else s[s.date != k]
    return np.mean([scores(q) for _, q in s.groupby("rep")], 0)


NM = ["R2_train", "R2_test", "R2_day", "share_day"]
for name, s in (("uncentred, same cells", U), ("uncentred, 132 films", W), ("centred", C)):
    for (sp, mo), q in s[s.model.isin(["network", "ridge", "boosting"])].groupby(["split", "model"]):
        a, lo, hi = jack(lambda k: mean(q, k), np.unique(q.date))
        rows += [(name, sp, mo, n, *v) for n, *v in zip(NM, a, lo, hi) if name != "centred" or n == "R2_day"]
for sp in "abc":
    for mo in ("network", "ridge", "boosting"):
        u, c = (s[(s.split == sp) & (s.model == mo)] for s in (U, C))
        a, lo, hi = jack(lambda k: mean(c, k)[2] - mean(u, k)[2], np.unique(u.date))
        rows.append(("centred - uncentred", sp, mo, "R2_day", a, lo, hi))
    u, c = (U[(U.split == sp) & (U.model == mo)] for mo in ("network", "ridge"))
    a, lo, hi = jack(lambda k: mean(u, k)[0] - mean(c, k)[0], np.unique(u.date))
    rows.append(("uncentred, same cells", sp, "network - ridge", "R2_train", a, lo, hi))
o = pd.DataFrame(rows, columns="form split model score value lo hi".split())
o.to_csv(OUT + "same_cells_summary.csv", index=False, float_format="%.6f")
print(o.round(3).to_string())
rows = []
for mode in ("norep", "retrain"):
    q = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(OUT + f"coverage_{mode}_*.csv"))])
    assert not q.duplicated(["left", "films", "refit", "pair"]).any()
    for k, x in q.groupby("films"):
        for u in ("cells", "films_unit", "films_wide"):
            if x[u].isna().all():
                continue
            v = x.groupby("left")[u].mean()
            J = v.drop(-1)
            n = len(J)
            h = (
                tq.ppf(0.975, n - 1) * np.sqrt((n - 1) / n * ((J - J.mean()) ** 2).sum())
                if k <= 32 and n == 12
                else np.nan
            )
            rows.append(
                (
                    mode,
                    k,
                    u,
                    v[-1],
                    v[-1] - h,
                    v[-1] + h,
                    x[x.left == -1].groupby("refit")[u].mean().std(ddof=1),
                    118 * (1 - (117 / 118) ** k),
                )
            )
o = pd.DataFrame(rows, columns="mode films unit value lo hi sd_trainings distinct_with_replacement".split())
o.to_csv(OUT + "coverage_extra_summary.csv", index=False, float_format="%.6f")
print(o.round(3).to_string())
t = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(OUT + "training_sd_*.csv"))])
print(t[t.left == -1].round(5).to_string())
