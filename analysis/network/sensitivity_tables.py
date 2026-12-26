import glob
from network import *
from scipy.stats import t as tq

m = pd.read_csv(O + "meta.csv")
out = []
sh = pd.read_csv(O + "channel_order.csv").groupby("film")["shift"].max()
d, _ = primary(*data())


def load(folder):
    s = pd.concat(
        [pd.read_csv(f).assign(rep=i) for i, f in enumerate(sorted(glob.glob(folder + "scores_centred_?.csv.gz")))]
    )
    s = s[(s.label == "real") & (s.model == "network")]
    s["date"] = m.date.to_numpy()[s.row]
    s["film"] = m.film.to_numpy()[s.row]
    return s


def table(s, dm):
    s = s.assign(yc=s.y - s.date.map(dm))
    s["e"] = (s.yc - s.p) ** 2
    s["t"] = s.yc**2
    s["n"] = 1.0
    return s.groupby(["split", "rep", "date", "film"])[["n", "yc", "p", "e", "t"]].sum().reset_index()


def score(T, w=None):
    o = []
    for _, q in T.groupby("rep"):
        z = np.ones(len(q)) if w is None else w[q.film].to_numpy()
        y, p, g = q.yc.to_numpy() / q.n.to_numpy(), q.p.to_numpy() / q.n.to_numpy(), q.date.to_numpy()
        W = pd.Series(z).groupby(g).transform("sum").to_numpy()
        y, p = [v - pd.Series(v * z).groupby(g).transform("sum").to_numpy() / np.where(W > 0, W, 1) for v in (y, p)]
        o.append(
            (1 - (z * q.e).sum() / (z * q.t).sum(), (z * y * p).sum() / np.sqrt((z * y * y).sum() * (z * p * p).sum()))
        )
    return np.mean(o, 0)


def add(name, T, boot=False):
    for sp, q in T.groupby("split"):
        a = score(q)
        days = np.unique(q.date)
        n = len(days)
        J = np.stack([score(q[q.date != k]) for k in days]) if n > 2 else np.full((2, 2), np.nan)
        h = tq.ppf(0.975, max(n - 1, 1)) * np.sqrt((n - 1) / n * ((J - J.mean(0)) ** 2).sum(0))
        r = dict(
            variant=name,
            split=sp,
            films=q.film.nunique(),
            days=n,
            R2=a[0],
            R2_lo=a[0] - h[0],
            R2_hi=a[0] + h[0],
            r_film=a[1],
            r_lo=a[1] - h[1],
            r_hi=a[1] + h[1],
        )
        if boot:
            rng = np.random.default_rng(77)
            fd = q.groupby("film").date.first()
            B = []
            for _ in range(boot):
                w = pd.Series(0.0, index=fd.index)
                for k in days:
                    f = fd.index[fd == k]
                    w[f] = np.bincount(rng.integers(0, len(f), len(f)), minlength=len(f))
                B.append(score(q, w))
            lo, hi = np.nanquantile(B, [0.025, 0.975], 0)
            r.update(boot_R2_lo=lo[0], boot_R2_hi=hi[0], boot_r_lo=lo[1], boot_r_hi=hi[1])
        out.append(r)
