from network import *
from scipy.stats import t as tq

dev = "dev" in sys.argv
d, _ = primary(*data(dev))
fi = d.film.to_numpy()
size = pd.Series(fi).value_counts()
ok = np.sort(size.index[size >= 25].to_numpy())
n = size[ok].to_numpy()
C, D = 200, 4000
part = int(sys.argv[1])
out = []
M = np.full((len(ok), 32), -1)
at0 = np.r_[0, np.cumsum(n)[:-1]]
fid = np.repeat(np.arange(len(ok)), n)
for i in range(len(ok)):
    M[i, : n[i]] = at0[i] + np.arange(n[i])
for q in np.arange(0, 0.91, 0.05)[part::4]:
    r = np.random.default_rng(4000 + round(q * 100))
    v = (np.sqrt(q) * r.normal(size=(len(ok), C))[fid] + np.sqrt(1 - q) * r.normal(size=(len(fid), C))).astype("f4")
    ref = np.add.reduceat(v, at0, axis=0) / n[:, None]
    ref = ref.mean(0)
    for si, k in enumerate((100, 4, 8, 16, 32)):
        g = np.random.default_rng(5000 + si)
        F = g.integers(0, len(ok), (D, k))
        m = [100 // k + (j < 100 % k) for j in range(k)]
        I = []
        for j in range(k):
            c = M[F[:, j]]
            key = g.random(c.shape)
            key[c < 0] = 2
            I.append(np.take_along_axis(c, np.argsort(key, 1)[:, : m[j]], 1))
        I = np.concatenate(I, 1)
        at = np.r_[0, np.cumsum(m)[:-1]]
        cc, cf = [], []
        for b in range(0, D, 500):
            x = v[I[b : b + 500]]
            y = np.add.reduceat(x, at, axis=1) / np.array(m)[None, :, None]
            cc.append(np.abs(x.mean(1) - ref) <= tq.ppf(0.975, 99) * x.std(1, ddof=1) / 10)
            cf.append(np.abs(y.mean(1) - ref) <= tq.ppf(0.975, k - 1) * y.std(1, ddof=1) / np.sqrt(k))
        out.append((round(q, 2), k, np.concatenate(cc).mean(), np.concatenate(cf).mean()))
o = pd.DataFrame(out, columns="share films cells films_unit".split())
o.to_csv(OUT + f'expected_{part}{"_dev" * dev}.csv', index=False, float_format="%.5f")
print(o.pivot(index="share", columns="films", values=["cells", "films_unit"]).round(3).to_string())
