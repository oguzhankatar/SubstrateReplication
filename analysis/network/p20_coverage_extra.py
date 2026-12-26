from itertools import combinations
from network import *
from scipy.stats import t as tq

mode, a0, a1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
D = 20000
d, _ = primary(*data())
g, fi = d.date.to_numpy(), d.film.to_numpy()
P4 = list(combinations(range(4), 2))
KS = (100, 4, 8, 16, 32)
size = pd.Series(fi).value_counts()
ok = np.sort(size.index[size >= 25].to_numpy())
fd = pd.Series(g).groupby(fi).first()
days = np.unique(g)
M = np.full((len(ok), 32), -1)
oday = fd[ok].to_numpy()
for i, f in enumerate(ok):
    k = np.flatnonzero(fi == f)
    M[i, : len(k)] = k


def pick(F, m, rng):
    o = []
    for j in range(F.shape[1]):
        c = M[F[:, j]]
        key = rng.random(c.shape)
        key[c < 0] = 2
        o.append(np.take_along_axis(c, np.argpartition(key, m[j] - 1, 1)[:, : m[j]], 1))
    return np.concatenate(o, 1)


if mode == "share":
    n = size[ok].to_numpy()
    C, E = 200, 4000
    at0 = np.r_[0, np.cumsum(n)[:-1]]
    fid = np.repeat(np.arange(len(ok)), n)
    out = []
    for i in range(len(ok)):
        M[i] = -1
        M[i, : n[i]] = at0[i] + np.arange(n[i])
    for q in np.arange(0, 0.91, 0.05):
        r = np.random.default_rng(4000 + round(q * 100))
        v = (np.sqrt(q) * r.normal(size=(len(ok), C))[fid] + np.sqrt(1 - q) * r.normal(size=(len(fid), C))).astype("f4")
        ref = (np.add.reduceat(v, at0, axis=0) / n[:, None]).mean(0)
        for si, k in enumerate(KS):
            u = np.random.default_rng(9000 + si)
            F = np.argsort(u.random((E, len(ok))), 1)[:, :k]
            m = [100 // k + (j < 100 % k) for j in range(k)]
            I = pick(F, m, u)
            at = np.r_[0, np.cumsum(m)[:-1]]
            cc, cf = [], []
            for b in range(0, E, 500):
                x = v[I[b : b + 500]]
                y = np.add.reduceat(x, at, axis=1) / np.array(m)[None, :, None]
                cc.append(np.abs(x.mean(1) - ref) <= tq.ppf(0.975, 99) * x.std(1, ddof=1) / 10)
                cf.append(np.abs(y.mean(1) - ref) <= tq.ppf(0.975, k - 1) * y.std(1, ddof=1) / np.sqrt(k))
            out.append((round(q, 2), k, np.concatenate(cc).mean(), np.concatenate(cf).mean()))
    pd.DataFrame(out, columns="share films cells films_unit".split()).to_csv(
        OUT + "expected_norep.csv", index=False, float_format="%.5f"
    )
    sys.exit()
A = []
for r in range(10):
    z = np.load(f"{O}run1/attributions_{r}.npz")
    assert (z["row"] == d.row.to_numpy()).all()
    c = np.abs(z["eg_trained"].astype("f8").reshape(len(d), -1, NW)).sum(2)
    A.append(np.stack([c[:, a] - c[:, b] for a, b in P4], 1))
A = np.stack(A, 1)
FM = np.stack([A[M[i][M[i] >= 0]].mean(0) for i in range(len(ok))])
out = []
tr = []
for left in range(a0, a1 + 1):
    use = np.flatnonzero(oday != days[left]) if left >= 0 else np.arange(len(ok))
    th = FM[use].mean(0)
    sT = th.std(0, ddof=1)
    oth = (th.sum(0) - th) / 9
    s9 = np.stack([np.delete(th, r, 0).std(0, ddof=1) for r in range(10)])
    for j in range(6):
        tr.append(
            (left, j, sT[j], *[FM[use][:, :, j].std(0, ddof=1).mean() / np.sqrt(k) for k in (4, 8, 16, 32, len(use))])
        )
    for si, k in enumerate(KS):
        if mode == "norep" and k > 32 and left >= 0:
            continue
        rng = np.random.default_rng((7000 if mode == "norep" else 3000) + 100 * (left + 1) + si)
        m = [100 // k + (j < 100 % k) for j in range(k)]
        F = (
            use[np.argsort(rng.random((D, len(use))), 1)[:, :k]]
            if mode == "norep"
            else use[rng.integers(0, len(use), (D, k))]
        )
        I = pick(F, m, rng)
        at = np.r_[0, np.cumsum(m)[:-1]]
        ref = th if mode == "norep" else oth
        H = np.zeros((3, 10, 6))
        W = 0.0
        for b in range(0, D, 2000):
            x = A[I[b : b + 2000]]
            q = x.mean(1)
            sc = x.std(1, ddof=1) / 10
            y = np.add.reduceat(x, at, axis=1) / np.array(m)[None, :, None, None]
            e = y.mean(1)
            v = y.var(1, ddof=1) / k
            H[0] += (np.abs(q - ref) <= tq.ppf(0.975, 99) * sc).sum(0)
            H[1] += (np.abs(e - ref) <= tq.ppf(0.975, k - 1) * np.sqrt(v)).sum(0)
            if mode == "retrain":
                w = (1 + 1 / 9) * s9**2
                df = (v + w) ** 2 / (v**2 / (k - 1) + w**2 / 8)
                H[2] += (np.abs(e - ref) <= tq.ppf(0.975, df) * np.sqrt(v + w)).sum(0)
        H /= D
        for r in range(10):
            for j in range(6):
                out.append((left, k, r, j, H[0, r, j], H[1, r, j], H[2, r, j] if mode == "retrain" else np.nan))
pd.DataFrame(out, columns="left films refit pair cells films_unit films_wide".split()).to_csv(
    OUT + f"coverage_{mode}_{a0}_{a1}.csv", index=False, float_format="%.6f"
)
if mode == "retrain":
    pd.DataFrame(tr, columns="left pair sd_trainings se4 se8 se16 se32 se_all".split()).to_csv(
        OUT + f"training_sd_{a0}_{a1}.csv", index=False, float_format="%.8f"
    )
print(mode, a0, a1, "films", len(ok))
