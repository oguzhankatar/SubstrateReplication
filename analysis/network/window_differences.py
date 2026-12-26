from network import *
from scipy.stats import t as tq

d, _ = primary(*data())
g, fi = d.date.to_numpy(), d.film.to_numpy()
films = np.unique(fi)
fd = pd.Series(g).groupby(fi).first()[films].to_numpy()
days = np.unique(g)
n = len(days)
R = [np.abs(np.load(OUT + f"attributions_{r}.npz")["eg_trained"].astype("f8")) for r in range(10)]
out = []


def one(name, V):
    M = np.stack([pd.Series(v).groupby(fi).mean()[films].to_numpy() for v in V])
    F = M.mean(0)
    J = np.array([F[fd != q].mean() for q in days])
    h = tq.ppf(0.975, n - 1) * np.hypot(
        np.sqrt((n - 1) / n * ((J - J.mean()) ** 2).sum()), M.mean(1).std(ddof=1) / np.sqrt(len(V))
    )
    out.append((name, F.mean(), F.mean() - h, F.mean() + h))
