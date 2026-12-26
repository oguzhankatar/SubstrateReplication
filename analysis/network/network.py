import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch, torch.nn as nn
import sys, numpy as np, pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
torch.set_num_threads(int(os.environ.get("NETWORK_THREADS", 4)))
O = "analysis/network/"
OUT = os.environ.get("NETWORK_OUT", O + "results/")
os.makedirs(OUT, exist_ok=True)
CH = ["ND", "LP725", "LP780", "SP775"]
WIN = [(0, 2), (2, 9), (9, 17), (17, 69), (69, 81), (81, 102)]
NW = len(WIN)
SEC = np.array([b - a for a, b in WIN]) * 7 / 3.0
DEV_OFF = {20230502, 20230607, 20230613, 20230808, 20230829}


def data(dev=False, repair=True):
    d = pd.read_csv(O + "meta.csv")
    d["row"] = np.arange(len(d))
    f = d.FF_forward
    f = f * 100 if f.quantile(0.99) <= 1.5 else f
    k = (
        d.PCE_forward.between(0, 30)
        & f.between(20, 90)
        & (d.date != 20230425)
        & (d.evac_duration == 720)
        & (d.molarity.round(3) == 0.67)
        & (d.ratio == 1)
    )
    if dev:
        k &= ~d.date.isin(DEV_OFF)
    d = d[k].reset_index(drop=True)
    d["y"] = d.PCE_forward
    Z = np.load(O + ("restored.npz" if repair else "raw.npz"))["L"][d.row.to_numpy()].astype("f4")
    assert np.isfinite(Z).all()
    d["nday"] = d.groupby("date").film.transform("nunique")
    return d, Z


def primary(d, Z):
    k = (d.nday >= 6).to_numpy()
    d = d[k].reset_index(drop=True)
    return d, day_centre(Z[k], d.date.to_numpy())


def day_centre(v, g):
    s = v.shape
    w = v.reshape(len(v), -1).astype("f8")
    return (w - pd.DataFrame(w).groupby(g).transform("mean").to_numpy()).reshape(s).astype(v.dtype)


def centre_train(y, g, tr):
    return y[tr] - pd.Series(y[tr]).groupby(g[tr]).transform("mean").to_numpy()


class CNN(nn.Module):
    def __init__(s, c=4, w=24, p=0.3):
        super().__init__()
        s.g = nn.Sequential(
            nn.Conv1d(c, w, 7, 2, 3),
            nn.BatchNorm1d(w),
            nn.ReLU(),
            nn.Conv1d(w, w, 5, 2, 2),
            nn.BatchNorm1d(w),
            nn.ReLU(),
            nn.Conv1d(w, w, 3, 1, 1),
            nn.BatchNorm1d(w),
            nn.ReLU(),
        )
        s.h = nn.Sequential(nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Dropout(p), nn.Linear(4 * w, 1))

    def forward(s, x):
        return s.h(s.g(x))[:, 0]


class Net:
    def __init__(s, net, mu, sd, ym, ys):
        s.net, s.mu, s.sd, s.ym, s.ys = net.eval(), mu, sd, ym, ys

    def x(s, Q):
        return torch.tensor((Q - s.mu) / s.sd, dtype=torch.float32)

    def __call__(s, Q):
        with torch.no_grad():
            return s.net(s.x(Q)).numpy() * s.ys + s.ym


def train(Z, y, seed, ep=40, lr=2e-3, wd=1e-2, B=128):
    torch.manual_seed(seed)
    mu = Z.mean((0, 2), keepdims=True)
    sd = Z.std((0, 2), keepdims=True)
    ym, ys = y.mean(), y.std()
    X = torch.tensor((Z - mu) / sd, dtype=torch.float32)
    Y = torch.tensor((y - ym) / ys, dtype=torch.float32)
    n = CNN(Z.shape[1])
    o = torch.optim.AdamW(n.parameters(), lr, weight_decay=wd)
    sc = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=ep * (len(X) // B + 1))
    g = torch.Generator().manual_seed(seed)
    n.train()
    for _ in range(ep):
        for i in torch.randperm(len(X), generator=g).split(B):
            if len(i) >= 8:
                o.zero_grad()
                nn.functional.smooth_l1_loss(n(X[i]), Y[i]).backward()
                o.step()
            sc.step()
    return Net(n, mu, sd, ym, ys)


def random_net(f, seed):
    torch.manual_seed(seed)
    return Net(CNN(), f.mu, f.sd, f.ym, f.ys)


def windows(A):
    return np.stack([A[..., a:b].sum(-1) for a, b in WIN], -1)


def expected_gradients(f, Q, T, rng, m=200, chunk=4096):
    q = f.x(Q)
    t = f.x(T)
    A = np.zeros((len(Q), Q.shape[1], NW))
    r = np.repeat(np.arange(len(Q)), m)
    b = rng.integers(0, len(T), len(r))
    u = torch.tensor(rng.random((len(r), 1, 1)), dtype=torch.float32)
    for s in range(0, len(r), chunk):
        e = slice(s, s + chunk)
        d = q[r[e]] - t[b[e]]
        x = (t[b[e]] + u[e] * d).requires_grad_(True)
        (g,) = torch.autograd.grad(f.net(x).sum(), x)
        np.add.at(A, r[e], windows((g * d).numpy()))
    return A / m * f.ys


def occlusion(f, Q, T):
    b = T.mean(0)
    p = f(Q)
    o = np.zeros((len(Q), Q.shape[1], NW))
    for c in range(Q.shape[1]):
        for w, (i, j) in enumerate(WIN):
            K = Q.copy()
            K[:, c, i:j] = b[c, i:j]
            o[:, c, w] = p - f(K)
    return o


def hirescam(f, Q):
    a = f.net.g(f.x(Q)).detach().requires_grad_(True)
    (g,) = torch.autograd.grad(f.net.h(a).sum(), a)
    return windows(np.repeat((a * g).sum(1).detach().numpy(), 4, 1)[:, : Q.shape[2]] / 4) * f.ys


def folds(film, date, seed, k=5):
    r = np.random.default_rng(seed)
    n = 0
    o = {}
    p = r.permutation(k)
    for q in r.permutation(np.unique(date)):
        for f in r.permutation(np.unique(film[date == q])):
            o[f] = p[n % k]
            n += 1
    return np.array([o[f] for f in film])


def shuffle_labels(y, film, seed):
    r = np.random.default_rng(seed)
    u = np.unique(film)
    m = pd.Series(y).groupby(film).mean()
    e = y - m[film].to_numpy()
    return pd.Series(m[u].to_numpy()[r.permutation(len(u))], index=u)[film].to_numpy() + r.permutation(e)
