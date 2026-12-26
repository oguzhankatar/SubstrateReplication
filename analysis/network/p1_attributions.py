import time
from network import *

dev = "dev" in sys.argv
d, X = primary(*data(dev))
y, g, fi = d.y.to_numpy(), d.date.to_numpy(), d.film.to_numpy()
for r in range(int(sys.argv[1]), int(sys.argv[2]) + 1):
    t0 = time.time()
    fo = folds(fi, g, 300 + r)
    rng = np.random.default_rng(400 + r)
    n = len(d)
    R = {}
    nets = {}

    def put(name, te, v):
        R.setdefault(name, np.zeros((n, *np.shape(v)[1:])))[te] += v

    for k in range(5):
        tr, te = np.flatnonzero(fo != k), np.flatnonzero(fo == k)
        yt = centre_train(y, g, tr)
        ys = shuffle_labels(yt, fi[tr], 500 + 10 * r + k)
        put("input", te, np.stack([(X[te] - X[tr].mean(0))[..., a:b].mean(-1) for a, b in WIN], -1))
        for s in range(3):
            q = 100000 + 1000 * r + 10 * k + s
            f = train(X[tr], yt, q)
            h = train(X[tr], ys, q + 500000)
            nets[k, s] = (f, h, random_net(f, q + 900000))
            for tag, m in (("trained", f), ("random", nets[k, s][2]), ("shuffled", h)):
                put("pred_" + tag, te, m(X[te])[:, None] / 3)
                put("eg_" + tag, te, expected_gradients(m, X[te], X[tr], rng) / 3)
                put("occ_" + tag, te, occlusion(m, X[te], X[tr]) / 3)
                put("hrc_" + tag, te, hirescam(m, X[te]) / 3)
    torch.save(
        {q: [(m.net.state_dict(), m.mu, m.sd, m.ym, m.ys) for m in v] for q, v in nets.items()},
        OUT + f'ag_{r}{"_dev" * dev}.pt',
    )
    np.savez_compressed(
        OUT + f'attributions_{r}{"_dev" * dev}.npz',
        row=d.row.to_numpy(),
        fold=fo,
        **{k: v.astype("f4") for k, v in R.items()},
    )
    print("refit", r, len(d), "cells", round(time.time() - t0), "s", flush=True)
