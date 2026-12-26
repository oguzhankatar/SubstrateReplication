import time
from network import *

dev = "dev" in sys.argv
d, X = primary(*data(dev))
g, fi = d.date.to_numpy(), d.film.to_numpy()
fo = folds(fi, g, 600)
n = len(d)
for t in range(int(sys.argv[1]), int(sys.argv[2]) + 1):
    if t % NW == 0:
        continue
    t0 = time.time()
    c, w = divmod(t, NW)
    v = X[:, c, WIN[w][0] : WIN[w][1]].mean(1).astype("f8")
    v = (v - v.mean()) / v.std()
    y = v + np.random.default_rng(700 + t).normal(0, np.sqrt(0.7 / 0.3), n)
    rng = np.random.default_rng(800 + t)
    R = dict(pred=np.zeros((n, 1)), eg=np.zeros((n, 4, NW)), occ=np.zeros((n, 4, NW)), hrc=np.zeros((n, NW)))
    for k in range(5):
        tr, te = np.flatnonzero(fo != k), np.flatnonzero(fo == k)
        yt = centre_train(y, g, tr)
        for s in range(3):
            f = train(X[tr], yt, 2000000 + 100 * t + 10 * k + s)
            for q, z in (
                ("pred", f(X[te])[:, None]),
                ("eg", expected_gradients(f, X[te], X[tr], rng, 50)),
                ("occ", occlusion(f, X[te], X[tr])),
                ("hrc", hirescam(f, X[te])),
            ):
                R[q][te] += z / 3
    np.savez_compressed(
        OUT + f'target_{t}{"_dev" * dev}.npz', row=d.row.to_numpy(), y=y, **{q: z.astype("f4") for q, z in R.items()}
    )
    print(CH[c], "window", w + 1, round(time.time() - t0), "s", flush=True)
