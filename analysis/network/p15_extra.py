from window_differences import *

S = [np.abs(np.load(OUT + f"attributions_{r}.npz")["eg_shuffled"].astype("f8")) for r in range(10)]
sec = lambda L, w: [(r.sum(1) / SEC)[:, w] for r in L]
for w in range(NW):
    one(f"trained, per second, window {w + 1}", sec(R, w))
    one(f"shuffled, per second, window {w + 1}", sec(S, w))
    one(f"trained, whole window {w + 1}", [r.sum(1)[:, w] for r in R])
for w in range(2, NW):
    a, b = sec(S, 1), sec(S, w)
    one(f"shuffled, per second, window 2 - {w + 1}", [x - y for x, y in zip(a, b)])
    one(f"trained, whole window 2 - {w + 1}", [r.sum(1)[:, 1] - r.sum(1)[:, w] for r in R])
a, b, c, e = sec(R, 1), sec(R, 2), sec(S, 1), sec(S, 2)
one("excess of trained over shuffled, per second, window 2 - 3", [w - x - y + z for w, x, y, z in zip(a, b, c, e)])
one("ND, per second, window 2 - 3", [(r[:, 0] / SEC)[:, 1] - (r[:, 0] / SEC)[:, 2] for r in R])
W = pd.DataFrame(out, columns="what value lo hi".split())
prim = d.copy()

from sensitivity_tables import table, score, load, sh

out = []


def ab(name, T):
    P, Q = T[T.split == "a"], T[T.split == "b"]
    f = lambda k: score(P[P.date != k])[0] - score(Q[Q.date != k])[0]
    days = np.unique(T.date)
    n = len(days)
    J = np.array([f(k) for k in days])
    h = tq.ppf(0.975, n - 1) * np.sqrt((n - 1) / n * ((J - J.mean()) ** 2).sum())
    out.append(("new cells - new films, " + name, f(-1), f(-1) - h, f(-1) + h))


dm = prim.groupby("date").y.mean()
T = table(load(OUT), dm)
ab("main", T)
for r in range(3):
    ab(f"repeat {r + 1}", T[T.rep == r])
ab("days of the selection set", T[~T.date.isin(DEV_OFF)])
ab("days outside the selection set", T[T.date.isin(DEV_OFF)])
ab("stored channel order", table(load("analysis/network/sensitivity/norepair/"), dm))
ab(
    "without films with a changed order",
    table(
        load("analysis/network/sensitivity/unshifted/"),
        prim[~prim.film.isin(sh.index[sh > 0])].groupby("date").y.mean(),
    ),
)
o = pd.concat([W, pd.DataFrame(out, columns=W.columns)])
o.to_csv(OUT + "extra.csv", index=False, float_format="%.6f")
print(o.round(4).to_string())
