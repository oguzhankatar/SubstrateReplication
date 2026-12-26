from p1_alarm import *

rng = np.random.default_rng(909)
z = two_or_more(sec(A2(), "F2")).reset_index(drop=True)
U = {g: M[valid(M, "4x4", 4)] for g, M in matrix(z, z.y.values, True).items()}
U = {g: M for g, M in U.items() if len(M) >= 8}
w = np.array([len(M) - 1.0 for M in U.values()])
P = []
for q in range(10):
    r = []
    for M in U.values():
        s = 0
        for _ in range(10):
            ix = rng.random((4000, len(M))).argsort(1)[:, :8]
            X = draw_test(M[ix], 4, "4x4")
            s += tt(X[:, :4].reshape(4000, -1), X[:, 4:].reshape(4000, -1), 30)[0].mean()
        r.append(s / 10)
    P.append(r)
P = np.array(P)
f = lambda r: jk([np.delete(w * r, i).sum() / np.delete(w, i).sum() for i in range(len(w))])
o = [f(r) for r in P]
print("pooled %.6f, mean of parts %.6f, mc %.6f" % (f(P.mean(0)), np.mean(o), np.std(o, ddof=1) / 10**0.5))
