from common2 import *

rng = np.random.default_rng(77)
c, _ = row_cells("A2_F1_f")
f = pd.factorize(c.film)[0]
k = pd.factorize(c.film + "/" + c.cpn.astype(str))[0]
a, b = [], []
for z in range(500):
    c["y"] = (
        1.5**0.5 * rng.normal(size=f.max() + 1)[f]
        + 1.2**0.5 * rng.normal(size=k.max() + 1)[k]
        + 3**0.5 * rng.normal(size=len(c))
    )
    for o, p in ((a, True), (b, False)):
        e = estimate(c, True, p)
        o.append((e.sub, e.coup, e.cell))
for n, v in (("position step", a), ("none", b)):
    v = np.array(v)
    print(n, v.mean(0).round(4), "+-", (v.std(0) / 500**0.5).round(4), "true 1.5 1.2 3")
