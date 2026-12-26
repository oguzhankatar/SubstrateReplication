import os, sys
import numpy as np, pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "analysis", "program1"), os.path.join(R, "analysis", "program2")]
NOTES = []
import common as one
import common2 as two


def series(rng, sub, coup, cell, days=8, films=6, coupons=8, cells=4, lost=0.15, position=1.0):
    g, f, c, p = (
        x.ravel() for x in np.meshgrid(range(days), range(films), range(coupons), range(cells), indexing="ij")
    )
    y = (
        2 * rng.normal(size=days)[g]
        + sub**0.5 * rng.normal(size=(days, films))[g, f]
        + coup**0.5 * rng.normal(size=(days, films, coupons))[g, f, c]
        + cell**0.5 * rng.normal(size=len(g))
    )
    d = pd.DataFrame(
        dict(g=g, f=f, c=c + 1, pos=10 * (c + 1) + p + 1, y=y + position * rng.normal(size=(coupons, cells))[c, p])
    )
    return d[rng.random(len(d)) > lost].reset_index(drop=True)


def first(d, coupon):
    z = pd.DataFrame(dict(g=d.g, film=d.g.astype(str) + "_" + d.f.astype(str), pos=d.pos, coupon=d.c, unit=d.g, y=d.y))
    return one.Data(z, coupon).components()


def second(d, coupon):
    e = two.estimate(
        pd.DataFrame(
            dict(
                grp=d.g.astype(str),
                film=d.g.astype(str) + "_" + d.f.astype(str),
                cpn=d.c,
                pos=d.pos,
                unit=d.g.astype(str),
                y=d.y,
            )
        ),
        coupon,
        coupon,
    )
    return np.array([e.sub, e.coup, e.cell])


def recover(true, coupon, n=300, **k):
    rng = np.random.default_rng(20261226)
    r = []
    for i in range(n):
        d = series(rng, *true, **k)
        a = first(d, coupon)
        if i < 25:
            assert np.allclose(a, second(d, coupon), rtol=0, atol=1e-9), "the two programs differ"
        r.append(a)
    m, s = np.mean(r, 0), np.std(r, 0, ddof=1) / n**0.5
    NOTES.append(f"true {true}, mean of {n} series {m.round(3).tolist()}, standard error {s.round(3).tolist()}")
    return m, s


def test_three_levels():
    t = (1.7, 1.5, 3.2)
    m, s = recover(t, True)
    assert (abs(m - t) <= 4 * s + np.array(t) * 1.5 / 48).all()


def test_two_levels():
    t = (5.0, 0.0, 9.5)
    m, s = recover(t, False, coupons=1, cells=8, days=20, films=4, position=0.0)
    assert (abs(m - t) <= 4 * s + 1e-9).all()


def test_no_shared_part():
    m, s = recover((0.0, 0.0, 4.0), True)
    assert abs(m[0]) <= 4 * s[0] + 0.1 and abs(m[1]) <= 4 * s[1] + 0.1


def test_reml():
    d = series(np.random.default_rng(3), 2.0, 0.0, 3.0, days=5, films=6, coupons=1, cells=5, lost=0)
    f = d.g * 10 + d.f
    n = 5
    w = d.y - d.y.groupby(f).transform("mean")
    mw = (w**2).sum() / (30 * (n - 1))
    b = d.y.groupby(f).mean()
    g = b.index // 10
    mb = n * ((b - b.groupby(g).transform("mean")) ** 2).sum() / (30 - 5)
    r = two.reml(d.y.values, d.g.values, f.values, d.c.values, False)
    assert mb > mw and np.allclose((r[0], r[2]), ((mb - mw) / n, mw), rtol=1e-5)
