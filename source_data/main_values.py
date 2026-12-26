import glob, math, os, sys

H = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(H, ".."))
os.chdir(R)
sys.path.insert(0, os.path.join(R, "analysis", "program1"))
from common import *

O = os.path.join(H, "csv")


def read_file(n):
    return pd.concat(
        [pd.read_csv(f, dtype={"mc_se": str}) for f in sorted(glob.glob("analysis/results/p%d_*.csv" % n))]
    ).set_index("id")


p1, p2 = read_file(1), read_file(2)


def value_of(k):
    a, b = p1.loc[k], p2.loc[k]
    f = abs(a.value - b.value)
    s = [pd.to_numeric(x.mc_se, errors="coerce") for x in (a, b)]
    s = [x for x in s if np.isfinite(x)]
    t = 3 * math.hypot(s[0], s[-1]) if s else 1e-6 * max(1, abs(a.value))
    assert f <= t, (k, a.value, b.value)
    return float(a.value)


def write_csv(label_, d):
    d.to_csv(os.path.join(O, label_ + ".csv"), index=False, float_format="%.8g")
    print(label_, len(d))


o, hc = [], []
for s, z in (("A2", sec(A2(), "F1")), ("A1", sec(A1(), "F1"))):
    z = two_or_more(z)
    x = 0.0
    for i, (g, q) in enumerate(z.groupby("g", sort=True)):
        for f, w in sorted(q.groupby("film").y, key=lambda t: t[0]):
            o.append((s, i + 1, x, len(w), *np.quantile(w, [0, 0.25, 0.5, 0.75, 1])))
            hc += [(s, x, v) for v in w]
            x += 1
        x += 1.6
write_csv("cell", pd.DataFrame(hc, columns="set x y".split()))
write_csv("film", pd.DataFrame(o, columns="set day x n lo q1 med q3 hi".split()))
d = pd.DataFrame(o)
assert (d[0] == "A2").sum() == value_of("A2_F1_f.n_sub") and (d[0] == "A1").sum() == value_of("A1_F1_f.n_sub")
z = two_or_more(sec(B(), "F1"))
q = (
    z.groupby("unit", sort=True)
    .agg(m=("y", "mean"), sd=("y", "std"), n=("y", "size"), k=("film", "nunique"))
    .reset_index(drop=True)
)
print("B batches", len(q), "groups", z.g.nunique(), "cells", q.n.sum(), "substrates", q.k.sum())
q.insert(0, "x", range(len(q)))
write_csv("batch", q)
write_csv(
    "share",
    pd.DataFrame(
        [
            (
                r,
                0.0 if r.split("_")[0] == "A1" else value_of(r + ".v_batch"),
                value_of(r + ".v_sub"),
                value_of(r + ".v_coup") if r[0] == "A" else 0.0,
                value_of(r + ".v_cell"),
            )
            for r in ("A2_F1_f", "A2_F2_f", "A1_F1_f", "A1_F2_f", "B_F1_f", "B_F2_f")
        ],
        columns="row batch sub coup cell".split(),
    ),
)

o = []
S = sorted({3 * int(round(v / 3)) for v in np.geomspace(3, 201, 60)})
for r, pl in (("A2_F1_f", ["1x1", "1x4", "4x1"]), ("A1_F1_f", ["1x1", "1x4", "4x1"]), ("B_F1_f", ["1x1", "1x6"])):
    h = (
        np.array([value_of(r + ".v_" + k) for k in ("sub", "coup", "cell")])
        if r[0] == "A"
        else np.array([value_of(r + ".v_sub"), 0.0, value_of(r + ".v_cell")])
    )
    for p in pl:
        K, m = map(int, p.split("x"))
        V = V_(h, K, m)
        for S0 in (3, 5, 10, 20):
            assert abs(gain(V, S0) - value_of("%s.gain%d_%s" % (r, S0, p))) < 1e-6
        assert S_(V) == value_of("%s.S_%s" % (r, p))
        main = p in ("4x1", "1x6")
        lo = hi = None
        if main:
            lo, hi = [V * (value_of("%s.gain10_%s%s" % (r, p, e)) / gain(V, 10)) ** 2 for e in ("_lo", "_hi")]
            for e, q in (("_lo", lo), ("_hi", hi)):
                for S0 in (3, 5, 20):
                    assert abs(gain(q, S0) - value_of("%s.gain%d_%s%s" % (r, S0, p, e))) < 1e-5
        for s in S:
            if dfb(s) > 0:
                o.append(
                    (
                        r.split("_")[0],
                        p,
                        s,
                        gain(V, s),
                        gain(lo, s) if main else np.nan,
                        gain(hi, s) if main else np.nan,
                    )
                )
        if main:
            t = h.sum()
            for s in S:
                a, b = 0.0, 1.0
                N = s * K * m
                f = lambda D: power(2 * t / N, 2 * N - 2, D)
                while f(b) < 0.8:
                    b *= 2
                for _ in range(60):
                    c = (a + b) / 2
                    if f(c) < 0.8:
                        a = c
                    else:
                        b = c
                o.append((r.split("_")[0], "ind", s, b, np.nan, np.nan))
            print(
                r,
                "independent at 1 point",
                value_of("%s.Sind_%s" % (r, p)),
                [x for x in o if x[1] == "ind" and x[0] == r.split("_")[0] and x[3] <= 1][0],
            )
write_csv("gain", pd.DataFrame(o, columns="set place S gain lo hi".split()))
write_csv(
    "point",
    pd.DataFrame(
        [
            (
                r.split("_")[0],
                p,
                value_of("%s.S_%s" % (r, p)),
                value_of("%s.Sind_%s" % (r, p)),
                value_of(r + ".S_1x4") if r[0] == "A" else 0,
            )
            for r, p in (("A2_F1_f", "4x1"), ("A1_F1_f", "4x1"), ("B_F1_f", "1x6"))
        ],
        columns="set place S ind one".split(),
    ),
)

o = []
for r in ("A2_F1_f", "A1_F1_f", "B_F1_f"):
    for p in ["1x4c", "1x4s", "1x6", "1x16", "2x8", "3x6", "4x4"] if r[0] == "A" else ["1x4", "1x6"]:
        k = "%s.fa_pos_%s" % (r, p)
        o.append(
            (
                r.split("_")[0],
                {"1x4": "1x4s"}.get(p, p) if r[0] == "B" else p,
                value_of(k),
                value_of(k + "_sh"),
                value_of(k + "_sm") if p in ("2x8", "3x6", "4x4") else np.nan,
                value_of(k + "_se"),
            )
        )
for p in ("1x16", "2x8", "4x4"):
    o.append(("L", p, value_of("luber_" + p), value_of("luber_%s_sh" % p), np.nan, value_of("luber_%s_se" % p)))
write_csv("alarm", pd.DataFrame(o, columns="set place counted shuffled means se".split()))

w = pd.read_pickle("data/wafer/thresholds.pkl")
w.columns = ["x", "y", "g", "v"]
w["die"] = w.x.astype(str) + "_" + w.y.astype(str)
sr = {g: i for i, g in enumerate(w.g.iloc[:27])}
q = w.g.map(sr)
w["dev"] = ((w.die != w.die.shift()) | (q <= q.shift())).cumsum()
w = w[w.dev <= 232].copy()
w["r"] = 1000 * (w.v - w.groupby("g").v.transform("mean"))
c = w.groupby("dev").agg(x=("x", "first"), y=("y", "first"), raw=("r", "mean")).reset_index()
X = np.c_[np.ones(len(c)), c.x, c.y, c.x**2, c.y**2, c.x * c.y].astype(float)
c["det"] = c.raw - X @ np.linalg.lstsq(X, c.raw, rcond=None)[0]
c["k"] = c.groupby(["x", "y"]).cumcount()
for k in ("raw", "det"):
    g = c.groupby(["x", "y"])[k]
    i = g.var(ddof=1).mean()
    b = g.mean().var(ddof=1) - i / 4
    assert abs(b / (b + i) - value_of("si_%s.icc" % k)) < 1e-6
print("range", c.raw.min(), c.raw.max(), c.det.min(), c.det.max(), "x", c.x.min(), c.x.max(), "y", c.y.min(), c.y.max())
write_csv("wafer", c[["x", "y", "k", "raw", "det"]])
write_csv(
    "silicon",
    pd.DataFrame(
        [
            (
                k,
                *[
                    value_of("si_%s.%s" % (k, n))
                    for n in ("sd_gate", "sd_dev3", "sd_die", "gap_1", "gap_2", "gap_3", "gap_4")
                ],
            )
            for k in ("raw", "det")
        ],
        columns="row gate device die g1 g2 g3 g4".split(),
    ),
)

L = (20, 30, 60, 120, 180, 240, 600)
write_csv(
    "quench",
    pd.DataFrame(
        [
            (F, i, a, b, *[value_of("Q_%s.%s_%d_%d" % (F, n, a, b)) for n in ("d", "lo", "hi", "dc", "clo", "chi")])
            for F in ("F1", "F2")
            for i, (a, b) in enumerate([(a, b) for j, a in enumerate(L) for b in L[j + 1 :]])
        ],
        columns="filt i a b d lo hi dc clo chi".split(),
    ),
)
