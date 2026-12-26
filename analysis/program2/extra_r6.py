from extra_common import *

row = sys.argv[1]
F = int(sys.argv[2]) if len(sys.argv) > 2 else 1
o = ExtraOut()
ROWS = ["A2_F1_f", "A1_F1_f", "B_F1_f", "B_F2_f"]
NR = 2000 * F
A = row[0] == "A"
A1 = row.startswith("A1")
c = used(row)
L = Lay(c, row)
K, m = L.K, L.m
N, nf, nc = len(L.y), len(L.fptr) - 1, L.cp.max() + 1
s, k, w, _ = (float(x) for x in comps(L.one()))
vs, vc, ve = max(s, 0), max(k, 0) if A else 0.0, max(w, 0)
vb = 0.0
if row.startswith("A2"):
    c0, _ = row_cells(row)
    vb = max(v_batch(row, c0, estimate(c0, True, True)), 0)
    assert close(vb, archive()[row + ".v_batch"], 1e-9)
unit_f = L.funit[L.film]
day = L.fgrp[L.film]
tot = vs + vc + ve


def eff(g, n, kind):
    if kind == "t5":
        return g.standard_t(5, n) / math.sqrt(5 / 3)
    if kind == "skew":
        return (0.6 * g.standard_normal(n) - 4 * (g.random(n) < 0.06) + 0.24) / math.sqrt(1.2624)
    return g.standard_normal(n)


tq = {}
for ks, sc in enumerate(("n", "t5", "skew", "het", "mis", "fail")):
    if sc == "het" and A1:
        continue
    g = np.random.default_rng([90210, 6, ROWS.index(row), ks, F])
    ts = vs + 0.76 if sc == "fail" else vs
    tV = ts + vc / K + ve / (K * m)
    tI = ts / (ts + vc + ve)
    r = np.full((NR, 5), np.nan)
    lost = 0
    for i in range(NR):
        d = math.sqrt(vb) * g.standard_normal(L.ng)[day] if vb > 0 else np.zeros(N)
        x = (
            math.sqrt(vs) * eff(g, nf, sc)[L.film]
            + math.sqrt(vc) * eff(g, nc, sc)[L.cp]
            + math.sqrt(ve) * eff(g, N, sc)
        )
        if sc == "het":
            x *= np.exp(0.4 * g.standard_normal(L.nu) - 0.16)[unit_f]
        keep = None
        if sc == "mis":
            keep = g.random(N) >= 1 / (1 + np.exp(2.5642215 + x / math.sqrt(tot)))
            lost += N - keep.sum()
        if sc == "fail":
            x -= 4.0 * (g.random(nf) < 0.05)[L.film]
        R = L.g(d + x, keep)
        S, C, W, gb = comps(R)
        with np.errstate(all="ignore"):
            V = V_of(S, C, W, K, m)
            I = S / gb
            G = len(R) - 1
            r[i, 0], r[i, 1] = V[0] / tV, I[0] / tI
            if G < 2:
                continue
            t = tq.setdefault(G, stats.t.ppf(0.975, G - 1))
            lv, li = np.log(V), np.arctanh(I)
            h = t * jse(lv[1:])
            r[i, 2] = 0 if math.log(tV) > lv[0] + h else 1 if math.log(tV) >= lv[0] - h else 2
            h = t * jse(li[1:])
            r[i, 3] = abs(li[0] - math.atanh(tI)) <= h if np.isfinite(h) and np.isfinite(li[0]) else np.nan
            if not np.isfinite(lv).all():
                r[i, 2] = np.nan
    no = ~np.isfinite(r[:, :4]).all(1)
    b = f"R6.{row}.{sc}."
    pr = lambda n, p: o.add(b + n, p, math.sqrt(p * (1 - p) / NR))
    pr("cov_V", float((r[:, 2] == 1).mean()))
    pr("cov_icc", float((r[:, 3] == 1).mean()))
    pr("low_V", float((r[:, 2] == 0).mean()))
    for n, j in (("ratio_V", 0), ("ratio_icc", 1)):
        x = r[np.isfinite(r[:, j]), j]
        q = quant(x, 0.5)
        o.add(b + n, q[0], (q[2] - q[1]) / 2)
    p = no.mean()
    o.add(b + "nofit", int(no.sum()), math.sqrt(NR * p * (1 - p)))
    if sc == "mis":
        print("mean share of removed cells", lost / NR / N)
o.write(f"R6_{row}" + (f"_x{F}" if F > 1 else ""))
