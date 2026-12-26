import argparse, math, sys
import numpy as np, pandas as pd
from scipy.optimize import brentq
from scipy.special import betainc
from scipy.stats import chi2, nct, poisson, t

LIMIT = 100000
COLUMNS = ("batch", "substrate", "coupon", "cell", "value")


def degrees(S, per_batch=3):
    return 2 * S - math.ceil(S / per_batch) - 1


def power_d(d, df, alpha=0.05):
    c = t.isf(alpha / 2, df)
    with np.errstate(all="ignore"):
        p = nct.sf(c, df, d) + nct.cdf(-c, df, d)
    if not np.isfinite(p):
        L = d * d / 2
        j = np.arange(max(0, int(L - 12 * math.sqrt(L) - 30)), int(L + 12 * math.sqrt(L) + 60))
        p = 1 - (poisson.pmf(j, L) * betainc(j + 0.5, df / 2, c * c / (c * c + df))).sum()
    return min(max(float(p), 0.0), 1.0)


def power(S, V, gain, alpha=0.05, per_batch=3):
    df = degrees(S, per_batch)
    return power_d(gain / math.sqrt(2 * V / S), df, alpha) if df >= 1 else 0.0


def substrates(V, gain, target=0.8, alpha=0.05, per_batch=3):
    ok = lambda S: power(S, V, gain, alpha, per_batch) >= target
    a, b = 1, 2
    while not ok(b):
        if b >= LIMIT:
            return None
        a, b = b, min(2 * b, LIMIT)
    while b - a > 1:
        m = (a + b) // 2
        if ok(m):
            b = m
        else:
            a = m
    return b


def detectable(S, V, target=0.8, alpha=0.05, per_batch=3):
    df = degrees(S, per_batch)
    f = lambda d: power_d(d, df, alpha) - target
    hi = 4.0
    while f(hi) < 0:
        hi *= 2
    return brentq(f, 0, hi, xtol=1e-13, rtol=1e-14) * math.sqrt(2 * V / S)


def complete(S, per_batch=3):
    return None if S is None else per_batch * math.ceil(S / per_batch)


def chi_interval(V, df):
    return V * df / chi2.ppf(0.975, df), V * df / chi2.ppf(0.025, df)


def plan(
    sd_substrate,
    sd_coupon,
    sd_cell,
    coupons=1,
    cells=1,
    gain=1.0,
    target=0.8,
    alpha=0.05,
    per_batch=3,
    given=5,
    interval=None,
):
    a, b, c = sd_substrate**2, sd_coupon**2, sd_cell**2
    tot = a + b + c
    V = a + b / coupons + c / (coupons * cells)
    k = coupons * cells
    S = substrates(V, gain, target, alpha, per_batch)
    r = dict(V=V, total=tot, icc_coupons=a / tot, icc_one=(a + b) / tot, n_eff=tot / V, design_effect=k * V / tot)
    for key, s in (("S", S), ("Sc", complete(S, per_batch))):
        r[key] = s
        r.update(
            {
                key + "_" + n: None if s is None else v(s)
                for n, v in (
                    ("both", lambda s: 2 * s),
                    ("cells", lambda s: s * k),
                    ("cells_both", lambda s: 2 * s * k),
                    ("batches", lambda s: math.ceil(s / per_batch)),
                    ("power", lambda s: power(s, V, gain, alpha, per_batch)),
                )
            }
        )
    r.update(
        given=given,
        given_power=power(given, V, gain, alpha, per_batch),
        given_gain=detectable(given, V, target, alpha, per_batch),
    )
    if interval:
        for n, v in zip(("lo", "hi"), interval):
            s = substrates(v, gain, target, alpha, per_batch)
            r.update({"V_" + n: v, "S_" + n: s, "Sc_" + n: complete(s, per_batch)})
    return r


def read_series(path):
    with open(path, encoding="utf-8-sig") as f:
        lines = f.read().splitlines()
    skip = next((i for i, l in enumerate(lines) if l.strip() and not l.lstrip().startswith("#")), 0)
    semi = bool(lines) and ";" in lines[skip]
    d = pd.read_csv(
        path,
        skiprows=skip,
        sep=";" if semi else ",",
        decimal="," if semi else ".",
        encoding="utf-8-sig",
        dtype={c: str for c in COLUMNS[:4]},
        skipinitialspace=True,
    )
    d.columns = [str(c).strip().lower() for c in d.columns]
    return d


def check_series(d):
    miss = [c for c in COLUMNS if c != "coupon" and c not in d]
    if miss:
        raise ValueError("missing column: " + ", ".join(miss))
    names = [c for c in COLUMNS[:4] if c in d]
    d = d[[*names, "value"]].copy()
    empty = d.value.isna()
    v = pd.to_numeric(d.value, errors="coerce")
    if (v.isna() & ~empty).any():
        raise ValueError("a value is not a number: %s" % d.value[v.isna() & ~empty].iloc[0])
    d["value"] = v
    d = d[np.isfinite(v)]
    if d[names].isna().any().any():
        raise ValueError("a row has a value but no complete name of batch, substrate, coupon and cell")
    if d.duplicated(names).any():
        raise ValueError("a cell occurs twice: " + " ".join(map(str, d[d.duplicated(names)][names].iloc[0])))
    return d


def batch_values(d):
    out, weight, name, dv = [], [], [], "coupon" in d
    for b, g in d.groupby("batch", sort=False):
        y = g.value - g.value.mean()
        s = g.substrate
        K = s.nunique()
        if K < 2:
            continue
        ss = lambda key: y.groupby(key).agg(lambda v: len(v) * ((v - v.mean()) ** 2).sum())
        pairs = lambda key: y.groupby(key).size().pipe(lambda n: n * (n - 1))
        A, P = ss(s), pairs(s)
        if dv:
            key = [s, g.coupon]
            a, p = ss(key).groupby(level=0).sum(), pairs(key).groupby(level=0).sum()
            with np.errstate(all="ignore"):
                w = (a / p.where(p > 0)).mean()
                h = ((A - a) / (P - p).where(P > p)).mean()
        else:
            w = h = (A / P.where(P > 0)).mean()
        M, E = y.groupby(s).mean(), (y**2).groupby(s).mean()
        between = (E.sum() * (K - 1) - (M.sum() ** 2 - (M**2).sum())) / (K * (K - 1))
        if np.isfinite([w, h, between]).all():
            out.append((w, h, between))
            weight.append(K - 1)
            name.append(b)
    return np.array(out).reshape(-1, 3), np.array(weight, float), name


def components(d, coupons=1, cells=1):
    d = check_series(d)
    g, w, name = batch_values(d)
    if not len(g):
        if "coupon" in d:
            raise ValueError(
                "no batch has pairs of cells on one coupon and on different coupons. Without such pairs the coupon column must be left out"
            )
        raise ValueError("no batch has two substrates and a substrate with two cells")

    def parts(g, w):
        m = (g * w[:, None]).sum(0) / w.sum()
        return np.array([m[2] - m[1], m[1] - m[0], m[0]])

    def var(c):
        return max(c[0], 0) + max(c[1], 0) / coupons + c[2] / (coupons * cells)

    c = parts(g, w)
    V = var(c)
    G = len(w)
    used = d[d.batch.isin(name)]
    n = int(w.sum()) + G
    tot = c.sum()
    r = dict(
        v_sub=c[0],
        v_coup=c[1],
        v_cell=c[2],
        V=V,
        n_batches=G,
        n_substrates=n,
        n_cells=len(used),
        icc_coupons=c[0] / tot if tot > 0 else math.nan,
        icc_one=(c[0] + c[1]) / tot if tot > 0 else math.nan,
        divided="coupon" in d,
    )
    if V <= 0:
        raise ValueError("all values are equal")
    J = np.array([var(parts(np.delete(g, i, 0), np.delete(w, i))) for i in range(G)]) if G >= 5 else np.zeros(1)
    if G >= 5 and (J > 0).all():
        q = np.log(J)
        h = t.ppf(0.975, G - 1) * math.sqrt((G - 1) / G * ((q - q.mean()) ** 2).sum())
        r.update(method="jackknife", V_lo=V * math.exp(-h), V_hi=V * math.exp(h))
    else:
        lo, hi = chi_interval(V, n - G)
        r.update(method="chi-square", V_lo=lo, V_hi=hi)
    return r


def components_from_summaries(batch, n, mean, sd, cells=1):
    d = pd.DataFrame(dict(b=batch, n=n, m=mean, s=sd)).dropna()
    d = d[d.n >= 2]
    K = d.groupby("b").m.transform("size")
    d, K = d[K >= 2], K[K >= 2]
    if d.empty:
        raise ValueError("no batch has two substrates with at least two cells")
    w = 1 - 1 / K
    f1 = w.sum()
    f2 = (d.n - 1).sum()
    v_cell = (w * d.s**2).sum() / f1
    A = ((d.m - d.groupby("b").m.transform("mean")) ** 2).sum() / f1
    v_sub = A - (w * d.s**2 / d.n).sum() / f1
    V = max(v_sub, 0) + v_cell / cells
    c = 1 / cells - (w / d.n).sum() / f1
    f = V**2 / (A**2 / f1 + (c * v_cell) ** 2 / f2)
    lo, hi = chi_interval(V, f)
    return dict(
        v_sub=v_sub,
        v_cell=v_cell,
        V=V,
        df=f,
        V_lo=lo,
        V_hi=hi,
        n_substrates=len(d),
        n_batches=d.b.nunique(),
        n_cells=int(d.n.sum()),
    )


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Estimated number of substrates per arm for a comparison of two groups of devices.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    a = p.add_argument
    a(
        "--data",
        help="CSV file with raw data: batch,substrate,coupon,cell,value (coupon optional). Replaces the three SDs",
    )
    a("--sd-substrate", type=float)
    a("--sd-coupon", type=float)
    a("--sd-cell", type=float)
    a("--coupons", type=int, default=1, help="planned coupons per substrate")
    a("--cells", type=int, default=1, help="planned cells per coupon")
    a("--gain", type=float, default=1.0, help="difference to be detected")
    a("--power", type=float, default=0.8)
    a("--alpha", type=float, default=0.05)
    a("--per-batch", type=int, default=3, help="substrates per arm in one batch")
    a(
        "--given-substrates",
        type=int,
        default=5,
        help="number of substrates per arm for which power and detectable difference are printed",
    )
    a("--n-substrates", type=int)
    a("--n-batches", type=int, default=1)
    a("--df", type=float, help="degrees of freedom of V, in place of --n-substrates and --n-batches")
    q = p.parse_args(argv)
    if (
        min(q.coupons, q.cells, q.per_batch) < 1
        or q.given_substrates < 2
        or not q.gain > 0
        or not 0 < q.alpha < q.power < 1
    ):
        p.error("values out of range")
    interval = None
    note = "The SDs are uncertain. Give --n-substrates and --n-batches for the interval."
    if q.data:
        if any(v is not None for v in (q.sd_substrate, q.sd_coupon, q.sd_cell, q.n_substrates, q.df)):
            p.error("--data replaces the SDs, --n-substrates and --df")
        try:
            r = components(read_series(q.data), q.coupons, q.cells)
        except (ValueError, OSError) as e:
            p.error(str(e))
        if q.coupons > 1 and not r["divided"]:
            p.error("--coupons needs a coupon column in the data")
        sd = [math.sqrt(max(r[k], 0)) for k in ("v_sub", "v_coup", "v_cell")]
        interval = r["V_lo"], r["V_hi"]
        print(f"first series: {r['n_batches']} batches, {r['n_substrates']} substrates, {r['n_cells']} cells")
        for n, k, s in zip(("substrates", "coupons", "cells"), ("v_sub", "v_coup", "v_cell"), sd):
            if k != "v_coup" or r["divided"]:
                print(
                    f"variance component between {n}: {r[k]:.4f}   SD: {s:.4f}"
                    + ("   (negative, set to 0 below)" if r[k] < 0 else "")
                )
        note = (
            "Interval: jackknife over batches."
            if r["method"] == "jackknife"
            else (
                "WARNING: the jackknife needs at least five batches. The interval is from the chi-square distribution with "
                "substrates minus batches degrees of freedom. It holds only if the first series had the planned numbers of coupons and cells, and it can be too short."
            )
        )
    else:
        if q.sd_substrate is None or q.sd_cell is None:
            p.error("--sd-substrate and --sd-cell are needed, or --data")
        sd = [q.sd_substrate, q.sd_coupon or 0.0, q.sd_cell]
        if min(sd) < 0 or not sum(sd) > 0 or not math.isfinite(sum(sd)):
            p.error("values out of range")
        V = sd[0] ** 2 + sd[1] ** 2 / q.coupons + sd[2] ** 2 / (q.coupons * q.cells)
        df = q.df if q.df is not None else (q.n_substrates - q.n_batches if q.n_substrates is not None else None)
        if df is not None:
            if df <= 0 or q.n_batches < 1:
                p.error("more substrates than batches are needed")
            interval = chi_interval(V, df)
            note = "Interval: chi-square distribution. It is approximate and can be too short."
    r = plan(*sd, q.coupons, q.cells, q.gain, q.power, q.alpha, q.per_batch, q.given_substrates, interval)
    show = lambda v: f"above {LIMIT}" if v is None else str(v)
    print(f"variance of a substrate mean: {r['V']:.3f}   total variance: {r['total']:.3f}")
    print(
        f"intraclass correlation: {r['icc_coupons']:.3f} for cells on different coupons, {r['icc_one']:.3f} on one coupon"
    )
    print(f"effective cells per substrate: {r['n_eff']:.2f}   design effect: {r['design_effect']:.2f}")
    for k, n in (("S", "estimated substrates per arm"), ("Sc", "the same for complete batches")):
        print(
            f"{n}: {show(r[k])}"
            + (
                ""
                if r[k] is None
                else f"   both arms: {r[k + '_both']}   cells per arm: {r[k + '_cells']}   cells in both arms: {r[k + '_cells_both']}   batches: {r[k + '_batches']}   estimated power: {r[k + '_power']:.4f}"
            )
        )
    print(
        f"with {r['given']} substrates per arm: estimated power {r['given_power']:.4f}, smallest detectable difference {r['given_gain']:.4f}"
    )
    if interval:
        print(
            f"substrates per arm at the lower end of the approximate 95% interval of V: {show(r['S_lo'])} (complete batches: {show(r['Sc_lo'])})"
        )
        print(
            f"substrates per arm at the upper end, the cautious choice: {show(r['S_hi'])} (complete batches: {show(r['Sc_hi'])})"
        )
    print(note)


if __name__ == "__main__":
    main()
