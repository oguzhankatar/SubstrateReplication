import glob, math
import numpy as np, pandas as pd


def read_file(n):
    return (
        pd.concat(
            [pd.read_csv(f) for f in sorted(glob.glob("analysis/results/extra/p%d_*.csv" % n)) if "_test" not in f]
        )
        .drop_duplicates("id", keep="last")
        .set_index("id")
    )


def load1():
    r = []
    for f in sorted(glob.glob("analysis/results/extra/p1_*.csv")):
        d = pd.read_csv(f)
        r.append(
            d if list(d.columns)[:2] == ["id", "value"] else pd.read_csv(f, header=None, names=["id", "value", "mc_se"])
        )
    return pd.concat(r).drop_duplicates("id", keep="last").set_index("id")


p1, p2 = load1(), read_file(2)
num = lambda x: pd.to_numeric(x, errors="coerce")


def D(k):
    if k not in p1.index:
        raise SystemExit("not in program 1: " + k)
    a = float(num(p1.loc[k, "value"]))
    if k not in p2.index:
        raise SystemExit("not in program 2: " + k)
    b = float(num(p2.loc[k, "value"]))
    s = [float(x) for x in (num(p1.loc[k, "mc_se"]), num(p2.loc[k, "mc_se"])) if np.isfinite(x) and x > 0]
    d = abs(a - b)
    rel = d / max(abs(a), 1e-300)
    if k[:3] == "R5." and ".S_" in k:
        ok = d <= 3 * math.hypot(s[0], s[-1]) if s else d <= 3
    elif s:
        ok = d <= 3 * math.hypot(s[0], s[-1])
    elif k[:3] in ("R2.", "R7."):
        ok = d <= 1e-6 or rel <= 1e-5
    else:
        ok = d <= (1e-7 if "moran" in k else 1e-9) or rel <= 1e-9
    assert ok, (k, a, b, s)
    return a
