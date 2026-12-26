import glob, os, sys
import pandas as pd, numpy as np

sys.stdout.reconfigure(encoding="utf-8")


def load(p):
    out = {}
    for f in sorted(glob.glob("analysis/results/extra/%s_*.csv" % p)):
        if "_test" in f:
            continue
        d = pd.read_csv(f)
        if list(d.columns)[:2] != ["id", "value"]:
            d = pd.read_csv(f, header=None)
        for r in d.itertuples(index=False):
            out[str(r[0])] = (r[1], r[2] if len(r) > 2 else np.nan, os.path.basename(f))
    return out


a, b = load("p1"), load("p2")
rows = []
for k in sorted(set(a) | set(b)):
    x = a.get(k)
    y = b.get(k)
    rows.append(
        (
            k,
            x[0] if x else None,
            y[0] if y else None,
            x[1] if x else None,
            y[1] if y else None,
            x[2] if x else "",
            y[2] if y else "",
        )
    )
d = pd.DataFrame(rows, columns="id p1 p2 se1 se2 f1 f2".split())
for c in "p1 p2 se1 se2".split():
    d[c] = pd.to_numeric(d[c], errors="coerce")
d["d"] = (d.p1 - d.p2).abs()
d["rel"] = d.d / d.p1.abs().clip(lower=1e-300)
d["z"] = d.d / np.sqrt(d.se1.fillna(0) ** 2 + d.se2.fillna(0) ** 2).replace(0, np.nan)
d["item"] = d.id.str.extract(r"^(R\d+)")[0]


def ok(r):
    if r.d <= 1e-9 or r.rel <= 1e-9:
        return True
    if r["item"] in ("R1", "R2", "R5") or "reml" in r["id"].lower() or r["item"] == "R7":
        if r.rel <= 1e-5 or r.d <= 1e-6:
            return True
    if r["item"] == "R8" and r.d <= 1e-7:
        return True
    return bool(r.z <= 3)


both = d[d.p1.notna() & d.p2.notna()].copy()
both["ok"] = both.apply(ok, axis=1)
d.to_csv("analysis/results/extra/comparison.csv", index=False)
for i, g in both.groupby("item"):
    print(i, "both", len(g), "ok", g.ok.sum(), "max rel of not ok", g[~g.ok].rel.max())
print("only p1", d[d.p2.isna() & d.p1.notna()].item.value_counts().to_dict())
print("only p2", d[d.p1.isna() & d.p2.notna()].item.value_counts().to_dict())
print(both[~both.ok].sort_values("rel", ascending=False)[["id", "p1", "p2", "se1", "se2", "rel"]].head(60).to_string())
