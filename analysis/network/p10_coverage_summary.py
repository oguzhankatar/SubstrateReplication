import glob
from network import *
from scipy.stats import t as tq

tag = "_dev" * ("dev" in sys.argv)
f = [x for x in sorted(glob.glob(OUT + "coverage_*_*.csv")) if x.endswith("_dev.csv") == bool(tag)]
o = pd.concat([pd.read_csv(x, dtype={"films": str}) for x in f]).drop_duplicates(
    ["left", "films", "quantity", "refit", "kind", "pair"]
)
k = ["quantity", "kind", "films"]
out = []
for key, q in o.groupby(k):
    r = {}
    for u in ("cells", "films_unit", "width"):
        m = q.groupby(["left", "refit"])[u].mean().unstack()
        a = m.loc[-1].mean()
        J = m.drop(-1).mean(axis=1)
        n = len(J)
        h = tq.ppf(0.975, n - 1) * np.sqrt((n - 1) / n * ((J - J.mean()) ** 2).sum())
        p = q[q.left == -1].groupby("pair")[u].mean()
        r.update(
            {
                u: a,
                u + "_lo": a - h,
                u + "_hi": a + h,
                u + "_sd_refits": m.loc[-1].std(ddof=1),
                u + "_min_pair": p.min(),
                u + "_max_pair": p.max(),
            }
        )
    out.append(dict(zip(k, key), refits=q.refit.nunique(), **r))
o = pd.DataFrame(out)
o.to_csv(OUT + f"coverage_summary{tag}.csv", index=False, float_format="%.6f")
print(
    o[
        [
            "quantity",
            "kind",
            "films",
            "refits",
            "cells",
            "cells_lo",
            "cells_hi",
            "cells_min_pair",
            "cells_max_pair",
            "films_unit",
            "films_unit_lo",
            "films_unit_hi",
            "width",
        ]
    ]
    .round(3)
    .to_string()
)
