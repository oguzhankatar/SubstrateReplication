import os, sys, numpy as np, pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(H, ".."))
D = os.path.join(R, sys.argv[1] if len(sys.argv) > 1 else "analysis/network/run1")
T = sys.argv[2] if len(sys.argv) > 2 else ""
V = os.path.join(H, "csv")
rd = lambda n: pd.read_csv(os.path.join(D, n + T + ".csv"), dtype={"films": str})
s = rd("scores_summary")
s = s[(s.label == "real") & (s.model == "network") & s.split.isin(list("abc"))][
    ["form", "split", "R2", "R2_lo", "R2_hi", "r_film", "r_lo", "r_hi"]
]
s.to_csv(os.path.join(V, "network_scores.csv"), index=False, float_format="%.6g")
o = rd("importance")
o = o[o.quantity == "eg_trained"]
sec = o.value / o.per_second
o = o.assign(m=1000 * o.per_second, h=1000 * o.half95 / sec)[["channel", "window", "m", "h"]]
o.to_csv(os.path.join(V, "network_importance.csv"), index=False, float_format="%.6g")
k = rd("coverage_summary")
k = k[(k.kind == "channels") & k.quantity.isin(["eg_trained", "eg_random", "input"]) & (k.films != "day")]
k = k.assign(films=k.films.astype(int), quantity=k.quantity.str.replace("eg_", ""))[
    ["quantity", "films", "cells", "cells_lo", "cells_hi", "films_unit", "width"]
].sort_values(["quantity", "films"])
k.to_csv(os.path.join(V, "network_coverage.csv"), index=False, float_format="%.6g")
c = rd("checks")
c = c[c.check.isin([2, 4]) & ~c.what.str.contains("margin|minus|input")]
c["what"] = c.what.str.replace("trained with ", "")
c.to_csv(os.path.join(V, "network_checks.csv"), index=False, float_format="%.6g")
Y = os.path.join(R, "analysis", "network")
m = pd.read_csv(Y + "/meta.csv")
q = pd.read_csv(Y + "/channel_order.csv")
n = q.groupby("film").agg(k=("frame", "size"), last=("frame", "max"))
m["row"] = range(len(m))
b = m[
    (m.date != 20230425)
    & (m.evac_duration == 720)
    & (m.molarity.round(3) == 0.67)
    & (m.ratio == 1)
    & m.PCE_forward.notna()
]
n = n[(n.k == 2) & n.index.isin(b.film)]
film = (n["last"] - 357).abs().idxmin()
i = m.row[m.film == film]
z = pd.DataFrame({"block": range(102)})
[
    z.__setitem__(f"{p}{j + 1}", np.exp(np.median(np.load(f"{Y}/{fn}.npz")["L"][i][:, j], 0)))
    for p, fn in (("stored", "raw"), ("restored", "restored"))
    for j in range(4)
]
z["change"] = n["last"][film] / 7
z.to_csv(os.path.join(V, "network_channel_order.csv"), index=False, float_format="%.6g")
print("film", film, "change at", n["last"][film] / 3, "s", z.iloc[:, 1:].min().min(), z.iloc[:, 1:].max().max())
print(c.to_string())
print(s.to_string(), o.to_string(), k.to_string(), sep="\n")
