import sys
from common import *
import glob, os

tag = sys.argv[1].replace("none", "")
sim = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(T + "sim_*.csv")) if "_99" not in f])
sim["draw"] = sim.draw.astype(str)
nsim = sim.groupby(["draw", "share"]).size().max()
sim = sim.groupby(["draw", "share"]).mean().reset_index()
R = [r for r in range(10) if os.path.exists(T + f"coverage_{r}{tag}.csv.gz")]
k = pd.concat([pd.read_csv(T + f"coverage_{r}{tag}.csv.gz") for r in R])
k["draw"] = k.draw.astype(str)
k["network"] = k.network.fillna("")
for c in ["cover_cells", "cover_films"]:
    k["exp_" + c] = 0.0
    for d in k.draw.unique():
        s = sim[sim.draw == d]
        i = (k.draw == d).values
        k.loc[i, "exp_" + c] = np.interp(k.share[i].clip(0, 1), s.share, s[c])
A = ["source", "network", "group", "draw"]
k0 = k[k.deleted == 0]
oz = []
cf = []


def extra(g, kk, pair):
    c = ["cover_cells", "cover_films", "share"]
    t = g[c].mean()
    s = kk[kk.deleted != 0].groupby("deleted")[c].mean()
    o = {}
    for j in c:
        a, se, lo, hi = jk(t[j], s[j].values)
        o[j], o[j + "_low"], o[j + "_high"] = a, lo, hi
    o["sd_refits"] = g.groupby("refit").cover_cells.mean().std()
    o["exp_cells"] = g.exp_cover_cells.mean()
    o["exp_films"] = g.exp_cover_films.mean()
    w = g.groupby("pair")[["width_cells", "width_films", "mean_ratio"]].mean()
    o["width_ratio"] = (w.width_films / w.width_cells).mean()
    o["mean_of_ratios"] = w.mean_ratio.mean()
    p = g.groupby("pair").cover_cells.mean()
    o["pair_min"], o["pair_max"] = p.min(), p.max()
    return o


gk = dict(list(k.groupby(A)))
for a, g in k0.groupby(A, sort=False):
    oz.append({**dict(zip(A, a)), **extra(g, gk[a], 0)})
oz = pd.DataFrame(oz)
oz.to_csv(O + f"t4_coverage{tag}.csv", index=False)
h = k[(k.source == "hrc") & ~k.pair.str.contains("2")]
hh = []
for a, g in h[h.deleted == 0].groupby(A, sort=False):
    hh.append({**dict(zip(A, a)), **extra(g, h[(h[A] == list(a)).all(1)], 0)})
hh = pd.DataFrame(hh)
hh["group"] = "windows 3 to 6"
hh.to_csv(O + f"t4_coverage_hrc36{tag}.csv", index=False)
pp = (
    k0.groupby(["source", "network", "group", "pair", "draw"], sort=False)[
        ["cover_cells", "exp_cover_cells", "cover_films", "exp_cover_films", "share"]
    ]
    .mean()
    .reset_index()
)
pp.to_csv(O + f"t4_coverage_pairs{tag}.csv", index=False)
v = oz[oz.group.isin(["channels", "value"])]
print(
    v[
        [
            "source",
            "network",
            "group",
            "draw",
            "cover_cells",
            "cover_cells_low",
            "cover_cells_high",
            "exp_cells",
            "cover_films",
            "exp_films",
            "width_ratio",
            "share",
            "sd_refits",
            "pair_min",
            "pair_max",
        ]
    ]
    .round(4)
    .to_string()
)
print(
    oz[oz.group == "windows"][
        ["source", "network", "draw", "cover_cells", "exp_cells", "cover_films", "exp_films", "width_ratio", "share"]
    ]
    .round(4)
    .to_string()
)
