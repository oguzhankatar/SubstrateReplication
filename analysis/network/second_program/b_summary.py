from common import *

C = "cells films cells_other films_other films_wide w_cells w_films w_wide different".split()
L = []
for k in (4, 8, 16, 32, 100):
    a = [pd.read_csv(T + f"b_coverage_{k}_{s}.csv") for s in (11, 12)]
    z = [x.groupby(["replace", "deleted"])[C].mean() for x in a]
    print(
        k,
        "largest difference between the two seeds in a coverage",
        round(float((z[0] - z[1])[C[:5]].abs().max().max()), 4),
    )
    x = pd.concat(a).groupby(["replace", "deleted", "refit", "pair"])[C].mean().reset_index()
    for r, g in x.groupby("replace"):
        f = g[g.deleted == 0]
        s = g[g.deleted != 0].groupby("deleted")[C].mean()
        for c in C[:5]:
            e, _, lo, hi = jk(f[c].mean(), s[c].values) if len(s) == 12 else (f[c].mean(), 0, np.nan, np.nan)
            p = f.groupby("pair")[c].mean()
            L.append(
                dict(
                    k=k,
                    draw="with" if r else "without",
                    measure=c,
                    value=e,
                    low=lo,
                    high=hi,
                    sd_trainings=f.groupby("refit")[c].mean().std(),
                    pair_min=p.min(),
                    pair_max=p.max(),
                    days=len(s),
                )
            )
        L.append(
            dict(
                k=k,
                draw="with" if r else "without",
                measure="different films",
                value=f.different.mean(),
                low=np.nan,
                high=np.nan,
            )
        )
        L.append(
            dict(k=k, draw="with" if r else "without", measure="width wide/films", value=(f.w_wide / f.w_films).mean())
        )
o = pd.DataFrame(L)
o.to_csv(O + "u_coverage.csv", index=False)
print(o.round(4).to_string())
print({k: round(118 * (1 - (117 / 118) ** k), 3) for k in (4, 8, 16, 32, 100)})
