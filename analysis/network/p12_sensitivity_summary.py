from sensitivity_tables import *

dm = d.groupby("date").y.mean()
T = table(load(OUT), dm)
add("main", T, 2000)
add("days outside the selection set", T[T.date.isin(DEV_OFF)])
add("days of the selection set", T[~T.date.isin(DEV_OFF)])
if "variants" in sys.argv:
    add("stored channel order", table(load("analysis/network/sensitivity/norepair/"), dm))
    k = ~d.film.isin(sh.index[sh > 0])
    add(
        "without films with a changed order",
        table(load("analysis/network/sensitivity/unshifted/"), d[k].groupby("date").y.mean()),
    )
o = pd.DataFrame(out)
o.to_csv(OUT + "sensitivity.csv", index=False, float_format="%.5f")
print(o.round(3).to_string())
k = pd.read_csv(O + "channel_order.csv")
sh = k[k.frame < 714].groupby("film")["shift"].max()
e, _ = data()
q = (
    e.assign(shifted=e.film.map(sh) > 0)
    .groupby("date")
    .agg(
        films=("film", "nunique"),
        cells=("film", "size"),
        changed=("film", lambda f: f[e.film[f.index].map(sh) > 0].nunique()),
    )
)
q["primary"] = q.films >= 6
q["selection"] = ~q.index.isin(list(DEV_OFF))
q.to_csv(OUT + "films_by_day.csv")
print(q.to_string())
