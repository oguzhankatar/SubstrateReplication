from common import *

E1 = D + "extra1/"
L = []
a = pd.read_csv(O + "u_n1.csv")
b = pd.read_csv(E1 + "same_cells_summary.csv")
a["form"] = a.set.map(
    {
        "same128": "uncentred, same cells",
        "uncentred132": "uncentred, 132 films",
        "centred128": "centred",
        "centred - uncentred": "centred - uncentred",
    }
)
c = b.merge(a, on=["form", "split", "model", "score"], how="left", suffixes=("_1", "_2"))
assert c.value_2.notna().all()
for n, g in c.groupby("form"):
    L.append(("N1 " + n, "value", len(g), (g.value_1 - g.value_2).abs().max(), 1e-4))
    L.append(("N1 " + n, "interval ends", len(g), max((g.lo - g.low).abs().max(), (g.hi - g.high).abs().max()), 1e-4))
a = pd.read_csv(O + "u_n2.csv")
b = pd.read_csv(E1 + "ref.csv")
assert len(a) == len(b)
L.append(("N2", "bound", len(a) - 1, (a.bound - b.bound).abs().max(), 1e-4))
L.append(
    (
        "N2",
        "changed films",
        len(a) * 3,
        max((a[f"changed_{k}"] - b[f"changed_{k}"]).abs().max() for k in (128, 132, 348)),
        0,
    )
)
L.append(
    (
        "N2",
        "films not certified",
        (len(a) - 1) * 3,
        max((a[f"not_certified_{k}"] - b[f"uncertified_{k}"])[:-1].abs().max() for k in (128, 132, 348)),
        0,
    )
)
a = pd.read_csv(O + "u_n3.csv")
a["what"] = a.form.replace(
    {
        "i": "cells",
        "ii": "weighted cells",
        "iii": "film means",
        "ii - i": "weighted cells - cells",
        "iii - i": "film means - cells",
    }
)
c = pd.read_csv(E1 + "film_units.csv").merge(a, on=["split", "what"], how="left", suffixes=("_1", "_2"))
assert c.value_2.notna().all()
L.append(("N3", "value", len(c), (c.value_1 - c.value_2).abs().max(), 1e-4))
L.append(("N3", "interval ends", len(c), max((c.lo - c.low).abs().max(), (c.hi - c.high).abs().max()), 1e-4))
a = pd.read_csv(O + "u_coverage.csv")
b = pd.read_csv(E1 + "coverage_extra_summary.csv")
b["draw"] = b["mode"].map({"norep": "without", "retrain": "with"})
b["measure"] = [
    (
        {"cells": "cells", "films_unit": "films"}[u]
        if m_ == "norep"
        else {"cells": "cells_other", "films_unit": "films_other", "films_wide": "films_wide"}[u]
    )
    for m_, u in zip(b["mode"], b.unit)
]
c = b.merge(
    a, left_on=["films", "draw", "measure"], right_on=["k", "draw", "measure"], how="left", suffixes=("_1", "_2")
)
assert c.value_2.notna().all()
c[
    ["mode", "films", "unit", "value_1", "lo", "hi", "value_2", "low", "high", "sd_trainings_1", "sd_trainings_2"]
].to_csv(O + "u_comparison_coverage.csv", index=False)
print(
    c[["mode", "films", "unit", "value_1", "lo", "hi", "value_2", "low", "high", "sd_trainings_1", "sd_trainings_2"]]
    .round(4)
    .to_string()
)
for n, g in c.groupby("mode"):
    q = {"norep": "N4 ", "retrain": "N6 "}[n]
    L.append((q + n, "coverage", len(g), (g.value_1 - g.value_2).abs().max(), 0.01))
    L.append(
        (
            q + n,
            "interval ends, k <= 32",
            int(g.lo.notna().sum()),
            max((g.lo - g.low).abs().max(), (g.hi - g.high).abs().max()),
            0.02,
        )
    )
a = pd.read_csv(O + "u_n6_sd.csv").iloc[:6]
b = pd.read_csv(E1 + "training_sd_-1_1.csv")
b = b[b.left == -1].sort_values("pair")
L.append(
    (
        "N6 (a)",
        "SD between trainings, standard errors",
        36,
        max(
            np.abs(a[x].values - b[y_].values).max()
            for x, y_ in [
                ("sd_trainings", "sd_trainings"),
                ("se_4", "se4"),
                ("se_8", "se8"),
                ("se_16", "se16"),
                ("se_32", "se32"),
                ("se_118", "se_all"),
            ]
        ),
        1e-4,
    )
)
a = pd.read_csv(O + "u_expected.csv")
a = a[a["replace"] == 0]
b = pd.read_csv(E1 + "expected_norep.csv")
L.append(
    (
        "N4 expected",
        "film share 0.39, normal values",
        10,
        max(
            max(
                abs(np.interp(0.39, g.share, g.cells) - a[a.k == k].at039_cells.iloc[0]),
                abs(np.interp(0.39, g.share, g.films_unit) - a[a.k == k].at039_films.iloc[0]),
            )
            for k, g in b.groupby("films")
        ),
        0.01,
    )
)
o = pd.DataFrame(L, columns=["item", "quantity", "numbers compared", "largest difference", "limit"])
o["within"] = o["largest difference"] <= o.limit
o.to_csv(O + "u_comparison.csv", index=False)
print(o.to_string())
