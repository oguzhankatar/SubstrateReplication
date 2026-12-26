import io, json, os, sys, h5py, numpy as np, pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
H = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(H, ".."))
import sys

sys.path.insert(0, "tools")
from array_reader import *

f = h5py.File("data/laboratory_A/data.h5", "r")["df"]
it = [x.decode() for x in f["block2_items"][()]]
a = np.asarray(U(io.BytesIO(np.asarray(f["block2_values"][0], dtype="u1").tobytes())).load(), dtype=object)
a = a.T if a.shape[0] == len(it) else a
d = pd.read_csv("data/laboratory_A/set2_identity.csv.gz")
assert (a[:, it.index("expID")] == d.expID.values).all() and (
    a[:, it.index("patchID")].astype(int) == d.patchID.astype(int).values
).all()
J = json.load(open(H + "/pair.json"))
Z = np.load(H + "/pair.npz")
o, z, e = [], [], []
for k, n in (("a", 1), ("b", 2)):
    q = d[
        (d.date == J["date"])
        & (d.expID == J["film_" + k]["id"])
        & (d.evac_duration == 720)
        & (d.molarity.round(3) == 0.67)
        & (d.ratio == 1)
        & d.PCE_forward.notna()
    ]
    assert len(q) == J["film_" + k]["n"] == 32
    for r in ("forward", "backward"):
        p = q["PCE_" + r]
        ff = q["FF_" + r]
        ff = ff * (100 if ff.median() < 1.5 else 1)
        g = 0
        for i in q.index:
            v, j = (
                np.asarray(a[i, it.index("voltage")], float) + 0.0,
                -np.asarray(a[i, it.index("j_" + r)], float) + 0.0,
            )
            g = max(g, abs((v * j).max() - d["PCE_" + r][i]))
            if r == "forward":
                assert min(np.abs(-j - w).max() for w in Z["jv_" + k] if np.isfinite(w).all()) < 1e-6
            m = j > 0
            w = d["VOC_" + r][i]
            e.append(w - v[m].max())
            o += [(n, r, w, 0.0)]
            o += [(n, r, x, y) for x, y in zip(v[m], j[m])]
            o += [(n, r, float("nan"), float("nan"))]
        assert g < 0.02, g
        z.append(
            (
                n,
                r,
                len(q),
                p.mean(),
                p.min(),
                p.max(),
                int((p.between(0, 30) & ff.between(20, 90)).sum()),
                q["VOC_" + r].max(),
                g,
            )
        )
    print(n, q.PCE_forward.sub(q.PCE_backward).describe()[["mean", "min", "max"]].round(2).to_dict())
pd.DataFrame(o, columns=["film", "scan", "v", "j"]).to_csv(
    H + "/csv/jv.csv", index=False, float_format="%.5g", na_rep="NaN"
)
z = pd.DataFrame(z, columns="film scan n mean lo hi valid voc gap".split())
z.to_csv(H + "/csv/jv_summary.csv", index=False, float_format="%.5f")
print(z, max(x[3] for x in o if x[3] == x[3]))
print("VOC minus last point with current", min(e), max(e))
assert min(e) >= 0 and max(e) < 0.02
