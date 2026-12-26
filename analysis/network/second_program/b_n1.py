import sys
from common import *

m = meta()
date = m.date.values
Y = m.PCE_forward.values
MO = ["mean", "network", "ridge", "boosting"]
SP = ["a", "b", "c"]


def read_file(pat):
    a = []
    for r in range(3):
        t = pd.read_csv(pat.format(r))
        if "label" in t:
            t = t[t.label == "real"]
        t = t[t.model.isin(MO)].assign(rep=r)
        a.append(t)
    s = pd.concat(a, ignore_index=True)
    assert np.abs(s.y.values - Y[s.row.values]).max() < 1e-5
    s["date"] = date[s.row.values]
    s["y"] = Y[s.row.values]
    b = s[s.model == "mean"][["rep", "split", "row", "p"]].rename(columns={"p": "ref"})
    n = len(s)
    s = s.merge(b, on=["rep", "split", "row"], validate="many_to_one")
    assert len(s) == n
    return s


def scores(y, p, ref, g):
    sse = ((y - p) ** 2).sum()
    u, k = np.unique(g, return_inverse=True)
    c = np.bincount(k)
    yd = np.bincount(k, y) / c
    pd_ = np.bincount(k, p) / c
    dy, dp = y - yd[k], p - pd_[k]
    return [
        1 - sse / ((y - ref) ** 2).sum(),
        1 - sse / ((y - y.mean()) ** 2).sum(),
        1 - ((dy - dp) ** 2).sum() / (dy**2).sum(),
        (c * (yd - pd_) ** 2).sum() / sse,
    ]


AD = ["R2_train", "R2_test", "R2_day", "share_day"]


def table(s):
    o = {}
    day_values = np.unique(s.date)
    for (sp, mo), g in s.groupby(["split", "model"]):
        R = [(q.y.values, q.p.values, q.ref.values, q.date.values) for _, q in g.groupby("rep")]
        assert len(R) == 3
        f = lambda d: np.mean([scores(*[v[a[3] != d] for v in a]) for a in R], 0)
        o[sp, mo] = (f(0), np.stack([f(d) for d in day_values]), np.stack([scores(*a) for a in R]))
    return o


sets = {
    "centred128": read_file(D + "run1/scores_centred_{}.csv.gz"),
    "uncentred132": read_file(D + "run1/scores_uncentred_{}.csv.gz"),
}
if sys.argv[1] != "none":
    s = read_file(sys.argv[1] + "/same_cells_{}.csv.gz")
    sets["same128"] = s
    k = ["rep", "split", "fold", "row"]
    a = s[s.model == "network"][k].sort_values(k).astype(str).values
    b = sets["centred128"]
    b = b[b.model == "network"][k].sort_values(k).astype(str).values
    print("same targets and folds as the centred run:", a.shape == b.shape and (a == b).all())
    x = s[s.model == "mean"].groupby(["rep", "split", "fold"]).p.nunique()
    print("one reference per job:", (x == 1).all(), "jobs", len(x))
T = {k: table(v) for k, v in sets.items()}
out = []


def append_rows(se, sp, mo, label_, t, j, rep=None):
    e, _, lo, hi = jk(t, j)
    out.append((se, sp, mo, label_, e, lo, hi, len(j), "" if rep is None else " ".join(f"{v:.4f}" for v in rep)))


for se, t in T.items():
    print(
        se,
        "rows",
        len(sets[se]),
        "days",
        sets[se].date.nunique(),
        "cells per repeat",
        sets[se][(sets[se].model == "network") & (sets[se].split == "b")].groupby("rep").size().tolist(),
    )
    for (sp, mo), (a, b, c) in t.items():
        for i, label_ in enumerate(AD):
            if se != "centred128" or label_ == "R2_day":
                append_rows(se, sp, mo, label_, a[i], b[:, i], c[:, i])
    if se != "centred128":
        for sp in SP:
            A, B = t[sp, "network"], t[sp, "ridge"]
            [append_rows(se, sp, "network - ridge", AD[i], A[0][i] - B[0][i], A[1][:, i] - B[1][:, i]) for i in (0, 2)]
if "same128" in T:
    for sp in SP:
        for mo in ("network", "ridge", "boosting"):
            A, B = T["centred128"][sp, mo], T["same128"][sp, mo]
            append_rows("centred - uncentred", sp, mo, "R2_day", A[0][2] - B[0][2], A[1][:, 2] - B[1][:, 2])
o = pd.DataFrame(out, columns="set split model score value low high days repeats".split())
o.to_csv(O + ("u_n1.csv" if sys.argv[1] != "none" else "tmp/b_n1_only_stored.csv"), index=False)
print(o.round(4).to_string())
