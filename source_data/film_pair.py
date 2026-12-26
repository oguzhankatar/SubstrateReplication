import glob, io, json, os, sys
import h5py, numpy as np, pandas as pd
from scipy import stats

H = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(H, ".."))
os.chdir(R)
import sys

sys.path.insert(0, "tools")
from array_reader import *

d = pd.read_csv("data/laboratory_A/set2_identity.csv.gz")
b = d[(d.evac_duration == 720) & (d.molarity.round(3) == 0.67) & (d.ratio == 1) & (d.date != 20230425)].copy()
b["ff"] = b.FF_forward * (100 if b.FF_forward.median() < 1.5 else 1)
b["ok"] = b.PCE_forward.between(0, 30) & b.ff.between(20, 90)
v = b[b.ok]
P = []
for g, q in v.groupby("date"):
    F = {k: w.PCE_forward.values for k, w in q.groupby("expID")}
    K = sorted(F)
    for i in range(len(K)):
        for j in range(i + 1, len(K)):
            x, y = F[K[i]], F[K[j]]
            if min(len(x), len(y)) < 2:
                continue
            P.append((g, K[i], K[j], len(x), len(y), x.mean() - y.mean(), stats.ttest_ind(x, y).pvalue))
P = pd.DataFrame(P, columns="date a b na nb diff p".split())
full = P[(P.na >= 30) & (P.nb >= 30)]
s = full[full.p < 0.05]
m = s["diff"].abs().median()
c = s.iloc[(s["diff"].abs() - m).abs().argsort(kind="stable").values[0]]
print(
    "pairs",
    len(P),
    "flagged",
    (P.p < 0.05).sum(),
    "| with >=30 cells",
    len(full),
    "flagged",
    len(s),
    "median |diff|",
    m,
)
print(c)

f = h5py.File("data/laboratory_A/data.h5", "r")["df"]
it = [x.decode() for x in f["block2_items"][()]]
a = np.asarray(U(io.BytesIO(bytes(np.asarray(f["block2_values"][0], dtype="u1")))).load(), dtype=object)
if a.shape[0] == len(it):
    a = a.T
A = pd.DataFrame(a, columns=it)
assert (A.expID.values == d.expID.values).all() and (A.patchID.astype(int).values == d.patchID.astype(int).values).all()
Z = {}
J = {}
pos = np.array([10 * i + k for i in range(1, 9) for k in range(1, 5)])
for n, e in (("a", c.a), ("b", c.b)):
    q = b[(b.expID == e) & (b.date == c.date)].copy()
    q["patchID"] = q.patchID.astype(int)
    q = q.set_index("patchID").reindex(pos)
    i = b[(b.expID == e) & (b.date == c.date)].index
    Z["pce_" + n] = np.where(q.ok == True, q.PCE_forward.astype(float), np.nan)
    B = A.loc[i].copy()
    B["patchID"] = B.patchID.astype(int)
    B = B.set_index("patchID").reindex(pos)
    Z["jv_" + n] = np.array([x if hasattr(x, "shape") else np.full(121, np.nan) for x in B.j_forward], float)
    Z["pl_" + n] = np.array([x if hasattr(x, "shape") else np.full(719, np.nan) for x in B.LP725], float)
    Z["volt"] = np.asarray([x for x in B.voltage if hasattr(x, "shape")][0], float)
    J["film_" + n] = dict(
        id=e,
        n=int(np.isfinite(Z["pce_" + n]).sum()),
        mean=float(np.nanmean(Z["pce_" + n])),
        sd=float(np.nanstd(Z["pce_" + n], ddof=1)),
    )
J.update(
    date=int(c.date),
    p=float(c.p),
    diff=float(c["diff"]),
    pairs=len(P),
    pairs_flagged=int((P.p < 0.05).sum()),
    pairs30=len(full),
    pairs30_flagged=len(s),
)
assert abs(J["film_a"]["mean"] - J["film_b"]["mean"] - c["diff"]) < 1e-9

T = (
    pd.concat([pd.read_csv(f"analysis/results/p1_{k}.csv") for k in ("design", "main", "alarm", "other", "silicon")])
    .set_index("id")
    .value
)
T2 = pd.concat([pd.read_csv(q) for q in glob.glob("analysis/results/p2_*.csv")]).set_index("id").value


def g(k):
    assert abs(T[k] - T2[k]) <= 1e-6 * max(1, abs(T[k])), k
    return float(T[k])


J["v"] = {r: {k: g(f"{r}.v_{k}") for k in ("sub", "coup", "cell")} for r in ("A2_F1_f", "A1_F1_f")}
J["v"].update({r: dict(sub=g(r + ".v_sub"), coup=0.0, cell=g(r + ".v_cell")) for r in ("B_F1_f", "B_F2_f")})
J["S"] = {
    r: dict(
        S=g(f"{r}.S_{p}"),
        lo=g(f"{r}.S_{p}_lo"),
        hi=g(f"{r}.S_{p}_hi"),
        ind=g(f"{r}.Sind_{p}"),
        pow=g(f"{r}.pow_{p}"),
        **(dict(one=g(r + ".S_1x4"), one_lo=g(r + ".S_1x4_lo"), one_hi=g(r + ".S_1x4_hi")) if r[0] == "A" else {}),
        icc=g(r + ".icc"),
    )
    for r, p in (("A2_F1_f", "4x1"), ("A1_F1_f", "4x1"), ("B_F1_f", "1x6"), ("B_F2_f", "1x6"))
}
J["si"] = {k: g(k) for k in ("si_raw.icc", "si_det.icc", "si_det.icc_lo", "si_det.icc_hi")}
w = pd.read_pickle("data/wafer/thresholds.pkl")
w.columns = ["x", "y", "g", "v"]
w["v"] = w.v * 1000
first = list(dict.fromkeys(w.g))[:27]
pos27 = {k: i for i, k in enumerate(first)}
dev = []
n = -1
last = None
for x, y, k in zip(w.x, w.y, w.g):
    if last is None or (x, y) != last[:2] or pos27[k] <= last[2]:
        n += 1
    dev.append(n)
    last = (x, y, pos27[k])
w["d"] = dev
w = w[w.d < 232].copy()
w["v"] -= w.groupby("g").v.transform("mean")
D = w.groupby("d").agg(x=("x", "first"), y=("y", "first"), v=("v", "mean"))
assert len(D) == 232 and (D.groupby(["x", "y"]).size() == 4).all() and D.groupby(["x", "y"]).ngroups == 58
gm = D.groupby(["x", "y"]).v
vd = D.v.values
within = gm.var(ddof=1).mean()
bt = gm.mean().var(ddof=1) - within / 4
assert abs(bt / (bt + within) - J["si"]["si_raw.icc"]) < 1e-6
Z["wafer"] = D[["x", "y", "v"]].values
np.savez(os.path.join(H, "pair.npz"), **Z)
json.dump(J, open(os.path.join(H, "pair.json"), "w"), indent=1)
print(json.dumps(J, indent=1))
