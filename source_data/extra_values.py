import os, sys

H = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(H, ".."))
os.chdir(R)
sys.path[:0] = [H, os.path.join(R, "analysis", "program1")]
from agreed_values import D
from common import *


def write(label_, rows, col):
    pd.DataFrame(rows, columns=col.split()).to_csv(
        os.path.join(H, "csv", label_ + ".csv"), index=False, float_format="%.8g"
    )
    print(label_, len(rows))


write(
    "correlation",
    [
        (s, q, *[D(f"R1.{s}_F1_{q}.icc{e}") for e in ("", "_lo", "_hi")])
        for s in ("A2", "A1", "B")
        for q in ("voc", "jsc", "ff", "pce")
    ],
    "set q icc lo hi",
)
write(
    "power",
    [(N, n, N // n, D(f"R3.A2_F1_f.pow_N{N}_n{n}")) for N in (24, 48, 96) for n in (8, 6, 4, 2, 1)],
    "N n S power",
)
write(
    "map",
    [(r / 10, x, D("R3.map_rho%g_R%g" % (r / 10, x))) for r in range(9) for x in (1, 1.5, 2, 2.5, 3, 4, 5)],
    "rho R S",
)
write("trend", [(t, D(f"R8.{t}.sd_die")) for t in ("none", "radp", "lin", "quad")], "trend sd")
write(
    "semivariance",
    [
        (k, D(f"R8.svn_{k}"), *[D(f"R8.sv_{a}_{k}{e}") for a in ("raw", "quad") for e in ("", "_lo", "_hi")])
        for k in range(1, 9)
    ],
    "k n raw raw_lo raw_hi quad quad_lo quad_hi",
)
print("same die", D("R8.sv_raw_same"))
write(
    "position",
    [
        (
            a,
            b,
            (a - 1) // 2 + 1,
            (a - 1) % 2 + 1,
            D(f"R11.A2_F1.m_p{a}{b}"),
            D(f"R11.A1_F1.m_p{a}{b}"),
            100 * D(f"R11.A1_F1.T_m_p{a}{b}"),
        )
        for a in range(1, 9)
        for b in range(1, 5)
    ],
    "a b col row pce2 pce1 thick",
)
write(
    "distance",
    [
        (s, c, *[D(f"R11.{s}_F1.g_{c}{e}") for e in ("", "_lo", "_hi")])
        for s in ("A2", "A1")
        for c in ("near", "mid", "far")
    ],
    "set c g lo hi",
)
x = A1()
x["T"] = pd.read_csv("data/laboratory_A/set1_labels.csv").meanThickness / 100
z = two_or_more(sec(x, "F1")).reset_index(drop=True)
for c in ("y", "T"):
    z[c + "p"] = z[c] - z.groupby("pos")[c].transform("mean") + z[c].mean()
g = z.groupby("film")[["Tp", "yp"]].mean()
assert len(g) == 38
write("thickness", [(100 * a, b) for a, b in g.values], "t pce")
b, lo, hi = [D("R2.F1_pce.m1.b_Tb" + e) for e in ("", "_lo", "_hi")]
m, M = g.Tp.mean(), g.yp.mean()
write(
    "thickness_line",
    [
        (100 * t, M + b * (t - m), M + min(lo * (t - m), hi * (t - m)), M + max(lo * (t - m), hi * (t - m)))
        for t in np.linspace(g.Tp.min(), g.Tp.max(), 41)
    ],
    "t y lo hi",
)
print("thickness", g.Tp.min(), g.Tp.max(), "PCE", g.yp.min(), g.yp.max())
y = pd.read_csv("analysis/network/extra1/same_cells_summary.csv")
print(y[["form", "split", "model", "score"]].drop_duplicates().to_string() if len(sys.argv) > 1 else "")
y = y.set_index(["form", "split", "model", "score"])
o = []
q = pd.read_csv("analysis/network/run1/scores_summary.csv")
q = q[(q.form == "centred") & (q.label == "real")].drop_duplicates(["model", "split"]).set_index(["model", "split"])
for s in "abc":
    for mo in ("network", "ridge"):
        r = q.loc[(mo, s)]
        o.append(("day", s, mo, r.R2, r.R2_lo, r.R2_hi))
        r = y.loc[("uncentred, same cells", s, mo, "R2_train")]
        o.append(("abs", s, mo, r.value, r.lo, r.hi))
write("network_paired", o, "form split model value lo hi")
e = pd.read_csv("analysis/network/run1/extra.csv").set_index("what")
write(
    "network_windows",
    [
        (
            w,
            *[
                1000 * e.loc[f"{k}, per second, window {w}", c]
                for k in ("trained", "shuffled")
                for c in ("value", "lo", "hi")
            ],
        )
        for w in range(1, 7)
    ],
    "window t tlo thi s slo shi",
)
k = pd.read_csv("analysis/network/run1/coverage_summary.csv", dtype={"films": str})
k = k[(k.kind == "channels") & (k.quantity == "eg_trained") & (k.films == "day")].iloc[0]
write(
    "network_days",
    [(k.cells, k.cells_lo, k.cells_hi, k.films_unit, k.films_unit_lo, k.films_unit_hi)],
    "c clo chi f flo fhi",
)
k = pd.read_csv("analysis/network/run1/coverage_summary.csv", dtype={"films": str})
k = k[(k.kind == "channels") & k.quantity.isin(["eg_trained", "eg_random"]) & (k.films != "day")]
write(
    "network_coverage_channels",
    [
        (r.quantity[3:], int(r.films), r.cells, r.cells_lo, r.cells_hi, r.films_unit, r.films_unit_lo, r.films_unit_hi)
        for r in k.itertuples()
    ],
    "q films c clo chi f flo fhi",
)
