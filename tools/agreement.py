import glob, math, os
import numpy as np, pandas as pd

KNOWN = {
    "A2_F2_f.fa_raw_4x4_se": "repeated with more draws in both programs: analysis/results/R10_repeat.csv",
    "R5.B_F2_f.icc_perc_lo": "repeated with four times the draws: analysis/results/extra/p2_part/p2_R5_B_F2_f_x4.csv",
}

KNOWN.update(
    {
        i: "change of a component in a model with the thickness"
        for i in (
            "R2.F1_voc.m1.d_film",
            "R2.F1_voc.m1.pct_film",
            "R2.F1_voc.m1.d_cell_hi",
            "R2.F1_voc.m2.d_film",
            "R2.F1_voc.m2.pct_film",
            "R2.F1_voc.m2.d_cell_hi",
            "R2.F1_voc.m3a.d_cell_hi",
            "R2.F1_voc.m3b.d_cell",
            "R2.F2_voc.m1.d_coup_lo",
            "R2.F2_ff.m1.pct_cell",
        )
    }
)


def read(pattern):
    files = sorted(glob.glob(pattern))
    assert files, "no file fits " + pattern
    t = []
    for f in files:
        d = pd.read_csv(f, header=None, names=["id", "value", "mc_se"], dtype=str)
        d = d[d.id != "id"]
        t.append(
            pd.DataFrame(
                {
                    "id": d.id,
                    "value": pd.to_numeric(d.value, errors="coerce"),
                    "mc_se": pd.to_numeric(d.mc_se, errors="coerce"),
                    "file": os.path.basename(f),
                }
            )
        )
    d = pd.concat(t)
    assert not d.id.duplicated().any(), d.id[d.id.duplicated()].tolist()[:5]
    return d.set_index("id")


def agree_main(i, a, b, sa, sb):
    if math.isnan(a) and math.isnan(b):
        return True, False
    s = [x for x in (sa, sb) if not math.isnan(x)]
    if s:
        return abs(a - b) <= 3 * math.hypot(s[0], s[-1]), True
    return abs(a - b) <= 1e-6 * max(1, abs(a)), False


def agree_extra(i, a, b, sa, sb):
    if math.isnan(a) and math.isnan(b):
        return True, False
    s = [x for x in (sa, sb) if not math.isnan(x) and x > 0]
    given = not (math.isnan(sa) and math.isnan(sb))
    d = abs(a - b)
    rel = d / max(abs(a), 1e-300)
    if i.startswith("R5.") and ".S_" in i:
        return (d <= 3 * math.hypot(s[0], s[-1]) if s else d <= 3), True
    if s:
        return d <= 3 * math.hypot(s[0], s[-1]), True
    if i.startswith(("R2.", "R7.")):
        return d <= 1e-6 or rel <= 1e-5, given
    return d <= (1e-7 if "moran" in i else 1e-9) or rel <= 1e-9, given


def compare(a, b, rule):
    j = a.join(b, how="inner", lsuffix="_a", rsuffix="_b")
    r = [rule(i, x, y, s, t) for i, x, y, s, t in zip(j.index, j.value_a, j.value_b, j.mc_se_a, j.mc_se_b)]
    j["ok"] = [bool(x[0]) for x in r]
    j["simulated"] = [bool(x[1]) for x in r]
    j["same"] = (j.value_a == j.value_b) | (j.value_a.isna() & j.value_b.isna())
    j["combined_se"] = np.hypot(
        j.mc_se_a.where(j.mc_se_a > 0).fillna(j.mc_se_b), j.mc_se_b.where(j.mc_se_b > 0).fillna(j.mc_se_a)
    )
    return j
