import os, sys
import numpy as np, pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, "tools"))
NOTES = []
import agreement as ag

C, Y = os.path.join(R, "analysis", "results"), os.path.join(R, "analysis", "network")


def test_main_values():
    j = ag.compare(ag.read(C + "/p1_*.csv"), ag.read(C + "/p2_*.csv"), ag.agree_main)
    s = j.simulated
    NOTES.append(
        f"{len(j)} common values: {(~s).sum()} calculated, {(~s & j.ok).sum()} agree; {s.sum()} simulated, {(s & j.ok).sum()} agree"
    )
    assert (len(j), (~s).sum(), s.sum()) == (3329, 3076, 253) and j.index[~j.ok].tolist() == ["A2_F2_f.fa_raw_4x4_se"]


def test_main_values_repeated_value():
    q = pd.read_csv(C + "/R10_repeat.csv")
    z = abs(q.value[0] - q.value[1]) / np.hypot(*q.mc_se)
    NOTES.append(
        f"A2_F2_f.fa_raw_4x4_se again: {q.value[0]:.6f} and {q.value[1]:.6f}, {z:.1f} combined standard errors"
    )
    assert z <= 3


def test_extra_values():
    a, b = ag.read(C + "/extra/p1_*.csv"), ag.read(C + "/extra/p2_*.csv")
    j = ag.compare(a, b, ag.agree_extra)
    s = j.simulated
    NOTES.append(
        f"{len(j)} common values: {(~s).sum()} calculated, {(~s & j.ok).sum()} agree; {s.sum()} simulated, {(s & j.ok).sum()} agree"
    )
    d = j[~j.ok & ~s]
    r = ((d.value_a - d.value_b) / d.value_a).abs().max()
    NOTES.append(
        f"{len(d)} changes of components in models with the thickness (R2) above the limit of 1e-5, largest relative difference {r:.1e}"
    )
    NOTES.append(
        f"{len(set(a.index) - set(b.index))} values are given by program 1 only (description of the thickness, simulated p values of the wafer)"
    )
    assert (
        len(j) == 2867
        and set(b.index) <= set(a.index)
        and set(j.index[~j.ok]) == set(ag.KNOWN) - {"A2_F2_f.fa_raw_4x4_se"}
        and len(d) == 10
        and r < 3e-5
    )


def test_extra_values_repeated_value():
    k = "R5.B_F2_f.icc_perc_lo"
    a, b = ag.read(C + "/extra/p1_r5_B.csv").loc[k], ag.read(C + "/extra/p2_part/p2_R5_B_F2_f_x4.csv").loc[k]
    z = abs(a.value - b.value) / np.hypot(a.mc_se, b.mc_se)
    NOTES.append(f"{k} with four times the draws: {a.value:.4f} and {b.value:.4f}, {z:.1f} combined standard errors")
    assert z <= 3


def test_main_numbers():
    a, b = ag.read(C + "/p1_*.csv").value, ag.read(C + "/p2_*.csv").value
    for k, v in (("A2_F1_f.S_4x1", 46), ("A1_F1_f.S_4x1", 26), ("B_F1_f.S_1x6", 104), ("B_F2_f.S_1x6", 75)):
        assert a[k] == b[k] == v, k


def test_network_runs_identical():
    f = [x for x in os.listdir(Y + "/run2") if x.endswith(".csv")]
    assert len(f) >= 11
    for x in f:
        assert open(f"{Y}/run1/{x}", "rb").read() == open(f"{Y}/run2/{x}", "rb").read(), x
    g = [x for x in os.listdir(Y + "/extra2") if x.endswith(".csv")]
    assert len(g) >= 4
    for x in g:
        assert open(f"{Y}/extra1/{x}", "rb").read() == open(f"{Y}/extra2/{x}", "rb").read(), x
    NOTES.append(
        f"{len(f)} summary files of the main run and {len(g)} of the additional items, two trainings, equal byte for byte"
    )


def test_network_second_program():
    n = 0
    for x in ("u_comparison.csv", "u_comparison_coverage.csv"):
        d = pd.read_csv(f"{Y}/second_program/{x}")
        if "within" in d:
            assert d.within.astype(str).eq("True").all(), x
            n += len(d)
    NOTES.append(f"{n} comparisons of the additional network items within their limits")
    assert n
