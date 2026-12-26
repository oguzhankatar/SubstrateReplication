import math, os, sys
import numpy as np

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [
    os.path.join(R, "analysis", "program1"),
    os.path.join(R, "analysis", "program2"),
    os.path.join(R, "calculator"),
]
NOTES = []
import common as one
import common2 as two
import substrate_calculator as calc

KNOWN = {0.2: 394, 0.3: 176, 0.4: 100, 0.5: 64, 0.8: 26, 1.0: 17, 1.2: 12}


def test_known_values():
    for d, n in KNOWN.items():
        assert (
            one.S_(1.0, d, 10**6) == n
            and two.S_need(1.0, d, 10**6) == n
            and two.N_need(1.0, d) == n
            and calc.substrates(1.0, d, per_batch=10**6) == n
        ), d
    NOTES.append(f"{len(KNOWN)} effect sizes, three programs")


def test_programs_agree():
    rng = np.random.default_rng(1)
    n = 0
    for V, D in zip(rng.uniform(0.3, 12, 60), rng.choice([0.5, 1.0, 2.0], 60)):
        a = one.S_(V, D)
        assert a == two.S_need(V, D) == calc.substrates(V, D), (V, D, a)
        n += 1
    NOTES.append(f"{n} random cases with three substrates per arm and batch")


def test_smallest():
    for V in (0.6, 1.7, 2.85, 6.5):
        S = two.S_need(V)
        assert two.power(1.0, 2 * V / S, two.df_block(S)) >= 0.8 > two.power(1.0, 2 * V / (S - 1), two.df_block(S - 1))


def test_simulated_power():
    from scipy.stats import t

    rng = np.random.default_rng(5)
    c, K, m = (1.7, 1.5, 3.2), 4, 1
    V = one.V_(c, K, m)
    S = one.S_(V)
    G = math.ceil(S / 3)
    B = np.arange(S) // 3
    N = 20000
    r = []
    for gain in (1.0, 0.0):
        y = c[0] ** 0.5 * rng.normal(size=(N, 2, S)) + (c[1] / K + c[2] / (K * m)) ** 0.5 * rng.normal(size=(N, 2, S))
        y[:, 1] += gain
        n = np.bincount(B)
        M = np.stack([y[:, :, B == g].mean(2) for g in range(G)], 2)
        w = n / S
        d = ((M[:, 1] - M[:, 0]) * w).sum(1)
        e = y - (M.mean(1)[:, None] + np.stack([-d / 2, d / 2], 1)[:, :, None])[:, :, B]
        df = 2 * S - G - 1
        s2 = (e**2).sum((1, 2)) / df
        r.append((abs(d) / np.sqrt(2 * s2 / S) > t.ppf(0.975, df)).mean())
    NOTES.append(f"S = {S}: power {100 * r[0]:.1f}%, false alarms {100 * r[1]:.1f}% ({N} comparisons each)")
    assert abs(r[0] - one.power(2 * V / S, one.dfb(S), 1.0)) < 0.012 and abs(r[1] - 0.05) < 0.006
