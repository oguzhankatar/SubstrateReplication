import contextlib, io, math, os, sys, tempfile

sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import numpy as np, pandas as pd
from scipy.special import betainc
from scipy.stats import poisson, t
import substrate_calculator as sc

SERIES = {
    "set 2": ((1.676444, 1.510874, 3.175602), 4, 1, 130, 13, 46, 48),
    "set 1": ((0.568977, 0.988142, 2.887906), 4, 1, 38, 1, 26, 27),
    "laboratory B, main filter": ((4.955064, 0, 9.461054), 1, 6, 119, 30, 104, 105),
    "laboratory B, stricter filter": ((4.077694, 0, 3.441469), 1, 6, 117, 29, 75, 75),
}


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1, abs(b))


def raises(fn):
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            fn()
    except (ValueError, SystemExit):
        return True
    return False


def output(*a):
    f = io.StringIO()
    with contextlib.redirect_stdout(f):
        sc.main(list(a))
    return f.getvalue()


def nested(seed, G=6, K=4, C=3, m=2, coupon=True):
    r = np.random.default_rng(seed)
    o = []
    for b in range(G):
        for s in range(K):
            a = r.standard_normal() + b
            for c in range(C):
                e = r.standard_normal()
                for k in range(m):
                    o.append((f"b{b}", f"s{s}", f"c{c}", f"{c}-{k}", a + e + 1.5 * r.standard_normal()))
    d = pd.DataFrame(o, columns=list(sc.COLUMNS))
    return d if coupon else d.drop(columns="coupon")


def test_main_numbers():
    for name, (v, K, m, n, G, S, Sc) in SERIES.items():
        r = sc.plan(*map(math.sqrt, v), K, m, interval=sc.chi_interval(v[0] + v[1] / K + v[2] / (K * m), n - G))
        assert (r["S"], r["Sc"]) == (S, Sc), name
        print(f"  {name}: S {r['S']}, complete batches {r['Sc']}, ends of the interval {r['S_lo']} and {r['S_hi']}")


def test_inputs_of_the_spreadsheet():
    for gain, S, Sc in ((1, 46, 48), (4.2, 4, 6), (5.2, 3, 3)):
        r = sc.plan(1.295, 1.229, 1.782, 4, 1, gain)
        assert (r["S"], r["Sc"]) == (S, Sc)


def test_detectable_difference():
    V = 1.676444 + 1.510874 / 4 + 3.175602 / 4
    for S, g in ((3, 5.182501), (5, 3.489962), (10, 2.262567), (20, 1.541913)):
        assert close(sc.detectable(S, V), g, 1e-6) and close(sc.power(S, V, sc.detectable(S, V)), 0.8)


def test_power_against_series():
    for df in (1, 2, 5, 30, 300):
        for d in (0.1, 1, 2.8, 6, 15):
            x = t.isf(0.025, df) ** 2
            j = np.arange(400)
            assert close(
                sc.power_d(d, df), 1 - (poisson.pmf(j, d * d / 2) * betainc(j + 0.5, df / 2, x / (x + df))).sum(), 1e-10
            )


def test_smallest_number():
    for V in (0.5, 3, 40):
        for b in (1, 3, 6):
            S = sc.substrates(V, 1, per_batch=b)
            assert sc.power(S, V, 1, per_batch=b) >= 0.8 and (S == 2 or sc.power(S - 1, V, 1, per_batch=b) < 0.8)
    assert sc.substrates(1e9, 1) is None


def test_structure():
    r = sc.plan(1, 1, 1, 2, 3)
    assert (
        close(r["V"], 1 + 1 / 2 + 1 / 6)
        and close(r["icc_coupons"], 1 / 3)
        and close(r["icc_one"], 2 / 3)
        and close(r["n_eff"] * r["design_effect"], 6)
    )


def test_components_by_definition():
    d = nested(3).sample(frac=0.8, random_state=1)
    half = lambda q: np.mean([(a - b) ** 2 / 2 for a, b in q])
    G = []
    W = []
    for b, g in d.groupby("batch"):
        f = [list(zip(x.coupon, x.value)) for _, x in g.groupby("substrate")]
        pairs = lambda x, same: [(p[1], q[1]) for i, p in enumerate(x) for q in x[:i] if (p[0] == q[0]) == same]
        w, h = ([half(pairs(x, s)) for x in f if pairs(x, s)] for s in (True, False))
        between = [half([(p[1], q[1]) for p in x for q in y]) for i, x in enumerate(f) for y in f[:i]]
        G.append([np.mean(w), np.mean(h), np.mean(between)])
        W.append(len(f) - 1)
    m = np.average(G, axis=0, weights=W)
    r = sc.components(d, 3, 1)
    assert close(r["v_sub"], m[2] - m[1]) and close(r["v_coup"], m[1] - m[0]) and close(r["v_cell"], m[0])


def test_intervals_from_data():
    r = sc.components(nested(1), 3, 1)
    q = [math.log(sc.components(nested(1)[lambda d: d.batch != f"b{i}"], 3, 1)["V"]) for i in range(6)]
    h = t.ppf(0.975, 5) * math.sqrt(5 / 6 * sum((x - np.mean(q)) ** 2 for x in q))
    assert (
        r["method"] == "jackknife"
        and close(r["V_hi"], r["V"] * math.exp(h))
        and close(r["V_lo"], r["V"] * math.exp(-h))
    )
    r = sc.components(nested(1, G=4), 3, 1)
    assert r["method"] == "chi-square" and close(r["V_hi"], sc.chi_interval(r["V"], 12)[1])


def test_summaries():
    for seed in range(5):
        d = nested(seed, coupon=False).sample(frac=0.85, random_state=seed)
        s = d.groupby(["batch", "substrate"]).value.agg(["size", "mean", "std"]).reset_index()
        assert s["size"].min() > 1
        a, b = sc.components(d, 1, 4), sc.components_from_summaries(s.batch, s["size"], s["mean"], s["std"], 4)
        assert close(a["v_sub"], b["v_sub"]) and close(a["v_cell"], b["v_cell"]) and close(a["V"], b["V"])


def test_command_line():
    a = output(
        "--sd-substrate",
        "1.295",
        "--sd-coupon",
        "1.229",
        "--sd-cell",
        "1.782",
        "--coupons",
        "4",
        "--cells",
        "1",
        "--gain",
        "1",
        "--n-substrates",
        "130",
        "--n-batches",
        "13",
    )
    assert "substrates per arm: 46" in a and "complete batches: 48" in a and "cautious choice: 60" in a
    a = output("--data", os.path.join(H, "example_series.csv"), "--coupons", "3")
    assert "6 batches, 24 substrates, 144 cells" in a and "jackknife" in a and "WARNING" not in a
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.csv")
        nested(1, G=2).to_csv(p, index=False, sep=";", decimal=",")
        a = output("--data", p, "--coupons", "3")
        assert "WARNING" in a and "2 batches, 8 substrates, 48 cells" in a
        nested(1).drop(columns="cell").to_csv(p, index=False)
        assert raises(lambda: sc.main(["--data", p]))
        nested(1, coupon=False).to_csv(p, index=False)
        assert raises(lambda: sc.main(["--data", p, "--coupons", "3"]))
    for bad in (
        ["--sd-cell", "1"],
        ["--sd-substrate", "0", "--sd-cell", "0"],
        ["--sd-substrate", "1", "--sd-cell", "1", "--gain", "0"],
        ["--sd-substrate", "1", "--sd-cell", "1", "--n-substrates", "3", "--n-batches", "3"],
    ):
        assert raises(lambda: sc.main(bad))


def test_wrong_data():
    d = nested(1)
    assert (
        raises(lambda: sc.components(pd.concat([d, d.iloc[:1]])))
        and raises(lambda: sc.components(d[d.substrate == "s0"]))
        and raises(lambda: sc.components(d.drop_duplicates(["batch", "substrate", "coupon"])))
    )
    e = d.astype({"value": object})
    e.loc[0, "value"] = "x"
    assert raises(lambda: sc.components(e))


if __name__ == "__main__":
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]
    for k, v in tests:
        v()
        print("ok", k)
    print(len(tests), "tests passed")
