from extra_common import *

arc = archive()
part = sys.argv[1]
o = ExtraOut()


def comp(row):
    c, _ = row_cells(row)
    A = row[0] == "A"
    e = estimate(c, A, A)
    assert close(e.sub, arc[row + ".v_sub"])
    return e


if part == "3":
    for row in ("A2_F1_f", "A1_F1_f", "B_F1_f", "B_F2_f"):
        e = comp(row)
        A = row[0] == "A"
        s, k, w = max(e.sub, 0), max(e.coup, 0) if A else 0.0, e.cell
        b = "R3." + row
        Vn = lambda n: s + (k + w) / n
        for N in (12, 24, 48, 96):
            for n in (1, 2, 4, 6, 8):
                if N % n or N // n < 2:
                    continue
                S = N // n
                o.add(f"{b}.pow_N{N}_n{n}", float(power(1.0, 2 * Vn(n) / S, df_block(S))))
                if A and n == 4:
                    o.add(f"{b}.pow_N{N}_n{n}_1c", float(power(1.0, 2 * (s + k + w / 4) / S, df_block(S))))
        Sn = [S_need(Vn(n)) for n in range(1, 9)]
        for n, S in enumerate(Sn, 1):
            o.add(f"{b}.S_n{n}", S)
        for r in (1, 5, 10, 20, 50):
            C = [S * (r + n) for n, S in enumerate(Sn, 1)]
            nb = int(np.argmin(C)) + 1
            for n, x in enumerate(C, 1):
                o.add(f"{b}.C_r{r}_n{n}", x)
            o.add(f"{b}.nbest_r{r}", nb)
            o.add(f"{b}.ncont_r{r}", min(8.0, max(1.0, math.sqrt(r * (k + w) / s))) if s > 0 else 8.0)
            if row == "A2_F1_f":
                assert (nb, C[nb - 1]) == {1: (2, 195), 5: (4, 414), 10: (6, 640), 20: (8, 1036), 50: (8, 2146)}[r]
                assert r != 10 or C[3] == 644
        if row == "A2_F1_f":
            assert Sn == [102, 65, 53, 46, 43, 40, 39, 37]
    for rho in np.arange(9) / 10:
        for R in (1, 1.5, 2, 2.5, 3, 4, 5):
            o.add(f"R3.map_rho{num(rho)}_R{num(R)}", S_need(R * R * (rho + (1 - rho) / 4)))
    o.write("R3")
if part == "4":
    CHK = {
        "A2_F1_f": (46, 48, 51, 54, 57),
        "A1_F1_f": (26, 27, 33, 33, 39),
        "B_F1_f": (104, 105, 111, 111, 117),
        "B_F2_f": (75, 75, 81, 81, 87),
        "A2_F2_f": (30, 30, 36, 39, 42),
        "A1_F2_f": (21, 21, 27, 27, 33),
    }

    def Sc(V):
        G = 1
        while power(1.0, 2 * V / (3 * G), 5 * G - 1) < 0.8:
            G += 1
        assert 3 * G == 3 * math.ceil(S_need(V) / 3)
        return 3 * G

    def Sb(V, tau):
        G = 2
        while power(1.0, (2 * V / 3 + tau**2) / G, G - 1) < 0.8:
            G += 1
        return 3 * G

    for row in (*CHK, "A2i_F1_f"):
        e = comp(row)
        t = "A" if row[0] == "A" else "B"
        V = Vpl(e, *PRIM[t])
        b = "R4." + row
        v = (Sc(V), Sb(V, 0.0), Sb(V, 0.25), Sb(V, 0.5))
        if row in CHK:
            assert (S_need(V), *v) == CHK[row], (row, v)
        for n, x in zip(("Sc", "Sb_tau0", "Sb_tau025", "Sb_tau05"), v):
            o.add(f"{b}.{n}", x)
        for K, m in PLACE[t]:
            o.add(f"{b}.Sc_{K}x{m}", Sc(Vpl(e, K, m)))
    o.write("R4")
if part == "7":
    for row in ("A2_F1_f", "A2_F2_f", "A1_F1_f", "A1_F2_f"):
        c = used(row)
        e = comp(row)
        X = np.column_stack(
            [(c.grp.to_numpy()[:, None] == np.unique(c.grp)), (c.pos.to_numpy()[:, None] == np.unique(c.pos))[:, 1:]]
        ).astype(float)
        R = Reml(c.y, X, pd.factorize(c.film)[0], c.cpn.to_numpy()).fit(((e.sub / e.cell, e.coup / e.cell),))
        val = R.dense_check()
        b = "R7." + row
        R0 = Reml(e.y, X[:, : len(np.unique(c.grp))], pd.factorize(c.film)[0], c.cpn.to_numpy()).fit()
        for n, x in (("sub", R0.sub), ("coup", R0.coup), ("cell", R0.cell)):
            assert close(x, arc[f"{row}.reml_{n}"], 1e-5, 1e-6)
        for n, x in (("sub", R.sub), ("coup", R.coup), ("cell", R.cell)):
            o.add(f"{b}.{n}", x)
        V = {p: Vpl(R, *p) for p in ((4, 1), (1, 4))}
        for p, v in V.items():
            o.add(f"{b}.V_{p[0]}x{p[1]}", v)
        for p, v in V.items():
            o.add(f"{b}.S_{p[0]}x{p[1]}", S_need(v))
        print(
            row,
            "N",
            R.N,
            "columns",
            R.p,
            "of",
            X.shape[1],
            "-2lR",
            round(val, 6),
            "ratio to the pair estimator",
            {p: round(v / Vpl(e, *p), 4) for p, v in V.items()},
        )
    o.write("R7")
