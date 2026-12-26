from common2 import *

o = Out()
v = pd.read_pickle(os.path.join(DATA, "wafer", "thresholds.pkl"))
v.columns = ["x", "y", "gate", "vt"]
v = v.reset_index(drop=True)
order = {g: i for i, g in enumerate(v.gate[:27])}
assert len(order) == 27
dev, last = [], None
k = -1
for x, y, g in zip(v.x, v.y, v.gate):
    if last is None or (x, y) != last[:2] or order[g] <= last[2]:
        k += 1
    dev.append(k)
    last = (x, y, order[g])
v["dev"] = dev
print("devices", k + 1, "electrodes per device", v.groupby("dev").size().value_counts().to_dict(), file=sys.stderr)
print(
    "devices per die, first 232:",
    v[v.dev < 232].groupby(["x", "y"]).dev.nunique().value_counts().to_dict(),
    file=sys.stderr,
)


def trend(d):
    x, y = d.x.to_numpy(float), d.y.to_numpy(float)
    x, y = x - 6, y - 6
    X = np.column_stack([np.ones(len(d)), x, y, x * x, y * y, x * y])
    return d.v.to_numpy() - X @ np.linalg.lstsq(X, d.v.to_numpy(), rcond=None)[0]


def est(val, die):
    gc, _, gb, nf = group_g(val, die, None, False)
    return NS(dev=gc, die=gb - gc, icc=(gb - gc) / gb)


P12 = [f"P{i}" for i in range(1, 13)]
for iv, (pre, nd, gates) in enumerate((("si", 232, None), ("si12", 232, P12), ("si246", 246, None))):
    u = v[v.dev < nd]
    u = u[u.gate.isin(gates)] if gates else u
    u = u.assign(z=1000 * (u.vt - u.groupby("gate").vt.transform("mean")))
    D = (
        u.groupby("dev")
        .agg(x=("x", "first"), y=("y", "first"), v=("z", "mean"), var=("z", "var"), n=("z", "size"))
        .reset_index()
    )
    die = (D.x * 100 + D.y).to_numpy()
    ud = np.unique(die)
    for it, (t, val) in enumerate((("raw", D.v.to_numpy()), ("det", trend(D)))):
        b = f"{pre}_{t}"
        e = est(val, die)
        o.add(b + ".v_die", e.die)
        o.add(b + ".v_dev", e.dev)
        o.add(b + ".icc", e.icc)
        if t == "det":
            reps = [est(trend(D[die != q]), die[die != q]).icc for q in ud]
            lo, hi = jack_ends(e.icc, reps, "atanh")
            o.add(b + ".icc_lo", lo)
            o.add(b + ".icc_hi", hi)
        o.add(b + ".sd_gate", math.sqrt(D["var"].mean()))
        o.add(b + ".sd_dev3", math.sqrt(max(0, e.dev - (D["var"] / D.n).mean())))
        o.add(b + ".sd_die", math.sqrt(max(0, e.die)))
        if nd == 232:
            Y = np.array([val[die == q] for q in ud])
            assert Y.shape == (58, 4)
            M = np.full((58, 58), np.nan)
            for i in range(58):
                for j in range(58):
                    if i != j:
                        M[i, j] = stats.ttest_ind(Y[i], Y[j]).pvalue < 0.05
            rate = np.nanmean(M)
            jk = np.array([np.nanmean(np.delete(np.delete(M, i, 0), i, 1)) for i in range(58)])
            o.add(b + ".fa_1x4", rate)
            o.add(b + ".fa_1x4_se", math.sqrt(57 / 58 * ((jk - jk.mean()) ** 2).sum()))
            rng = np.random.default_rng([10, iv, it])
            h = N = 0
            for _ in range(20):
                S = val[np.argpartition(rng.random((20000, len(val))), 8, axis=1)[:, :8]]
                S = rng.permuted(S, axis=1)
                h += (stats.ttest_ind(S[:, :4], S[:, 4:], axis=1).pvalue < 0.05).sum()
                N += len(S)
            o.add(b + ".fa_1x4_sh", h / N, math.sqrt(h / N * (1 - h / N) / N))
        m = np.array([val[die == q].mean() for q in ud])
        xy = np.column_stack([ud // 100, ud % 100])
        i, j = np.triu_indices(len(ud), 1)
        d2 = ((xy[i] - xy[j]) ** 2).sum(1)
        gap = np.abs(m[i] - m[j])
        bins = [d2 < 2.25, (d2 >= 2.25) & (d2 < 9), (d2 >= 9) & (d2 <= 25), d2 > 25]
        for q, z in enumerate(bins, 1):
            o.add(f"{b}.gap_{q}", float(np.median(gap[z])))
            o.add(f"{b}.gapn_{q}", int(z.sum()))
o.write("silicon")
