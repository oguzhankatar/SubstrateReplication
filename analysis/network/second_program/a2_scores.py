import sys
from common import *
import glob, os, warnings

warnings.filterwarnings("ignore")
K = sys.argv[1]
tag = sys.argv[2] if len(sys.argv) > 2 else ""
m = meta()
count = []


def P(*a):
    s = " ".join(map(str, a))
    print(s)
    count.append(s)


def fraction(x, y):
    x = x - x.mean()
    y = y - y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return (x * y).sum() / d if d > 1e-12 else np.nan


def measured(d, form):
    p = d.p.values
    y = d.yc.values if form == "centred" else d.yt.values
    o = {}
    sst = ((y - y.mean()) ** 2).sum()
    sse = ((y - p) ** 2).sum()
    o["R2"] = 1 - sse / sst
    o["R2_zero_ref"] = 1 - sse / (y**2).sum() if form == "centred" else np.nan
    o["MAE"] = np.abs(y - p).mean()
    g = pd.DataFrame(dict(film=d.film.values, date=d.date.values, p=p, y=y))
    fm = g.groupby("film").agg(date=("date", "first"), p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    o["A_film"] = ((fm.n * (fm.y - y.mean()) ** 2).sum() - (fm.n * (fm.y - fm.p) ** 2).sum()) / sst
    gm = g.groupby("film")[["p", "y"]].transform("mean")
    py, yy = (g.p - gm.p).values, (g.y - gm.y).values
    o["B_within"] = ((yy**2).sum() - ((yy - py) ** 2).sum()) / sst
    o["share_SST_film"] = (fm.n * (fm.y - y.mean()) ** 2).sum() / sst
    dm = fm.groupby("date")[["p", "y"]].transform("mean")
    o["r_film_day"] = fraction((fm.p - dm.p).values, (fm.y - dm.y).values)
    o["r_film_day_uncorrected"] = fraction(fm.p.values, fm.y.values)
    o["r_within"] = fraction(py, yy)
    return o


top = []
total = []
for form in ["centred", "uncentred"]:
    al = []
    for t in range(3):
        f = f"{K}/scores_{form}_{t}{tag}.csv.gz"
        if not os.path.exists(f):
            continue
        s = pd.read_csv(f)
        s["rep"] = t
        al.append(s)
    if not al:
        continue
    s = pd.concat(al, ignore_index=True)
    q = m.loc[s.row.values]
    for c in ["film", "date", "coupon"]:
        s[c] = q[c].values
    s["ym"] = q.PCE_forward.values
    s["main"] = (q.main if form == "centred" else q.ok).values
    P(
        f"## {form}: {len(s)} rows, repeats {sorted(s.rep.unique())}, missing p {s.p.isna().sum()}, form column {s.form.unique()}"
    )
    P("rows outside the analysis set:", (~s.main).sum())
    e = s[s.label == "real"]
    P("real label: largest |y - PCE_forward|", np.abs(e.y - e.ym).max())
    x = s[s.label != "real"]
    if len(x):
        P("exchanged label: share of rows with y = PCE_forward", (np.abs(x.y - x.ym) < 1e-6).mean())
        xx = x.drop_duplicates(["rep", "row"])
        fd = (xx.y - xx.ym).groupby([xx.rep, xx.film])
        P(
            "exchanged: largest range of (y - PCE) within a film",
            (fd.max() - fd.min()).max(),
            " films with shift not 0:",
            (fd.mean().abs() > 1e-6).sum(),
            "of",
            len(fd),
        )
        M0 = (m[m.main if form == "centred" else m.ok]).groupby("film").PCE_forward.mean()
        dd = fd.mean().reset_index()
        dd.columns = ["rep", "film", "d"]
        dd["date"] = dd.film.str[:8]
        dd["m0"] = dd.film.map(M0)
        dd["m1"] = dd.m0 + dd.d
        P(
            "exchanged: film means after the exchange are the film means of the same day; largest difference",
            max(np.abs(np.sort(v.m0.values) - np.sort(v.m1.values)).max() for _, v in dd.groupby(["rep", "date"])),
        )
    for (rep, lab), g in s.groupby(["rep", "label"]):
        se = {k: set(v.row) for k, v in g.groupby(["split", "model"])}
        ay = all(v == list(se.values())[0] for v in se.values())
        single = g.groupby(["split", "model"]).row.apply(lambda v: v.is_unique).all()
        w = g[(g.split == "b") & (g.model == "network")].drop_duplicates("row")
        kc = w.groupby("film").coupon.nunique()
        full = m[m.main if form == "centred" else m.ok]
        kt = full.groupby("film").coupon.nunique().reindex(kc.index)
        target = np.where(kt >= 8, 4, kt // 2)
        hc = set(w.coupon)
        missing = len(set(full[full.coupon.isin(hc)].row) - set(w.row))
        ff = w.groupby("film").fold.nunique().max()
        fa = g[(g.split == "a") & (g.model == "network")].set_index("row").fold
        fb = w.set_index("row").fold
        gb = (
            w.drop_duplicates("film")
            .groupby(["date", "fold"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=range(5), fill_value=0)
        )
        den = (gb.max(1) - gb.min(1)).max()
        P(
            f'repeat {rep} {lab}: cells {len(w)}, films {w.film.nunique()} of {full.film.nunique()}; same cells in all splits and models {ay}; each cell once {single}; coupons per film max {kc.max()}, films off the rule {(kc.values!=target).sum()}; other valid cells of target coupons missing {missing}; folds per film {ff}; same fold in a and b {(fa.reindex(fb.index)==fb).all()}; films per fold {w.groupby("fold").film.nunique().tolist()}, largest difference within a day {den}; fold of c = day {(g[g.split=="c"].fold==g[g.split=="c"].date).all()}'
        )
    kept = m[m.main if form == "centred" else m.ok]
    gm = kept.groupby("date").PCE_forward.mean()
    s["yt"] = s.y
    s["yc"] = s.y - s.date.map(gm)
    if len(x):
        fs = s[s.label != "real"].drop_duplicates(["rep", "film"])
        nf = kept.groupby("film").size()
        fs = fs.assign(d=fs.y - fs.ym, n=fs.film.map(nf))
        h = (fs.d * fs.n).groupby([fs.rep, fs.date]).sum()
        nd = kept.groupby("date").size()
        i = s.label != "real"
        kk = pd.Series([h.get((a, b), 0) / nd[b] for a, b in zip(s.rep[i], s.date[i])], index=s.index[i])
        s.loc[i, "yc"] -= kk
    day_values = sorted(s.date.unique())
    store = {}
    for (lab, sp, mo), g in s.groupby(["label", "split", "model"]):

        def scores_of(g):
            return pd.DataFrame([measured(v, form) for _, v in g.groupby("rep")])

        complete = scores_of(g)
        removed = np.array([scores_of(g[g.date != d]).mean().values for d in day_values])
        store[lab, sp, mo] = (complete.mean().values, removed, list(complete.columns))
        ta, se, lo, hi = jk(complete.mean().values, removed)
        for j, c in enumerate(complete.columns):
            total.append(
                (
                    form,
                    lab,
                    mo,
                    sp,
                    c,
                    ta[j],
                    lo[j],
                    hi[j],
                    se[j],
                    complete[c].std() if len(complete) > 1 else np.nan,
                    " ".join(f"{v:.4f}" for v in complete[c]),
                )
            )
    for lab in s.label.unique():
        for mo in s.model.unique():
            for u, v in [("a", "b"), ("b", "c"), ("a", "c")]:
                if (lab, u, mo) in store and (lab, v, mo) in store:
                    A, B = store[lab, u, mo], store[lab, v, mo]
                    ta, se, lo, hi = jk(A[0] - B[0], A[1] - B[1])
                    for j, c in enumerate(A[2]):
                        if c in ("R2", "MAE", "r_film_day", "r_within"):
                            total.append((form, lab, mo, u + "-" + v, c, ta[j], lo[j], hi[j], se[j], np.nan, ""))
r = pd.DataFrame(total, columns="form label model split measure value low high se sd_repeats repeats".split())
r.to_csv(O + f"t2_scores{tag}.csv", index=False)
open(T + f"scores_check{tag}.txt", "w", encoding="utf-8").write("\n".join(count))
print(
    r[
        (r.measure.isin(["R2", "R2_zero_ref", "r_film_day", "r_within", "A_film", "B_within"]))
        & r.model.isin(["network", "network, window 1"])
    ]
    .round(4)
    .to_string()
)
