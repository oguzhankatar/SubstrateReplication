import sys
from common import *
import glob, os, re
from scipy.stats import rankdata

K = sys.argv[1]
tag = sys.argv[2] if len(sys.argv) > 2 else ""
m = meta()
count = []
W = np.load(T + "windows.npy")


def P(*a):
    s = " ".join(map(str, a))
    print(s)
    count.append(s)


def write_row(label_, r):
    r.to_csv(O + f"{label_}{tag}.csv", index=False)
    print(label_)
    print(r.round(4).to_string())


R = []
for r in range(10):
    f = f"{K}/attributions_{r}{tag}.npz"
    if os.path.exists(f):
        z = np.load(f)
        z = {k: z[k] for k in z.files}
        o = np.argsort(z["row"])
        R.append({k: v[o].astype(float) if k not in ("row", "fold") else v[o] for k, v in z.items()})
row = R[0]["row"]
q = m.loc[row]
film = q.film.values
day_values = q.date.values
main = np.where(m.main)[0]
P(
    f'refits {len(R)}; cells {len(row)}; same rows in all refits {all((z["row"]==row).all() for z in R)}; rows = analysis cells {set(row)==set(main)}; doubled rows {len(row)-len(set(row))}; rows outside {len(set(row)-set(main))}'
)
fu, fi = np.unique(film, return_inverse=True)
fc = np.bincount(fi)
fg = np.array([day_values[film == f][0] for f in fu])
gu = np.unique(fg)


def fo(v):
    v = np.asarray(v, float)
    s = np.zeros((len(fu),) + v.shape[1:])
    np.add.at(s, fi, v)
    return s / fc.reshape((-1,) + (1,) * (v.ndim - 1))


def fjk(F, fun=lambda a: a.mean(0)):
    return jk(fun(F), [fun(F[fg != g]) for g in gu])


for i, z in enumerate(R):
    bad = [k for k, v in z.items() if not np.isfinite(v).all()]
    kf = max(len(set(z["fold"][film == f])) for f in fu)
    t = []
    for net in ["trained", "random", "shuffled"]:
        s = z["eg_" + net].sum((1, 2))
        p = z["pred_" + net].mean(1) if z["pred_" + net].ndim > 1 else z["pred_" + net]
        d = p - s
        ic = np.concatenate([d[z["fold"] == k] - d[z["fold"] == k].mean() for k in np.unique(z["fold"])])
        t.append(f"{net} r={np.corrcoef(p,s)[0,1]:.4f} rest SD/pred SD={ic.std()/p.std():.4f}")
    gm = m[m.main].groupby("date").PCE_forward.mean()
    y = q.PCE_forward.values - pd.Series(day_values).map(gm).values
    pp = z["pred_trained"].mean(1)
    P(
        f'refit {i}: not finite {bad}; folds per film max {kf}; films per fold {[len(set(film[z["fold"]==k])) for k in np.unique(z["fold"])]}; sum of eg against prediction: {"; ".join(t)}; R2 of prediction (all cells) {1-((y-pp)**2).sum()/((y-y.mean())**2).sum():.4f}'
    )
P(
    "assignments differ between refits: ",
    all((R[i]["fold"] != R[j]["fold"]).any() for i in range(len(R)) for j in range(i)),
    "; identical arrays between refits:",
    any(np.array_equal(R[i]["eg_trained"], R[j]["eg_trained"]) for i in range(len(R)) for j in range(i)),
)
wa = W[main]
fa = m.film.values[main]
ga = m.date.values[main]
wc = np.empty_like(wa, dtype=float)
for g in np.unique(ga):
    i = ga == g
    wc[i] = wa[i] - np.mean([wa[fa == f].mean(0) for f in np.unique(fa[i])], 0)
ix = pd.Series(np.arange(len(main)), index=main).loc[row].values
wr = wc[ix]
c = np.array([[np.corrcoef(wr[:, a, b], R[0]["input"][:, a, b])[0, 1] for b in range(6)] for a in range(4)])
P("stored input against own window means, correlation: smallest", c.min().round(4), "median", np.median(c).round(4))
P("own SD / stored SD by channel (window 4)", (wr[:, :, 3].std(0) / R[0]["input"][:, :, 3].std(0)).round(4))
C = np.corrcoef(wc.reshape(len(main), 24).T)
rs = []
I20 = [(a, b) for a in range(4) for b in range(1, 6)]
for t in range(24):
    f = f"{K}/target_{t}{tag}.npz"
    if not os.path.exists(f):
        continue
    z = np.load(f)
    ch, w = divmod(t, 6)
    hr = z["row"]
    h = pd.Series(np.arange(len(main)), index=main).loc[hr].values
    hf = pd.factorize(m.film.values[hr])[0]
    y = z["y"].astype(float)
    p = z["pred"].astype(float).reshape(len(hr), -1).mean(1)
    cy = np.array([np.corrcoef(y, wc[h][:, a, b])[0, 1] for a in range(4) for b in range(6)])
    s = z["eg"].astype(float).sum((1, 2))
    o = dict(
        t=t,
        channel=CHANNELS[ch],
        window=w + 1,
        cells=len(hr),
        r_y_input=cy[t],
        best_r_input=f"{CHANNELS[cy.argmax()//6]} {cy.argmax()%6+1}",
        R2=1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
        r_eg_pred=np.corrcoef(s, p)[0, 1],
    )
    accepted_pairs = [(a, b) for a, b in I20 if C[t, 6 * a + b] >= 0.8]
    o["accepted"] = len(accepted_pairs)
    for label_ in ["eg", "occ"]:
        for bi, nm in [(0, ""), (1, "_cells")]:
            v = np.abs(z[label_].astype(float)) / SECONDS
            v = v.mean(0) if bi else pd.DataFrame(v.reshape(len(hr), 24)).groupby(hf).mean().mean().values.reshape(4, 6)
            b = max(I20, key=lambda ab: v[ab])
            o[label_ + nm + "_top"] = f"{CHANNELS[b[0]]} {b[1]+1}"
            o[label_ + nm + "_exact"] = b == (ch, w)
            o[label_ + nm + "_pass"] = b in accepted_pairs
            if not bi:
                o[label_ + "_channel"] = (v * SECONDS).sum(1).argmax() == ch
                o[label_ + "_channel26"] = (v * SECONDS)[:, 1:].sum(1).argmax() == ch
    v = np.abs(z["hrc"].astype(float) / SECONDS)
    vf = pd.DataFrame(v).groupby(hf).mean().mean().values
    o["hrc_top"] = vf[2:].argmax() + 3
    o["hrc_exact"] = vf[2:].argmax() + 2 == w if w >= 2 else np.nan
    o["hrc_cells_exact"] = v.mean(0)[2:].argmax() + 2 == w if w >= 2 else np.nan
    rs.append(o)
r = pd.DataFrame(rs)
write_row("t3_checks1_target", r)
r = r[r.window > 1]
oz = []
for label_ in ["eg", "occ"]:
    oz.append(
        dict(
            method=label_,
            targets=len(r),
            passed=r[label_ + "_pass"].sum(),
            passed_cells=r[label_ + "_cells_pass"].sum(),
            exact=r[label_ + "_exact"].sum(),
            exact_cells=r[label_ + "_cells_exact"].sum(),
            random_exact=len(r) / 20,
            random_accepted=(r.accepted / 20).sum(),
            right_channel=r[label_ + "_channel"].sum(),
            right_channel_w2to6=r[label_ + "_channel26"].sum(),
            limit=15,
        )
    )
r = r[r.window > 2]
oz.append(
    dict(
        method="hrc",
        targets=len(r),
        passed=int(r.hrc_exact.astype(float).sum()),
        passed_cells=int(r.hrc_cells_exact.astype(float).sum()),
        exact=int(r.hrc_exact.astype(float).sum()),
        exact_cells=int(r.hrc_cells_exact.astype(float).sum()),
        random_exact=len(r) / 4,
        limit=12,
    )
)
write_row("t3_checks1", pd.DataFrame(oz))
np.savetxt(O + "r_input_reference.csv", C, delimiter=",", fmt="%.4f")


def spe(a, b):
    a = rankdata(a, axis=1)
    b = rankdata(b, axis=1)
    a -= a.mean(1, keepdims=True)
    b -= b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def al(z, label_, ne, absolute):
    if label_ == "hrc":
        v = z["hrc_" + ne] / SECONDS
        v = v[:, 2:]
    else:
        v = (z[label_ + "_" + ne] / SECONDS)[:, :, 1:].reshape(len(row), -1)
    return np.abs(v) if absolute else v


pair_list = [(i, i + 1) for i in range(0, len(R) - 1, 2)]
oz = []
for label_ in ["eg", "occ", "hrc"]:
    F = {k: [] for k in "trained random shuffled input signed signed_random signed_shuffled".split()}
    for i, j in pair_list:
        a = al(R[i], label_, "trained", 1)
        F["trained"].append(fo(spe(a, al(R[j], label_, "trained", 1))))
        F["random"].append(fo(spe(a, al(R[i], label_, "random", 1))))
        F["shuffled"].append(fo(spe(a, al(R[i], label_, "shuffled", 1))))
        g = np.abs(R[i]["input"])
        g = g[:, :, 1:].reshape(len(row), -1) if label_ != "hrc" else g.sum(1)[:, 2:]
        F["input"].append(fo(spe(a, g)))
        b = al(R[i], label_, "trained", 0)
        F["signed"].append(fo(spe(b, al(R[j], label_, "trained", 0))))
        F["signed_random"].append(fo(spe(b, al(R[i], label_, "random", 0))))
        F["signed_shuffled"].append(fo(spe(b, al(R[i], label_, "shuffled", 0))))
    F = {k: np.stack(v, 1) for k, v in F.items()}
    M = {k: v.mean(1) for k, v in F.items()}
    M["trained - random"] = M["trained"] - M["random"]
    M["trained - shuffled"] = M["trained"] - M["shuffled"]
    F["trained - random"] = F["trained"] - F["random"]
    F["trained - shuffled"] = F["trained"] - F["shuffled"]
    for k, v in M.items():
        ta, se, lo, hi = fjk(v)
        li = 0.2 if " - " in k else 0.6 if k == "signed" else np.nan
        oz.append(
            dict(
                method=label_,
                check={"signed": "3"}.get(k, "2" if " - " in k else ""),
                agreement=k,
                value=ta,
                low=lo,
                high=hi,
                limit=li,
                passed="" if li != li else bool(ta >= li and lo > 0),
                pairs=" ".join(f"{x:.4f}" for x in F[k].mean(0)),
            )
        )
write_row("t3_checks23", pd.DataFrame(oz))
A = {}
for label_ in ["eg", "occ", "hrc"]:
    for ne in ["trained", "random", "shuffled"]:
        A[label_, ne] = np.stack([np.abs(z[label_ + "_" + ne]).reshape(len(row), -1) for z in R])
A["input", ""] = np.stack([(np.abs(z["input"]) * SECONDS).reshape(len(row), -1) for z in R])
nR = len(R)
oz = []
share5 = []
for (label_, ne), V in A.items():
    s = np.tile(SECONDS, V.shape[2] // 6)
    U = V / s
    Fr = np.stack([fo(u) for u in U])
    F = Fr.mean(0)
    Uo = U.mean(0)
    ta, sj, _, _ = fjk(F)
    sr = Fr.mean(1).std(0, ddof=1) if nR > 1 else np.zeros(U.shape[2])
    for j in range(U.shape[2]):
        top = np.sqrt(sj[j] ** 2 + sr[j] ** 2 / nR)
        qg = tq(len(gu) - 1)
        oz.append(
            dict(
                method=label_,
                network=ne,
                channel=CHANNELS[j // 6] if U.shape[2] == 24 else "all",
                window=j % 6 + 1,
                per_second=ta[j],
                low=ta[j] - qg * top,
                high=ta[j] + qg * top,
                se_cells=Uo[:, j].std(ddof=1) / np.sqrt(len(row)),
                se_films=F[:, j].std(ddof=1) / np.sqrt(len(fu)),
                se_days=sj[j],
                sd_refits=sr[j],
                se_refits=sr[j] / np.sqrt(nR),
            )
        )
    if label_ != "hrc":
        Fs = np.stack([fo(v) for v in V])
        pf = lambda G: G[..., [0, 6, 12, 18]].mean(-2).sum(-1) / G.mean(-2).sum(-1)
        t0 = pf(Fs.mean(0))
        tr = pf(Fs)
        _, sj, _, _ = jk(t0, [pf(Fs.mean(0)[fg != g]) for g in gu])
        sr = tr.std(ddof=1) if nR > 1 else 0
        se = np.sqrt(sj**2 + sr**2 / nR)
        qg = tq(len(gu) - 1)
        hc = V.mean(0).mean(0)
        share5.append(
            dict(
                method=label_,
                network=ne,
                share_window1=t0,
                low=t0 - qg * se,
                high=t0 + qg * se,
                se_days=sj,
                sd_refits=sr,
                share_cells=hc[[0, 6, 12, 18]].sum() / hc.sum(),
                limit=0.0098,
                passed=bool(t0 + qg * se < 0.0098) if (label_, ne) == ("eg", "trained") else "",
            )
        )
write_row("t3_importance", pd.DataFrame(oz))
write_row("t3_checks5", pd.DataFrame(share5))
oz = []
iu = np.triu_indices(20, 1)
sec = [6 * a + b for a, b in I20]


def compare_pairs(U):
    F = fo(U)
    G = np.stack([F[fg == g].mean(0) for g in gu])
    o = []
    for X in (U, F, G):
        d = X[:, iu[0]] - X[:, iu[1]]
        n = len(d)
        o.append((np.abs(d.mean(0)) > tq(n - 1) * d.std(0, ddof=1) / np.sqrt(n)).mean())
    return o


for (label_, ne), V in A.items():
    if label_ == "hrc":
        continue
    U = (V / np.tile(SECONDS, 4))[:, :, sec]
    a = compare_pairs(U.mean(0))
    b = np.array([compare_pairs(u) for u in U])
    oz.append(
        dict(
            method=label_,
            network=ne,
            cells=a[0],
            films=a[1],
            days=a[2],
            cells_single_refit=b.mean(0)[0],
            films_single_refit=b.mean(0)[1],
            days_single_refit=b.mean(0)[2],
        )
    )
write_row("t3_order190", pd.DataFrame(oz))
open(T + f"attributions_check{tag}.txt", "w", encoding="utf-8").write("\n".join(count))
