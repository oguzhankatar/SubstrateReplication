from training_rows import *

P = []
for r in range(3):
    s = pd.read_csv(D + f"run1/scores_centred_{r}.csv.gz")
    s = s[s.label == "real"]
    J = job_lists(r)
    for sp, fo, tr, te in J:
        w = s[(s.split == sp) & (s.fold == fo)]
        assert sorted(w[w.model == "ridge"].row) == sorted(row[te])
        c = y[tr] - pd.Series(y[tr]).groupby(g[tr]).transform("mean").values
        fr = ic[tr]
        nf = np.bincount(fr, minlength=len(films))
        ft = ic[te]
        ut = np.unique(ft)
        mean = lambda v, i, q: np.stack([v[i == j].mean(0) for j in q])
        Ft = mean(F[te], ft, ut)
        A = {}
        sc = StandardScaler().fit(F[tr])
        M = RidgeCV(AL).fit(sc.transform(F[tr]), c)
        A["i"] = M.predict(sc.transform(Ft))
        own = M.predict(sc.transform(F[te]))
        q = w[w.model == "ridge"].set_index("row").p.reindex(row[te]).values
        dif = np.abs(own - q).max()
        we = 1 / nf[fr]
        sc = StandardScaler().fit(F[tr], sample_weight=we)
        M = RidgeCV(AL).fit(sc.transform(F[tr]), c, sample_weight=we)
        A["ii"] = M.predict(sc.transform(Ft))
        a2 = M.alpha_
        ur = np.unique(fr)
        G, cf = mean(F[tr], fr, ur), mean(c, fr, ur)
        sc = StandardScaler().fit(G)
        M = RidgeCV(AL).fit(sc.transform(G), cf)
        A["iii"] = M.predict(sc.transform(Ft))
        a3 = M.alpha_
        A["network"] = mean(w[w.model == "network"].set_index("row").p.reindex(row[te]).values, ft, ut)
        for k_, v in A.items():
            P.append(
                pd.DataFrame(
                    dict(rep=r, split=sp, form=k_, film=ut, date=fday[ut], p=v, y=mean(yday[te], ft, ut), dif=dif)
                )
            )
P = pd.concat(P)
print("largest difference between my cell ridge and the stored ridge", P.dif.max())
out = []
V = {}


def sk(q):
    return np.mean([1 - ((v.y - v.p) ** 2).sum() / (v.y**2).sum() for _, v in q.groupby("rep")])


for (sp, f), q in P.groupby(["split", "form"]):
    assert (q.groupby("rep").film.nunique() == 128).all()
    V[sp, f] = (sk(q), np.array([sk(q[q.date != d]) for d in u]))
for sp in "bc":
    for f in ("i", "ii", "iii", "network"):
        e, _, lo, hi = jk(*V[sp, f])
        out.append((sp, f, e, lo, hi))
    for f in ("ii", "iii"):
        e, _, lo, hi = jk(V[sp, f][0] - V[sp, "i"][0], V[sp, f][1] - V[sp, "i"][1])
        out.append((sp, f + " - i", e, lo, hi))
o = pd.DataFrame(out, columns="split form value low high".split())
o.to_csv(O + "u_n3.csv", index=False)
print(o.round(4).to_string())
