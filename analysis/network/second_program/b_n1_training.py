from training_rows import *

X = Z.astype("f4")
S = [X[:, :, p:q].mean(2) for p, q in ((0, 10), (10, 28), (28, 72), (72, 102))]
t = np.diff(X[:, :, :20], axis=2)
F = np.concatenate([*S, np.abs(t[:, :1]).argmax(2), t[:, 1:].argmax(2)], 1).astype("f8")
for r in range(3):
    s = pd.read_csv(D + f"extra1/same_cells_{r}.csv.gz")
    dm = {}
    dr_ = {}
    J = job_lists(r, True)
    ed = 0
    for sp, fo, tr, te in J:
        w = s[(s.split == sp) & (s.fold == fo)]
        v = lambda k: w[w.model == k].set_index("row").p.reindex(row[te]).values
        dm[sp] = max(dm.get(sp, 0), np.abs(v("mean") - y[tr].mean()).max())
        sc = StandardScaler().fit(F[tr])
        M = RidgeCV(AL).fit(sc.transform(F[tr]), y[tr])
        dr_[sp] = max(dr_.get(sp, 0), np.abs(M.predict(sc.transform(F[te])) - v("ridge")).max())
        ed += M.alpha_ in (AL[0], AL[-1])
    print(
        "repeat",
        r,
        "jobs",
        len(J),
        "training cells",
        len(J[0][2]),
        "largest difference of the job mean",
        dm,
        "of the ridge prediction",
        dr_,
        "penalty at the edge of the grid",
        ed,
    )
