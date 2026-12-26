import time
from job_lists import *
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor

r = int(sys.argv[1])
t0 = time.time()
d, X, _, target, J, N = jobs(r)
F = features(X)
y = d.y.to_numpy()
out = []
for n, (sp, k, tr, te) in enumerate(J):
    s = 1000 * (r + 1) + 10 * n
    yt = y[tr]
    m = {"mean": np.full(len(te), yt.mean()), "network": np.mean([train(X[tr], yt, s + i)(X[te]) for i in range(3)], 0)}
    m["ridge"] = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-1, 4, 16))).fit(F[tr], yt).predict(F[te])
    m["boosting"] = (
        HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=8,
            min_samples_leaf=40,
            l2_regularization=5.0,
            random_state=s,
        )
        .fit(F[tr], yt)
        .predict(F[te])
    )
    out += [pd.DataFrame(dict(split=sp, fold=k, model=a, row=d.row.to_numpy()[te], p=p, y=y[te])) for a, p in m.items()]
print("cells", len(d), "films", d.film.nunique(), "targets", int(target.sum()), "training cells", N)
print(round(time.time() - t0), "s", file=sys.stderr)
pd.concat(out).to_csv(
    OUT + f"same_cells_{r}.csv.gz", index=False, float_format="%.6f", compression=dict(method="gzip", mtime=0)
)
