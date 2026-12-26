from common import *
import warnings

warnings.filterwarnings("ignore")
from scipy.ndimage import median_filter

m = meta()
z = np.load(D + "signals.npz")
X = z["X"]
n = z["n"]
k = pd.read_csv(D + "channel_order.csv")
out = []
label_ = []
film = m.film.values
W = np.full((len(m), 4, 6), np.nan, "f4")
steps = []
for f in pd.unique(film):
    i = np.where(film == f)[0]
    nf = int(np.median(n[i]))
    L = np.log(np.clip(X[i][:, :, :nf], 1e-3, None))
    c = np.stack([L[:, s] - L[:, (s + 2) % 4] for s in range(4)])
    a = np.where(np.isfinite(c).all(0), c.argmax(0), -1)
    oy = np.stack([(a == s).sum(0) for s in range(4)])
    s1 = (4 - oy.argmax(0)) % 4
    share_of = oy.max(0) / len(i)
    q = k[k.film == f].sort_values("frame")
    s2 = np.zeros(max(nf, 2000), int)
    for fr, sh in zip(q.frame, q["shift"]):
        s2[fr:] = sh
    s2 = s2[:nf]
    u = np.where(np.diff(s1) != 0)[0] + 1
    u2 = np.where(np.diff(s2) != 0)[0] + 1
    g = min(nf, 714)
    steps += [((s1[t] - s1[t - 1]) % 4) for t in u]
    label_.append(f)
    out.append(
        dict(
            film=f,
            date=f[:8],
            frames=nf,
            agree714=(s1 == s2)[:g].mean(),
            agree_all=(s1 == s2).mean(),
            changes_own=(u < 714).sum(),
            changes_first=(u2 < 714).sum(),
            changes_own_all=len(u),
            changes_first_all=len(u2),
            changes_table_rows=len(q) - 1,
            start_own=s1[0],
            start_first=s2[0],
            vote_min=share_of.min(),
            frames_differ=" ".join(map(str, np.where(s1 != s2)[0][:12])),
            base=m.base.values[i[0]],
        )
    )
    if m.base.values[i[0]] and nf >= 714:
        Y = np.empty_like(L[:, :, :714])
        for ch in range(4):
            Y[:, ch] = (
                L[:, (ch - s1[:714]) % 4, np.arange(714)].T
                if False
                else np.take_along_axis(L[:, :, :714], ((ch - s1[:714]) % 4)[None, None, :].repeat(len(i), 0), 1)[:, 0]
            )
        absent = np.zeros(714, bool)
        for t in u[u < 714]:
            absent[max(t - 1, 0) : t + 1] = True
        Y[:, :, absent] = np.nan
        pad = np.pad(Y, ((0, 0), (0, 0), (2, 2)), constant_values=np.nan)
        M = np.nanmedian(np.lib.stride_tricks.sliding_window_view(pad, 5, axis=2), -1)
        B = np.nanmean(M.reshape(len(i), 4, 102, 7), -1)
        for w in range(6):
            W[i, :, w] = np.nanmean(B[:, :, SIN[w] : SIN[w + 1]], -1)
np.save(T + "windows.npy", W)
r = pd.DataFrame(out)
ok = set(m[m.ok].film)
a12 = set(m[m.main].film)
g = m[m.ok].groupby("date").film.nunique()
r["f132"] = r.film.isin(ok)
r["f128"] = r.film.isin(a12)
r["f130"] = r.f132 & r.date.astype(int).isin(g[g >= 2].index)
r.to_csv(O + "channel_order_second_program.csv", index=False)
oz = []
for a, q in [
    ("128 films, 12 days", r[r.f128]),
    ("130 films, 13 days", r[r.f130]),
    ("132 films", r[r.f132]),
    ("183 baseline films", r[r.base]),
    ("348 films", r),
]:
    oz.append(
        dict(
            films=a,
            N=len(q),
            changed_own=(q.changes_own > 0).sum(),
            changed_first=(q.changes_first > 0).sum(),
            changed_own_full_record=(q.changes_own_all > 0).sum(),
            changed_first_full_record=(q.changes_first_all > 0).sum(),
            agree_min=q.agree714.min(),
            agree_mean=q.agree714.mean(),
            films_below_098=(q.agree714 < 0.98).sum(),
            number_of_changes_differs=(q.changes_own != q.changes_first).sum(),
        )
    )
oz = pd.DataFrame(oz)
oz.to_csv(O + "t1_channel_order.csv", index=False)
print(oz.to_string())
print(
    "changes full record, 348 films:",
    len(steps),
    "by one position (either way):",
    sum(a in (1, 3) for a in steps),
    pd.Series(steps).value_counts().to_dict(),
)
print(
    r[(r.agree_all < 1) | (r.changes_own_all != r.changes_first_all)][
        [
            "film",
            "frames",
            "agree714",
            "agree_all",
            "changes_own",
            "changes_first",
            "changes_own_all",
            "changes_first_all",
            "changes_table_rows",
            "frames_differ",
            "f132",
        ]
    ].to_string()
)
c = r[r.f128 & (r.changes_own > 0)].groupby("date").size()
print("changed films by day", c.to_dict())
print("windows missing in analysis cells", np.isnan(W[m.main.values]).sum())
