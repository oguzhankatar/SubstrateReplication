from array_reader import *

f = h5py.File("data/laboratory_A/data.h5", "r")["df"]
o = {}
for b in (0, 1):
    it = [x.decode() for x in f[f"block{b}_items"][()]]
    v = f[f"block{b}_values"][()]
    print(b, it)
    o.update({c: v[:, i] for i, c in enumerate(it)})
it = [x.decode() for x in f["block2_items"][()]]
print(2, it)
a = U(io.BytesIO(bytes(np.asarray(f["block2_values"][0], dtype="u1")))).load()
a = np.asarray(a, dtype=object)
print(a.shape)
if a.shape[0] == len(it):
    a = a.T
for i, c in enumerate(it):
    x = a[0, i]
    print(c, type(x).__name__, getattr(x, "shape", str(x)[:60]))
    if not hasattr(x, "shape") or np.ndim(x) == 0:
        o[c] = a[:, i]
d = pd.DataFrame(o)
d.to_csv("data/laboratory_A/set2_identity.csv.gz", index=False)
print(d.shape)
print(d.iloc[:3].T)
