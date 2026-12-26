import os, sys, gzip, numpy as np

sys.stdout.reconfigure(encoding="utf-8")
A, B = "analysis/network/run1/", "analysis/network/run2/"
same = bad = 0
for f in sorted(os.listdir(B)):
    if f == "log" or f.endswith(".pt"):
        continue
    if not os.path.exists(A + f):
        print("missing in run 1", f)
        continue
    if f.endswith(".npz"):
        a, b = np.load(A + f), np.load(B + f)
        d = {
            k: float(np.abs(a[k].astype("f8") - b[k].astype("f8")).max()) for k in a.files if a[k].dtype.kind in "fiub"
        }
        ok = a.files == b.files and max(d.values()) == 0
        if not ok:
            print(f, {k: v for k, v in d.items() if v})
    else:
        r = lambda p: gzip.open(p).read() if p.endswith("gz") else open(p, "rb").read()
        ok = r(A + f) == r(B + f)
        ok or print("differs", f)
    same += ok
    bad += not ok
print("identical", same, "different", bad)
