import urllib.request, io, zipfile, sys, re, numpy as np, pandas as pd
from scipy.stats import t as T, ttest_ind

sys.stdout.reconfigure(encoding="utf-8")
U = "https://zenodo.org/api/records/10601293/files/dataset.zip/content"
N = 72298543


class R(io.RawIOBase):
    p = 0

    def seekable(s):
        return True

    def readable(s):
        return True

    def tell(s):
        return s.p

    def seek(s, o, w=0):
        s.p = o if w == 0 else s.p + o if w == 1 else N + o
        return s.p

    def readinto(s, b):
        n = min(len(b), N - s.p)
        if n <= 0:
            return 0
        r = urllib.request.urlopen(
            urllib.request.Request(U, headers={"User-Agent": "research-script/1.0", "Range": f"bytes={s.p}-{s.p+n-1}"}),
            timeout=30,
        )
        if r.status != 206:
            raise SystemExit("no range")
        d = r.read()
        b[: len(d)] = d
        s.p += len(d)
        return len(d)


z = zipfile.ZipFile(io.BufferedReader(R(), 1 << 18))
for i in z.infolist():
    if re.search(r"readme|\.txt|\.md", i.filename, re.I):
        print(i.filename, z.read(i).decode("utf-8", "replace")[:1500])
print([(i.filename, i.file_size) for i in z.infolist() if "fig-3" in i.filename or "fig-2" in i.filename][:16])
f = [i for i in z.namelist() if i.endswith("main-fig-3/panel_c.csv")][0]
d = pd.read_csv(z.open(f))
print(d.shape, list(d.columns))
print(d.head(4).to_string())
print(d.nunique().to_dict())
num = [c for c in d.columns if d[c].dtype.kind == "f"]
print(d.describe().round(3).to_string())
d.to_pickle(sys.argv[1])
