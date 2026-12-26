import io, os, pickletools, sys, time, urllib.error, urllib.request
import h5py, numpy as np, pandas as pd

URL, SIZE, BLOCK = "https://zenodo.org/api/records/7503391/files/dataset.hdf5/content", 29561574564, 65536


class Remote(io.RawIOBase):
    def __init__(self):
        self.p, self.c = 0, {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.p

    def seek(self, o, w=0):
        self.p = o if w == 0 else self.p + o if w == 1 else SIZE + o
        return self.p

    def block(self, i):
        if i not in self.c:
            q = urllib.request.Request(
                URL,
                headers={
                    "User-Agent": "research-script/1.0",
                    "Range": f"bytes={i * BLOCK}-{min((i + 1) * BLOCK, SIZE) - 1}",
                },
            )
            for k in range(6):
                try:
                    with urllib.request.urlopen(q, timeout=60) as r:
                        if r.status != 206:
                            raise SystemExit("the server does not support reading in pieces")
                        self.c[i] = r.read()
                        break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(5 * (k + 1))
            else:
                raise SystemExit("no answer from zenodo.org")
        return self.c[i]

    def readinto(self, b):
        n = min(len(b), SIZE - self.p)
        if n <= 0:
            return 0
        i, j = self.p // BLOCK, (self.p + n - 1) // BLOCK
        d = b"".join(self.block(k) for k in range(i, j + 1))
        o = self.p - i * BLOCK
        b[:n] = d[o : o + n]
        self.p += n
        return n


def names(raw):
    out, memo, last, n = [], {}, None, 0
    for op, arg, _ in pickletools.genops(raw):
        if op.name in ("SHORT_BINUNICODE", "BINUNICODE"):
            last = arg
            out.append(arg)
        elif op.name == "MEMOIZE":
            memo[n] = last
            n += 1
        elif op.name in ("BINPUT", "LONG_BINPUT"):
            memo[arg] = last
        elif op.name in ("BINGET", "LONG_BINGET"):
            out.append(memo.get(arg))
    return [x for x in out if isinstance(x, str) and len(x) == 3 and x.isupper()]


def table(h):
    t = []
    for s in ("train", "test"):
        g = h[s]["labels"]
        d = pd.DataFrame(g["block2_values"][()], columns=[x.decode() for x in g["block2_items"][()]])
        d["patch"] = g["block1_values"][()][:, 0]
        d["sub"] = names(bytes(np.asarray(g["block0_values"][0], dtype="u1")))
        d["set"] = s
        t.append(d)
    return pd.concat(t, ignore_index=True)


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, "data", "laboratory_A", "set1_labels.csv")
    if os.path.exists(out):
        raise SystemExit("exists already, nothing done: data/laboratory_A/set1_labels.csv")
    with h5py.File(sys.argv[1] if len(sys.argv) > 1 else Remote(), "r") as h:
        d = table(h)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    d.to_csv(out, index=False)
    print(len(d), "cells,", d["sub"].nunique(), "films written to data/laboratory_A/set1_labels.csv")
