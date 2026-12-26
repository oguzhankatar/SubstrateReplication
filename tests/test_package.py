import hashlib, os

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTES = []


def test_checksums():
    n = 0
    for l in open(os.path.join(R, "SHA256SUMS"), encoding="utf-8"):
        s, f = l.rstrip("\n").split(" *", 1)
        p = os.path.join(R, f)
        assert os.path.exists(p), "missing: " + f
        assert hashlib.sha256(open(p, "rb").read()).hexdigest() == s, "changed: " + f
        n += 1
    NOTES.append(f"{n} files")
    assert n > 150
