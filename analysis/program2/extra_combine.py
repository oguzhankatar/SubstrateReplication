from extra_common import *

x = sys.argv[1] if len(sys.argv) > 1 else ""
for it, rows in (
    ("R5", ["A2_F1_f", "A2_F2_f", "A1_F1_f", "A1_F2_f", "B_F1_f", "B_F2_f"]),
    ("R6", ["A2_F1_f", "A1_F1_f", "B_F1_f", "B_F2_f"]),
):
    t = [
        open(os.path.join(EXTRA, "p2_part", f"p2_{it}_{r}{x}.csv"), encoding="utf-8").read().split("\n", 1)
        for r in rows
    ]
    assert all(h == "id,value,mc_se" for h, _ in t)
    s = t[0][0] + "\n" + "".join(b for _, b in t)
    ids = [l.split(",")[0] for l in s.splitlines()]
    assert len(set(ids)) == len(ids)
    with open(os.path.join(EXTRA, f"p2_{it}{x}.csv"), "w", newline="\n", encoding="utf-8") as h:
        h.write(s)
    print(it, len(ids) - 1, hashlib.sha256(s.encode()).hexdigest())
