from window_differences import *

for w in range(1, NW):
    one(f"window {w + 1}", [(r.sum(1) / SEC)[:, w] for r in R])
for w in range(2, NW):
    one(f"window 2 - {w + 1}", [(r.sum(1) / SEC)[:, 1] - (r.sum(1) / SEC)[:, w] for r in R])
for c in range(4):
    one(CH[c], [r.sum(2)[:, c] for r in R])
for c in range(3):
    one(f"SP775 - {CH[c]}", [r.sum(2)[:, 3] - r.sum(2)[:, c] for r in R])
o = pd.DataFrame(out, columns="what value lo hi".split())
o.to_csv(OUT + "windows.csv", index=False, float_format="%.6f")
print(o.round(4).to_string())
