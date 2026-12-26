from c_alarm import *

r = "A2_F2_f"
c, _ = row_cells(r)
e = estimate(c, True, True)
d = c.assign(yp=e.y, yr=c.y.to_numpy())
q = run(d, "A2", 4, 4, 0, 77_000_000, 100000, 10)
print("raw rate %.6f mc %.6f | jackknife SE pooled %.6f, mc %.6f" % (q.val[1], q.mc[1], q.se[1], q.semc[1]))
