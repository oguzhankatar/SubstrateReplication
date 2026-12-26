from common2 import *
from scipy import integrate

mx = 0
for df in (1, 2, 4, 7, 30, 115, 1000, 4000):
    tc = stats.t.ppf(0.975, df)
    a, b = stats.chi2.ppf([1e-15, 1 - 1e-15], df)
    for d in (0.01, 0.5, 1, 2, 2.8, 3.5, 6, 10):
        f = lambda u: stats.chi2.pdf(u, df) * (
            stats.norm.sf(tc * math.sqrt(u / df) - d) + stats.norm.cdf(-tc * math.sqrt(u / df) - d)
        )
        mx = max(mx, abs(power(d, 1.0, df) - integrate.quad(f, a, b, epsabs=1e-13, epsrel=1e-12, limit=400)[0]))
print("largest difference", mx)
