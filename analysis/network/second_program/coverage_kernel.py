import numpy as np
from numba import njit


@njit(cache=False)
def draw_test(V, b0, cn, use, k, B, seed, repl, T, TQ, VT, TW, dW):
    np.random.seed(seed)
    Q = V.shape[1]
    H = np.zeros((9, Q))
    nu = len(use)
    perm = np.arange(nu)
    idx = np.arange(200)
    nt = np.array([100 // k + (1 if j < 100 % k else 0) for j in range(k)])
    s = np.zeros(Q)
    s2 = np.zeros(Q)
    fs = np.zeros(Q)
    fs2 = np.zeros(Q)
    w = np.zeros(Q)
    seen = np.zeros(nu)
    for b in range(B):
        s[:] = 0
        s2[:] = 0
        fs[:] = 0
        fs2[:] = 0
        seen[:] = 0
        for j in range(k):
            if repl:
                e = np.random.randint(0, nu)
            else:
                x = np.random.randint(j, nu)
                perm[j], perm[x] = perm[x], perm[j]
                e = perm[j]
            seen[e] = 1
            F = use[e]
            c = cn[F]
            w[:] = 0
            for a in range(c):
                idx[a] = a
            for h in range(nt[j]):
                x = np.random.randint(h, c)
                idx[h], idx[x] = idx[x], idx[h]
                R = b0[F] + idx[h]
                for l in range(Q):
                    v = V[R, l]
                    w[l] += v
                    s2[l] += v * v
            for l in range(Q):
                s[l] += w[l]
                v = w[l] / nt[j]
                fs[l] += v
                fs2[l] += v * v
        H[8] += seen.sum()
        for l in range(Q):
            a = s[l] / 100
            hc = TQ[0] * np.sqrt(max(s2[l] - 100 * a * a, 0) / 99 / 100)
            p = fs[l] / k
            vf = max(fs2[l] - k * p * p, 0) / (k - 1) / k
            hf = TQ[1] * np.sqrt(vf)
            se2 = vf + VT[l]
            df = se2 * se2 / (vf * vf / (k - 1) + VT[l] * VT[l] / 8)
            x = (df - TW[0]) / dW
            n0 = int(x)
            hw = (TW[1 + n0] + (TW[2 + n0] - TW[1 + n0]) * (x - n0)) * np.sqrt(se2)
            H[0, l] += abs(a - T[0, l]) <= hc
            H[1, l] += abs(p - T[0, l]) <= hf
            H[2, l] += abs(a - T[1, l]) <= hc
            H[3, l] += abs(p - T[1, l]) <= hf
            H[4, l] += abs(p - T[1, l]) <= hw
            H[5, l] += hc
            H[6, l] += hf
            H[7, l] += hw
    return H / B
