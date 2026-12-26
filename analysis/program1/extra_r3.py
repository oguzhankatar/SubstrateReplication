from extra_common import *


def components(s, F):
    z = data_row(s, F)
    return Data(z, s[0] == "A").components()


C = {(s, F): components(s, F) for s in ("A2", "A1", "B") for F in ("F1", "F2")}
ar = lambda x: max(x, 0)
Vn = lambda c, n: ar(c[0]) + (ar(c[1]) + c[2]) / n
P = lambda V, S, D=1.0: power(2 * V / S, dfb(S), D)
for s, F in (("A2", "F1"), ("A1", "F1"), ("B", "F1"), ("B", "F2")):
    c = C[s, F]
    o = "R3.%s_%s_f." % (s, F)
    for N in (12, 24, 48, 96):
        for n in (1, 2, 4, 6, 8):
            if N % n == 0 and N // n >= 2:
                write(o + "pow_N%d_n%d" % (N, n), P(Vn(c, n), N // n))
        if s[0] == "A" and N // 4 >= 2:
            write(o + "pow_N%d_n4_1c" % N, P(ar(c[0]) + ar(c[1]) + c[2] / 4, N // 4))
    Sn = {n: S_(Vn(c, n)) for n in range(1, 9)}
    for n in Sn:
        write(o + "S_n%d" % n, Sn[n])
    for r in (1, 5, 10, 20, 50):
        Cn = {n: Sn[n] * (r + n) for n in Sn}
        b = min(Cn, key=lambda n: (Cn[n], n))
        write(o + "nbest_r%d" % r, b)
        nc = math.sqrt(r * (ar(c[1]) + c[2]) / ar(c[0])) if c[0] > 0 else 8
        write(o + "ncont_r%d" % r, min(max(nc, 1), 8))
        for n in Cn:
            write(o + "C_r%d_n%d" % (r, n), Cn[n])
for rho in [i / 10 for i in range(9)]:
    for R in (1, 1.5, 2, 2.5, 3, 4, 5):
        write("R3.map_rho%g_R%g" % (rho, R), S_(R * R * (rho + (1 - rho) / 4)))
C["A2i", "F1"] = components("A2i", "F1")


def S_complete(V):
    G = 1
    while power(2 * V / (3 * G), 5 * G - 1, 1.0) < 0.8:
        G += 1
    return 3 * G


def S_difference(V, tau):
    G = 2
    while power((2 * V / 3 + tau**2) / G, G - 1, 1.0) < 0.8:
        G += 1
    return 3 * G


for (s, F), c in C.items():
    o = "R4.%s_%s_f." % (s, F)
    K, m = PRI(s)
    V = V_(c, K, m)
    write(o + "Sc", S_complete(V))
    for t, n in ((0, "0"), (0.25, "025"), (0.5, "05")):
        write(o + "Sb_tau" + n, S_difference(V, t))
    for K, m in PLACEMENTS[s[0]]:
        v = V_(c, K, m)
        a = S_complete(v)
        assert a == 3 * math.ceil(S_(v) / 3)
        write(o + "Sc_%dx%d" % (K, m), a)
