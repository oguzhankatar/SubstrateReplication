from extra_common import *

o = ExtraOut()
raw = {"A2": load_A2(), "A1": load_A1(), "B": load_B()}
x = pd.read_excel(os.path.join(DATA, "laboratory_B", "nz2c00463_si_004.xlsx"), header=None)
nrow = int(x.iloc[3:, 0].notna().sum())
print("B: rows with a file name", nrow, "repeated scans", nrow - len(raw["B"]))
CHK = {"A2": {4: 4041, 5: 3988, 7: 3924}, "A1": {4: 1129, 5: 1124, 7: 1124}, "B": {4: 843, 5: 827, 7: 688}}
for st, d in raw.items():
    for fl in ("F1", "F2"):
        lo, hi = FILT[fl]
        s = [d]
        s.append(s[0][s[0].grp != "20230425"] if st == "A2" else s[0])
        s.append(s[1][np.isfinite(s[1].pf)])
        s.append(s[2][(s[2].pf >= 0) & (s[2].pf <= 30)])
        s.append(s[3][np.isfinite(s[3].ff) & (s[3].ff >= lo) & (s[3].ff <= hi)])
        s.append(s[4][s[4].groupby("grp").film.transform("nunique") >= 2])
        L = [
            g
            for g, i in s[5].groupby("grp")
            if i.groupby("film").size().max() >= 2
            and (
                st == "B"
                or (i.groupby(["film", "cpn"]).size().max() >= 2 and i.groupby("film").cpn.nunique().max() >= 2)
            )
        ]
        s.append(s[5][s[5].grp.isin(L)])
        assert len(s[6]) == len(used(f"{st}_{fl}_f"))
        if fl == "F1":
            for k, v in CHK[st].items():
                assert len(s[k - 1]) == v, (st, k, len(s[k - 1]))
        if (st, fl) == ("B", "F2"):
            assert (len(s[5]), len(s[6])) == (578, 576)
        for k, t in enumerate(s, 1):
            for n, v in (
                ("cells", len(t)),
                ("subs", t.film.nunique()),
                ("groups", t.grp.nunique()),
                ("units", t.unit.nunique()),
            ):
                o.add(f"R9.{st}_{fl}.step{k}_{n}", v)
o.write("R9")
