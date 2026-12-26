import argparse, concurrent.futures as cf, hashlib, gzip, json, os, re, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8")
DATA = json.load(open(os.path.join(ROOT, "tools", "data_files.json"), encoding="utf-8"))
MAIN1 = {
    "p1_alarm": ("p1_alarmA2", "p1_alarmA1", "p1_alarmB"),
    "p1_main": ("p1_main",),
    "p1_other": ("p1_other",),
    "p1_silicon": ("p1_silicon",),
    "p1_design": ("p1_design",),
}
MAIN2 = ("a_design", "b_extras", "c1_alarm", "c2_alarm", "c3_alarm", "d_other", "e_silicon")
ROWS5, ROWS6 = ("A2_F1_f", "A2_F2_f", "A1_F1_f", "A1_F2_f", "B_F1_f", "B_F2_f"), (
    "A2_F1_f",
    "A1_F1_f",
    "B_F1_f",
    "B_F2_f",
)
EXTRA1 = [
    "r1",
    "r2 F1",
    "r2 F2",
    "r3",
    "r5 A2",
    "r5 A1",
    "r5 B",
    "r6 A2 F1",
    "r6 A1 F1",
    "r6 B F1",
    "r6 B F2",
    "r7",
    "r8",
    "r9",
    "r11",
]
EXTRA2 = (
    ["extra_r1", "extra_r2", "extra_r347 3", "extra_r347 4", "extra_r347 7", "extra_r8", "extra_r9", "extra_r11"]
    + ["extra_r5 " + r for r in ROWS5]
    + ["extra_r6 " + r for r in ROWS6]
    + ["extra_r5 B_F2_f 4"]
)
H5, SET2 = "data/laboratory_A/data.h5", "data/laboratory_A/set2_identity.csv.gz"
SET1, WAFER = "data/laboratory_A/set1_labels.csv", "data/wafer/thresholds.pkl"
FOLDERS = ("analysis", "source_data", "tools")
COVER = (("A2", "F1"), ("A1", "F1"), ("B", "F1"), ("B", "F2"))


def say(*a):
    print(*a, flush=True)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def checksum(path, kind):
    if kind == "raw":
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        return h.hexdigest()
    if kind == "text":
        with (gzip.open if path.endswith(".gz") else open)(path, "rb") as f:
            return sha(f.read().replace(b"\r\n", b"\n"))
    import pandas as pd

    return sha(pd.read_pickle(path).to_csv(index=False, lineterminator="\n").encode())


def state(d):
    p = os.path.join(ROOT, d["path"])
    if not os.path.exists(p):
        return "missing"
    return "correct" if checksum(p, d["kind"]) == d["sha256"] else "DIFFERENT CHECKSUM"


def env():
    e = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        e[k] = "1"
    return e


def script(args, cwd, out):
    t = time.time()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "wb") as o, open(out + ".err", "wb") as e:
        c = subprocess.call([sys.executable, "-u", *args], cwd=cwd, stdout=o, stderr=e, env=env())
    say(f'  {"done  " if c == 0 else "FAILED"} {time.time() - t:7.1f} s  {" ".join(args)}')
    return c


def many(jobs, cwd, n):
    with cf.ThreadPoolExecutor(n) as x:
        r = list(x.map(lambda j: script(j[0], cwd, j[1]), jobs))
    bad = [j for j, c in zip(jobs, r) if c]
    for a, o in bad:
        say("\n", " ".join(a), "\n", open(o + ".err", encoding="utf-8", errors="replace").read()[-1500:])
    if bad:
        raise SystemExit(f"{len(bad)} script(s) failed")


def data(a):
    bad = 0
    for d in DATA:
        s = state(d)
        bad += s != "correct"
        say(f'{s:18s} {d["path"]}')
        say(f'{"":18s} {d["source"]}, {d["license"]}')
        if s != "correct":
            say(f'{"":18s} {d["how"]}')
            say(f'{"":18s} SHA-256 {d["sha256"]}' + ("" if d["kind"] == "raw" else " (of the content, see DATA.md)"))
    say("all input files are present and correct" if not bad else f"{bad} file(s) missing or different")
    return bad


def prepare(a):
    if not os.path.exists(os.path.join(ROOT, H5)) and not os.path.exists(os.path.join(ROOT, SET2)):
        raise SystemExit(H5 + " has to be downloaded first")
    os.makedirs(os.path.join(ROOT, "data", "wafer"), exist_ok=True)
    jobs = {SET2: ["tools/read_set2.py"], WAFER: ["tools/read_wafer.py", WAFER], SET1: ["tools/read_set1.py"]}
    bad = 0
    for d in DATA:
        if d["path"] not in jobs:
            continue
        w = "found"
        if state(d) == "missing":
            many([(jobs[d["path"]], os.path.join(ROOT, "data", "log", os.path.basename(d["path"]) + ".txt"))], ROOT, 1)
            w = "created"
        s = state(d)
        bad += s != "correct"
        say(f'{s:18s} {d["path"]} ({w})')
    return bad


def work(a):
    return os.path.join(ROOT, a.out)


def copy_code(a):
    w = work(a)
    if os.path.exists(w):
        raise SystemExit(f'the folder "{a.out}" exists already. Choose another name with --out.')
    skip = [
        os.path.normpath(os.path.join(ROOT, x))
        for x in ("analysis/results", "source_data/csv", "source_data/pair.json")
    ]
    ig = lambda d, names: [n for n in names if os.path.normpath(os.path.join(d, n)) in skip or n == "__pycache__"]
    for k in FOLDERS:
        shutil.copytree(os.path.join(ROOT, k), os.path.join(w, k), ignore=ig)
    for k in (
        "analysis/results/extra/p2_part",
        "analysis/results/coverage",
        "analysis/network/second_program/tmp",
        "source_data/csv",
        "log",
    ):
        os.makedirs(os.path.join(w, k), exist_ok=True)
    for d in DATA:
        s, t = os.path.join(ROOT, d["path"]), os.path.join(w, d["path"])
        if not os.path.exists(s):
            say("not there, left out:", d["path"])
            continue
        os.makedirs(os.path.dirname(t), exist_ok=True)
        try:
            os.link(s, t)
        except OSError:
            shutil.copy2(s, t)
    return w


def analysis(a):
    miss = [d["path"] for d in DATA if state(d) != "correct"]
    if miss:
        raise SystemExit(
            "data that are missing or different: " + ", ".join(miss) + "\nrun the steps data and prepare first"
        )
    w = copy_code(a)
    L = lambda n: os.path.join(w, "log", re.sub(r"[ /]", "_", n) + ".txt")
    C = os.path.join(w, "analysis", "results")
    say("main items, both programs")
    many(
        [([f"analysis/program1/{s}.py"], L(s)) for v in MAIN1.values() for s in v]
        + [([f"analysis/program2/{s}.py"], L(s)) for s in MAIN2],
        w,
        a.jobs,
    )
    for k, v in MAIN1.items():
        t = ["id,value,mc_se"] + [
            x
            for s in v
            for x in open(L(s), encoding="utf-8").read().splitlines()
            if re.match(r"^[A-Za-z][\w.]*,[^,]*,[^,]*$", x) and not x.startswith("id,")
        ]
        open(os.path.join(C, k + ".csv"), "w", encoding="utf-8", newline="\n").write("\n".join(t) + "\n")
    say("items R1 to R11, both programs")
    extra = [
        (
            [f"analysis/program1/extra_{s.split()[0]}.py", *s.split()[1:]],
            os.path.join(C, "extra", "p1_" + s.replace(" ", "_") + ".csv"),
        )
        for s in EXTRA1
    ]
    extra += [([f"analysis/program2/{s.split()[0]}.py", *s.split()[1:]], L(s)) for s in EXTRA2]
    say("simulated coverage of the intervals, and the repeated value R10")
    extra += [
        (["analysis/program1/p1_coverage.py", s, f, "1500"], os.path.join(C, "coverage", f"{s}_{f}_1.txt"))
        for s, f in COVER
    ] + [
        (["analysis/program1/p1_single_value.py"], L("p1_single_value")),
        (["analysis/program2/f_single_value.py"], L("f_single_value")),
    ]
    many(extra, w, a.jobs)
    many([(["analysis/program2/extra_combine.py"], L("extra_combine"))], w, 1)
    n = lambda f, p: [float(x) for x in re.search(p, open(L(f), encoding="utf-8").read()).groups()]
    r = [
        (1, *n("p1_single_value", r"pooled ([\d.]+).*mc ([\d.]+)")),
        (2, *n("f_single_value", r"SE pooled ([\d.]+), mc ([\d.]+)")),
    ]
    open(os.path.join(C, "R10_repeat.csv"), "w", newline="\n").write(
        "id,program,value,mc_se\n" + "".join(f"R10.A2_F2_f.fa_raw_4x4_se,{p},{v},{s}\n" for p, v, s in r)
    )
    say("results in", os.path.relpath(C, ROOT))
    return 0


def compare(a):
    import pandas as pd
    import agreement as ag

    P, N = os.path.join(ROOT, "analysis", "results"), os.path.join(work(a), "analysis", "results")
    bad = 0
    rec = []
    if not os.path.isdir(N):
        raise SystemExit("run the step analysis first")

    def one(name, x, y, rule, known=()):
        nonlocal bad
        j = ag.compare(x, y, rule)
        no = j[~j.ok]
        new = [i for i in no.index if i not in known]
        bad += len(new)
        s = j.simulated
        say(
            f"{name}: {len(j)} common values, {(~s).sum()} calculated ({(~s & j.ok).sum()} agree), {s.sum()} simulated ({(s & j.ok).sum()} agree), {j.same.sum()} identical"
        )
        for i in no.index:
            say(
                f'   outside the limit: {i}  {j.value_a[i]:.6g}  {j.value_b[i]:.6g}  {"known: " + ag.KNOWN[i] if i in known else "new"}'
            )
        rec.append(j.assign(comparison=name))

    for part, sub, rule in (("main items", "", ag.agree_main), ("items R1 to R11", "extra", ag.agree_extra)):
        R = {
            (w, p): ag.read(os.path.join(d, sub, f"p{p}_*.csv")) for w, d in (("stored", P), ("new", N)) for p in (1, 2)
        }
        say("\n" + part)
        one("stored, program 1 against 2", R["stored", 1], R["stored", 2], rule, ag.KNOWN)
        one("new run, program 1 against 2", R["new", 1], R["new", 2], rule, ag.KNOWN)
        for p in (1, 2):
            x, y = R["stored", p], R["new", p]
            d = set(x.index) ^ set(y.index)
            bad += len(d)
            one(f"program {p}, stored against new", x, y, rule)
            if d:
                say("   only in one of the two:", sorted(d)[:20])
    say("\nrepeated values")
    for w, d in (("stored", P), ("new", N)):
        q = pd.read_csv(os.path.join(d, "R10_repeat.csv"))
        z = abs(q.value[0] - q.value[1]) / (q.mc_se[0] ** 2 + q.mc_se[1] ** 2) ** 0.5
        bad += z > 3
        say(
            f"{w}: R10, A2_F2_f.fa_raw_4x4_se  {q.value[0]:.6f} and {q.value[1]:.6f}, difference {z:.1f} combined standard errors"
        )
        k = "R5.B_F2_f.icc_perc_lo"
        x, y = (
            ag.read(os.path.join(d, "extra", "p1_*.csv")).loc[k],
            ag.read(os.path.join(d, "extra", "p2_part", "p2_R5_B_F2_f_x4.csv")).loc[k],
        )
        z = abs(x.value - y.value) / (x.mc_se**2 + y.mc_se**2) ** 0.5
        bad += z > 3
        say(
            f"{w}: {k}  program 1 {x.value:.4f}, program 2 with four times the draws {y.value:.4f}, difference {z:.1f} combined standard errors"
        )
    x, y = (
        pd.concat([pd.read_csv(os.path.join(d, "coverage", f"{s}_{f}_1.txt"), header=None) for s, f in COVER])
        for d in (P, N)
    )
    m = (x.values == y.values).all(axis=1)
    say(f"coverage of the intervals: {len(m)} values, {m.sum()} identical")
    bad += int((~m).sum())
    pd.concat(rec).to_csv(os.path.join(work(a), "comparison.csv"))
    say(f"\nall values: {a.out}/comparison.csv")
    say(
        "no difference outside the limits, apart from the known values listed above"
        if not bad
        else f"{bad} new difference(s)"
    )
    return bad


def equal(f, w, rtol):
    import numpy as np, pandas as pd

    x, y = (pd.read_csv(os.path.join(d, f), skip_blank_lines=False) for d in (ROOT, w))
    n = x.select_dtypes("number").columns
    return (
        x.shape == y.shape
        and list(x) == list(y)
        and np.allclose(x[n], y[n], rtol=rtol, atol=1e-9, equal_nan=True)
        and x.drop(columns=n).astype(str).equals(y.drop(columns=n).astype(str))
    )


def source(a):
    w = work(a)
    bad = 0
    if not os.path.isdir(w):
        raise SystemExit("run the step analysis first")
    for s in ("film_pair", "main_values", "current_voltage", "extra_values"):
        many([([f"source_data/{s}.py"], os.path.join(w, "log", s + ".txt"))], w, 1)
    x, y = (json.load(open(os.path.join(d, "source_data", "pair.json"), encoding="utf-8")) for d in (ROOT, w))
    bad += x != y
    say("source_data/pair.json:", "equal" if x == y else "different")
    V = "source_data/csv"
    made = sorted(os.listdir(os.path.join(w, V)))
    ok = 0
    for f in made:
        same = os.path.exists(os.path.join(ROOT, V, f)) and equal(f"{V}/{f}", w, 1e-6)
        ok += same
        bad += not same
        if not same:
            say("   different:", f)
    say(f"{len(made)} source data files, {ok} equal to the stored ones")
    rest = sorted(set(os.listdir(os.path.join(ROOT, V))) - set(made))
    if rest:
        say("   made by the step signals or by the network scripts:", ", ".join(rest))
    return bad


def tests(a):
    c = subprocess.call([sys.executable, os.path.join(ROOT, "tests", "run_tests.py")], cwd=ROOT, env=env())
    return c


def signals(a):
    w = work(a)
    bad = 0
    if not os.path.isdir(w):
        raise SystemExit("run the step analysis first")
    k = "analysis/network/channel_order.csv"
    os.remove(os.path.join(w, k))
    for s in (
        "analysis/network/signals.py",
        "analysis/network/restore.py",
        "analysis/network/p0_raw.py",
        "source_data/network_values.py",
    ):
        many([([s], os.path.join(w, "log", os.path.basename(s)[:-3] + ".txt"))], w, 1)
    for f in [k] + [
        f"source_data/csv/network_{x}.csv" for x in ("channel_order", "coverage", "importance", "checks", "scores")
    ]:
        same = equal(f, w, 1e-5)
        bad += not same
        say("equal    " if same else "different", f)
    return bad


STEPS = dict(
    data=data, prepare=prepare, analysis=analysis, compare=compare, source=source, tests=tests, signals=signals
)
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Recalculation of the stored results.")
    p.add_argument("step", choices=[*STEPS, "all"])
    p.add_argument("--out", default="run", help="folder of the new run")
    p.add_argument("--jobs", type=int, default=4, help="processes at the same time")
    a = p.parse_args()
    if not re.fullmatch(r"[\w.-]+", a.out) or a.out in (*FOLDERS, "data", "tests", "calculator", ".", ".."):
        raise SystemExit("--out has to be the name of a new folder")
    t0 = time.time()
    r = 0
    for s in ("prepare", "data", "analysis", "compare", "source", "tests") if a.step == "all" else (a.step,):
        t = time.time()
        say(f"== {s}")
        c = STEPS[s](a)
        r += bool(c)
        say(f'== {s}: {"passed" if not c else "not passed"}, {time.time() - t:.0f} s\n')
        if c and s in ("prepare", "data"):
            break
    sys.exit(1 if r else 0)
