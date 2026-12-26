import importlib, os, subprocess, sys, time, traceback

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
sys.dont_write_bytecode = True
ok = bad = 0
for m in ("test_package", "test_results", "test_estimator", "test_sample_size"):
    M = importlib.import_module(m)
    for n in [x for x in dir(M) if x.startswith("test_")]:
        t = time.time()
        try:
            r = getattr(M, n)()
            ok += 1
            s = "passed"
        except Exception:
            r = None
            bad += 1
            s = "FAILED"
            traceback.print_exc()
        print(f"{s} {time.time() - t:5.1f} s  {m}.{n}", flush=True)
        for l in getattr(M, "NOTES", []):
            print("         ", l)
        getattr(M, "NOTES", []).clear()
c = subprocess.call([sys.executable, os.path.join(H, "..", "calculator", "test_calculator.py")])
ok += c == 0
bad += c != 0
print(f'{"passed" if c == 0 else "FAILED"}          calculator/test_calculator.py')
print(f"{ok} passed, {bad} failed")
sys.exit(bad > 0)
