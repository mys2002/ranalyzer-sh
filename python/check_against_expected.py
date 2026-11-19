"""Compare the freshly computed JSON outputs with the reference copies in ../expected/results_py."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
new_dir, ref_dir = os.path.join(HERE, "results_py"), os.path.join(HERE, "..", "expected", "results_py")
bad = 0


def cmp(a, b, path, tol=1e-6):
    global bad
    if isinstance(a, dict):
        for k in b:
            if k not in a:
                print("missing", path + "/" + k); bad += 1
            else:
                cmp(a[k], b[k], path + "/" + k)
    elif isinstance(a, list):
        for i, (x, y) in enumerate(zip(a, b)):
            cmp(x, y, f"{path}[{i}]")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if abs(a - b) > tol * max(1.0, abs(b)):
            print(f"differs {path}: {a} vs {b}"); bad += 1
    elif a != b:
        print(f"differs {path}: {a} vs {b}"); bad += 1


for f in sorted(os.listdir(ref_dir)):
    if f.endswith(".json") and os.path.exists(os.path.join(new_dir, f)):
        cmp(json.load(open(os.path.join(new_dir, f))), json.load(open(os.path.join(ref_dir, f))), f)
print("REPRODUCED" if bad == 0 else f"{bad} differences (see above)")
sys.exit(1 if bad else 0)
