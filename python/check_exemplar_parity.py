"""Python/C++ comparison for exemplar refinement (omega = 0).

Fixture cases carry: rows, cols, patch, radius, min_hole_pixels, an optional
rule (0 = paper's misorientation rule, 1 = notebook GPU Euclidean rule), a
mask, the prediction map, and the reference output ("reference_output", or
"notebook_output" in the older fixture). The fixture may set "tolerance"
(default 1e-12). Synthetic random maps only.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def write_case(path, case):
    lines = [
        f"{case['rows']} {case['cols']} {case['patch']} {case['radius']} "
        f"{case['min_hole_pixels']} {case.get('rule', 0)}"
    ]
    for m, p in zip(case["mask"], case["prediction"]):
        lines.append(
            str(int(m)) + " " + " ".join(format(v, ".17g") for v in p)
        )
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", default="build/exemplar_refine_check")
    parser.add_argument("--fixture", default="tests/data/exemplar_fixture.json")
    args = parser.parse_args()
    exe = str(Path(args.exe).resolve())

    fixture = json.loads(Path(args.fixture).read_text())
    tolerance = fixture.get("tolerance", 1e-12)
    changed_total = 0

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "case.txt"
        for case in fixture["cases"]:
            write_case(path, case)
            result = subprocess.run(
                [exe, str(path)], capture_output=True, text=True
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"C++ failed on {case['name']}: {result.stderr}"
                )
            values = [float(x) for x in result.stdout.split()]
            n = len(case["mask"])
            if len(values) != 3 * n:
                raise RuntimeError("Unexpected C++ output size.")

            reference = case.get("reference_output", case.get("notebook_output"))
            changed = 0
            for i in range(n):
                got = values[3 * i : 3 * i + 3]
                want = reference[i]
                if max(abs(a - b) for a, b in zip(got, want)) > tolerance:
                    raise RuntimeError(
                        f"Mismatch in {case['name']}[{i}]: cpp={got}, "
                        f"reference={want}"
                    )
                if got != case["prediction"][i]:
                    changed += 1
            if "changed_pixels" in case and changed != case["changed_pixels"]:
                raise RuntimeError(
                    f"{case['name']}: changed {changed} pixels, "
                    f"expected {case['changed_pixels']}"
                )
            changed_total += changed

    print(f"Cases checked: {len(fixture['cases'])}")
    print(f"Refined (changed) pixels compared: {changed_total}")
    print("C++ exemplar refinement matches the fixture.")


if __name__ == "__main__":
    main()
