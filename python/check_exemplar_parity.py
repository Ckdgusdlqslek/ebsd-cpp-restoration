"""Python/C++ comparison for exemplar refinement (omega = 0).

Reference: the notebook's exemplar_patch_matching_numba (Cell 13: squared
misorientation over the hole positions of the query patch), run in float64
on synthetic random maps (tests/data/exemplar_fixture.json). The reference
outputs are copies of source pixels, so the comparison is exact. Inputs have
no near-ties. The notebook's later GPU variant (Cell 23/24) uses a different
distance and is NOT what this checks.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

TOLERANCE = 1e-12


def write_case(path, case):
    lines = [
        f"{case['rows']} {case['cols']} {case['patch']} {case['radius']} "
        f"{case['min_hole_pixels']}"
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

            changed = 0
            for i in range(n):
                got = values[3 * i : 3 * i + 3]
                want = case["notebook_output"][i]
                if max(abs(a - b) for a, b in zip(got, want)) > TOLERANCE:
                    raise RuntimeError(
                        f"Mismatch in {case['name']}[{i}]: cpp={got}, "
                        f"notebook={want}"
                    )
                if got != case["prediction"][i]:
                    changed += 1
            if changed != case["changed_pixels"]:
                raise RuntimeError(
                    f"{case['name']}: changed {changed} pixels, "
                    f"expected {case['changed_pixels']}"
                )
            changed_total += changed

    print(f"Cases checked: {len(fixture['cases'])}")
    print(f"Refined (changed) pixels compared: {changed_total}")
    print("C++ exemplar refinement matches notebook fixture.")


if __name__ == "__main__":
    main()
