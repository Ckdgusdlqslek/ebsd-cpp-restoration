"""Python/C++ comparison for rotation-space NS inpainting.

Fixture cases carry: rows, cols, radius, mask, the damaged map ("prediction")
and "reference_output" from the notebook's ns_rotspace. The fixture sets the
comparison "tolerance". Euler channels 0 and 2 are compared as circular
distances (a value of 0.0 and 1.0 is the same angle). Synthetic maps only.

Cases flagged "near_top_left_border" have a hole pixel closer than
radius + 3 to the top row or the left column. OpenCV before 4.10 inpaints
such holes wrongly (opencv issue 25389), so with --skip-near-top-left-border
they are not compared.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def write_case(path, case):
    lines = [f"{case['rows']} {case['cols']} {case['radius']}"]
    for m, p in zip(case["mask"], case["prediction"]):
        lines.append(str(int(m)) + " " + " ".join(format(v, ".17g") for v in p))
    Path(path).write_text("\n".join(lines) + "\n")


def channel_distance(channel, a, b):
    d = abs(a - b)
    return min(d, 1.0 - d) if channel in (0, 2) else d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", default="build/rotation_space_ns_check")
    parser.add_argument("--fixture", default="tests/data/rotation_space_ns_fixture.json")
    parser.add_argument("--skip-near-top-left-border", action="store_true")
    args = parser.parse_args()
    exe = str(Path(args.exe).resolve())

    fixture = json.loads(Path(args.fixture).read_text())
    tolerance = fixture["tolerance"]
    worst = 0.0
    filled = 0
    checked = 0
    skipped = []

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "case.txt"
        for case in fixture["cases"]:
            if args.skip_near_top_left_border and case.get("near_top_left_border"):
                skipped.append(case["name"])
                continue
            checked += 1
            write_case(path, case)
            result = subprocess.run([exe, str(path)], capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"C++ failed on {case['name']}: {result.stderr}")
            values = [float(x) for x in result.stdout.split()]
            n = len(case["mask"])
            if len(values) != 3 * n:
                raise RuntimeError("Unexpected C++ output size.")

            for i in range(n):
                got = values[3 * i : 3 * i + 3]
                want = case["reference_output"][i]
                err = max(channel_distance(c, a, b) for c, (a, b) in enumerate(zip(got, want)))
                worst = max(worst, err)
                if err > tolerance:
                    raise RuntimeError(
                        f"Mismatch in {case['name']}[{i}]: cpp={got}, reference={want}"
                    )
                if case["mask"][i]:
                    filled += 1
                elif got != case["prediction"][i]:
                    raise RuntimeError(f"Known pixel changed in {case['name']}[{i}]")

    if checked == 0:
        raise RuntimeError("No case was compared.")
    if skipped:
        print(
            "Skipped (hole near the top/left border, OpenCV < 4.10 is wrong "
            "there): " + ", ".join(skipped)
        )
    print(f"Cases checked: {checked}")
    print(f"Hole pixels compared: {filled}")
    print(f"Largest difference: {worst:.3g} (tolerance {tolerance:g})")
    print("C++ rotation-space NS matches the fixture.")


if __name__ == "__main__":
    main()
