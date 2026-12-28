"""Python/C++ comparison for rotation matrix -> normalized Euler.

Reference: the notebook's R_to_euler_norm on the fixture inputs
(tests/data/rotation_to_euler_fixture.json). The notebook's rotation matrix
is D*R*D with D = diag(1, -1, 1) relative to this repository's matrix; the
fixture already accounts for that. Phi is compared directly, phi1 and phi2
by circular distance (0 and 1 are the same angle). Synthetic inputs only.
"""

import argparse
import json
import subprocess
from pathlib import Path

TOLERANCE = 1e-9


def circular_distance(a, b):
    d = abs(a - b) % 1.0
    return min(d, 1.0 - d)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", default="build/rotation_to_euler_check")
    parser.add_argument(
        "--fixture", default="tests/data/rotation_to_euler_fixture.json"
    )
    args = parser.parse_args()
    exe = str(Path(args.exe).resolve())

    fixture = json.loads(Path(args.fixture).read_text())
    worst = 0.0

    for case in fixture["cases"]:
        argv = [format(x, ".17g") for x in case["matrix"]]
        argv.append(format(case["eps"], ".17g"))
        result = subprocess.run(
            [exe, *argv], capture_output=True, text=True
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"C++ failed on {case['name']}: {result.stderr}"
            )
        values = [float(x) for x in result.stdout.split()]
        if len(values) != 3:
            raise RuntimeError("Unexpected C++ output.")

        expected = case["notebook_euler"]
        error = max(
            circular_distance(values[0], expected[0]),
            abs(values[1] - expected[1]),
            circular_distance(values[2], expected[2]),
        )
        worst = max(worst, error)
        if error > TOLERANCE:
            raise RuntimeError(
                f"Mismatch on {case['name']} (eps={case['eps']}): "
                f"cpp={values}, notebook={expected}"
            )

    print(f"Cases checked: {len(fixture['cases'])}")
    print(f"Max Euler error vs notebook: {worst:.17g}")
    print("C++ rotation_to_euler matches notebook fixture.")


if __name__ == "__main__":
    main()
