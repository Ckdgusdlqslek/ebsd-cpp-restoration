"""Python/C++ comparison for the TTA fusion step.

Reference: the notebook pipeline euler_to_R_np -> chordal_mean_np ->
R_to_euler_norm(eps=0.02), composited with the observed pixels, evaluated on
synthetic predictions (tests/data/tta_fusion_fixture.json). The notebook
works with D*R*D matrices (D = diag(1, -1, 1)); the end-to-end Euler result
does not depend on that choice. Phi is compared directly, phi1 and phi2 by
circular distance (0 and 1 are the same angle); observed pixels must match
exactly. Synthetic inputs only; the network and the exemplar stage are not
involved.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

TOLERANCE = 1e-9


def circular_distance(a, b):
    d = abs(a - b) % 1.0
    return min(d, 1.0 - d)


def write_case(path, case):
    lines = [f"{case['rows']} {case['cols']} {case['k']}"]
    for i, m in enumerate(case["mask"]):
        parts = [str(int(m))]
        parts += [format(v, ".17g") for v in case["observed"][i]]
        for k in range(case["k"]):
            parts += [format(v, ".17g") for v in case["predictions"][k][i]]
        lines.append(" ".join(parts))
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", default="build/tta_fusion_check")
    parser.add_argument(
        "--fixture", default="tests/data/tta_fusion_fixture.json"
    )
    args = parser.parse_args()
    exe = str(Path(args.exe).resolve())

    fixture = json.loads(Path(args.fixture).read_text())
    worst = 0.0
    hole_pixels = 0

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

            for i in range(n):
                got = values[3 * i : 3 * i + 3]
                want = case["notebook_output"][i]
                if case["mask"][i] == 0:
                    if got != case["observed"][i]:
                        raise RuntimeError(
                            f"Observed pixel changed in {case['name']}[{i}]"
                        )
                    continue
                hole_pixels += 1
                error = max(
                    circular_distance(got[0], want[0]),
                    abs(got[1] - want[1]),
                    circular_distance(got[2], want[2]),
                )
                worst = max(worst, error)
                if error > TOLERANCE:
                    raise RuntimeError(
                        f"Mismatch in {case['name']}[{i}]: cpp={got}, "
                        f"notebook={want}"
                    )

    print(f"Cases checked: {len(fixture['cases'])} ({hole_pixels} hole pixels)")
    print(f"Max Euler error vs notebook: {worst:.17g}")
    print("C++ TTA fusion matches notebook fixture.")


if __name__ == "__main__":
    main()
