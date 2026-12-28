"""Compare C++ masked AMD with values computed by the notebook.

The fixture tests/data/notebook_amd_fixture.json is produced by running
tools/export_notebook_amd_fixture.py inside the notebook. This checks the
C++ metric against the notebook's own calc_amd_masked on small synthetic
maps; it is not a reproduction of any paper table.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

TOLERANCE_RAD = 1e-6


def write_case(path, case):
    lines = [f"{case['rows']} {case['cols']}"]
    for p, r, m in zip(case["pred"], case["reference"], case["mask"]):
        lines.append(
            " ".join(format(x, ".17g") for x in (*p, *r)) + f" {int(m)}"
        )
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", default="build/masked_amd_check")
    parser.add_argument(
        "--fixture", default="tests/data/notebook_amd_fixture.json"
    )
    args = parser.parse_args()
    exe = str(Path(args.exe).resolve())

    fixture = json.loads(Path(args.fixture).read_text())
    max_error = 0.0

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
            amd_text, count_text = result.stdout.split()
            amd_cpp, count_cpp = float(amd_text), int(count_text)

            error = abs(amd_cpp - case["amd_notebook_rad"])
            max_error = max(max_error, error)

            if count_cpp != case["evaluated_pixels"] or error > TOLERANCE_RAD:
                raise RuntimeError(
                    f"Mismatch on {case['name']}: cpp=({amd_cpp}, {count_cpp}), "
                    f"notebook=({case['amd_notebook_rad']}, "
                    f"{case['evaluated_pixels']})"
                )

    print(f"Cases checked: {len(fixture['cases'])}")
    print(f"Max AMD error vs notebook (rad): {max_error:.17g}")
    print("C++ masked AMD matches notebook fixture.")


if __name__ == "__main__":
    main()
