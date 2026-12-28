"""Python/C++ comparison for the chordal mean of rotation matrices.

Two references:
1. tests/data/chordal_mean_fixture.json: results of the notebook's
   chordal_mean_np (numpy SVD) on synthetic, near-consensus rotations.
2. An independent pure-Python polar decomposition (Newton iteration),
   used only when det(mean) > 0, where it equals U @ Vt.

Synthetic inputs only; this is not a reproduction of any paper result.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

TOLERANCE = 1e-10


def det3(m):
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def inverse3(m):
    d = det3(m)
    cof = [
        [
            m[1][1] * m[2][2] - m[1][2] * m[2][1],
            m[0][2] * m[2][1] - m[0][1] * m[2][2],
            m[0][1] * m[1][2] - m[0][2] * m[1][1],
        ],
        [
            m[1][2] * m[2][0] - m[1][0] * m[2][2],
            m[0][0] * m[2][2] - m[0][2] * m[2][0],
            m[0][2] * m[1][0] - m[0][0] * m[1][2],
        ],
        [
            m[1][0] * m[2][1] - m[1][1] * m[2][0],
            m[0][1] * m[2][0] - m[0][0] * m[2][1],
            m[0][0] * m[1][1] - m[0][1] * m[1][0],
        ],
    ]
    return [[cof[i][j] / d for j in range(3)] for i in range(3)]


def mean_matrix(rotations):
    k = len(rotations)
    return [
        [sum(r[3 * i + j] for r in rotations) / k for j in range(3)]
        for i in range(3)
    ]


def polar_newton(m, iterations=200):
    q = [row[:] for row in m]
    for _ in range(iterations):
        inv_t = [list(col) for col in zip(*inverse3(q))]
        nxt = [
            [0.5 * (q[i][j] + inv_t[i][j]) for j in range(3)] for i in range(3)
        ]
        delta = max(abs(nxt[i][j] - q[i][j]) for i in range(3) for j in range(3))
        q = nxt
        if delta < 1e-15:
            break
    return [x for row in q for x in row]


def run_cpp(exe, path, rotations):
    lines = [str(len(rotations))]
    lines += [" ".join(format(x, ".17g") for x in r) for r in rotations]
    Path(path).write_text("\n".join(lines) + "\n")
    result = subprocess.run([exe, str(path)], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"C++ failed: {result.stderr}")
    values = [float(x) for x in result.stdout.split()]
    if len(values) != 9:
        raise RuntimeError("Unexpected C++ output.")
    return values


def max_diff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", default="build/chordal_mean_check")
    parser.add_argument(
        "--fixture", default="tests/data/chordal_mean_fixture.json"
    )
    args = parser.parse_args()
    exe = str(Path(args.exe).resolve())

    fixture = json.loads(Path(args.fixture).read_text())
    worst_notebook = 0.0
    worst_polar = 0.0
    polar_cases = 0

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "case.txt"
        for case in fixture["cases"]:
            rotations = case["rotations"]
            cpp = run_cpp(exe, path, rotations)

            diff = max_diff(cpp, case["notebook_mean"])
            worst_notebook = max(worst_notebook, diff)
            if diff > TOLERANCE:
                raise RuntimeError(
                    f"Notebook mismatch on {case['name']}: {diff}"
                )

            mean = mean_matrix(rotations)
            if det3(mean) > 0.0:
                diff = max_diff(cpp, polar_newton(mean))
                worst_polar = max(worst_polar, diff)
                polar_cases += 1
                if diff > TOLERANCE:
                    raise RuntimeError(
                        f"Polar mismatch on {case['name']}: {diff}"
                    )

    print(f"Cases checked: {len(fixture['cases'])}")
    print(f"Max entry error vs notebook: {worst_notebook:.17g}")
    print(f"Max entry error vs polar reference ({polar_cases} cases): "
          f"{worst_polar:.17g}")
    print("C++ chordal mean matches notebook fixture and polar reference.")


if __name__ == "__main__":
    main()
