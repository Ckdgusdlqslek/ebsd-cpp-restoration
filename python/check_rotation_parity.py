"""Equation-based reference and Python/C++ numerical parity check.

Uses only the Python standard library. This is not yet a validation
against the notebook or the trained model.
"""

import argparse
import math
import random
import subprocess
from pathlib import Path


def matmul(a, b):
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def transpose(a):
    return [list(row) for row in zip(*a)]


def euler_to_rotation(f):
    if len(f) != 3 or any(
        not math.isfinite(x) or not 0.0 <= x <= 1.0 for x in f
    ):
        raise ValueError("Expected three finite components in [0, 1].")

    p1, p, p2 = 2 * math.pi * f[0], math.pi * f[1], 2 * math.pi * f[2]

    def rz(a):
        c, s = math.cos(a), math.sin(a)
        return [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]

    c, s = math.cos(p), math.sin(p)
    rx = [[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]]
    return matmul(matmul(rz(p2), rx), rz(p1))


def orientation_angle(a, b):
    relative = matmul(euler_to_rotation(a), transpose(euler_to_rotation(b)))
    cosine = (sum(relative[i][i] for i in range(3)) - 1.0) / 2.0
    return math.acos(max(-1.0, min(1.0, cosine)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", default="build/rotation_check")
    args = parser.parse_args()
    executable = str(Path(args.exe).resolve())

    cases = [
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], [0.25, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], [0.5, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        ([0.13, 0.0, 0.71], [0.84, 0.0, 0.0]),
        ([0.13, 1.0, 0.71], [0.20, 1.0, 0.30]),
    ]

    rng = random.Random(2026)
    for _ in range(100):
        a = [rng.random() for _ in range(3)]
        b = [rng.random() for _ in range(3)]
        cases.extend([(a, b), (a, a)])

    max_matrix_error = 0.0
    max_angle_error = 0.0

    for a, b in cases:
        result = subprocess.run(
            [executable, *[format(x, ".17g") for x in a + b]],
            check=True,
            capture_output=True,
            text=True,
        )
        values = [float(x) for x in result.stdout.split()]
        if len(values) != 10 or not all(math.isfinite(x) for x in values):
            raise RuntimeError("Unexpected or non-finite C++ output.")

        expected = [x for row in euler_to_rotation(a) for x in row]
        matrix_error = max(abs(x - y) for x, y in zip(values[:9], expected))
        angle_error = abs(values[9] - orientation_angle(a, b))

        max_matrix_error = max(max_matrix_error, matrix_error)
        max_angle_error = max(max_angle_error, angle_error)

        if matrix_error > 1e-12 or angle_error > 1e-7:
            raise RuntimeError(
                f"Parity failed: a={a}, b={b}, "
                f"matrix_error={matrix_error}, angle_error={angle_error}"
            )

    print(f"Cases checked: {len(cases)}")
    print(f"Max matrix entry error: {max_matrix_error:.17g}")
    print(f"Max angle error (rad): {max_angle_error:.17g}")
    print("Python/C++ rotation parity passed.")


if __name__ == "__main__":
    main()
