"""Python/C++ parity check for the masked AMD metric.

Reference: mean rotation angle over mask==1 pixels, no symmetry reduction.
Uses only the Python standard library. Synthetic random maps only; this is
not yet a validation against the notebook or the trained model.
"""

import argparse
import math
import random
import subprocess
import tempfile
from pathlib import Path

from check_rotation_parity import orientation_angle


def write_case(path, rows, cols, pred, ref, mask):
    lines = [f"{rows} {cols}"]
    for p, r, m in zip(pred, ref, mask):
        lines.append(
            " ".join(format(x, ".17g") for x in (*p, *r)) + f" {m}"
        )
    Path(path).write_text("\n".join(lines) + "\n")


def run_exe(exe, path):
    return subprocess.run(
        [exe, str(path)], capture_output=True, text=True
    )


def python_masked_amd(pred, ref, mask):
    angles = [
        orientation_angle(p, r) for p, r, m in zip(pred, ref, mask) if m == 1
    ]
    if not angles:
        raise ValueError("empty selection")
    return sum(angles) / len(angles), len(angles)


def random_orientation(rng):
    return [rng.random() for _ in range(3)]


def make_case(rng, rows, cols, density):
    n = rows * cols
    mask = [1 if rng.random() < density else 0 for _ in range(n)]
    if sum(mask) == 0:
        mask[rng.randrange(n)] = 1
    pred, ref = [], []
    for m in mask:
        if m == 1:
            pred.append(random_orientation(rng))
            ref.append(random_orientation(rng))
        else:
            # Unselected pixels may hold garbage; they must be ignored.
            garbage = rng.choice([[7.5, -2.0, 9.0], [float("nan")] * 3])
            pred.append(garbage)
            ref.append(random_orientation(rng))
    return pred, ref, mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", default="build/masked_amd_check")
    args = parser.parse_args()
    exe = str(Path(args.exe).resolve())

    rng = random.Random(2026)
    shapes = [(1, 1), (3, 4), (16, 16), (32, 24), (64, 64)]
    densities = [0.05, 0.3, 0.9, 1.0]

    max_amd_error = 0.0
    n_cases = 0

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "case.txt"

        for rows, cols in shapes:
            for density in densities:
                pred, ref, mask = make_case(rng, rows, cols, density)
                write_case(path, rows, cols, pred, ref, mask)

                result = run_exe(exe, path)
                if result.returncode != 0:
                    raise RuntimeError(
                        f"C++ failed on {rows}x{cols}: {result.stderr}"
                    )
                amd_cpp, count_cpp = result.stdout.split()
                amd_cpp, count_cpp = float(amd_cpp), int(count_cpp)
                amd_py, count_py = python_masked_amd(pred, ref, mask)

                error = abs(amd_cpp - amd_py)
                max_amd_error = max(max_amd_error, error)
                n_cases += 1

                if count_cpp != count_py or error > 1e-7:
                    raise RuntimeError(
                        f"Parity failed on {rows}x{cols}, density={density}: "
                        f"cpp=({amd_cpp}, {count_cpp}), "
                        f"py=({amd_py}, {count_py})"
                    )

        # C++ must reject these inputs with a non-zero exit code.
        base = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
        rejected = {
            "empty selection": (base, base, [0, 0]),
            "mask value 255": (base, base, [1, 255]),
            "selected NaN": (
                [[float("nan"), 0.0, 0.0], base[1]], base, [1, 1]
            ),
            "selected out of range": (
                [[1.5, 0.0, 0.0], base[1]], base, [1, 1]
            ),
        }
        for name, (pred, ref, mask) in rejected.items():
            write_case(path, 1, 2, pred, ref, mask)
            if run_exe(exe, path).returncode == 0:
                raise RuntimeError(f"C++ accepted invalid case: {name}")

    print(f"Cases checked: {n_cases} valid, {len(rejected)} rejected")
    print(f"Max AMD error (rad): {max_amd_error:.17g}")
    print("Python/C++ masked AMD parity passed.")


if __name__ == "__main__":
    main()
