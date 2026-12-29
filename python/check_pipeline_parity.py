"""Comparison of the whole C++ restoration pipeline with the notebook.

The fixture (tests/data/ours_pipeline_fixture.json) holds one real EBSD crop:
the damaged map, the hole mask, the notebook result after test-time
augmentation ("tta") and the notebook result after exemplar refinement
("final"). The C++ pipeline runs the ONNX network on four rotations, fuses,
restores the known pixels and refines.

The maps are compared by rotation angle (radians), not by Euler values: the
same rotation can have different Euler triples near the gimbal-lock and
wrap-around cases. Known pixels must match exactly.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def fmt(value):
    return format(value, ".17g")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True)
    parser.add_argument("--model", default="models/ours_official_ft_best.onnx")
    parser.add_argument("--fixture", default="tests/data/ours_pipeline_fixture.json")
    parser.add_argument("--tta-max-angle", type=float, default=2e-4,
                        help="largest allowed angle after fusion (rad); the measured value on "
                             "the first fixture is 4e-5, the difference between the notebook "
                             "(PyTorch) and ONNX Runtime float32 arithmetic")
    parser.add_argument("--final-bad-fraction", type=float, default=0.0,
                        help="allowed fraction of hole pixels with angle > 1e-3 rad after "
                             "refinement; 0 because both implementations copy the same source "
                             "pixel, so only a different choice of source pixel can fail this")
    args = parser.parse_args()

    data = json.loads(Path(args.fixture).read_text())
    height, width = data["height"], data["width"]
    n = height * width
    for key, size in (("damaged", 3 * n), ("mask", n), ("tta", 3 * n), ("final", 3 * n)):
        if len(data[key]) != size:
            raise RuntimeError(f"Fixture field {key} has the wrong size.")

    lines = [
        f"{height} {width} {data['n_rot']} {data['exemplar_rule']} "
        f"{data['refine_min_hole_pixels']}"
    ]
    for i in range(n):
        values = (
            data["damaged"][3 * i : 3 * i + 3]
            + [data["mask"][i]]
            + data["tta"][3 * i : 3 * i + 3]
            + data["final"][3 * i : 3 * i + 3]
        )
        lines.append(" ".join(fmt(v) for v in values))

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.txt"
        path.write_text("\n".join(lines) + "\n")
        exe = str(Path(args.exe).resolve())
        result = subprocess.run([exe, args.model, str(path)], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"pipeline_check failed: {result.stderr}")

    stats = {}
    for line in result.stdout.splitlines():
        name, value = line.split()
        stats[name] = float(value)
    for line in result.stdout.splitlines():
        print(line)

    problems = []
    for stage in ("fused", "final"):
        if stats[f"{stage}_known_mismatch"] != 0:
            problems.append(f"{stage}: known pixels differ from the notebook")
    if stats["fused_hole_max_angle"] > args.tta_max_angle:
        problems.append(
            f"fused: largest angle {stats['fused_hole_max_angle']:.3g} rad exceeds {args.tta_max_angle:g}"
        )
    allowed = args.final_bad_fraction * stats["final_hole_pixels"]
    if stats["final_hole_over_1e-3"] > allowed:
        problems.append(
            f"final: {int(stats['final_hole_over_1e-3'])} hole pixels differ by more than 1e-3 rad "
            f"(allowed {allowed:.1f})"
        )
    if problems:
        raise RuntimeError("; ".join(problems))
    print("C++ pipeline matches the notebook fixture.")


if __name__ == "__main__":
    main()
