"""Comparison of the network input preparation and the ONNX network with the
notebook fixture (tests/data/ours_network_fixture.json).

The fixture holds the NCHW input tensor (damaged Euler, mask, soft mask) and
the PyTorch output for one 64x64 example.

--mode soft    : rebuild the soft mask in C++ from the damaged map and the mask
                 and compare it with the fixture's fifth input channel.
--mode network : run the ONNX model in C++ on the fixture input and on the
                 input built in C++; both are compared with the PyTorch output.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def load_fixture(path):
    data = json.loads(Path(path).read_text())
    height, width = data["height"], data["width"]
    plane = height * width
    flat_in, flat_out = data["input"], data["output"]
    if len(flat_in) != 5 * plane or len(flat_out) != 3 * plane:
        raise RuntimeError("Unexpected fixture sizes.")
    return height, width, plane, flat_in, flat_out


def fmt(value):
    return format(value, ".17g")


def run(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {result.stderr}")
    return result.stdout


def check_soft(args):
    height, width, plane, flat_in, _ = load_fixture(args.fixture)
    for value in flat_in[3 * plane : 4 * plane]:
        if value not in (0.0, 1.0):
            raise RuntimeError("Fixture mask channel is not 0/1.")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.txt"
        lines = [f"{height} {width}"]
        for i in range(plane):
            lines.append(
                " ".join(
                    fmt(flat_in[c * plane + i]) for c in range(4)
                )
            )
        path.write_text("\n".join(lines) + "\n")
        values = [float(x) for x in run([args.exe, str(path)]).split()]

    if len(values) != plane:
        raise RuntimeError("Unexpected C++ output size.")
    worst = max(abs(values[i] - flat_in[4 * plane + i]) for i in range(plane))
    print(f"Soft mask pixels compared: {plane}")
    print(f"Largest difference: {worst:.3g} (tolerance {args.tolerance:g})")
    if worst > args.tolerance:
        raise RuntimeError("Soft mask differs from the fixture.")
    print("C++ soft mask matches the fixture.")


def check_network(args):
    height, width, plane, flat_in, flat_out = load_fixture(args.fixture)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.txt"
        lines = [f"{height} {width}"]
        for i in range(plane):
            values = [flat_in[c * plane + i] for c in range(5)]
            values += [flat_out[c * plane + i] for c in range(3)]
            lines.append(" ".join(fmt(v) for v in values))
        path.write_text("\n".join(lines) + "\n")
        out = run([args.exe, args.model, str(path)])

    diffs = {}
    for line in out.splitlines():
        name, value = line.split()
        diffs[name] = float(value)
    for name in ("fixture_input_max_diff", "own_input_max_diff"):
        print(f"{name}: {diffs[name]:.3g} (tolerance {args.tolerance:g})")
        if diffs[name] > args.tolerance:
            raise RuntimeError(f"{name} exceeds the tolerance.")
    print("C++ ONNX Runtime output matches the PyTorch fixture.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["soft", "network"], required=True)
    parser.add_argument("--exe", required=True)
    parser.add_argument("--model", default="models/ours_official_ft_best.onnx")
    parser.add_argument("--fixture", default="tests/data/ours_network_fixture.json")
    parser.add_argument("--tolerance", type=float, default=None)
    args = parser.parse_args()
    args.exe = str(Path(args.exe).resolve())
    if args.tolerance is None:
        args.tolerance = 1e-6 if args.mode == "soft" else 1e-4
    if args.mode == "soft":
        check_soft(args)
    else:
        check_network(args)


if __name__ == "__main__":
    main()
