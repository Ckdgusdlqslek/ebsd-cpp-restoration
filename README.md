# ebsd-cpp-restoration

C++ evaluation utilities for the EBSD inpainting work
"Misorientation-Guided Inpainting of Electron Backscatter Diffraction Maps
with a Differentiable Crystallographic Loss". The Python and training code
live in the original notebook; this repository ports and checks pieces of it
in C++.

## Status

Implemented and tested:

- Bunge Euler (normalized) to rotation matrix, passive convention.
- Rotation angle between two orientations, without symmetry reduction.
- Masked AMD over a 2D orientation map, in radians.
- Chordal L2 mean of rotation matrices (SVD with determinant correction).
- Rotation matrix to normalized Euler, with gimbal-lock handling.

Not implemented: exemplar refinement, NS inpainting in rotation space,
network inference, and the full test-time-augmentation pipeline.

These checks compare C++ with an equation-based Python reference and with
small fixtures generated with the notebook's functions. They do not reproduce any result of the
paper. See docs/equations_to_code.md for conventions and verification scope.

## Build and test

Requirements: CMake 3.16+, a C++17 compiler, OpenCV, GoogleTest, Python 3.
The devcontainer installs them.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
```

Expected: all tests pass (43 at the time of writing).

## Layout

- include/ebsd_restore, src: library and small command-line checkers
- tests: C++ unit tests and the notebook fixture (tests/data)
- python: Python reference and parity scripts
- tools: fixture export script
- docs: equation-to-code notes
