# ebsd-cpp-restoration

C++ evaluation and post-processing utilities for the EBSD inpainting work
"Misorientation-Guided Inpainting of Electron Backscatter Diffraction Maps
with a Differentiable Crystallographic Loss". The training code and the
network live in the original Python notebook; this repository ports and
checks the surrounding pieces in C++.

## Status

Implemented and tested:

- Normalized Bunge Euler to rotation matrix (passive convention, paper eq. R).
- Rotation angle between two orientations, without symmetry reduction.
- Masked AMD over a 2D orientation map, in radians.
- Chordal L2 mean of rotation matrices (SVD with determinant correction).
- Rotation matrix to normalized Euler, with gimbal-lock handling (eps = 0.02).
- Test-time-augmentation fusion: per-pixel chordal mean of K predictions in
  the hole, observed pixels copied unchanged.
- Exemplar refinement, omega = 0 variant, with two matching rules: the paper's
  (squared misorientation over the hole positions of a 5x5 patch) and the
  notebook's GPU rule (Euclidean Euler differences over the whole patch);
  search radius 20.
- Navier-Stokes inpainting in rotation space (the notebook's ns_rotspace): the
  nine rotation-matrix entries are inpainted with cv::inpaint(INPAINT_NS) and
  projected back to the nearest rotation.

Not implemented: the network and its inference, the spatial rotation of
inputs and predictions, and a GPU version of the exemplar stage. No timing
has been measured, and the exemplar code is not optimized.

## What the checks do and do not show

Each piece has C++ unit tests and a comparison with a reference: an
equation-based Python implementation and/or small fixtures computed with the
notebook's own functions on synthetic random inputs. All comparisons agree
within the stated tolerances. They do not reproduce any table or figure of the
paper, and they use no real EBSD scans or trained-model outputs.

Two points to keep in mind:

- The notebook has two exemplar implementations. The paper's results were
  produced with the GPU version, whose matching rule differs from the
  equation printed in the paper (plain Euclidean differences over the whole
  patch instead of squared misorientation over the hole positions). Both
  rules are implemented here; the default is the paper's equation.
- The notebook defines a float32 and a float64 variant of its masked AMD; they
  differ by up to about 8e-7 rad on the test inputs.

See docs/equations_to_code.md for conventions, formulas, tolerances and the
full verification scope.

## Build and test

Requirements: CMake 3.16+, a C++17 compiler, OpenCV (with the photo module), GoogleTest, Python 3.
The devcontainer installs them.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
```

Expected: all tests pass (68 at the time of writing).

OpenCV before 4.10 inpaints wrongly where holes are close to the top or left
image border (opencv issue 25389); the rotation-space NS comparison skips
those cases on older versions. Use OpenCV 4.10 or newer to match the notebook at
borders.

## Layout

- include/ebsd_restore, src: library and small command-line checkers
- tests: C++ unit tests; tests/data holds the notebook fixtures
- python: Python references and comparison scripts
- tools: fixture export script
- docs: equation-to-code notes
