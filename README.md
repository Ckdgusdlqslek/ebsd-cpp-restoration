# ebsd-cpp-restoration

C++ evaluation, post-processing and inference utilities for the EBSD inpainting
work "Misorientation-Guided Inpainting of Electron Backscatter Diffraction Maps
with a Differentiable Crystallographic Loss". The training code stays in the
original Python notebook; this repository ports the surrounding pieces to C++
and checks each one against the notebook.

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
  projected back to the nearest rotation. It is not part of the restoration
  pipeline below.
- Spatial quarter-turn rotation (numpy.rot90 / torch.rot90).
- Network input preparation (damaged Euler, mask and soft mask as a float32
  tensor).
- Network inference with ONNX Runtime on the CPU (optional, needs the model file).
- The restoration pipeline `restore()`: the network on four rotated copies,
  fusion by chordal mean, copy of the known pixels, and exemplar refinement of
  holes larger than 300 pixels. See docs/pipeline.md.
- A timing benchmark (`pipeline_benchmark`).

Not implemented: training, the ONNX export of the network, a GPU version of the
exemplar stage or of the network inference, and batch evaluation on a dataset.
The code is not optimized: on a 2-CPU machine one 256x256 map takes about 4.6 to
5.3 s, nearly all of it the four network passes (details in docs/pipeline.md).

## What the checks do and do not show

Each piece has C++ unit tests and a comparison with a reference: an
equation-based Python implementation and/or fixtures computed with the
notebook's own functions. The fixtures are:

- synthetic random inputs for AMD, chordal mean, rotation to Euler, TTA fusion,
  both exemplar rules and rotation-space NS;
- one 64x64 example with the PyTorch output of the trained network, for the
  input preparation and the ONNX model;
- two 128x128 crops of real maps from the official test split, with the
  notebook's results after TTA fusion and after exemplar refinement, for the
  whole pipeline.

All comparisons agree within the stated tolerances. On the two real crops the
C++ pipeline differs from the notebook by at most 4.0e-5 rad after fusion, and
the known pixels are identical. This does not reproduce any table or figure of
the paper: two small crops and one hole layout each are a spot check, not an
evaluation on the test set.

Three points to keep in mind:

- The notebook has two exemplar implementations. The paper's results were
  produced with the GPU version, whose matching rule differs from the
  equation printed in the paper (plain Euclidean differences over the whole
  patch instead of squared misorientation over the hole positions). Both
  rules are implemented here; the default is the paper's equation. The
  pipeline comparisons use the GPU rule, and to reproduce the notebook with
  `restore()` you must select it (`options.exemplar.rule =
  ExemplarRule::kEuclideanPatch`).
- The notebook defines a float32 and a float64 variant of its masked AMD; they
  differ by up to about 8e-7 rad on the test inputs.
- The pipeline fixtures depend on the checkpoint, the test files and a GPU run
  in Colab; tools/pipeline_fixture_maker.ipynb regenerates them.

See docs/equations_to_code.md for conventions, formulas, tolerances and the
verification scope, and docs/pipeline.md for the network and the pipeline.

## Build and test

Requirements: CMake 3.16+, a C++17 compiler, OpenCV (with the photo module),
GoogleTest, Python 3. The devcontainer installs them.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
```

Expected: all tests pass (77 without the network part, 80 with it).

The network part is optional and needs two things that are not in the
repository:

- ONNX Runtime: a prebuilt release directory (include/ and
  lib/libonnxruntime.so). CMake uses /opt/onnxruntime if it exists, otherwise
  pass `-DONNXRUNTIME_ROOT=<dir>`.
- The model: models/ours_official_ft_best.onnx, exported from the notebook.
  Without ONNX Runtime the network targets are skipped; without the model the
  three tests that run it are not registered.

Timing, including the network stages:

```bash
./build/pipeline_benchmark --model models/ours_official_ft_best.onnx
```

Without `--model` only the post-processing stages are timed. Other options:
`--tta-k`, `--exemplar-reps`, `--ns-reps`, `--pipeline-reps`, `--ort-threads`.

OpenCV before 4.10 inpaints wrongly where holes are close to the top or left
image border (opencv issue 25389); the rotation-space NS comparison skips
those cases on older versions. Use OpenCV 4.10 or newer to match the notebook at
borders.

## Layout

- include/ebsd_restore, src: library and small command-line checkers
- tests: C++ unit tests; tests/data holds the notebook fixtures
- python: Python references and comparison scripts
- tools: fixture export scripts and the notebook that makes the pipeline fixtures
- docs: equation-to-code notes and the network/pipeline notes
- models: the ONNX model (not tracked)
