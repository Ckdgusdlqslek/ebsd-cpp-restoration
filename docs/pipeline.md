# Network and restoration pipeline

This page covers the part of the notebook's inference ("infer_ours") that
needs the trained network: input preparation, ONNX Runtime inference, the
spatial rotation for test-time augmentation, and the pipeline that ties them
to the fusion and exemplar stages described in equations_to_code.md.

## What restore() does

`ebsd_restore::restore(network, damaged, mask, options)` for one map:

1. For k = 0 .. K-1 (K = options.rotations, at most 4): rotate the damaged map
   and the mask by k quarter turns, run the network, rotate the prediction
   back by -k quarter turns.
2. Fuse the K predictions at the hole pixels with the chordal mean (TTA fusion)
   and copy the known pixels from the damaged map. This is `PipelineResult::fused`.
3. If options.refine is set and the hole has more than 300 pixels, refine it
   with the exemplar stage. This is `PipelineResult::refined` (a copy of
   `fused` when refinement is off or the hole is not larger than 300 pixels).

Input: 2D CV_64FC3 normalized Euler map and a CV_8UC1 mask that is strictly 0
or 1 (1 marks the hole). Height and width must be multiples of 16, because the
network pools four times.

The notebook's n_rot = 8 repeats the same four rotations, so its chordal mean
equals the one with K = 4; restore() allows at most 4.

Defaults that differ from the notebook: `PipelineOptions` uses the paper's
exemplar rule. The notebook's results come from its GPU rule, so to reproduce
them set `options.exemplar.rule = ExemplarRule::kEuclideanPatch`. The pipeline
comparisons below use that rule.

## Pieces

- Spatial rotation (`rotate_quarter_turns`): counterclockwise quarter turns,
  the same as numpy.rot90 on the (row, column) axes and torch.rot90 with
  dims [2, 3]. Negative turns rotate clockwise; turns are reduced modulo 4.
- Network input (`pack_network_input`): float32 NCHW tensor with five channels
  [damaged Euler (3), hole mask (1), soft mask (1)]. The soft mask
  (`make_soft_mask`) is the hole mask smoothed three times with a 5x5 box
  filter, stride 1, zero padding at the border, divided by 25 (torch
  avg_pool2d with count_include_pad = true).
- Network inference (`NetworkRunner`): runs the exported ONNX model with ONNX
  Runtime on the CPU. The model takes the five-channel input and returns three
  channels, the sigmoid-bounded normalized Euler map. `predict` returns the raw
  prediction; it is not composited with the known pixels (restore() does that
  in the fusion step).

## Build requirements

The network part is optional.

- ONNX Runtime: a prebuilt release directory containing include/ and
  lib/libonnxruntime.so. CMake uses /opt/onnxruntime when it exists, or the
  directory given with `-DONNXRUNTIME_ROOT=<dir>`. The devcontainer does not
  install it.
- The model: models/ours_official_ft_best.onnx. The model file is not stored
  in this repository, and no script in this repository exports it from the
  notebook. If the export uses external weights, the .onnx.data file must sit
  next to the .onnx file.

Without ONNX Runtime the network targets are skipped. Without the model file
the three comparison tests that run the network are not registered
(network_onnx_notebook_fixture, pipeline_onnx_notebook_fixture and
pipeline_onnx_notebook_fixture_b).

## Verification

Network input and inference (tests/data/ours_network_fixture.json, one 64x64
example with the PyTorch output):

- Soft mask rebuilt in C++ against the fixture's fifth input channel:
  tolerance 1e-6.
- ONNX Runtime output against the PyTorch output: tolerance 1e-4. Measured
  largest difference: 7.15e-07 with the fixture's input tensor and 7.75e-07
  with the input built in C++.

Whole pipeline (tests/data/ours_pipeline_fixture.json and
ours_pipeline_fixture_b.json): each file holds one 128x128 crop of a real map
from the official test split, the damaged map, the hole mask, and the
notebook's result after TTA fusion ("tta") and after exemplar refinement
("final"), computed with the trained model, K = 4 and the GPU exemplar rule.
The C++ pipeline runs on the same damaged map and mask. The maps are compared
by rotation angle, not by Euler values, because the same rotation can have
different Euler triples near gimbal lock and at the wrap-around.

| | Fixture A | Fixture B |
|---|---|---|
| Hole | two squares and a thin line | two circles, a thick line, a rectangle touching the top border |
| Hole pixels | 687 | 809 |
| Largest angle after fusion | 4.0e-5 rad | 8.3e-6 rad |
| Largest angle after refinement | 2.1e-8 rad | 3.2e-6 rad |
| Hole pixels above 1e-3 rad | 0 | 0 |
| Known pixels that differ | 0 | 0 |

Pass criteria (python/check_pipeline_parity.py): known pixels identical; largest
angle after fusion at most 2e-4 rad; no hole pixel above 1e-3 rad after
refinement. The fusion differences come from float32 arithmetic in PyTorch
(notebook run) and in ONNX Runtime (C++). After refinement both implementations
copy the same source pixel, so the differences are tiny; only the pixels
within 2 pixels of the border, which the exemplar stage leaves unchanged,
keep the fusion-level difference (fixture B).

The thresholds were set from these two measurements. A third fixture where two
candidate source pixels have almost equal distances could make the two
implementations choose different pixels; that would show up as a few hole
pixels with large angles after refinement.

### Regenerating the fixtures

tools/pipeline_fixture_maker.ipynb makes both files in Colab without
training: it defines the notebook's model and inference functions (copied
unchanged), loads the checkpoint, takes a real map from the test split, builds
the hole mask, runs the notebook pipeline and writes the JSON. Set `CASE` to
'A' or 'B' in the first cell. The fixtures depend on the checkpoint, the test
files, and the GPU, so a regenerated file can differ in the last float32 digits.

## Timing

Measured with `build/pipeline_benchmark --model models/ours_official_ft_best.onnx`
(Release build, 2026-12-29): one synthetic 256x256 map with a 10% circular hole
(6557 pixels), random orientations, median of 3 repetitions for the network
stages. Machine: 2 CPUs, OpenCV 4.6.0, ONNX Runtime on the CPU with automatic
thread count. The code is not optimized.

| Stage | Median |
|---|---|
| Network, one forward pass | 1138 ms |
| restore(), K = 4, fusion only | 4584 ms |
| restore(), K = 4, paper-rule exemplar | 5309 ms |
| restore(), K = 4, GPU-rule exemplar | 4624 ms |
| TTA fusion, K = 4 (1 thread / 2 threads) | 11.7 ms / 11.7 ms |
| Exemplar, GPU rule (1 thread / 2 threads) | 193 ms / 131 ms |
| Exemplar, paper rule (1 thread / 2 threads) | 1170 ms / 683 ms |
| NS in rotation space (1 thread / 2 threads) | 41 ms / 36 ms |

The four network passes take most of the time. The three restore() runs differ
by more than their exemplar stages alone would explain for the GPU rule (about
40 ms measured against 131 ms stand-alone); with 3 repetitions and spreads of
100 to 300 ms this is within the run-to-run noise. The paper's 23.5 ms exemplar
time was measured with the notebook's GPU implementation and cannot be compared
with these CPU numbers.
