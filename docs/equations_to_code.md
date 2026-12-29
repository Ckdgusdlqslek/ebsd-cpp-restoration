# Equations to code

Reference: main_article_v37.tex, labels eq:R and eq:geodesic.

## Input convention

- Order: f = (phi1/(2*pi), Phi/pi, phi2/(2*pi)).
- Input components must be finite and in [0, 1].
- Endpoints 0 and 1 are accepted.
- This is orientation data, not JPEG RGB/BGR data.

## Passive rotation matrices

Rz(a) = [[cos(a), sin(a), 0],
         [-sin(a), cos(a), 0],
         [0, 0, 1]]

Rx(a) = [[1, 0, 0],
         [0, cos(a), sin(a)],
         [0, -sin(a), cos(a)]]

R(f) = Rz(2*pi*f[2]) * Rx(pi*f[1]) * Rz(2*pi*f[0]).

## Angular distance

theta = acos(clamp((trace(Ra * Rb.T) - 1)/2, -1, 1)).

- Units: radians.
- No crystallographic symmetry reduction.
- Clamp only to [-1, 1]; no epsilon offset from the endpoints.
- This is an evaluation function, not a differentiable training loss.

## Masked AMD

AMD = (1/|Omega|) * sum over x in Omega of theta(R_pred(x), R_ref(x)).

- Omega is the set of pixels where the mask equals 1.
- Maps: 2D CV_64FC3 normalized Euler maps. Mask: CV_8UC1, strictly 0 or 1.
  A 0/255 mask is rejected rather than silently converted.
- Euler values are validated only at selected pixels; unselected pixels
  are ignored.
- An empty selection, size mismatch, or wrong type is an error.
- Output: mean angle in radians and the number of evaluated pixels.

## Chordal mean

R_mean = U * diag(1, 1, det(U * Vt)) * Vt, where U * S * Vt = svd(mean of the
inputs). This is the paper's eq. (chordal) and matches the notebook's
chordal_mean_np / average_rotations_chordal.

- Input: non-empty list of finite 3x3 matrices, expected to roughly agree.
- Output: a proper rotation (det = +1).
- If the singular values of the mean are nearly repeated (widely spread
  inputs), the result is not well determined; such cases are not in the
  fixture.

## Rotation matrix to Euler

Repository convention (R = Rz(phi2) Rx(Phi) Rz(phi1), the paper's eq. (R)):

- Phi = acos(clamp(R22, -1, 1)).
- If sin(Phi) > eps: phi1 = atan2(R20, -R21), phi2 = atan2(R02, R12).
- Gimbal lock (sin(Phi) <= eps): phi2 = 0. For R22 > 0, phi1 = atan2(-R10,
  R00); otherwise phi1 = atan2(R01, R00).
- Angles are wrapped to [0, 2*pi) like numpy.mod and divided by their
  period. A tiny negative angle can become exactly 1.0 (same rotation).
- eps = 0.02 is the paper's and the notebook's value. Folding the gimbal
  region changes the rotation by up to about 2.3 degrees (about 2*asin(eps),
  measured numerically), consistent with the paper's "about 2 degrees".
  eps = 1e-6 is the rounding-level setting.
- The paper writes the threshold as sin(Phi) < 0.02; the code (like the
  notebook) treats sin(Phi) = 0.02 as gimbal. The two differ only at exact
  equality.

## TTA fusion

fuse_rotated_predictions: at every hole pixel, convert the K spatially
aligned predictions to rotation matrices, take their chordal mean, convert
back with rotation_to_euler, and keep observed pixels unchanged elsewhere
(paper: f_final = f_hat * M + f_obs * (1 - M)). Predictions outside the hole
are not inspected. The spatial rotation of the input and of the predictions
(0, 90, 180, 270 degrees) is not part of this function; restore() does it
(see docs/pipeline.md).

## Exemplar refinement (omega = 0)

For every hole pixel i, copy the pixel s that minimizes

  (1 / |Omega_i|) * sum over u in Omega_i of theta^2(f(i + u), f(s + u)),

where Omega_i is the set of offsets u in the 5x5 patch with i + u in the hole,
theta is the angular distance above, and s ranges over known pixels within
Chebyshev distance 20 of i whose whole 5x5 patch is known and inside the
image (paper's exemplar equation). All hole pixels read the same input.

- Refinement runs only if the hole has more than T pixels (T = 0 in the paper;
  the notebook's pipeline, and restore(), use T = 300).
- Ties go to the first candidate in row-major order (strict "<").
- Border: hole pixels closer than 2 pixels to the image border are left
  unchanged, and a pixel without a valid source keeps its predicted value.
  The paper does not specify this; it follows the notebook's CPU version.

Two matching rules are implemented (ExemplarRule):

- kMisorientationHoleOnly (default): the paper's equation above, ported from
  the notebook's CPU version (Cell 13).
- kEuclideanPatch: the notebook's GPU version (Cells 23/24, Jacobi update).
  It sums squared differences of the three normalized Euler channels over the
  whole 5x5 patch, including the known positions of the query patch, with no
  angle wrap. The source only needs a known centre pixel; its patch may
  contain hole pixels, whose predicted values are used. Candidates are
  scanned in row-major order with strict "<".

The author states that the paper's results were produced after the GPU
version replaced the CPU version (Cell 24). The paper's exemplar equation
therefore does not describe the rule that produced those results: it uses
squared misorientation over the hole positions, the GPU code uses Euclidean
Euler differences over the whole patch. On random maps the two rules pick
different pixels almost everywhere, which says nothing about real EBSD data.
The paper text, or the experiments, need to be aligned.

## Convention note: notebook rotation matrices

The notebook's euler_norm_to_R returns D * R * D, where R is this
repository's matrix (and the paper's eq. (R)) and D = diag(1, -1, 1)
(entries (0,1), (1,0), (1,2), (2,1) have the opposite sign). Angular
distances and chordal means are unaffected, because D * D = I. Do not feed a
matrix from one convention to the other's Euler conversion; the fixtures
account for this.

## Implementation map

| Item | File |
|---|---|
| Rotation API | include/ebsd_restore/rotation.hpp |
| Rotation implementation | src/rotation.cpp |
| Masked AMD API | include/ebsd_restore/orientation_metrics.hpp |
| Masked AMD implementation | src/orientation_metrics.cpp |
| Chordal mean | include/ebsd_restore/chordal_mean.hpp, src/chordal_mean.cpp |
| Rotation to Euler | include/ebsd_restore/euler_conversion.hpp, src/euler_conversion.cpp |
| TTA fusion | include/ebsd_restore/tta_fusion.hpp, src/tta_fusion.cpp |
| Exemplar refinement | include/ebsd_restore/exemplar_refinement.hpp, src/exemplar_refinement.cpp |
| Rotation-space NS | include/ebsd_restore/rotation_space_ns.hpp, src/rotation_space_ns.cpp |
| Spatial rotation | include/ebsd_restore/spatial_rotation.hpp, src/spatial_rotation.cpp |
| Network input | include/ebsd_restore/network_input.hpp, src/network_input.cpp |
| Network inference (ONNX Runtime) | include/ebsd_restore/network_runner.hpp, src/network_runner.cpp |
| Restoration pipeline | include/ebsd_restore/restoration_pipeline.hpp, src/restoration_pipeline.cpp |
| Rotation unit tests | tests/test_rotation.cpp |
| Masked AMD unit tests | tests/test_orientation_metrics.cpp |
| Rotation parity CLI | src/rotation_check.cpp |
| Masked AMD parity CLI | src/masked_amd_check.cpp |
| Python rotation reference and parity | python/check_rotation_parity.py |
| Python masked AMD parity | python/check_masked_amd_parity.py |
| Chordal mean tests and parity | tests/test_chordal_mean.cpp, src/chordal_mean_check.cpp, python/check_chordal_mean_parity.py |
| Rotation to Euler tests and parity | tests/test_euler_conversion.cpp, src/rotation_to_euler_check.cpp, python/check_rotation_to_euler_parity.py |
| TTA fusion tests and parity | tests/test_tta_fusion.cpp, src/tta_fusion_check.cpp, python/check_tta_fusion_parity.py |
| Exemplar tests and parity | tests/test_exemplar_refinement.cpp, src/exemplar_refine_check.cpp, python/check_exemplar_parity.py, tools/export_exemplar_euclid_reference.py |
| Rotation-space NS tests and parity | tests/test_rotation_space_ns.cpp, src/rotation_space_ns_check.cpp, python/check_ns_parity.py |
| Spatial rotation tests | tests/test_spatial_rotation.cpp |
| Network input tests and parity | tests/test_network_input.cpp, src/network_input_check.cpp, python/check_network_parity.py (--mode soft) |
| Network inference parity | src/network_check.cpp, python/check_network_parity.py (--mode network) |
| Pipeline parity | src/pipeline_check.cpp, python/check_pipeline_parity.py |
| Timing benchmark | src/pipeline_benchmark.cpp |
| Notebook fixture comparison | python/check_notebook_amd_fixture.py |
| Notebook fixtures | tests/data/*.json (see tests/data/README.md) |
| Fixture export scripts | tools/export_notebook_amd_fixture.py, tools/pipeline_fixture_maker.ipynb |

## Verification scope

Unit tests cover identity, passive X/Z turns, multiplication order,
orthogonality, determinant, known distances, a hand-computed masked mean,
exclusion of unselected pixels, and rejection of invalid inputs.

Python/C++ parity:

- Rotation: fixed-seed inputs and endpoint cases. Matrix-entry tolerance
  1e-12, angle tolerance 1e-7 rad (endpoint acos sensitivity).
- Masked AMD: 20 synthetic cases (seed 2026) with unselected pixels holding
  garbage values, plus 4 inputs that must be rejected. Tolerance 1e-7 rad.

Notebook fixture:

- 4 synthetic maps (seed 2026), reference values computed with the
  notebook's float64 calc_amd_masked and its numba misorientation functions.
- Tolerance 1e-6 rad. Observed max difference: about 1.3e-15 rad.
- Chordal mean: 9 synthetic cases from the notebook's numpy function, plus
  an independent Newton polar-decomposition reference when det(mean) > 0.
  Tolerance 1e-10 per entry.
- Rotation to Euler: 112 synthetic cases (generic angles, both gimbal regions
  on both sides of the eps threshold, exact endpoints, inputs with 2e-3
  noise) at eps = 0.02 and 1e-6. Phi compared directly, phi1 and phi2 by
  circular distance. Tolerance 1e-9.
- TTA fusion: 5 synthetic cases (K = 1 to 4, 194 hole pixels, including
  wrap-around and gimbal-region pixels), compared with the notebook pipeline
  euler_to_R_np, chordal_mean_np, R_to_euler_norm. Tolerance 1e-9.
- Exemplar refinement, Euclidean (GPU) rule: 6 synthetic cases (190 refined
  pixels). The reference output comes from the notebook's own source of
  exemplar_patch_matching_torch (Cell 23, Jacobi mode), executed on a NumPy
  stand-in for the torch operations it uses, in float32 (tolerance 1e-6).
  It is not output from real PyTorch or a GPU; tools/
  export_exemplar_euclid_reference.py produces that on the notebook side.
- Exemplar refinement, misorientation rule: 6 synthetic random-map cases (hole blocks, scattered
  pixels, border holes, a line, different patch sizes and radii, and a case
  where T suppresses refinement), 145 refined pixels, compared exactly with
  the notebook's Cell 13 CPU function in float64. Smallest gap between the best
  and second-best distance: about 3e-3, so float rounding cannot change the
  choice.
- The notebook also defines a float32 variant of calc_amd_masked. On the same
  inputs it differed from the float64 variant by up to 7.7e-7 rad. Which
  variant produced the paper's numbers is not established.
- Network input, network inference and the whole restoration pipeline (the
  latter on two 128x128 crops of real test maps with the trained network):
  see docs/pipeline.md.

## Not verified

- Any table or figure of the paper. The only real EBSD data and trained-model
  output used are one 64x64 network example and two 128x128 pipeline crops.
- Crystal symmetry reduction (the paper's metric does not use it).
- The paper-rule exemplar inside the full pipeline: the pipeline fixtures were
  made with the notebook's GPU rule, so only that rule is compared there.
- NS inpainting in rotation space is verified on its own; it is not part of
  restore().
- GPU execution: the exemplar stage has no GPU version (the GPU matching rule
  itself runs on the CPU) and the network runs on the CPU. The timings in
  docs/pipeline.md come from one 2-CPU machine and cannot be compared with the
  paper's GPU timings.

## Navier-Stokes inpainting in rotation space

Source: the notebook's ns_rotspace (radius 3). Per-channel NS on Euler angles
ignores the wrap-around of phi1 and phi2; this version works on the rotation
matrix instead.

1. Every pixel (including the hole fill value) is converted to a rotation
   matrix. Each of the nine entries is mapped from [-1, 1] to uint16
   (truncating, like numpy astype).
2. Each entry image is inpainted with cv::inpaint(INPAINT_NS, radius) using
   the hole mask.
3. Hole pixels only: the nine values are mapped back to [-1, 1], re-projected
   to the nearest rotation (SVD with determinant correction, i.e. the chordal
   mean of one matrix), and converted to normalized Euler with eps = 0.02 and
   clipped to [0, 1]. Known pixels are returned unchanged.

Verification: 5 unit tests (uniform orientation, known pixels unchanged,
empty hole, a hole between phi1 = 0.98 and phi1 = 0.02 that is filled near 0
instead of 0.5, invalid inputs) and 14 synthetic cases (672 hole pixels)
compared with the notebook function run on OpenCV 4.11.0. Tolerance 2e-4;
Euler channels 0 and 2 are compared circularly. The reference is float32;
the C++ result is float64. The inpainting works on uint16 values, so one
quantization step (about 3e-5 in a matrix entry) can change a normalized
Euler value by up to about 1e-4. A wrong inpainting radius changes the
result by about 0.14, so the tolerance still catches real errors.

OpenCV version: before 4.10, cv::inpaint is wrong near the top and left image
border (opencv issue 25389, fixed in 4.10.0). On OpenCV 4.6.0 a hole in
column 0 surrounded by one uniform orientation came out about 0.9 degrees
off, and with radius 5 a hole at row 2 (not touching the border) differed from
the 4.11.0 reference by about 4e-3. The exact extent of the affected zone is
not established; the fixture therefore flags every case with a hole pixel
closer than radius + 3 to the top row or left column (8 of 14 cases). CMake
skips these cases when it finds OpenCV older than 4.10 and compares the other
6 cases (295 hole pixels). The 1-pixel-border workaround from the issue
changes the result by up to 7e-3 on a fixed OpenCV, so the code does not
apply it. For results that match the notebook near the image border, build
against OpenCV 4.10 or newer. No real EBSD data is involved.
