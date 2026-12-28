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

R_mean = U * V' where U * S * Vt = svd(mean of the input matrices) and
V' is Vt with its last row negated when det(U * Vt) < 0. This matches the
notebook's chordal_mean_np / average_rotations_chordal.

- Input: non-empty list of finite 3x3 matrices, expected to roughly agree.
- Output: a proper rotation (det = +1).
- If the singular values of the mean are nearly repeated (widely spread
  inputs), the result is not well determined; such cases are not in the
  fixture.

## Rotation matrix to Euler

Repository convention (R = Rz(phi2) Rx(Phi) Rz(phi1)):

- Phi = acos(clamp(R22, -1, 1)).
- If sin(Phi) > eps: phi1 = atan2(R20, -R21), phi2 = atan2(R02, R12).
- Gimbal lock (sin(Phi) <= eps): phi2 = 0. For R22 > 0, phi1 = atan2(-R10,
  R00); otherwise phi1 = atan2(R01, R00).
- Angles are wrapped to [0, 2*pi) like numpy.mod and divided by their
  period. A tiny negative angle can become exactly 1.0 (same rotation).
- eps = 0.02 is the notebook default and changes the rotation by up to about
  eps near gimbal lock; eps = 1e-6 is the rounding-level setting.

## Convention note: notebook rotation matrices

The notebook's euler_norm_to_R returns D * R * D, where R is this
repository's matrix and D = diag(1, -1, 1) (entries (0,1), (1,0), (1,2),
(2,1) have the opposite sign). Angular distances and chordal means are
unaffected, because D * D = I. Do not feed a matrix from one convention to
the other's Euler conversion; the fixtures account for this.

## Implementation map

| Item | File |
|---|---|
| Rotation API | include/ebsd_restore/rotation.hpp |
| Rotation implementation | src/rotation.cpp |
| Masked AMD API | include/ebsd_restore/orientation_metrics.hpp |
| Masked AMD implementation | src/orientation_metrics.cpp |
| Chordal mean API and implementation | include/ebsd_restore/chordal_mean.hpp, src/chordal_mean.cpp |
| Rotation to Euler API and implementation | include/ebsd_restore/euler_conversion.hpp, src/euler_conversion.cpp |
| Rotation unit tests | tests/test_rotation.cpp |
| Masked AMD unit tests | tests/test_orientation_metrics.cpp |
| Rotation parity CLI | src/rotation_check.cpp |
| Masked AMD parity CLI | src/masked_amd_check.cpp |
| Python rotation reference and parity | python/check_rotation_parity.py |
| Python masked AMD parity | python/check_masked_amd_parity.py |
| Chordal mean tests and parity | tests/test_chordal_mean.cpp, src/chordal_mean_check.cpp, python/check_chordal_mean_parity.py |
| Rotation to Euler tests and parity | tests/test_euler_conversion.cpp, src/rotation_to_euler_check.cpp, python/check_rotation_to_euler_parity.py |
| Notebook fixture comparison | python/check_notebook_amd_fixture.py |
| Notebook fixtures | tests/data/notebook_amd_fixture.json, chordal_mean_fixture.json, rotation_to_euler_fixture.json |
| Fixture export script | tools/export_notebook_amd_fixture.py |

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

- Masked AMD: 4 synthetic maps (seed 2026), reference values computed with the
  notebook's float64 calc_amd_masked and its numba misorientation functions.
- Tolerance 1e-6 rad. Observed max difference: about 1.3e-15 rad.
- Chordal mean: 9 synthetic cases from the notebook's numpy function, plus
  an independent Newton polar-decomposition reference when det(mean) > 0.
  Tolerance 1e-10 per entry.
- Rotation to Euler: 112 synthetic cases (generic angles, both gimbal
  regions on both sides of the eps threshold, exact endpoints, and inputs
  with 2e-3 noise) at eps = 0.02 and 1e-6. Phi compared directly, phi1 and
  phi2 by circular distance. Tolerance 1e-9.
- The notebook also defines a float32 variant of calc_amd_masked. On the same
  inputs it differed from the float64 variant by up to 7.7e-7 rad. Which
  variant produced the paper's numbers is not established.

## Not verified

- Real EBSD maps, trained-model predictions, or any table of the paper.
- Crystal symmetry reduction (the paper's metric does not use it).
- Exemplar refinement, NS inpainting in rotation space, and network
  inference: not implemented.
- Full TTA fusion pipeline (rotate, predict, rotate back, fuse): only its
  building blocks (chordal mean, rotation to Euler) exist.
