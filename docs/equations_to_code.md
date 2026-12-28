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

## Implementation map

| Item | File |
|---|---|
| Rotation API | include/ebsd_restore/rotation.hpp |
| Rotation implementation | src/rotation.cpp |
| Masked AMD API | include/ebsd_restore/orientation_metrics.hpp |
| Masked AMD implementation | src/orientation_metrics.cpp |
| Rotation unit tests | tests/test_rotation.cpp |
| Masked AMD unit tests | tests/test_orientation_metrics.cpp |
| Rotation parity CLI | src/rotation_check.cpp |
| Masked AMD parity CLI | src/masked_amd_check.cpp |
| Python rotation reference and parity | python/check_rotation_parity.py |
| Python masked AMD parity | python/check_masked_amd_parity.py |
| Notebook fixture comparison | python/check_notebook_amd_fixture.py |
| Notebook fixture | tests/data/notebook_amd_fixture.json |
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

- 4 synthetic maps (seed 2026), reference values computed with the
  notebook's float64 calc_amd_masked and its numba misorientation functions.
- Tolerance 1e-6 rad. Observed max difference: about 1.3e-15 rad.
- The notebook also defines a float32 variant of calc_amd_masked. On the same
  inputs it differed from the float64 variant by up to 7.7e-7 rad. Which
  variant produced the paper's numbers is not established.

## Not verified

- Real EBSD maps, trained-model predictions, or any table of the paper.
- Crystal symmetry reduction (the paper's metric does not use it).
- Chordal mean, exemplar refinement, and network inference: not implemented.
