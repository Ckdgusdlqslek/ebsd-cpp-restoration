# Equations to code: rotation core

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
- Image-level masked AMD is not implemented in this step.

## Implementation map

- C++ API: include/ebsd_restore/rotation.hpp
- C++ implementation: src/rotation.cpp
- Unit tests: tests/test_rotation.cpp
- CLI for parity checks: src/rotation_check.cpp
- Equation-based Python reference: python/check_rotation_parity.py

## Verification scope

The C++ tests include identity, passive X/Z turns, multiplication order,
orthogonality, determinant, known distances, and invalid input rejection.

Python/C++ parity uses fixed-seed inputs and selected endpoint cases.
Matrix-entry tolerance: 1e-12.
Angle tolerance: 1e-7 radians, allowing endpoint acos sensitivity.

These checks do not establish parity with the original notebook,
trained-model inference, or the paper's benchmark results.
