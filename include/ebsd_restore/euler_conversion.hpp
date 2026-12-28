#pragma once

#include "ebsd_restore/rotation.hpp"

#include <opencv2/core.hpp>

namespace ebsd_restore {

// Rotation matrix (repository convention, R = Rz(phi2) Rx(Phi) Rz(phi1)) to
// normalized Bunge Euler (phi1/(2*pi), Phi/pi, phi2/(2*pi)).
//
// If sin(Phi) <= eps the matrix is treated as gimbal lock: phi2 is set to 0
// and phi1 carries phi1 + phi2 (Phi near 0) or phi1 - phi2 (Phi near pi).
// eps = 0.02 is the paper's and the notebook's value; eps = 1e-6 is the
// rounding-level setting. With eps = 0.02 this representative changes the
// rotation by up to about 2.3 degrees (about 2 * asin(eps)).
//
// Angles are wrapped like numpy.mod, so a tiny negative angle can map to
// exactly 1.0 (same rotation, different Euler value).
//
// The matrix must be finite; it is not required to be exactly orthogonal.
// eps must be finite and non-negative.
EulerNormalized rotation_to_euler(const cv::Matx33d& r, double eps = 0.02);

}  // namespace ebsd_restore
