#pragma once

#include <opencv2/core.hpp>
#include <array>

namespace ebsd_restore {

using EulerNormalized = std::array<double, 3>;

// Input order: phi1/(2*pi), Phi/pi, phi2/(2*pi).
// Every component must be finite and in [0, 1].
cv::Matx33d euler_to_rotation(const EulerNormalized& f);

// Rotation-space angle in radians, without crystal symmetry reduction.
double orientation_angle(
    const EulerNormalized& a,
    const EulerNormalized& b
);

}  // namespace ebsd_restore
