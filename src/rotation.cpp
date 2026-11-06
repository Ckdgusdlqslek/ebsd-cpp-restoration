#include "ebsd_restore/rotation.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ebsd_restore {
namespace {

void validate(const EulerNormalized& f) {
    for (double value : f) {
        if (!std::isfinite(value) || value < 0.0 || value > 1.0) {
            throw std::invalid_argument(
                "Normalized Euler components must be finite and in [0, 1]."
            );
        }
    }
}

cv::Matx33d rz(double angle) {
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    return cv::Matx33d(
         c, s, 0,
        -s, c, 0,
         0, 0, 1
    );
}

cv::Matx33d rx(double angle) {
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    return cv::Matx33d(
        1,  0, 0,
        0,  c, s,
        0, -s, c
    );
}

}  // namespace

cv::Matx33d euler_to_rotation(const EulerNormalized& f) {
    validate(f);
    const double pi = std::acos(-1.0);

    return rz(2.0 * pi * f[2])
         * rx(pi * f[1])
         * rz(2.0 * pi * f[0]);
}

double orientation_angle(
    const EulerNormalized& a,
    const EulerNormalized& b
) {
    const cv::Matx33d ra = euler_to_rotation(a);
    const cv::Matx33d rb = euler_to_rotation(b);
    const cv::Matx33d relative = ra * rb.t();

    const double trace =
        relative(0, 0) + relative(1, 1) + relative(2, 2);
    const double cosine = std::clamp((trace - 1.0) / 2.0, -1.0, 1.0);

    return std::acos(cosine);
}

}  // namespace ebsd_restore
