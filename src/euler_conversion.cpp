#include "ebsd_restore/euler_conversion.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ebsd_restore {

namespace {

double wrap_two_pi(double x) {
    const double two_pi = 2.0 * std::acos(-1.0);
    double m = std::fmod(x, two_pi);
    if (m == 0.0) {
        return 0.0;
    }
    if (m < 0.0) {
        m += two_pi;
    }
    return m;
}

}  // namespace

EulerNormalized rotation_to_euler(const cv::Matx33d& r, double eps) {
    if (!std::isfinite(eps) || eps < 0.0) {
        throw std::invalid_argument("eps must be finite and non-negative.");
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (!std::isfinite(r(i, j))) {
                throw std::invalid_argument("Matrix entries must be finite.");
            }
        }
    }

    const double pi = std::acos(-1.0);
    const double r22 = std::clamp(r(2, 2), -1.0, 1.0);
    const double big_phi = std::acos(r22);

    double phi1 = 0.0;
    double phi2 = 0.0;

    if (std::sin(big_phi) > eps) {
        phi1 = std::atan2(r(2, 0), -r(2, 1));
        phi2 = std::atan2(r(0, 2), r(1, 2));
    } else if (r(2, 2) > 0.0) {
        // Phi near 0: only phi1 + phi2 is defined.
        phi1 = std::atan2(-r(1, 0), r(0, 0));
    } else {
        // Phi near pi: only phi1 - phi2 is defined.
        phi1 = std::atan2(r(0, 1), r(0, 0));
    }

    return EulerNormalized{
        wrap_two_pi(phi1) / (2.0 * pi),
        big_phi / pi,
        wrap_two_pi(phi2) / (2.0 * pi),
    };
}

}  // namespace ebsd_restore
