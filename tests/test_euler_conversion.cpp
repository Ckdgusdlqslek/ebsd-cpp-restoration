#include "ebsd_restore/euler_conversion.hpp"
#include "ebsd_restore/rotation.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace {

using ebsd_restore::EulerNormalized;
using ebsd_restore::euler_to_rotation;
using ebsd_restore::rotation_to_euler;

void expect_close(const cv::Matx33d& a, const cv::Matx33d& b, double tol) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            EXPECT_NEAR(a(i, j), b(i, j), tol) << "entry " << i << "," << j;
        }
    }
}

}  // namespace

TEST(RotationToEuler, GenericAnglesRoundTrip) {
    const EulerNormalized inputs[] = {
        {0.13, 0.41, 0.77},
        {0.62, 0.33, 0.08},
        {0.95, 0.80, 0.50},
        {0.02, 0.25, 0.98},
    };
    for (const auto& f : inputs) {
        const auto r = euler_to_rotation(f);
        const auto back = rotation_to_euler(r);
        for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(back[c], f[c], 1e-12) << "channel " << c;
        }
        expect_close(euler_to_rotation(back), r, 1e-12);
    }
}

TEST(RotationToEuler, GimbalLockAtZeroFoldsSumIntoPhi1) {
    const auto r = euler_to_rotation({0.2, 0.0, 0.3});
    const auto f = rotation_to_euler(r);
    EXPECT_NEAR(f[0], 0.5, 1e-12);
    EXPECT_NEAR(f[1], 0.0, 1e-12);
    EXPECT_DOUBLE_EQ(f[2], 0.0);
    expect_close(euler_to_rotation(f), r, 1e-12);
}

TEST(RotationToEuler, GimbalLockAtPiFoldsDifferenceIntoPhi1) {
    const auto r = euler_to_rotation({0.7, 1.0, 0.2});
    const auto f = rotation_to_euler(r);
    EXPECT_NEAR(f[0], 0.5, 1e-12);
    EXPECT_NEAR(f[1], 1.0, 1e-12);
    EXPECT_DOUBLE_EQ(f[2], 0.0);
    expect_close(euler_to_rotation(f), r, 1e-12);
}

TEST(RotationToEuler, EpsControlsGimbalBranch) {
    // Phi = 0.01 rad, so sin(Phi) is below the default eps = 0.02.
    const double pi = std::acos(-1.0);
    const EulerNormalized f{0.2, 0.01 / pi, 0.3};
    const auto r = euler_to_rotation(f);

    const auto folded = rotation_to_euler(r);
    EXPECT_DOUBLE_EQ(folded[2], 0.0);

    const auto exact = rotation_to_euler(r, 1e-6);
    for (int c = 0; c < 3; ++c) {
        EXPECT_NEAR(exact[c], f[c], 1e-9) << "channel " << c;
    }
}

TEST(RotationToEuler, OutputIsInUnitInterval) {
    const double pi = std::acos(-1.0);
    for (double a = 0.0; a <= 1.0; a += 0.125) {
        for (double b = 0.0; b <= 1.0; b += 0.125) {
            for (double p = 0.0; p <= 1.0; p += 0.25) {
                const auto f =
                    rotation_to_euler(euler_to_rotation({a, p, b}));
                for (int c = 0; c < 3; ++c) {
                    EXPECT_TRUE(std::isfinite(f[c]));
                    EXPECT_GE(f[c], 0.0);
                    EXPECT_LE(f[c], 1.0);
                }
            }
        }
    }
    (void)pi;
}

TEST(RotationToEuler, SlightlyOutOfRangeR22IsClamped) {
    cv::Matx33d r = cv::Matx33d::eye();
    r(2, 2) = 1.0 + 1e-12;
    const auto f = rotation_to_euler(r);
    EXPECT_NEAR(f[1], 0.0, 1e-12);
}

TEST(RotationToEuler, InvalidInputsAreRejected) {
    auto r = euler_to_rotation({0.1, 0.2, 0.3});
    r(1, 1) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(rotation_to_euler(r), std::invalid_argument);

    const auto ok = euler_to_rotation({0.1, 0.2, 0.3});
    EXPECT_THROW(rotation_to_euler(ok, -0.1), std::invalid_argument);
    EXPECT_THROW(
        rotation_to_euler(ok, std::numeric_limits<double>::quiet_NaN()),
        std::invalid_argument
    );
}
