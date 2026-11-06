#include "ebsd_restore/rotation.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace {

void expect_matrix_near(
    const cv::Matx33d& actual,
    const cv::Matx33d& expected,
    double tolerance = 1e-12
) {
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            EXPECT_NEAR(actual(row, col), expected(row, col), tolerance);
        }
    }
}

}  // namespace

TEST(Rotation, ZeroEulerIsIdentity) {
    expect_matrix_near(
        ebsd_restore::euler_to_rotation({0.0, 0.0, 0.0}),
        cv::Matx33d::eye()
    );
}

TEST(Rotation, PassiveQuarterTurnZ) {
    const cv::Matx33d expected(
         0, 1, 0,
        -1, 0, 0,
         0, 0, 1
    );
    expect_matrix_near(
        ebsd_restore::euler_to_rotation({0.25, 0.0, 0.0}),
        expected
    );
}

TEST(Rotation, PassiveQuarterTurnX) {
    const cv::Matx33d expected(
        1,  0, 0,
        0,  0, 1,
        0, -1, 0
    );
    expect_matrix_near(
        ebsd_restore::euler_to_rotation({0.0, 0.5, 0.0}),
        expected
    );
}

TEST(Rotation, NoncommutingCompositionOrder) {
    const cv::Matx33d expected(
         0,  1, 0,
         0,  0, 1,
         1,  0, 0
    );
    expect_matrix_near(
        ebsd_restore::euler_to_rotation({0.25, 0.5, 0.0}),
        expected
    );
}

TEST(Rotation, OrthogonalAndProper) {
    const auto r =
        ebsd_restore::euler_to_rotation({0.13, 0.37, 0.71});

    expect_matrix_near(r * r.t(), cv::Matx33d::eye());
    EXPECT_NEAR(cv::determinant(cv::Mat(r)), 1.0, 1e-12);
}

TEST(Rotation, FullTurnIsEquivalent) {
    EXPECT_NEAR(
        ebsd_restore::orientation_angle(
            {0.0, 0.0, 0.0},
            {1.0, 0.0, 0.0}
        ),
        0.0,
        1e-7
    );
}

TEST(Rotation, KnownAngles) {
    const double pi = std::acos(-1.0);

    EXPECT_NEAR(
        ebsd_restore::orientation_angle(
            {0.0, 0.0, 0.0},
            {0.25, 0.0, 0.0}
        ),
        pi / 2.0,
        1e-12
    );

    EXPECT_NEAR(
        ebsd_restore::orientation_angle(
            {0.0, 0.0, 0.0},
            {0.5, 0.0, 0.0}
        ),
        pi,
        1e-12
    );
}

TEST(Rotation, InvalidInputsAreRejected) {
    EXPECT_THROW(
        ebsd_restore::euler_to_rotation({-0.1, 0.0, 0.0}),
        std::invalid_argument
    );
    EXPECT_THROW(
        ebsd_restore::euler_to_rotation({0.0, 1.1, 0.0}),
        std::invalid_argument
    );

    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(
        ebsd_restore::euler_to_rotation({nan, 0.0, 0.0}),
        std::invalid_argument
    );
}
