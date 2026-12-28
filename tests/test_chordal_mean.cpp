#include "ebsd_restore/chordal_mean.hpp"
#include "ebsd_restore/rotation.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using ebsd_restore::chordal_mean;
using ebsd_restore::euler_to_rotation;

void expect_close(const cv::Matx33d& a, const cv::Matx33d& b, double tol) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            EXPECT_NEAR(a(i, j), b(i, j), tol) << "entry " << i << "," << j;
        }
    }
}

void expect_proper_rotation(const cv::Matx33d& r) {
    expect_close(r * r.t(), cv::Matx33d::eye(), 1e-12);
    EXPECT_NEAR(cv::determinant(r), 1.0, 1e-12);
}

}  // namespace

TEST(ChordalMean, SingleRotationIsUnchanged) {
    const auto r = euler_to_rotation({0.13, 0.41, 0.77});
    expect_close(chordal_mean({r}), r, 1e-12);
}

TEST(ChordalMean, IdenticalRotationsGiveSameRotation) {
    const auto r = euler_to_rotation({0.62, 0.33, 0.08});
    expect_close(chordal_mean({r, r, r, r}), r, 1e-12);
}

TEST(ChordalMean, OppositeZTurnsGiveIdentity) {
    const double theta = 0.6;
    const double f = theta / (2.0 * std::acos(-1.0));
    const auto plus = euler_to_rotation({f, 0.0, 0.0});
    const auto minus = euler_to_rotation({1.0 - f, 0.0, 0.0});
    expect_close(chordal_mean({plus, minus}), cv::Matx33d::eye(), 1e-12);
}

TEST(ChordalMean, NearbyRotationsGiveProperRotation) {
    const std::vector<cv::Matx33d> rotations = {
        euler_to_rotation({0.30, 0.40, 0.50}),
        euler_to_rotation({0.31, 0.41, 0.49}),
        euler_to_rotation({0.29, 0.39, 0.51}),
        euler_to_rotation({0.30, 0.42, 0.50}),
    };
    expect_proper_rotation(chordal_mean(rotations));
}

TEST(ChordalMean, InputOrderDoesNotMatter) {
    const auto a = euler_to_rotation({0.30, 0.40, 0.50});
    const auto b = euler_to_rotation({0.32, 0.41, 0.48});
    const auto c = euler_to_rotation({0.28, 0.39, 0.52});
    expect_close(chordal_mean({a, b, c}), chordal_mean({c, a, b}), 1e-12);
}

TEST(ChordalMean, ImproperInputStillGivesProperRotation) {
    cv::Matx33d reflection = cv::Matx33d::eye();
    reflection(2, 2) = -1.0;
    expect_proper_rotation(chordal_mean({reflection}));
}

TEST(ChordalMean, EmptyListIsRejected) {
    EXPECT_THROW(chordal_mean({}), std::invalid_argument);
}

TEST(ChordalMean, NonFiniteEntryIsRejected) {
    auto r = euler_to_rotation({0.1, 0.2, 0.3});
    r(0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(chordal_mean({r}), std::invalid_argument);

    r(0, 0) = std::numeric_limits<double>::infinity();
    EXPECT_THROW(chordal_mean({r}), std::invalid_argument);
}
