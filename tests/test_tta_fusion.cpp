#include "ebsd_restore/tta_fusion.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using ebsd_restore::fuse_rotated_predictions;

cv::Mat uniform_map(const cv::Vec3d& value, int rows = 2, int cols = 3) {
    return cv::Mat(rows, cols, CV_64FC3, cv::Scalar(value[0], value[1], value[2]));
}

cv::Mat full_mask(int rows = 2, int cols = 3) {
    return cv::Mat(rows, cols, CV_8UC1, cv::Scalar(1));
}

double circular_distance(double a, double b) {
    double d = std::fmod(std::abs(a - b), 1.0);
    return std::min(d, 1.0 - d);
}

}  // namespace

TEST(TtaFusion, SinglePredictionIsReturnedInHole) {
    const cv::Vec3d f(0.13, 0.41, 0.77);
    const auto result = fuse_rotated_predictions(
        {uniform_map(f)}, uniform_map(cv::Vec3d(0.9, 0.9, 0.9)), full_mask()
    );
    for (int y = 0; y < result.rows; ++y) {
        for (int x = 0; x < result.cols; ++x) {
            const auto& v = result.at<cv::Vec3d>(y, x);
            for (int c = 0; c < 3; ++c) {
                EXPECT_NEAR(v[c], f[c], 1e-12);
            }
        }
    }
}

TEST(TtaFusion, IdenticalPredictionsGiveSameOrientation) {
    const cv::Vec3d f(0.62, 0.33, 0.08);
    const auto p = uniform_map(f);
    const auto result = fuse_rotated_predictions(
        {p, p, p, p}, uniform_map(cv::Vec3d(0, 0, 0)), full_mask()
    );
    const auto& v = result.at<cv::Vec3d>(1, 2);
    for (int c = 0; c < 3; ++c) {
        EXPECT_NEAR(v[c], f[c], 1e-12);
    }
}

TEST(TtaFusion, ObservedPixelsAreCopiedAndPredictionsThereIgnored) {
    const cv::Vec3d observed_value(0.25, 0.5, 0.75);
    auto observed = uniform_map(observed_value);
    auto mask = full_mask();
    mask.at<unsigned char>(0, 1) = 0;

    auto prediction = uniform_map(cv::Vec3d(0.3, 0.4, 0.5));
    prediction.at<cv::Vec3d>(0, 1) =
        cv::Vec3d(std::numeric_limits<double>::quiet_NaN(), 7.0, -3.0);

    const auto result = fuse_rotated_predictions({prediction}, observed, mask);
    const auto& v = result.at<cv::Vec3d>(0, 1);
    for (int c = 0; c < 3; ++c) {
        EXPECT_DOUBLE_EQ(v[c], observed_value[c]);
    }
}

TEST(TtaFusion, WrapAroundPredictionsFuseAcrossTheSeam) {
    // phi1 = 0.99 and 0.01 are 0.02 apart on the circle; the fused phi1 must
    // be near 0 (equivalently 1), not the arithmetic mean 0.5.
    const auto a = uniform_map(cv::Vec3d(0.99, 0.4, 0.3));
    const auto b = uniform_map(cv::Vec3d(0.01, 0.4, 0.3));
    const auto result = fuse_rotated_predictions(
        {a, b}, uniform_map(cv::Vec3d(0, 0, 0)), full_mask()
    );
    const auto& v = result.at<cv::Vec3d>(0, 0);
    EXPECT_LT(circular_distance(v[0], 0.0), 1e-9);
    EXPECT_NEAR(v[1], 0.4, 1e-9);
    EXPECT_NEAR(v[2], 0.3, 1e-9);
}

TEST(TtaFusion, EmptyHoleReturnsObserved) {
    const auto observed = uniform_map(cv::Vec3d(0.1, 0.2, 0.3));
    const cv::Mat mask(2, 3, CV_8UC1, cv::Scalar(0));
    const auto result = fuse_rotated_predictions(
        {uniform_map(cv::Vec3d(0.5, 0.5, 0.5))}, observed, mask
    );
    EXPECT_EQ(cv::countNonZero(result.reshape(1) != observed.reshape(1)), 0);
}

TEST(TtaFusion, InvalidInputsAreRejected) {
    const auto observed = uniform_map(cv::Vec3d(0.1, 0.2, 0.3));
    const auto p = uniform_map(cv::Vec3d(0.5, 0.5, 0.5));

    EXPECT_THROW(
        fuse_rotated_predictions({}, observed, full_mask()),
        std::invalid_argument
    );
    EXPECT_THROW(
        fuse_rotated_predictions({uniform_map(cv::Vec3d(0, 0, 0), 3, 3)},
                                 observed, full_mask()),
        std::invalid_argument
    );
    EXPECT_THROW(
        fuse_rotated_predictions(
            {cv::Mat(2, 3, CV_32FC3, cv::Scalar(0, 0, 0))}, observed,
            full_mask()
        ),
        std::invalid_argument
    );
    EXPECT_THROW(
        fuse_rotated_predictions(
            {p}, observed, cv::Mat(2, 3, CV_8UC1, cv::Scalar(255))
        ),
        std::invalid_argument
    );
    EXPECT_THROW(
        fuse_rotated_predictions(
            {uniform_map(cv::Vec3d(1.5, 0.5, 0.5))}, observed, full_mask()
        ),
        std::invalid_argument
    );
}
