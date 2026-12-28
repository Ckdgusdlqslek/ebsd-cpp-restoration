#include "ebsd_restore/rotation_space_ns.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {

using ebsd_restore::inpaint_rotation_space_ns;

double circular_distance(double a, double b) {
    const double d = std::fabs(a - b);
    return std::min(d, 1.0 - d);
}

cv::Mat filled_map(int rows, int cols, const cv::Vec3d& value) {
    return cv::Mat(rows, cols, CV_64FC3, cv::Scalar(value[0], value[1], value[2]));
}

}  // namespace

TEST(RotationSpaceNs, UniformOrientationIsReproduced) {
    const cv::Vec3d orientation(0.30, 0.40, 0.60);
    cv::Mat damaged = filled_map(24, 24, orientation);
    cv::Mat mask(24, 24, CV_8UC1, cv::Scalar(0));
    for (int y = 10; y < 13; ++y) {
        for (int x = 10; x < 13; ++x) {
            mask.at<unsigned char>(y, x) = 1;
            damaged.at<cv::Vec3d>(y, x) = cv::Vec3d(0.5, 0.5, 0.5);
        }
    }

    const cv::Mat result = inpaint_rotation_space_ns(damaged, mask);

    for (int y = 10; y < 13; ++y) {
        for (int x = 10; x < 13; ++x) {
            const auto& v = result.at<cv::Vec3d>(y, x);
            for (int c = 0; c < 3; ++c) {
                EXPECT_NEAR(v[c], orientation[c], 1e-4);
            }
        }
    }
}

TEST(RotationSpaceNs, KnownPixelsAreUnchanged) {
    cv::Mat damaged = filled_map(20, 20, cv::Vec3d(0.2, 0.5, 0.7));
    for (int y = 0; y < 20; ++y) {
        for (int x = 10; x < 20; ++x) {
            damaged.at<cv::Vec3d>(y, x) = cv::Vec3d(0.6, 0.3, 0.1);
        }
    }
    cv::Mat mask(20, 20, CV_8UC1, cv::Scalar(0));
    mask(cv::Rect(8, 8, 4, 4)).setTo(1);

    const cv::Mat result = inpaint_rotation_space_ns(damaged, mask);

    for (int y = 0; y < 20; ++y) {
        for (int x = 0; x < 20; ++x) {
            if (mask.at<unsigned char>(y, x) == 0) {
                EXPECT_EQ(result.at<cv::Vec3d>(y, x), damaged.at<cv::Vec3d>(y, x));
            }
        }
    }
}

TEST(RotationSpaceNs, EmptyHoleReturnsCopy) {
    const cv::Mat damaged = filled_map(12, 12, cv::Vec3d(0.2, 0.5, 0.7));
    const cv::Mat mask(12, 12, CV_8UC1, cv::Scalar(0));

    const cv::Mat result = inpaint_rotation_space_ns(damaged, mask);

    EXPECT_EQ(cv::norm(result, damaged, cv::NORM_INF), 0.0);
    EXPECT_NE(result.data, damaged.data);
}

TEST(RotationSpaceNs, InterpolatesAcrossTheEulerSeam) {
    // phi1 = 0.98 on the left and 0.02 on the right are 14.4 degrees apart in
    // rotation space. Rotation-space inpainting fills the hole with phi1 close
    // to 0 (equivalently 1); per-channel inpainting would give about 0.5.
    cv::Mat damaged(24, 24, CV_64FC3);
    for (int y = 0; y < 24; ++y) {
        for (int x = 0; x < 24; ++x) {
            damaged.at<cv::Vec3d>(y, x) =
                x < 12 ? cv::Vec3d(0.98, 0.40, 0.30) : cv::Vec3d(0.02, 0.40, 0.30);
        }
    }
    cv::Mat mask(24, 24, CV_8UC1, cv::Scalar(0));
    for (int y = 10; y < 14; ++y) {
        for (int x = 10; x < 14; ++x) {
            mask.at<unsigned char>(y, x) = 1;
            damaged.at<cv::Vec3d>(y, x) = cv::Vec3d(0.5, 0.5, 0.5);
        }
    }

    const cv::Mat result = inpaint_rotation_space_ns(damaged, mask);

    for (int y = 10; y < 14; ++y) {
        for (int x = 10; x < 14; ++x) {
            const auto& v = result.at<cv::Vec3d>(y, x);
            EXPECT_LT(circular_distance(v[0], 0.0), 0.03);
            EXPECT_NEAR(v[1], 0.40, 1e-3);
            EXPECT_NEAR(v[2], 0.30, 1e-3);
        }
    }
}

TEST(RotationSpaceNs, InvalidInputsAreRejected) {
    const cv::Mat damaged = filled_map(12, 12, cv::Vec3d(0.2, 0.5, 0.7));
    cv::Mat mask(12, 12, CV_8UC1, cv::Scalar(0));
    mask.at<unsigned char>(5, 5) = 1;

    EXPECT_THROW(inpaint_rotation_space_ns(cv::Mat(), mask), std::invalid_argument);
    EXPECT_THROW(
        inpaint_rotation_space_ns(cv::Mat(12, 12, CV_32FC3, cv::Scalar(0.5, 0.5, 0.5)), mask),
        std::invalid_argument);
    EXPECT_THROW(
        inpaint_rotation_space_ns(damaged, cv::Mat(12, 12, CV_8UC3, cv::Scalar(0, 0, 0))),
        std::invalid_argument);
    EXPECT_THROW(
        inpaint_rotation_space_ns(damaged, cv::Mat(10, 12, CV_8UC1, cv::Scalar(0))),
        std::invalid_argument);
    EXPECT_THROW(inpaint_rotation_space_ns(damaged, mask, 0), std::invalid_argument);

    cv::Mat mask255 = mask.clone();
    mask255.at<unsigned char>(5, 5) = 255;
    EXPECT_THROW(inpaint_rotation_space_ns(damaged, mask255), std::invalid_argument);

    const cv::Mat all_holes(12, 12, CV_8UC1, cv::Scalar(1));
    EXPECT_THROW(inpaint_rotation_space_ns(damaged, all_holes), std::invalid_argument);

    cv::Mat out_of_range = damaged.clone();
    out_of_range.at<cv::Vec3d>(0, 0)[1] = 1.5;
    EXPECT_THROW(inpaint_rotation_space_ns(out_of_range, mask), std::invalid_argument);

    cv::Mat not_finite = damaged.clone();
    not_finite.at<cv::Vec3d>(0, 0)[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(inpaint_rotation_space_ns(not_finite, mask), std::invalid_argument);
}
