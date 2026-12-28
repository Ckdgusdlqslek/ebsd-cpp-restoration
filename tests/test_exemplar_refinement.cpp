#include "ebsd_restore/exemplar_refinement.hpp"
#include "ebsd_restore/rotation.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <limits>
#include <stdexcept>

namespace {

using ebsd_restore::ExemplarOptions;
using ebsd_restore::exemplar_refine;
using ebsd_restore::orientation_angle;

const cv::Vec3d kA(0.10, 0.30, 0.20);
const cv::Vec3d kB(0.60, 0.50, 0.70);
const cv::Vec3d kC(0.80, 0.10, 0.40);  // value predicted inside the hole

// 21x21 map: columns 0-8 are A, columns 12-20 are B, the 3x3 hole in the
// middle holds C, and everything else around it is A.
struct Scene {
    cv::Mat prediction = cv::Mat(21, 21, CV_64FC3);
    cv::Mat mask = cv::Mat(21, 21, CV_8UC1, cv::Scalar(0));

    Scene() {
        for (int y = 0; y < 21; ++y) {
            for (int x = 0; x < 21; ++x) {
                prediction.at<cv::Vec3d>(y, x) = (x >= 12) ? kB : kA;
            }
        }
        for (int y = 9; y <= 11; ++y) {
            for (int x = 9; x <= 11; ++x) {
                mask.at<unsigned char>(y, x) = 1;
                prediction.at<cv::Vec3d>(y, x) = kC;
            }
        }
    }
};

double angle(const cv::Vec3d& a, const cv::Vec3d& b) {
    return orientation_angle({a[0], a[1], a[2]}, {b[0], b[1], b[2]});
}

}  // namespace

TEST(ExemplarRefine, HoleCopiesTheNearerOrientationZone) {
    Scene scene;
    const auto result = exemplar_refine(scene.prediction, scene.mask);

    const cv::Vec3d expected = angle(kC, kA) < angle(kC, kB) ? kA : kB;
    const auto& v = result.at<cv::Vec3d>(10, 10);
    for (int c = 0; c < 3; ++c) {
        EXPECT_DOUBLE_EQ(v[c], expected[c]);
    }
}

TEST(ExemplarRefine, KnownPixelsAreUnchanged) {
    Scene scene;
    const auto result = exemplar_refine(scene.prediction, scene.mask);
    for (int y = 0; y < 21; ++y) {
        for (int x = 0; x < 21; ++x) {
            if (scene.mask.at<unsigned char>(y, x) == 0) {
                EXPECT_EQ(result.at<cv::Vec3d>(y, x), scene.prediction.at<cv::Vec3d>(y, x));
            }
        }
    }
}

TEST(ExemplarRefine, EmptyHoleReturnsCopy) {
    Scene scene;
    scene.mask.setTo(0);
    const auto result = exemplar_refine(scene.prediction, scene.mask);
    EXPECT_EQ(cv::countNonZero(result.reshape(1) != scene.prediction.reshape(1)), 0);
}

TEST(ExemplarRefine, SmallHoleBelowThresholdIsLeftUntouched) {
    Scene scene;
    ExemplarOptions options;
    options.min_hole_pixels = 9;  // the hole has exactly 9 pixels: not > 9
    const auto result = exemplar_refine(scene.prediction, scene.mask, options);
    EXPECT_EQ(result.at<cv::Vec3d>(10, 10), kC);

    options.min_hole_pixels = 8;  // 9 > 8: refine
    const auto refined = exemplar_refine(scene.prediction, scene.mask, options);
    EXPECT_NE(refined.at<cv::Vec3d>(10, 10), kC);
}

TEST(ExemplarRefine, HolePixelNearTheBorderIsLeftUnchanged) {
    Scene scene;
    scene.mask.at<unsigned char>(0, 0) = 1;
    scene.prediction.at<cv::Vec3d>(0, 0) = kC;
    const auto result = exemplar_refine(scene.prediction, scene.mask);
    EXPECT_EQ(result.at<cv::Vec3d>(0, 0), kC);
}

TEST(ExemplarRefine, PixelWithoutValidSourceKeepsItsPrediction) {
    Scene scene;
    ExemplarOptions options;
    options.search_radius = 1;  // no source has a fully known patch this close
    const auto result = exemplar_refine(scene.prediction, scene.mask, options);
    EXPECT_EQ(result.at<cv::Vec3d>(10, 10), kC);
}

TEST(ExemplarRefine, InvalidInputsAreRejected) {
    Scene scene;
    ExemplarOptions even;
    even.patch_size = 4;
    EXPECT_THROW(exemplar_refine(scene.prediction, scene.mask, even),
                 std::invalid_argument);

    ExemplarOptions negative;
    negative.search_radius = -1;
    EXPECT_THROW(exemplar_refine(scene.prediction, scene.mask, negative),
                 std::invalid_argument);

    cv::Mat wrong_size(5, 5, CV_8UC1, cv::Scalar(0));
    EXPECT_THROW(exemplar_refine(scene.prediction, wrong_size), std::invalid_argument);

    cv::Mat mask255 = scene.mask.clone();
    mask255.at<unsigned char>(10, 10) = 255;
    EXPECT_THROW(exemplar_refine(scene.prediction, mask255), std::invalid_argument);

    cv::Mat wrong_type(21, 21, CV_32FC3, cv::Scalar(0, 0, 0));
    EXPECT_THROW(exemplar_refine(wrong_type, scene.mask), std::invalid_argument);

    cv::Mat with_nan = scene.prediction.clone();
    with_nan.at<cv::Vec3d>(2, 2)[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(exemplar_refine(with_nan, scene.mask), std::invalid_argument);
}
