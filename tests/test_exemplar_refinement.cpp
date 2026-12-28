#include "ebsd_restore/exemplar_refinement.hpp"
#include "ebsd_restore/rotation.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <algorithm>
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

TEST(ExemplarRefineEuclidean, SourcePatchMayContainHolePixels) {
    // 7x7 map with a single hole pixel in the middle: every candidate centre
    // has a patch that covers the hole. The misorientation rule needs a fully
    // known source patch and keeps the prediction; the Euclidean rule copies
    // a known neighbouring pixel.
    cv::Mat prediction(7, 7, CV_64FC3);
    for (int y = 0; y < 7; ++y) {
        for (int x = 0; x < 7; ++x) {
            prediction.at<cv::Vec3d>(y, x) = cv::Vec3d(
                0.05 + 0.11 * y, 0.10 + 0.07 * x, 0.90 - 0.06 * (x + y));
        }
    }
    cv::Mat mask(7, 7, CV_8UC1, cv::Scalar(0));
    mask.at<unsigned char>(3, 3) = 1;
    const cv::Vec3d original = prediction.at<cv::Vec3d>(3, 3);

    const auto paper = exemplar_refine(prediction, mask);
    EXPECT_EQ(paper.at<cv::Vec3d>(3, 3), original);

    ExemplarOptions options;
    options.rule = ebsd_restore::ExemplarRule::kEuclideanPatch;
    const auto gpu_rule = exemplar_refine(prediction, mask, options);
    EXPECT_NE(gpu_rule.at<cv::Vec3d>(3, 3), original);
}

TEST(ExemplarRefineEuclidean, MatchesBruteForceReference) {
    const int rows = 16;
    const int cols = 14;
    const int pad = 2;
    const int radius = 6;

    cv::Mat prediction(rows, cols, CV_64FC3);
    cv::Mat mask(rows, cols, CV_8UC1, cv::Scalar(0));
    unsigned int state = 12345u;
    auto next = [&state]() {
        state = state * 1664525u + 1013904223u;
        return static_cast<double>(state >> 8) / static_cast<double>(1u << 24);
    };
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            prediction.at<cv::Vec3d>(y, x) = cv::Vec3d(next(), next(), next());
        }
    }
    for (int y = 6; y < 9; ++y) {
        for (int x = 5; x < 9; ++x) {
            mask.at<unsigned char>(y, x) = 1;
        }
    }

    ExemplarOptions options;
    options.search_radius = radius;
    options.rule = ebsd_restore::ExemplarRule::kEuclideanPatch;
    const auto result = exemplar_refine(prediction, mask, options);

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            const bool interior = i >= pad && i < rows - pad && j >= pad && j < cols - pad;
            if (mask.at<unsigned char>(i, j) == 0 || !interior) {
                EXPECT_EQ(result.at<cv::Vec3d>(i, j), prediction.at<cv::Vec3d>(i, j));
                continue;
            }
            double best = std::numeric_limits<double>::infinity();
            cv::Vec3d expected = prediction.at<cv::Vec3d>(i, j);
            for (int si = std::max(pad, i - radius); si < std::min(rows - pad, i + radius + 1); ++si) {
                for (int sj = std::max(pad, j - radius); sj < std::min(cols - pad, j + radius + 1); ++sj) {
                    if (mask.at<unsigned char>(si, sj) != 0) {
                        continue;
                    }
                    double dist = 0.0;
                    for (int a = -pad; a <= pad; ++a) {
                        for (int b = -pad; b <= pad; ++b) {
                            const cv::Vec3d d = prediction.at<cv::Vec3d>(i + a, j + b) -
                                                prediction.at<cv::Vec3d>(si + a, sj + b);
                            dist += d.dot(d);
                        }
                    }
                    if (dist < best) {
                        best = dist;
                        expected = prediction.at<cv::Vec3d>(si, sj);
                    }
                }
            }
            EXPECT_EQ(result.at<cv::Vec3d>(i, j), expected) << "pixel " << i << "," << j;
        }
    }
}

TEST(ExemplarRefineEuclidean, NonFiniteValueIsRejected) {
    cv::Mat prediction(9, 9, CV_64FC3, cv::Scalar(0.5, 0.5, 0.5));
    cv::Mat mask(9, 9, CV_8UC1, cv::Scalar(0));
    mask.at<unsigned char>(4, 4) = 1;
    prediction.at<cv::Vec3d>(0, 0)[1] = std::numeric_limits<double>::infinity();
    ExemplarOptions options;
    options.rule = ebsd_restore::ExemplarRule::kEuclideanPatch;
    EXPECT_THROW(exemplar_refine(prediction, mask, options), std::invalid_argument);
}
