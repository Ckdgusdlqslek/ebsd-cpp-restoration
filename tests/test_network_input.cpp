#include "ebsd_restore/network_input.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace {

using ebsd_restore::make_soft_mask;
using ebsd_restore::pack_network_input;

}  // namespace

TEST(NetworkInput, SoftMaskOfAnEmptyMaskIsZero) {
    const cv::Mat mask(16, 16, CV_8UC1, cv::Scalar(0));
    const cv::Mat soft = make_soft_mask(mask);
    ASSERT_EQ(soft.type(), CV_32FC1);
    EXPECT_EQ(cv::norm(soft, cv::NORM_INF), 0.0);
}

TEST(NetworkInput, SoftMaskOfAFullMaskFollowsTheZeroPaddedBoxFilter) {
    // Three 5x5 box passes with zero padding. The 1D profile at the border,
    // 0.408 at index 0 and 0.8 at index 2, multiplies in 2D; reference values
    // come from torch-style avg_pool2d (count_include_pad) applied three times.
    const cv::Mat mask(16, 16, CV_8UC1, cv::Scalar(1));
    const cv::Mat soft = make_soft_mask(mask);

    EXPECT_NEAR(soft.at<float>(8, 8), 1.0F, 1e-6);
    EXPECT_NEAR(soft.at<float>(0, 8), 0.408F, 1e-6);
    EXPECT_NEAR(soft.at<float>(0, 0), 0.166464F, 1e-6);
    EXPECT_NEAR(soft.at<float>(2, 2), 0.64F, 1e-6);
    EXPECT_NEAR(soft.at<float>(15, 15), soft.at<float>(0, 0), 1e-7);
}

TEST(NetworkInput, PackedTensorIsChannelFirstWithMaskAndSoftMaskLast) {
    const int rows = 6;
    const int cols = 4;
    cv::Mat damaged(rows, cols, CV_64FC3);
    cv::Mat mask(rows, cols, CV_8UC1, cv::Scalar(0));
    mask.at<unsigned char>(2, 1) = 1;
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            damaged.at<cv::Vec3d>(y, x) = cv::Vec3d(0.01 * y, 0.02 * x, 0.5 + 0.001 * y * x);
        }
    }

    const std::vector<float> tensor = pack_network_input(damaged, mask);
    const std::size_t plane = static_cast<std::size_t>(rows) * cols;
    ASSERT_EQ(tensor.size(), 5 * plane);

    const cv::Mat soft = make_soft_mask(mask);
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            const std::size_t index = static_cast<std::size_t>(y) * cols + x;
            const auto& v = damaged.at<cv::Vec3d>(y, x);
            EXPECT_FLOAT_EQ(tensor[0 * plane + index], static_cast<float>(v[0]));
            EXPECT_FLOAT_EQ(tensor[1 * plane + index], static_cast<float>(v[1]));
            EXPECT_FLOAT_EQ(tensor[2 * plane + index], static_cast<float>(v[2]));
            EXPECT_FLOAT_EQ(tensor[3 * plane + index], mask.at<unsigned char>(y, x));
            EXPECT_FLOAT_EQ(tensor[4 * plane + index], soft.at<float>(y, x));
        }
    }
}

TEST(NetworkInput, InvalidInputsAreRejected) {
    const cv::Mat damaged(8, 8, CV_64FC3, cv::Scalar(0.5, 0.5, 0.5));
    cv::Mat mask(8, 8, CV_8UC1, cv::Scalar(0));

    EXPECT_THROW(make_soft_mask(cv::Mat()), std::invalid_argument);
    EXPECT_THROW(make_soft_mask(cv::Mat(8, 8, CV_32FC1, cv::Scalar(0))), std::invalid_argument);

    cv::Mat mask255 = mask.clone();
    mask255.at<unsigned char>(3, 3) = 255;
    EXPECT_THROW(make_soft_mask(mask255), std::invalid_argument);
    EXPECT_THROW(pack_network_input(damaged, mask255), std::invalid_argument);

    EXPECT_THROW(
        pack_network_input(cv::Mat(8, 8, CV_32FC3, cv::Scalar(0.5, 0.5, 0.5)), mask),
        std::invalid_argument);
    EXPECT_THROW(pack_network_input(damaged, cv::Mat(8, 6, CV_8UC1, cv::Scalar(0))),
                 std::invalid_argument);

    cv::Mat not_finite = damaged.clone();
    not_finite.at<cv::Vec3d>(0, 0)[2] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(pack_network_input(not_finite, mask), std::invalid_argument);
}
