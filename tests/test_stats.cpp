#include "ebsd_restore/stats.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <cmath>
#include <stdexcept>

TEST(ImageStats, ConstantGrayImage) {
    const cv::Mat image(4, 5, CV_8UC1, cv::Scalar(42));
    const auto stats = ebsd_restore::compute_stats(image);

    EXPECT_EQ(stats.width, 5);
    EXPECT_EQ(stats.height, 4);
    EXPECT_EQ(stats.channels, 1);

    ASSERT_EQ(stats.channel_stats.size(), 1U);
    EXPECT_DOUBLE_EQ(stats.channel_stats[0].minimum, 42.0);
    EXPECT_DOUBLE_EQ(stats.channel_stats[0].maximum, 42.0);
    EXPECT_DOUBLE_EQ(stats.channel_stats[0].mean, 42.0);
    EXPECT_DOUBLE_EQ(stats.channel_stats[0].standard_deviation, 0.0);
    EXPECT_DOUBLE_EQ(stats.gradient_energy, 0.0);
}

TEST(ImageStats, KnownPixelValues) {
    const cv::Mat image =
        (cv::Mat_<unsigned char>(2, 2) << 0, 2, 4, 6);
    const auto stats = ebsd_restore::compute_stats(image);

    ASSERT_EQ(stats.channel_stats.size(), 1U);
    EXPECT_DOUBLE_EQ(stats.channel_stats[0].minimum, 0.0);
    EXPECT_DOUBLE_EQ(stats.channel_stats[0].maximum, 6.0);
    EXPECT_DOUBLE_EQ(stats.channel_stats[0].mean, 3.0);
    EXPECT_NEAR(
        stats.channel_stats[0].standard_deviation,
        std::sqrt(5.0),
        1e-12
    );
}

TEST(ImageStats, ConstantColorChannels) {
    const cv::Mat image(4, 5, CV_8UC3, cv::Scalar(10, 20, 30));
    const auto stats = ebsd_restore::compute_stats(image);

    ASSERT_EQ(stats.channel_stats.size(), 3U);
    EXPECT_DOUBLE_EQ(stats.channel_stats[0].mean, 10.0);
    EXPECT_DOUBLE_EQ(stats.channel_stats[1].mean, 20.0);
    EXPECT_DOUBLE_EQ(stats.channel_stats[2].mean, 30.0);
    EXPECT_DOUBLE_EQ(stats.gradient_energy, 0.0);
}

TEST(ImageStats, EmptyImageIsRejected) {
    EXPECT_THROW(
        ebsd_restore::compute_stats(cv::Mat()),
        std::invalid_argument
    );
}

TEST(ImageStats, SixteenBitImageIsRejected) {
    const cv::Mat image(4, 5, CV_16UC1, cv::Scalar(1000));
    EXPECT_THROW(
        ebsd_restore::compute_stats(image),
        std::invalid_argument
    );
}

TEST(ImageStats, AlphaChannelImageIsRejected) {
    const cv::Mat image(4, 5, CV_8UC4, cv::Scalar(10, 20, 30, 255));
    EXPECT_THROW(
        ebsd_restore::compute_stats(image),
        std::invalid_argument
    );
}
