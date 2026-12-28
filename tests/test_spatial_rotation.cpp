#include "ebsd_restore/spatial_rotation.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <stdexcept>
#include <vector>

namespace {

using ebsd_restore::rotate_quarter_turns;

cv::Mat two_by_three() {
    cv::Mat m(2, 3, CV_8UC1);
    const unsigned char values[2][3] = {{1, 2, 3}, {4, 5, 6}};
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 3; ++x) {
            m.at<unsigned char>(y, x) = values[y][x];
        }
    }
    return m;
}

void expect_matrix(const cv::Mat& got, const std::vector<std::vector<int>>& want) {
    ASSERT_EQ(got.rows, static_cast<int>(want.size()));
    ASSERT_EQ(got.cols, static_cast<int>(want[0].size()));
    for (int y = 0; y < got.rows; ++y) {
        for (int x = 0; x < got.cols; ++x) {
            EXPECT_EQ(static_cast<int>(got.at<unsigned char>(y, x)), want[y][x])
                << "at " << y << "," << x;
        }
    }
}

}  // namespace

TEST(SpatialRotation, MatchesNumpyRot90OnAnAsymmetricMatrix) {
    const cv::Mat m = two_by_three();
    expect_matrix(rotate_quarter_turns(m, 0), {{1, 2, 3}, {4, 5, 6}});
    expect_matrix(rotate_quarter_turns(m, 1), {{3, 6}, {2, 5}, {1, 4}});
    expect_matrix(rotate_quarter_turns(m, 2), {{6, 5, 4}, {3, 2, 1}});
    expect_matrix(rotate_quarter_turns(m, 3), {{4, 1}, {5, 2}, {6, 3}});
}

TEST(SpatialRotation, TurnsAreReducedModuloFour) {
    const cv::Mat m = two_by_three();
    EXPECT_EQ(cv::norm(rotate_quarter_turns(m, 4), m, cv::NORM_INF), 0.0);
    EXPECT_EQ(cv::norm(rotate_quarter_turns(m, -1), rotate_quarter_turns(m, 3), cv::NORM_INF), 0.0);
    EXPECT_EQ(cv::norm(rotate_quarter_turns(m, 7), rotate_quarter_turns(m, 3), cv::NORM_INF), 0.0);
}

TEST(SpatialRotation, RotatingBackRestoresTheImage) {
    cv::Mat m(5, 7, CV_64FC3);
    for (int y = 0; y < m.rows; ++y) {
        for (int x = 0; x < m.cols; ++x) {
            m.at<cv::Vec3d>(y, x) = cv::Vec3d(0.01 * y, 0.02 * x, 0.5 + 0.001 * x * y);
        }
    }
    for (int k = 0; k < 4; ++k) {
        const cv::Mat rotated = rotate_quarter_turns(m, k);
        EXPECT_EQ(rotated.type(), m.type());
        EXPECT_EQ(cv::norm(rotate_quarter_turns(rotated, -k), m, cv::NORM_INF), 0.0);
    }
}

TEST(SpatialRotation, ThreeChannelPixelsStayTogether) {
    cv::Mat m(2, 3, CV_64FC3);
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 3; ++x) {
            m.at<cv::Vec3d>(y, x) = cv::Vec3d(y, x, 10 * y + x);
        }
    }
    const cv::Mat rotated = rotate_quarter_turns(m, 1);
    ASSERT_EQ(rotated.rows, 3);
    ASSERT_EQ(rotated.cols, 2);
    // numpy.rot90: rotated[i][j] = m[j][cols - 1 - i]
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 2; ++j) {
            EXPECT_EQ(rotated.at<cv::Vec3d>(i, j), m.at<cv::Vec3d>(j, 2 - i));
        }
    }
    EXPECT_THROW(rotate_quarter_turns(cv::Mat(), 1), std::invalid_argument);
}
