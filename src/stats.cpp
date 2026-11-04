#include "ebsd_restore/stats.hpp"

#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <vector>

namespace ebsd_restore {

ImageStats compute_stats(const cv::Mat& image) {
    if (image.empty()) {
        throw std::invalid_argument("Input image is empty.");
    }

    if (image.depth() != CV_8U) {
        throw std::invalid_argument("Only 8-bit images are supported.");
    }

    if (image.channels() != 1 && image.channels() != 3) {
        throw std::invalid_argument(
            "Only 1-channel grayscale and 3-channel BGR images are supported."
        );
    }

    ImageStats result;
    result.width = image.cols;
    result.height = image.rows;
    result.channels = image.channels();

    std::vector<cv::Mat> planes;
    cv::split(image, planes);

    for (const auto& plane : planes) {
        ChannelStats channel;
        cv::minMaxLoc(plane, &channel.minimum, &channel.maximum);

        cv::Scalar mean;
        cv::Scalar deviation;
        cv::meanStdDev(plane, mean, deviation);

        channel.mean = mean[0];
        channel.standard_deviation = deviation[0];
        result.channel_stats.push_back(channel);
    }

    cv::Mat gray;
    if (image.channels() == 1) {
        gray = image;
    } else {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    }

    cv::Mat gx;
    cv::Mat gy;
    cv::Sobel(
        gray, gx, CV_64F, 1, 0,
        3, 1.0, 0.0, cv::BORDER_REFLECT_101
    );
    cv::Sobel(
        gray, gy, CV_64F, 0, 1,
        3, 1.0, 0.0, cv::BORDER_REFLECT_101
    );

    const cv::Mat squared_gradient = gx.mul(gx) + gy.mul(gy);
    result.gradient_energy = cv::mean(squared_gradient)[0];

    return result;
}

}  // namespace ebsd_restore
