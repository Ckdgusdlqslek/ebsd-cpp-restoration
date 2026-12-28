#include "ebsd_restore/network_input.hpp"

#include <opencv2/imgproc.hpp>

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace ebsd_restore {

namespace {

void validate_mask(const cv::Mat& mask) {
    if (mask.empty() || mask.dims != 2) {
        throw std::invalid_argument("Mask must be a non-empty 2D image.");
    }
    if (mask.type() != CV_8UC1) {
        throw std::invalid_argument("Mask must have type CV_8UC1.");
    }
    for (int y = 0; y < mask.rows; ++y) {
        const auto* row = mask.ptr<unsigned char>(y);
        for (int x = 0; x < mask.cols; ++x) {
            if (row[x] != 0 && row[x] != 1) {
                throw std::invalid_argument("Mask values must be strictly 0 or 1.");
            }
        }
    }
}

}  // namespace

cv::Mat make_soft_mask(const cv::Mat& mask) {
    validate_mask(mask);

    cv::Mat soft;
    mask.convertTo(soft, CV_32F);
    for (int pass = 0; pass < 3; ++pass) {
        cv::Mat smoothed;
        cv::blur(soft, smoothed, cv::Size(5, 5), cv::Point(-1, -1), cv::BORDER_CONSTANT);
        soft = smoothed;
    }
    return soft;
}

std::vector<float> pack_network_input(const cv::Mat& damaged, const cv::Mat& mask) {
    if (damaged.empty() || damaged.dims != 2) {
        throw std::invalid_argument("Damaged map must be a non-empty 2D image.");
    }
    if (damaged.type() != CV_64FC3) {
        throw std::invalid_argument("Damaged map must have type CV_64FC3.");
    }
    if (damaged.size() != mask.size()) {
        throw std::invalid_argument("Damaged map and mask sizes differ.");
    }

    const cv::Mat soft = make_soft_mask(mask);

    const int rows = damaged.rows;
    const int cols = damaged.cols;
    const std::size_t plane = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    std::vector<float> data(5 * plane);

    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            const std::size_t index = static_cast<std::size_t>(y) * cols + x;
            const auto& v = damaged.at<cv::Vec3d>(y, x);
            for (int c = 0; c < 3; ++c) {
                if (!std::isfinite(v[c])) {
                    throw std::invalid_argument("Damaged map values must be finite.");
                }
                data[static_cast<std::size_t>(c) * plane + index] = static_cast<float>(v[c]);
            }
            data[3 * plane + index] = static_cast<float>(mask.at<unsigned char>(y, x));
            data[4 * plane + index] = soft.at<float>(y, x);
        }
    }
    return data;
}

}  // namespace ebsd_restore
