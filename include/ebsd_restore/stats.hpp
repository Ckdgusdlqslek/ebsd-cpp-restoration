#pragma once

#include <opencv2/core.hpp>
#include <vector>

namespace ebsd_restore {

struct ChannelStats {
    double minimum = 0.0;
    double maximum = 0.0;
    double mean = 0.0;
    double standard_deviation = 0.0;
};

struct ImageStats {
    int width = 0;
    int height = 0;
    int channels = 0;
    std::vector<ChannelStats> channel_stats;
    double gradient_energy = 0.0;
};

ImageStats compute_stats(const cv::Mat& image);

}  // namespace ebsd_restore
