#pragma once

#include <opencv2/core.hpp>

#include <vector>

namespace ebsd_restore {

// Soft mask used as the fifth network input channel (notebook soft_mask_of):
// the hole mask smoothed three times with a 5x5 box filter, stride 1, zero
// padding at the image border, divided by 25 (torch avg_pool2d with the
// default count_include_pad = true).
//
// mask: 2D CV_8UC1, strictly 0 or 1; 1 marks the hole.
// Returns a CV_32FC1 map with values in [0, 1].
cv::Mat make_soft_mask(const cv::Mat& mask);

// Network input tensor as the notebook builds it: channels
// [damaged Euler (3), hole mask (1), soft mask (1)], layout NCHW with batch 1,
// float32, so the vector has 5 * rows * cols entries.
//
// damaged: 2D CV_64FC3 normalized Euler map; every value must be finite.
// mask:    same-size CV_8UC1, strictly 0 or 1.
std::vector<float> pack_network_input(const cv::Mat& damaged, const cv::Mat& mask);

}  // namespace ebsd_restore
