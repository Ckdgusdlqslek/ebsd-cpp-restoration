#pragma once

#include <opencv2/core.hpp>
#include <vector>

namespace ebsd_restore {

// Test-time-augmentation fusion on SO(3) (paper: "Rotation fusion").
//
// predictions: K >= 1 maps, 2D CV_64FC3 normalized Euler, already rotated
//              back to the input frame. Only hole pixels are inspected.
// observed:    same-size CV_64FC3 map; copied unchanged where mask == 0.
// mask:        same-size CV_8UC1, strictly 0 or 1; 1 marks the hole.
// eps:         gimbal-lock threshold of rotation_to_euler (default 0.02).
//
// At every hole pixel the K predictions are converted to rotation matrices,
// fused by the chordal L2 mean, and converted back to normalized Euler. An
// empty hole is allowed and returns a copy of `observed`.
cv::Mat fuse_rotated_predictions(
    const std::vector<cv::Mat>& predictions,
    const cv::Mat& observed,
    const cv::Mat& mask,
    double eps = 0.02
);

}  // namespace ebsd_restore
