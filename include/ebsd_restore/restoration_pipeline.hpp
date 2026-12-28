#pragma once

#include "ebsd_restore/exemplar_refinement.hpp"
#include "ebsd_restore/network_runner.hpp"

#include <opencv2/core.hpp>

#include <cstddef>

namespace ebsd_restore {

struct PipelineOptions {
    // Number of distinct 90-degree rotations used for test-time augmentation
    // (1 to 4). The notebook's n_rot = 8 repeats the same four rotations, which
    // gives the same chordal mean as 4.
    int rotations = 4;

    // Gimbal-lock threshold of the rotation-to-Euler conversion.
    double gimbal_eps = 0.02;

    // Exemplar refinement after the fusion. exemplar.min_hole_pixels is the
    // notebook's threshold: holes of 300 pixels or fewer are not refined.
    bool refine = true;
    ExemplarOptions exemplar = make_default_exemplar_options();

    static ExemplarOptions make_default_exemplar_options() {
        ExemplarOptions options;
        options.min_hole_pixels = 300;
        return options;
    }
};

struct PipelineResult {
    // After test-time augmentation and restoring the known pixels.
    cv::Mat fused;
    // After exemplar refinement (a copy of `fused` when refinement is off or
    // the hole is not larger than the threshold).
    cv::Mat refined;
};

// The notebook's inference for one map ("infer_ours"): the network runs on
// `rotations` quarter-turn versions of the input, every prediction is rotated
// back, the predictions are fused by the chordal mean at the hole pixels, the
// known pixels are copied from `damaged`, and large holes are refined.
//
// damaged: 2D CV_64FC3 normalized Euler map (hole pixels hold any valid fill).
// mask:    same-size CV_8UC1, strictly 0 or 1; 1 marks the hole.
// Height and width must be multiples of 16.
PipelineResult restore(
    NetworkRunner& network,
    const cv::Mat& damaged,
    const cv::Mat& mask,
    const PipelineOptions& options = PipelineOptions()
);

}  // namespace ebsd_restore
