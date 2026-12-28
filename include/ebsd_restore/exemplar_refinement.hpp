#pragma once

#include <opencv2/core.hpp>
#include <cstddef>

namespace ebsd_restore {

struct ExemplarOptions {
    int patch_size = 5;                 // odd; the paper uses 5
    int search_radius = 20;             // Chebyshev radius; the paper uses 20
    std::size_t min_hole_pixels = 0;    // refine only if |hole| > this (T)
};

// Exemplar refinement, omega = 0 variant (paper: "Exemplar refinement").
//
// prediction: 2D CV_64FC3 normalized Euler map (the fused prediction already
//             composited with the intact pixels). All pixels must be finite
//             and in [0, 1] when refinement runs.
// mask:       same-size CV_8UC1, strictly 0 or 1; 1 marks the hole.
//
// Every hole pixel i copies the pixel s that minimizes the mean squared
// misorientation angle over the hole positions of the patch around i,
// comparing prediction(i + u) with prediction(s + u). Candidates s lie within
// the search radius, are known pixels, and have their whole patch known and
// inside the image. All hole pixels read the same input (one parallel pass).
// Ties go to the first candidate in row-major order.
//
// Hole pixels closer than patch_size / 2 to the image border are left
// unchanged (the paper does not specify border handling; this follows the
// notebook). If no candidate exists, the pixel keeps its predicted value. If
// the hole has at most min_hole_pixels pixels, a copy of the input is
// returned.
cv::Mat exemplar_refine(
    const cv::Mat& prediction,
    const cv::Mat& mask,
    const ExemplarOptions& options = ExemplarOptions()
);

}  // namespace ebsd_restore
