#pragma once

#include <opencv2/core.hpp>
#include <cstddef>

namespace ebsd_restore {

enum class ExemplarRule {
    // Paper's exemplar equation: mean squared misorientation angle over the
    // hole positions of the query patch; the source's whole patch is known.
    // This is the notebook's CPU version (Cell 13).
    kMisorientationHoleOnly = 0,

    // Notebook GPU version (Cells 23/24, Jacobi update): sum of squared
    // differences of the three normalized Euler channels over the whole
    // patch (known and hole positions of the query), no angle wrap. The
    // source only needs a known centre pixel; its patch may contain hole
    // pixels (their predicted values are used).
    kEuclideanPatch = 1,
};

struct ExemplarOptions {
    int patch_size = 5;                 // odd; the paper uses 5
    int search_radius = 20;             // Chebyshev radius; the paper uses 20
    std::size_t min_hole_pixels = 0;    // refine only if |hole| > this (T)
    ExemplarRule rule = ExemplarRule::kMisorientationHoleOnly;
};

// Exemplar refinement, omega = 0 variant.
//
// prediction: 2D CV_64FC3 normalized Euler map (the fused prediction already
//             composited with the intact pixels). For the misorientation rule
//             every pixel must be finite and in [0, 1]; for the Euclidean
//             rule it must be finite.
// mask:       same-size CV_8UC1, strictly 0 or 1; 1 marks the hole.
//
// Every hole pixel copies the best-matching candidate pixel s within the
// search radius (patch distance defined by `rule`). All hole pixels read the
// same input (one parallel pass). Ties go to the first candidate in
// row-major order.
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
