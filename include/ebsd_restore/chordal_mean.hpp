#pragma once

#include <opencv2/core.hpp>
#include <vector>

namespace ebsd_restore {

// Chordal L2 mean of rotation matrices: the rotation closest (Frobenius
// norm) to the arithmetic mean of the inputs, via SVD re-projection with a
// determinant correction (Markley et al. 2007).
//
// Every entry must be finite; the list must not be empty. Inputs are
// expected to be rotations that roughly agree. If the singular values of the
// mean are nearly repeated (for example, widely spread inputs), the result is
// not well determined. Always returns a proper rotation (det = +1).
cv::Matx33d chordal_mean(const std::vector<cv::Matx33d>& rotations);

}  // namespace ebsd_restore
