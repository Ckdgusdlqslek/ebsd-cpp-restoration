#pragma once

#include <opencv2/core.hpp>

namespace ebsd_restore {

// Rotates a 2D image by `turns` quarter turns counterclockwise, exactly like
// numpy.rot90(image, turns) on the (row, column) axes and torch.rot90 with
// dims [2, 3] on an NCHW tensor. Negative turns rotate clockwise; turns are
// reduced modulo 4. Odd turns swap rows and columns. Pixel values are copied
// unchanged, so any element type and channel count works.
cv::Mat rotate_quarter_turns(const cv::Mat& image, int turns);

}  // namespace ebsd_restore
