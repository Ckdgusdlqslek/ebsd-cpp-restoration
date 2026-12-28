#pragma once

#include <opencv2/core.hpp>

namespace ebsd_restore {

// Navier-Stokes inpainting in rotation space (the notebook's ns_rotspace).
//
// Each pixel's orientation is converted to a rotation matrix; the nine matrix
// entries (each in [-1, 1]) are mapped to uint16 and inpainted one by one with
// cv::inpaint(INPAINT_NS, radius). Every hole pixel is then projected back to
// the nearest rotation (SVD with determinant correction, the same operation as
// a chordal mean of one matrix) and converted to normalized Euler with
// eps = 0.02. Known pixels are returned unchanged.
//
// damaged: 2D CV_64FC3 normalized Euler map; every pixel, including the hole
//          fill value, must be finite and in [0, 1].
// mask:    same-size CV_8UC1, strictly 0 or 1; 1 marks the hole. At least one
//          pixel must be known.
// radius:  inpainting radius in pixels, at least 1 (the notebook uses 3).
//
// Inpainting works on 16-bit quantized matrix entries, so the result agrees
// with an exact computation only to about 1e-4 (one quantization step).
//
// OpenCV before 4.10 inpaints wrongly where hole pixels are close to the top
// or left image border (opencv issue 25389; seen up to 5 pixels from the
// border). Results there differ from the notebook, which ran on a newer
// OpenCV, by up to about 5e-3.
cv::Mat inpaint_rotation_space_ns(
    const cv::Mat& damaged,
    const cv::Mat& mask,
    int radius = 3
);

}  // namespace ebsd_restore
