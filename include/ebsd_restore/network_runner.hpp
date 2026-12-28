#pragma once

#include <opencv2/core.hpp>

#include <memory>
#include <string>
#include <vector>

namespace ebsd_restore {

// Runs the exported inpainting network (ONNX) with ONNX Runtime on the CPU.
//
// The model takes an NCHW float32 tensor with 5 channels (see
// pack_network_input) and returns an NCHW float32 tensor with 3 channels:
// the sigmoid-bounded normalized Euler map. Height and width must be
// multiples of 16 (four 2x2 poolings). If the model uses external weights,
// the .onnx.data file must sit next to the .onnx file.
class NetworkRunner {
public:
    // intra_op_threads = 0 lets ONNX Runtime choose.
    explicit NetworkRunner(const std::string& model_path, int intra_op_threads = 0);
    ~NetworkRunner();

    NetworkRunner(const NetworkRunner&) = delete;
    NetworkRunner& operator=(const NetworkRunner&) = delete;

    // input: batch * 5 * height * width floats (NCHW).
    // Returns batch * 3 * height * width floats (NCHW).
    std::vector<float> run(
        const std::vector<float>& input, int batch, int height, int width
    );

    // Builds the input from the damaged map and the hole mask and returns the
    // raw network prediction as a CV_64FC3 normalized Euler map. The result is
    // not composited with the known pixels.
    cv::Mat predict(const cv::Mat& damaged, const cv::Mat& mask);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ebsd_restore
