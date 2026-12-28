#include "ebsd_restore/network_runner.hpp"

#include "ebsd_restore/network_input.hpp"

#include <onnxruntime_cxx_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace ebsd_restore {

struct NetworkRunner::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "ebsd_restore"};
    Ort::SessionOptions options;
    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::string input_name;
    std::string output_name;
};

NetworkRunner::NetworkRunner(const std::string& model_path, int intra_op_threads)
    : impl_(new Impl()) {
    if (intra_op_threads < 0) {
        throw std::invalid_argument("intra_op_threads must not be negative.");
    }
    if (intra_op_threads > 0) {
        impl_->options.SetIntraOpNumThreads(intra_op_threads);
    }
    impl_->options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    impl_->session = std::make_unique<Ort::Session>(
        impl_->env, model_path.c_str(), impl_->options
    );

    Ort::AllocatorWithDefaultOptions allocator;
    if (impl_->session->GetInputCount() != 1 || impl_->session->GetOutputCount() < 1) {
        throw std::runtime_error("Unexpected model: expected one input and an output.");
    }
    impl_->input_name = impl_->session->GetInputNameAllocated(0, allocator).get();
    impl_->output_name = impl_->session->GetOutputNameAllocated(0, allocator).get();
}

NetworkRunner::~NetworkRunner() = default;

std::vector<float> NetworkRunner::run(
    const std::vector<float>& input, int batch, int height, int width
) {
    if (batch < 1 || height < 16 || width < 16 || height % 16 != 0 || width % 16 != 0) {
        throw std::invalid_argument(
            "batch must be at least 1; height and width must be multiples of 16."
        );
    }
    const std::size_t plane = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
    const std::size_t expected = static_cast<std::size_t>(batch) * 5 * plane;
    if (input.size() != expected) {
        throw std::invalid_argument("Input size does not match batch * 5 * height * width.");
    }

    const std::array<std::int64_t, 4> shape = {batch, 5, height, width};
    Ort::Value tensor = Ort::Value::CreateTensor<float>(
        impl_->memory,
        const_cast<float*>(input.data()),
        input.size(),
        shape.data(),
        shape.size()
    );

    const char* input_names[] = {impl_->input_name.c_str()};
    const char* output_names[] = {impl_->output_name.c_str()};
    auto outputs = impl_->session->Run(
        Ort::RunOptions{nullptr}, input_names, &tensor, 1, output_names, 1
    );

    const std::size_t count = outputs[0].GetTensorTypeAndShapeInfo().GetElementCount();
    if (count != static_cast<std::size_t>(batch) * 3 * plane) {
        throw std::runtime_error("Unexpected output size from the network.");
    }
    const float* data = outputs[0].GetTensorData<float>();
    return std::vector<float>(data, data + count);
}

cv::Mat NetworkRunner::predict(const cv::Mat& damaged, const cv::Mat& mask) {
    const std::vector<float> input = pack_network_input(damaged, mask);
    const int rows = damaged.rows;
    const int cols = damaged.cols;
    const std::vector<float> output = run(input, 1, rows, cols);

    const std::size_t plane = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    cv::Mat result(rows, cols, CV_64FC3);
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            const std::size_t index = static_cast<std::size_t>(y) * cols + x;
            result.at<cv::Vec3d>(y, x) = cv::Vec3d(
                output[index], output[plane + index], output[2 * plane + index]
            );
        }
    }
    return result;
}

}  // namespace ebsd_restore
