#include "ebsd_restore/network_input.hpp"
#include "ebsd_restore/network_runner.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

double read_double(std::istream& in) {
    std::string text;
    if (!(in >> text)) {
        throw std::invalid_argument("Unexpected end of input.");
    }
    std::size_t consumed = 0;
    const double value = std::stod(text, &consumed);
    if (consumed != text.size()) {
        throw std::invalid_argument("Invalid numeric input.");
    }
    return value;
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: network_check model.onnx input.txt\n"
                  << "Format: rows cols, then rows*cols lines of:\n"
                  << "d1 d2 d3 mask soft o1 o2 o3 (row-major; o = reference output).\n";
        return 2;
    }

    try {
        std::ifstream in(argv[2]);
        if (!in) {
            throw std::runtime_error("Cannot open input file.");
        }
        const int rows = static_cast<int>(read_double(in));
        const int cols = static_cast<int>(read_double(in));
        if (rows <= 0 || cols <= 0) {
            throw std::invalid_argument("rows and cols must be positive.");
        }
        const std::size_t plane = static_cast<std::size_t>(rows) * cols;

        std::vector<float> fixture_input(5 * plane);
        std::vector<float> reference(3 * plane);
        cv::Mat damaged(rows, cols, CV_64FC3);
        cv::Mat mask(rows, cols, CV_8UC1);
        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < cols; ++x) {
                const std::size_t index = static_cast<std::size_t>(y) * cols + x;
                auto& v = damaged.at<cv::Vec3d>(y, x);
                for (int c = 0; c < 3; ++c) {
                    v[c] = read_double(in);
                    fixture_input[c * plane + index] = static_cast<float>(v[c]);
                }
                const double m = read_double(in);
                mask.at<unsigned char>(y, x) = static_cast<unsigned char>(m);
                fixture_input[3 * plane + index] = static_cast<float>(m);
                fixture_input[4 * plane + index] = static_cast<float>(read_double(in));
                for (int c = 0; c < 3; ++c) {
                    reference[c * plane + index] = static_cast<float>(read_double(in));
                }
            }
        }

        ebsd_restore::NetworkRunner runner(argv[1]);

        // (a) the fixture's own input tensor.
        const std::vector<float> output = runner.run(fixture_input, 1, rows, cols);
        double diff_fixture = 0.0;
        for (std::size_t i = 0; i < reference.size(); ++i) {
            diff_fixture = std::max(
                diff_fixture, std::fabs(static_cast<double>(output[i]) - reference[i])
            );
        }

        // (b) the input built by this repository from damaged map and mask.
        const cv::Mat predicted = runner.predict(damaged, mask);
        double diff_own = 0.0;
        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < cols; ++x) {
                const std::size_t index = static_cast<std::size_t>(y) * cols + x;
                const auto& p = predicted.at<cv::Vec3d>(y, x);
                for (int c = 0; c < 3; ++c) {
                    diff_own = std::max(diff_own, std::fabs(p[c] - reference[c * plane + index]));
                }
            }
        }

        std::cout << std::setprecision(9) << "fixture_input_max_diff " << diff_fixture << '\n'
                  << "own_input_max_diff " << diff_own << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
