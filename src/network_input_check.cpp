#include "ebsd_restore/network_input.hpp"

#include <cstddef>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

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
    if (argc != 2) {
        std::cerr << "Usage: network_input_check input.txt\n"
                  << "Format: rows cols, then rows*cols lines of: d1 d2 d3 mask\n"
                  << "(row-major). Prints the soft mask, one value per line.\n";
        return 2;
    }

    try {
        std::ifstream in(argv[1]);
        if (!in) {
            throw std::runtime_error("Cannot open input file.");
        }
        const int rows = static_cast<int>(read_double(in));
        const int cols = static_cast<int>(read_double(in));
        if (rows <= 0 || cols <= 0) {
            throw std::invalid_argument("rows and cols must be positive.");
        }

        cv::Mat damaged(rows, cols, CV_64FC3);
        cv::Mat mask(rows, cols, CV_8UC1);
        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < cols; ++x) {
                auto& v = damaged.at<cv::Vec3d>(y, x);
                for (int c = 0; c < 3; ++c) {
                    v[c] = read_double(in);
                }
                const int m = static_cast<int>(read_double(in));
                if (m < 0 || m > 255) {
                    throw std::invalid_argument("Mask token out of byte range.");
                }
                mask.at<unsigned char>(y, x) = static_cast<unsigned char>(m);
            }
        }

        // Go through pack_network_input so the whole input preparation is
        // exercised; the soft mask is channel 4 of the NCHW tensor.
        const std::vector<float> tensor = ebsd_restore::pack_network_input(damaged, mask);
        const std::size_t plane = static_cast<std::size_t>(rows) * cols;

        std::cout << std::setprecision(9);
        for (std::size_t i = 0; i < plane; ++i) {
            std::cout << tensor[4 * plane + i] << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
