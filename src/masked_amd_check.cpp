#include "ebsd_restore/orientation_metrics.hpp"

#include <opencv2/core.hpp>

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

int read_int(std::istream& in) {
    std::string text;
    if (!(in >> text)) {
        throw std::invalid_argument("Unexpected end of input.");
    }
    std::size_t consumed = 0;
    const int value = std::stoi(text, &consumed);
    if (consumed != text.size()) {
        throw std::invalid_argument("Invalid integer input.");
    }
    return value;
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr
            << "Usage: masked_amd_check input.txt\n"
            << "Format: rows cols, then rows*cols lines of\n"
            << "p1 p2 p3 r1 r2 r3 mask (row-major).\n";
        return 2;
    }

    try {
        std::ifstream in(argv[1]);
        if (!in) {
            throw std::runtime_error("Cannot open input file.");
        }

        const int rows = read_int(in);
        const int cols = read_int(in);
        if (rows <= 0 || cols <= 0) {
            throw std::invalid_argument("rows and cols must be positive.");
        }

        cv::Mat predicted(rows, cols, CV_64FC3);
        cv::Mat reference(rows, cols, CV_64FC3);
        cv::Mat mask(rows, cols, CV_8UC1);

        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < cols; ++x) {
                auto& p = predicted.at<cv::Vec3d>(y, x);
                auto& r = reference.at<cv::Vec3d>(y, x);
                for (int c = 0; c < 3; ++c) {
                    p[c] = read_double(in);
                }
                for (int c = 0; c < 3; ++c) {
                    r[c] = read_double(in);
                }
                const int m = read_int(in);
                if (m < 0 || m > 255) {
                    throw std::invalid_argument("Mask token out of byte range.");
                }
                mask.at<unsigned char>(y, x) = static_cast<unsigned char>(m);
            }
        }

        const auto result =
            ebsd_restore::masked_amd(predicted, reference, mask);

        std::cout << std::setprecision(17)
                  << result.amd_rad << ' ' << result.evaluated_pixels << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
