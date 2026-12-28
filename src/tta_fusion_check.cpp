#include "ebsd_restore/tta_fusion.hpp"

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
    if (argc != 2) {
        std::cerr << "Usage: tta_fusion_check input.txt\n"
                  << "Format: rows cols K, then rows*cols lines of\n"
                  << "mask o1 o2 o3 followed by K predictions (3 values each).\n";
        return 2;
    }

    try {
        std::ifstream in(argv[1]);
        if (!in) {
            throw std::runtime_error("Cannot open input file.");
        }

        const int rows = static_cast<int>(read_double(in));
        const int cols = static_cast<int>(read_double(in));
        const int k = static_cast<int>(read_double(in));
        if (rows <= 0 || cols <= 0 || k <= 0) {
            throw std::invalid_argument("rows, cols and K must be positive.");
        }

        cv::Mat observed(rows, cols, CV_64FC3);
        cv::Mat mask(rows, cols, CV_8UC1);
        std::vector<cv::Mat> predictions;
        for (int i = 0; i < k; ++i) {
            predictions.emplace_back(rows, cols, CV_64FC3);
        }

        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < cols; ++x) {
                const int m = static_cast<int>(read_double(in));
                if (m < 0 || m > 255) {
                    throw std::invalid_argument("Mask token out of byte range.");
                }
                mask.at<unsigned char>(y, x) = static_cast<unsigned char>(m);

                auto& o = observed.at<cv::Vec3d>(y, x);
                for (int c = 0; c < 3; ++c) {
                    o[c] = read_double(in);
                }
                for (int i = 0; i < k; ++i) {
                    auto& p = predictions[i].at<cv::Vec3d>(y, x);
                    for (int c = 0; c < 3; ++c) {
                        p[c] = read_double(in);
                    }
                }
            }
        }

        const cv::Mat fused =
            ebsd_restore::fuse_rotated_predictions(predictions, observed, mask);

        std::cout << std::setprecision(17);
        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < cols; ++x) {
                const auto& v = fused.at<cv::Vec3d>(y, x);
                std::cout << v[0] << ' ' << v[1] << ' ' << v[2] << '\n';
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
