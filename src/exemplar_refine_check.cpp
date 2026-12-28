#include "ebsd_restore/exemplar_refinement.hpp"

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
        std::cerr << "Usage: exemplar_refine_check input.txt\n"
                  << "Format: rows cols patch radius min_hole_pixels rule, then\n"
                  << "rows*cols lines of: mask f1 f2 f3 (row-major).\n";
        return 2;
    }

    try {
        std::ifstream in(argv[1]);
        if (!in) {
            throw std::runtime_error("Cannot open input file.");
        }

        const int rows = static_cast<int>(read_double(in));
        const int cols = static_cast<int>(read_double(in));
        ebsd_restore::ExemplarOptions options;
        options.patch_size = static_cast<int>(read_double(in));
        options.search_radius = static_cast<int>(read_double(in));
        options.min_hole_pixels = static_cast<std::size_t>(read_double(in));
        const int rule = static_cast<int>(read_double(in));
        if (rule != 0 && rule != 1) {
            throw std::invalid_argument("rule must be 0 or 1.");
        }
        options.rule = rule == 1 ? ebsd_restore::ExemplarRule::kEuclideanPatch
                                 : ebsd_restore::ExemplarRule::kMisorientationHoleOnly;
        if (rows <= 0 || cols <= 0) {
            throw std::invalid_argument("rows and cols must be positive.");
        }

        cv::Mat prediction(rows, cols, CV_64FC3);
        cv::Mat mask(rows, cols, CV_8UC1);
        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < cols; ++x) {
                const int m = static_cast<int>(read_double(in));
                if (m < 0 || m > 255) {
                    throw std::invalid_argument("Mask token out of byte range.");
                }
                mask.at<unsigned char>(y, x) = static_cast<unsigned char>(m);
                auto& p = prediction.at<cv::Vec3d>(y, x);
                for (int c = 0; c < 3; ++c) {
                    p[c] = read_double(in);
                }
            }
        }

        const cv::Mat refined =
            ebsd_restore::exemplar_refine(prediction, mask, options);

        std::cout << std::setprecision(17);
        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < cols; ++x) {
                const auto& v = refined.at<cv::Vec3d>(y, x);
                std::cout << v[0] << ' ' << v[1] << ' ' << v[2] << '\n';
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
