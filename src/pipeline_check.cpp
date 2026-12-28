#include "ebsd_restore/restoration_pipeline.hpp"
#include "ebsd_restore/rotation.hpp"

#include <algorithm>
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

namespace {

struct Stats {
    double max_angle = 0.0;
    double sum_angle = 0.0;
    long holes = 0;
    long over_1e3 = 0;
    long over_1e2 = 0;
    long known_mismatch = 0;
};

Stats compare(const cv::Mat& got, const cv::Mat& reference, const cv::Mat& mask) {
    Stats stats;
    for (int y = 0; y < mask.rows; ++y) {
        for (int x = 0; x < mask.cols; ++x) {
            const auto& g = got.at<cv::Vec3d>(y, x);
            const auto& r = reference.at<cv::Vec3d>(y, x);
            if (mask.at<unsigned char>(y, x) == 1) {
                const double angle = ebsd_restore::orientation_angle(
                    ebsd_restore::EulerNormalized{g[0], g[1], g[2]},
                    ebsd_restore::EulerNormalized{r[0], r[1], r[2]}
                );
                ++stats.holes;
                stats.sum_angle += angle;
                stats.max_angle = std::max(stats.max_angle, angle);
                stats.over_1e3 += angle > 1e-3 ? 1 : 0;
                stats.over_1e2 += angle > 1e-2 ? 1 : 0;
            } else if (g != r) {
                ++stats.known_mismatch;
            }
        }
    }
    return stats;
}

void print(const std::string& name, const Stats& s) {
    std::cout << name << "_hole_pixels " << s.holes << '\n'
              << name << "_hole_max_angle " << s.max_angle << '\n'
              << name << "_hole_mean_angle " << (s.holes ? s.sum_angle / s.holes : 0.0) << '\n'
              << name << "_hole_over_1e-3 " << s.over_1e3 << '\n'
              << name << "_hole_over_1e-2 " << s.over_1e2 << '\n'
              << name << "_known_mismatch " << s.known_mismatch << '\n';
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: pipeline_check model.onnx input.txt\n"
                  << "Format: rows cols rotations rule min_hole_pixels, then rows*cols\n"
                  << "lines of: d1 d2 d3 mask t1 t2 t3 f1 f2 f3 (row-major;\n"
                  << "t = reference after fusion, f = reference after refinement).\n";
        return 2;
    }

    try {
        std::ifstream in(argv[2]);
        if (!in) {
            throw std::runtime_error("Cannot open input file.");
        }
        const int rows = static_cast<int>(read_double(in));
        const int cols = static_cast<int>(read_double(in));
        ebsd_restore::PipelineOptions options;
        options.rotations = static_cast<int>(read_double(in));
        const int rule = static_cast<int>(read_double(in));
        if (rule != 0 && rule != 1) {
            throw std::invalid_argument("rule must be 0 or 1.");
        }
        options.exemplar.rule = rule == 1 ? ebsd_restore::ExemplarRule::kEuclideanPatch
                                          : ebsd_restore::ExemplarRule::kMisorientationHoleOnly;
        options.exemplar.min_hole_pixels = static_cast<std::size_t>(read_double(in));
        if (rows <= 0 || cols <= 0) {
            throw std::invalid_argument("rows and cols must be positive.");
        }

        cv::Mat damaged(rows, cols, CV_64FC3);
        cv::Mat mask(rows, cols, CV_8UC1);
        cv::Mat reference_fused(rows, cols, CV_64FC3);
        cv::Mat reference_final(rows, cols, CV_64FC3);
        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < cols; ++x) {
                auto& d = damaged.at<cv::Vec3d>(y, x);
                for (int c = 0; c < 3; ++c) {
                    d[c] = read_double(in);
                }
                mask.at<unsigned char>(y, x) = static_cast<unsigned char>(read_double(in));
                auto& t = reference_fused.at<cv::Vec3d>(y, x);
                for (int c = 0; c < 3; ++c) {
                    t[c] = read_double(in);
                }
                auto& f = reference_final.at<cv::Vec3d>(y, x);
                for (int c = 0; c < 3; ++c) {
                    f[c] = read_double(in);
                }
            }
        }

        ebsd_restore::NetworkRunner network(argv[1]);
        const ebsd_restore::PipelineResult result =
            ebsd_restore::restore(network, damaged, mask, options);

        std::cout << std::setprecision(9);
        print("fused", compare(result.fused, reference_fused, mask));
        print("final", compare(result.refined, reference_final, mask));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
