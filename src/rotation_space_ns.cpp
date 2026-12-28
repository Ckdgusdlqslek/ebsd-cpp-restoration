#include "ebsd_restore/rotation_space_ns.hpp"

#include "ebsd_restore/chordal_mean.hpp"
#include "ebsd_restore/euler_conversion.hpp"
#include "ebsd_restore/rotation.hpp"

#include <opencv2/core/utility.hpp>
#include <opencv2/photo.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ebsd_restore {

namespace {

constexpr double kGimbalEps = 0.02;
constexpr double kQuantMax = 65535.0;

}  // namespace

cv::Mat inpaint_rotation_space_ns(
    const cv::Mat& damaged,
    const cv::Mat& mask,
    int radius
) {
    if (damaged.empty() || mask.empty()) {
        throw std::invalid_argument("Damaged map and mask must not be empty.");
    }
    if (damaged.dims != 2 || mask.dims != 2) {
        throw std::invalid_argument("Damaged map and mask must be two-dimensional.");
    }
    if (damaged.type() != CV_64FC3) {
        throw std::invalid_argument("Damaged map must have type CV_64FC3.");
    }
    if (mask.type() != CV_8UC1) {
        throw std::invalid_argument("Mask must have type CV_8UC1.");
    }
    if (damaged.size() != mask.size()) {
        throw std::invalid_argument("Damaged map and mask sizes differ.");
    }
    if (radius < 1) {
        throw std::invalid_argument("radius must be at least 1.");
    }

    const int rows = mask.rows;
    const int cols = mask.cols;

    std::size_t hole_count = 0;
    for (int y = 0; y < rows; ++y) {
        const auto* row = mask.ptr<unsigned char>(y);
        for (int x = 0; x < cols; ++x) {
            if (row[x] != 0 && row[x] != 1) {
                throw std::invalid_argument("Mask values must be strictly 0 or 1.");
            }
            hole_count += row[x];
        }
    }

    if (hole_count == 0) {
        return damaged.clone();
    }
    if (hole_count == static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols)) {
        throw std::invalid_argument("The mask must leave at least one known pixel.");
    }

    std::array<cv::Mat, 9> components;
    for (auto& component : components) {
        component.create(rows, cols, CV_16UC1);
    }
    for (int y = 0; y < rows; ++y) {
        const auto* row = damaged.ptr<cv::Vec3d>(y);
        for (int x = 0; x < cols; ++x) {
            const cv::Matx33d r =
                euler_to_rotation(EulerNormalized{row[x][0], row[x][1], row[x][2]});
            for (int c = 0; c < 9; ++c) {
                const double scaled = std::clamp((r.val[c] + 1.0) / 2.0, 0.0, 1.0);
                components[c].at<std::uint16_t>(y, x) =
                    static_cast<std::uint16_t>(scaled * kQuantMax);
            }
        }
    }

    cv::Mat mask255;
    mask.convertTo(mask255, CV_8UC1, 255.0);

    // The nine entry images are independent, so they are inpainted in
    // parallel; each call is the same cv::inpaint as in a serial loop.
    std::array<cv::Mat, 9> filled;
    cv::parallel_for_(cv::Range(0, 9), [&](const cv::Range& range) {
        for (int c = range.start; c < range.end; ++c) {
            cv::inpaint(components[c], mask255, filled[c], radius, cv::INPAINT_NS);
        }
    });

    cv::Mat result = damaged.clone();

    auto project_rows = [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            for (int x = 0; x < cols; ++x) {
                if (mask.at<unsigned char>(y, x) != 1) {
                    continue;
                }
                cv::Matx33d m;
                for (int c = 0; c < 9; ++c) {
                    m.val[c] =
                        filled[c].at<std::uint16_t>(y, x) / kQuantMax * 2.0 - 1.0;
                }
                const cv::Matx33d r = chordal_mean(std::vector<cv::Matx33d>{m});
                const EulerNormalized e = rotation_to_euler(r, kGimbalEps);
                result.at<cv::Vec3d>(y, x) = cv::Vec3d(
                    std::clamp(e[0], 0.0, 1.0),
                    std::clamp(e[1], 0.0, 1.0),
                    std::clamp(e[2], 0.0, 1.0)
                );
            }
        }
    };

    cv::parallel_for_(cv::Range(0, rows), project_rows);
    return result;
}

}  // namespace ebsd_restore
