#include "ebsd_restore/exemplar_refinement.hpp"

#include "ebsd_restore/rotation.hpp"

#include <opencv2/core/utility.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ebsd_restore {

namespace {

void validate(
    const cv::Mat& prediction,
    const cv::Mat& mask,
    const ExemplarOptions& options
) {
    if (prediction.empty() || mask.empty()) {
        throw std::invalid_argument("Prediction and mask must not be empty.");
    }
    if (prediction.dims != 2 || mask.dims != 2) {
        throw std::invalid_argument("Prediction and mask must be two-dimensional.");
    }
    if (prediction.type() != CV_64FC3) {
        throw std::invalid_argument("Prediction must have type CV_64FC3.");
    }
    if (mask.type() != CV_8UC1) {
        throw std::invalid_argument("Mask must have type CV_8UC1.");
    }
    if (prediction.size() != mask.size()) {
        throw std::invalid_argument("Prediction and mask sizes differ.");
    }
    if (options.patch_size < 1 || options.patch_size % 2 == 0) {
        throw std::invalid_argument("patch_size must be a positive odd number.");
    }
    if (options.search_radius < 0) {
        throw std::invalid_argument("search_radius must be non-negative.");
    }
}

}  // namespace

cv::Mat exemplar_refine(
    const cv::Mat& prediction,
    const cv::Mat& mask,
    const ExemplarOptions& options
) {
    validate(prediction, mask, options);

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

    if (hole_count == 0 || hole_count <= options.min_hole_pixels) {
        return prediction.clone();
    }

    const bool euclidean = options.rule == ExemplarRule::kEuclideanPatch;
    const int pad = options.patch_size / 2;
    const int radius = options.search_radius;

    std::vector<cv::Matx33d> rotation;
    if (euclidean) {
        for (int y = 0; y < rows; ++y) {
            const auto* row = prediction.ptr<cv::Vec3d>(y);
            for (int x = 0; x < cols; ++x) {
                if (!std::isfinite(row[x][0]) || !std::isfinite(row[x][1]) ||
                    !std::isfinite(row[x][2])) {
                    throw std::invalid_argument("Prediction values must be finite.");
                }
            }
        }
    } else {
        rotation.resize(static_cast<std::size_t>(rows) * cols);
        for (int y = 0; y < rows; ++y) {
            const auto* row = prediction.ptr<cv::Vec3d>(y);
            for (int x = 0; x < cols; ++x) {
                rotation[static_cast<std::size_t>(y) * cols + x] = euler_to_rotation(
                    EulerNormalized{row[x][0], row[x][1], row[x][2]}
                );
            }
        }
    }

    cv::Mat result = prediction.clone();
    if (rows <= 2 * pad || cols <= 2 * pad) {
        return result;
    }

    // Misorientation rule: a source needs its whole patch known.
    std::vector<unsigned char> valid_source(static_cast<std::size_t>(rows) * cols, 0);
    for (int si = pad; si < rows - pad; ++si) {
        for (int sj = pad; sj < cols - pad; ++sj) {
            bool ok = mask.at<unsigned char>(si, sj) == 0;
            if (ok && !euclidean) {
                for (int a = -pad; a <= pad && ok; ++a) {
                    for (int b = -pad; b <= pad; ++b) {
                        if (mask.at<unsigned char>(si + a, sj + b) != 0) {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            valid_source[static_cast<std::size_t>(si) * cols + sj] = ok ? 1 : 0;
        }
    }

    auto process_rows = [&](const cv::Range& range) {
        std::vector<std::pair<int, int>> offsets;
        for (int i = range.start; i < range.end; ++i) {
            for (int j = pad; j < cols - pad; ++j) {
                if (mask.at<unsigned char>(i, j) != 1) {
                    continue;
                }

                offsets.clear();
                for (int a = -pad; a <= pad; ++a) {
                    for (int b = -pad; b <= pad; ++b) {
                        if (euclidean || mask.at<unsigned char>(i + a, j + b) == 1) {
                            offsets.emplace_back(a, b);
                        }
                    }
                }

                const double offset_count = static_cast<double>(offsets.size());
                double best = std::numeric_limits<double>::infinity();
                int best_i = -1;
                int best_j = -1;

                const int r_min = std::max(pad, i - radius);
                const int r_max = std::min(rows - pad, i + radius + 1);
                const int c_min = std::max(pad, j - radius);
                const int c_max = std::min(cols - pad, j + radius + 1);

                for (int si = r_min; si < r_max; ++si) {
                    for (int sj = c_min; sj < c_max; ++sj) {
                        if (!valid_source[static_cast<std::size_t>(si) * cols + sj]) {
                            continue;
                        }

                        double dist = 0.0;
                        bool pruned = false;
                        if (euclidean) {
                            for (const auto& off : offsets) {
                                const auto& p =
                                    prediction.at<cv::Vec3d>(i + off.first, j + off.second);
                                const auto& q =
                                    prediction.at<cv::Vec3d>(si + off.first, sj + off.second);
                                for (int c = 0; c < 3; ++c) {
                                    const double d = p[c] - q[c];
                                    dist += d * d;
                                }
                                if (dist >= best) {
                                    pruned = true;
                                    break;
                                }
                            }
                        } else {
                            for (const auto& off : offsets) {
                                const auto& ra =
                                    rotation[static_cast<std::size_t>(i + off.first) * cols +
                                             (j + off.second)];
                                const auto& rb =
                                    rotation[static_cast<std::size_t>(si + off.first) * cols +
                                             (sj + off.second)];
                                double trace = 0.0;
                                for (int k = 0; k < 9; ++k) {
                                    trace += ra.val[k] * rb.val[k];
                                }
                                const double c = std::clamp((trace - 1.0) / 2.0, -1.0, 1.0);
                                const double angle = std::acos(c);
                                dist += angle * angle;
                                // Terms are non-negative, so the final mean cannot
                                // fall below the current best once the partial mean
                                // has reached it. Pruned candidates would not pass
                                // the strict "<" test, so the result is unchanged.
                                if (dist / offset_count >= best) {
                                    pruned = true;
                                    break;
                                }
                            }
                            if (!pruned) {
                                dist /= offset_count;
                            }
                        }

                        if (!pruned && dist < best) {
                            best = dist;
                            best_i = si;
                            best_j = sj;
                        }
                    }
                }

                if (best_i >= 0) {
                    result.at<cv::Vec3d>(i, j) = prediction.at<cv::Vec3d>(best_i, best_j);
                }
            }
        }
    };

    cv::parallel_for_(cv::Range(pad, rows - pad), process_rows);
    return result;
}

}  // namespace ebsd_restore
