#include "ebsd_restore/tta_fusion.hpp"

#include "ebsd_restore/chordal_mean.hpp"
#include "ebsd_restore/euler_conversion.hpp"
#include "ebsd_restore/rotation.hpp"

#include <cstddef>
#include <stdexcept>

namespace ebsd_restore {

cv::Mat fuse_rotated_predictions(
    const std::vector<cv::Mat>& predictions,
    const cv::Mat& observed,
    const cv::Mat& mask,
    double eps
) {
    if (predictions.empty()) {
        throw std::invalid_argument("Need at least one prediction.");
    }
    if (observed.empty() || mask.empty()) {
        throw std::invalid_argument("Observed map and mask must not be empty.");
    }
    if (observed.dims != 2 || mask.dims != 2) {
        throw std::invalid_argument("Maps and mask must be two-dimensional.");
    }
    if (observed.type() != CV_64FC3) {
        throw std::invalid_argument("Observed map must have type CV_64FC3.");
    }
    if (mask.type() != CV_8UC1) {
        throw std::invalid_argument("Mask must have type CV_8UC1.");
    }
    if (observed.size() != mask.size()) {
        throw std::invalid_argument("Observed map and mask sizes differ.");
    }
    for (const auto& p : predictions) {
        if (p.empty() || p.dims != 2 || p.type() != CV_64FC3) {
            throw std::invalid_argument(
                "Predictions must be non-empty 2D CV_64FC3 maps."
            );
        }
        if (p.size() != observed.size()) {
            throw std::invalid_argument("Prediction size differs from map size.");
        }
    }

    for (int y = 0; y < mask.rows; ++y) {
        const auto* row = mask.ptr<unsigned char>(y);
        for (int x = 0; x < mask.cols; ++x) {
            if (row[x] != 0 && row[x] != 1) {
                throw std::invalid_argument("Mask values must be strictly 0 or 1.");
            }
        }
    }

    cv::Mat output = observed.clone();
    std::vector<cv::Matx33d> rotations(predictions.size());

    for (int y = 0; y < mask.rows; ++y) {
        const auto* mask_row = mask.ptr<unsigned char>(y);
        auto* out_row = output.ptr<cv::Vec3d>(y);

        for (int x = 0; x < mask.cols; ++x) {
            if (mask_row[x] == 0) {
                continue;
            }

            for (std::size_t k = 0; k < predictions.size(); ++k) {
                const auto& p = predictions[k].at<cv::Vec3d>(y, x);
                rotations[k] = euler_to_rotation(EulerNormalized{p[0], p[1], p[2]});
            }

            const auto fused = rotation_to_euler(chordal_mean(rotations), eps);
            out_row[x] = cv::Vec3d(fused[0], fused[1], fused[2]);
        }
    }

    return output;
}

}  // namespace ebsd_restore
