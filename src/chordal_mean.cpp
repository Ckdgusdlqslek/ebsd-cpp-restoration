#include "ebsd_restore/chordal_mean.hpp"

#include <cmath>
#include <stdexcept>

namespace ebsd_restore {

namespace {

cv::Matx33d to_matx(const cv::Mat& m) {
    cv::Matx33d out;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            out(i, j) = m.at<double>(i, j);
        }
    }
    return out;
}

}  // namespace

cv::Matx33d chordal_mean(const std::vector<cv::Matx33d>& rotations) {
    if (rotations.empty()) {
        throw std::invalid_argument("Need at least one rotation.");
    }

    cv::Matx33d mean = cv::Matx33d::zeros();
    for (const auto& r : rotations) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                if (!std::isfinite(r(i, j))) {
                    throw std::invalid_argument(
                        "Rotation entries must be finite."
                    );
                }
                mean(i, j) += r(i, j);
            }
        }
    }
    mean = mean * (1.0 / static_cast<double>(rotations.size()));

    cv::Mat w, u_mat, vt_mat;
    cv::SVD::compute(cv::Mat(mean), w, u_mat, vt_mat);

    const cv::Matx33d u = to_matx(u_mat);
    cv::Matx33d vt = to_matx(vt_mat);

    // det(U * Vt) is +1 or -1; flip the row of Vt that belongs to the
    // smallest singular value when it is -1.
    if (cv::determinant(u * vt) < 0.0) {
        for (int j = 0; j < 3; ++j) {
            vt(2, j) = -vt(2, j);
        }
    }

    return u * vt;
}

}  // namespace ebsd_restore
