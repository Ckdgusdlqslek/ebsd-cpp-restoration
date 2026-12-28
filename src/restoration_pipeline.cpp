#include "ebsd_restore/restoration_pipeline.hpp"

#include "ebsd_restore/spatial_rotation.hpp"
#include "ebsd_restore/tta_fusion.hpp"

#include <stdexcept>
#include <vector>

namespace ebsd_restore {

PipelineResult restore(
    NetworkRunner& network,
    const cv::Mat& damaged,
    const cv::Mat& mask,
    const PipelineOptions& options
) {
    if (damaged.empty() || damaged.dims != 2 || damaged.type() != CV_64FC3) {
        throw std::invalid_argument("Damaged map must be a non-empty 2D CV_64FC3 image.");
    }
    if (mask.type() != CV_8UC1 || mask.size() != damaged.size()) {
        throw std::invalid_argument("Mask must be CV_8UC1 with the size of the damaged map.");
    }
    if (options.rotations < 1 || options.rotations > 4) {
        throw std::invalid_argument("rotations must be between 1 and 4.");
    }
    if (damaged.rows % 16 != 0 || damaged.cols % 16 != 0) {
        throw std::invalid_argument("Height and width must be multiples of 16.");
    }

    std::vector<cv::Mat> predictions;
    predictions.reserve(static_cast<std::size_t>(options.rotations));
    for (int k = 0; k < options.rotations; ++k) {
        const cv::Mat rotated_damaged = rotate_quarter_turns(damaged, k);
        const cv::Mat rotated_mask = rotate_quarter_turns(mask, k);
        const cv::Mat prediction = network.predict(rotated_damaged, rotated_mask);
        predictions.push_back(rotate_quarter_turns(prediction, -k));
    }

    PipelineResult result;
    result.fused = fuse_rotated_predictions(predictions, damaged, mask, options.gimbal_eps);
    result.refined = options.refine
        ? exemplar_refine(result.fused, mask, options.exemplar)
        : result.fused.clone();
    return result;
}

}  // namespace ebsd_restore
