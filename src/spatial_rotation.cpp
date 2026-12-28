#include "ebsd_restore/spatial_rotation.hpp"

#include <cstddef>
#include <cstring>
#include <stdexcept>

namespace ebsd_restore {

cv::Mat rotate_quarter_turns(const cv::Mat& image, int turns) {
    if (image.empty() || image.dims != 2) {
        throw std::invalid_argument("Image must be a non-empty 2D image.");
    }

    const int k = ((turns % 4) + 4) % 4;
    const int rows = image.rows;
    const int cols = image.cols;
    cv::Mat result(k % 2 == 0 ? rows : cols, k % 2 == 0 ? cols : rows, image.type());
    const std::size_t element = image.elemSize();

    for (int i = 0; i < result.rows; ++i) {
        for (int j = 0; j < result.cols; ++j) {
            int si = i;
            int sj = j;
            switch (k) {
                case 1:
                    si = j;
                    sj = cols - 1 - i;
                    break;
                case 2:
                    si = rows - 1 - i;
                    sj = cols - 1 - j;
                    break;
                case 3:
                    si = rows - 1 - j;
                    sj = i;
                    break;
                default:
                    break;
            }
            std::memcpy(
                result.ptr(i) + static_cast<std::size_t>(j) * element,
                image.ptr(si) + static_cast<std::size_t>(sj) * element,
                element
            );
        }
    }
    return result;
}

}  // namespace ebsd_restore
