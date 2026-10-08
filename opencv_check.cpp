#include <opencv2/core.hpp>

#include <iostream>

int main() {
    // Create a grayscale image: 4 rows, 5 columns, pixel value 42.
    const cv::Mat image(4, 5, CV_8UC1, cv::Scalar(42));

    const double mean_value = cv::mean(image)[0];

    std::cout << "OpenCV version: " << CV_VERSION << '\n';
    std::cout << "Image size: "
              << image.cols << " x " << image.rows << '\n';
    std::cout << "Channels: " << image.channels() << '\n';
    std::cout << "Mean pixel value: " << mean_value << '\n';

    if (mean_value != 42.0) {
        std::cerr << "OpenCV check failed.\n";
        return 1;
    }

    std::cout << "OpenCV check passed.\n";
    return 0;
}