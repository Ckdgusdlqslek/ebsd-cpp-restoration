#include "ebsd_restore/stats.hpp"

#include <opencv2/imgcodecs.hpp>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char* argv[]) {
    if (argc != 3 || std::string(argv[1]) != "--input") {
        std::cerr << "Usage: image_stats --input IMAGE_PATH\n";
        return 2;
    }

    try {
        const std::string path = argv[2];
        const cv::Mat image = cv::imread(path, cv::IMREAD_UNCHANGED);

        if (image.empty()) {
            std::cerr << "Could not read image: " << path << '\n';
            return 1;
        }

        const auto stats = ebsd_restore::compute_stats(image);

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "Input: " << path << '\n';
        std::cout << "Size: "
                  << stats.width << " x " << stats.height << '\n';
        std::cout << "Channels: " << stats.channels << '\n';
        std::cout << "Channel order: "
                  << (stats.channels == 3 ? "B, G, R" : "Gray")
                  << '\n';

        for (std::size_t i = 0; i < stats.channel_stats.size(); ++i) {
            const auto& channel = stats.channel_stats[i];
            std::cout << "Channel " << i
                      << ": min=" << channel.minimum
                      << " max=" << channel.maximum
                      << " mean=" << channel.mean
                      << " stddev=" << channel.standard_deviation
                      << '\n';
        }

        std::cout << "Gradient energy: "
                  << stats.gradient_energy << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
