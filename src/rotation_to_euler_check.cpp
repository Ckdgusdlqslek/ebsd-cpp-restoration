#include "ebsd_restore/euler_conversion.hpp"

#include <cstddef>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char* argv[]) {
    if (argc != 11) {
        std::cerr << "Usage: rotation_to_euler_check r00 r01 r02 r10 r11 r12 "
                     "r20 r21 r22 eps\n";
        return 2;
    }

    try {
        double v[10];
        for (int i = 0; i < 10; ++i) {
            const std::string text = argv[i + 1];
            std::size_t consumed = 0;
            v[i] = std::stod(text, &consumed);
            if (consumed != text.size()) {
                throw std::invalid_argument("Invalid numeric input.");
            }
        }

        cv::Matx33d r;
        for (int i = 0; i < 9; ++i) {
            r(i / 3, i % 3) = v[i];
        }

        const auto f = ebsd_restore::rotation_to_euler(r, v[9]);

        std::cout << std::setprecision(17) << f[0] << ' ' << f[1] << ' '
                  << f[2] << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
