#include "ebsd_restore/rotation.hpp"

#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char* argv[]) {
    if (argc != 7) {
        std::cerr
            << "Usage: rotation_check a1 a2 a3 b1 b2 b3\n"
            << "All inputs are normalized Euler components in [0, 1].\n";
        return 2;
    }

    try {
        ebsd_restore::EulerNormalized a{};
        ebsd_restore::EulerNormalized b{};

        for (int i = 0; i < 6; ++i) {
            const std::string text = argv[i + 1];
            std::size_t consumed = 0;
            const double value = std::stod(text, &consumed);

            if (consumed != text.size()) {
                throw std::invalid_argument("Invalid numeric input.");
            }

            if (i < 3) {
                a[i] = value;
            } else {
                b[i - 3] = value;
            }
        }

        const auto r = ebsd_restore::euler_to_rotation(a);
        const double angle = ebsd_restore::orientation_angle(a, b);

        // Machine-readable: 9 row-major matrix entries, then angle.
        std::cout << std::setprecision(17);
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                std::cout << r(row, col) << ' ';
            }
        }
        std::cout << angle << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
