#include "ebsd_restore/chordal_mean.hpp"

#include <cstddef>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

double read_double(std::istream& in) {
    std::string text;
    if (!(in >> text)) {
        throw std::invalid_argument("Unexpected end of input.");
    }
    std::size_t consumed = 0;
    const double value = std::stod(text, &consumed);
    if (consumed != text.size()) {
        throw std::invalid_argument("Invalid numeric input.");
    }
    return value;
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: chordal_mean_check input.txt\n"
                  << "Format: K, then K rows of 9 row-major matrix entries.\n";
        return 2;
    }

    try {
        std::ifstream in(argv[1]);
        if (!in) {
            throw std::runtime_error("Cannot open input file.");
        }

        const int count = static_cast<int>(read_double(in));
        if (count <= 0) {
            throw std::invalid_argument("K must be positive.");
        }

        std::vector<cv::Matx33d> rotations;
        for (int k = 0; k < count; ++k) {
            cv::Matx33d r;
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    r(i, j) = read_double(in);
                }
            }
            rotations.push_back(r);
        }

        const cv::Matx33d mean = ebsd_restore::chordal_mean(rotations);

        std::cout << std::setprecision(17);
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                std::cout << mean(i, j) << (i == 2 && j == 2 ? '\n' : ' ');
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
