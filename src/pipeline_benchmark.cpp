// Timing of the post-processing stages on one synthetic 256x256 map with a
// 10% circular hole, following the notebook's timing cell (Cell 41): fixed
// seed, random orientations (the values do not matter for the timing), hole
// filled with 0.5, median over repeated runs after warm-up runs.
//
// With --model (needs a build with ONNX Runtime) the network stages are timed
// too: one forward pass, and the whole restoration of the map (the network on
// K rotated copies, fusion, and optionally exemplar refinement).
//
// Usage: pipeline_benchmark [--tta-k K] [--exemplar-reps N] [--ns-reps N]
//                           [--model PATH] [--pipeline-reps N] [--ort-threads N]

#include "ebsd_restore/exemplar_refinement.hpp"
#include "ebsd_restore/rotation_space_ns.hpp"
#include "ebsd_restore/tta_fusion.hpp"

#ifdef EBSD_HAVE_NETWORK
#include "ebsd_restore/network_runner.hpp"
#include "ebsd_restore/restoration_pipeline.hpp"
#endif

#include <opencv2/core.hpp>
#include <opencv2/core/utility.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

constexpr int kSize = 256;
constexpr double kPi = 3.14159265358979323846;

struct Timing {
    double median_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    int reps = 0;
};

Timing time_it(const std::function<void()>& fn, int reps, int warmup) {
    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    std::vector<double> ms;
    ms.reserve(static_cast<std::size_t>(reps));
    for (int i = 0; i < reps; ++i) {
        const auto start = Clock::now();
        fn();
        const auto stop = Clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
    }
    std::sort(ms.begin(), ms.end());
    Timing t;
    t.reps = reps;
    t.min_ms = ms.front();
    t.max_ms = ms.back();
    const std::size_t n = ms.size();
    t.median_ms = n % 2 == 1 ? ms[n / 2] : 0.5 * (ms[n / 2 - 1] + ms[n / 2]);
    return t;
}

cv::Mat circular_hole_mask() {
    cv::Mat mask(kSize, kSize, CV_8UC1, cv::Scalar(0));
    const double r2 = 0.10 * kSize * kSize / kPi;
    for (int y = 0; y < kSize; ++y) {
        for (int x = 0; x < kSize; ++x) {
            const double dy = y - kSize / 2;
            const double dx = x - kSize / 2;
            if (dy * dy + dx * dx < r2) {
                mask.at<unsigned char>(y, x) = 1;
            }
        }
    }
    return mask;
}

cv::Mat random_map(std::mt19937_64& rng) {
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    cv::Mat map(kSize, kSize, CV_64FC3);
    for (int y = 0; y < kSize; ++y) {
        for (int x = 0; x < kSize; ++x) {
            auto& v = map.at<cv::Vec3d>(y, x);
            for (int c = 0; c < 3; ++c) {
                v[c] = uniform(rng);
            }
        }
    }
    return map;
}

cv::Mat perturbed(const cv::Mat& base, std::mt19937_64& rng, double amplitude) {
    std::uniform_real_distribution<double> noise(-amplitude, amplitude);
    cv::Mat map = base.clone();
    for (int y = 0; y < kSize; ++y) {
        for (int x = 0; x < kSize; ++x) {
            auto& v = map.at<cv::Vec3d>(y, x);
            for (int c = 0; c < 3; ++c) {
                v[c] = std::min(1.0, std::max(0.0, v[c] + noise(rng)));
            }
        }
    }
    return map;
}

int changed_pixels(const cv::Mat& a, const cv::Mat& b, const cv::Mat& mask) {
    int count = 0;
    for (int y = 0; y < kSize; ++y) {
        for (int x = 0; x < kSize; ++x) {
            if (mask.at<unsigned char>(y, x) == 1 &&
                a.at<cv::Vec3d>(y, x) != b.at<cv::Vec3d>(y, x)) {
                ++count;
            }
        }
    }
    return count;
}

int parse_positive(const std::string& text, const char* name) {
    const int value = std::stoi(text);
    if (value < 1) {
        throw std::invalid_argument(std::string(name) + " must be at least 1.");
    }
    return value;
}

struct Stage {
    std::string name;
    int reps;
    int warmup;
    std::function<void()> run;
    // false: run once with the default OpenCV thread count only (the network
    // stages are dominated by ONNX Runtime, which has its own thread setting).
    bool thread_sweep = true;
};

}  // namespace

int main(int argc, char* argv[]) {
    try {
        int tta_k = 4;
        int exemplar_reps = 3;
        int ns_reps = 5;
        int pipeline_reps = 3;
        int ort_threads = 0;
        std::string model_path;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for " + arg);
            }
            const std::string value = argv[++i];
            if (arg == "--tta-k") {
                tta_k = parse_positive(value, "--tta-k");
            } else if (arg == "--exemplar-reps") {
                exemplar_reps = parse_positive(value, "--exemplar-reps");
            } else if (arg == "--ns-reps") {
                ns_reps = parse_positive(value, "--ns-reps");
            } else if (arg == "--pipeline-reps") {
                pipeline_reps = parse_positive(value, "--pipeline-reps");
            } else if (arg == "--ort-threads") {
                ort_threads = std::stoi(value);
                if (ort_threads < 0) {
                    throw std::invalid_argument("--ort-threads must not be negative.");
                }
            } else if (arg == "--model") {
                model_path = value;
            } else {
                throw std::invalid_argument("Unknown option " + arg);
            }
        }
#ifndef EBSD_HAVE_NETWORK
        if (!model_path.empty()) {
            throw std::invalid_argument(
                "--model needs a build with ONNX Runtime (configure with "
                "-DONNXRUNTIME_ROOT=<dir>).");
        }
        static_cast<void>(pipeline_reps);
        static_cast<void>(ort_threads);
#endif

        std::mt19937_64 rng(0);
        const cv::Mat mask = circular_hole_mask();
        const cv::Mat truth = random_map(rng);
        cv::Mat damaged = truth.clone();
        int hole_pixels = 0;
        for (int y = 0; y < kSize; ++y) {
            for (int x = 0; x < kSize; ++x) {
                if (mask.at<unsigned char>(y, x) == 1) {
                    damaged.at<cv::Vec3d>(y, x) = cv::Vec3d(0.5, 0.5, 0.5);
                    ++hole_pixels;
                }
            }
        }

        std::vector<cv::Mat> predictions;
        for (int k = 0; k < tta_k; ++k) {
            predictions.push_back(perturbed(truth, rng, 0.005));
        }

        ebsd_restore::ExemplarOptions paper_rule;
        ebsd_restore::ExemplarOptions gpu_rule;
        gpu_rule.rule = ebsd_restore::ExemplarRule::kEuclideanPatch;

        cv::Mat sink;
        std::vector<Stage> stages;
        stages.push_back({"TTA fusion, K=" + std::to_string(tta_k), 30, 5, [&]() {
            sink = ebsd_restore::fuse_rotated_predictions(predictions, damaged, mask);
        }});
        stages.push_back({"exemplar, paper rule", exemplar_reps, 1, [&]() {
            sink = ebsd_restore::exemplar_refine(truth, mask, paper_rule);
        }});
        stages.push_back({"exemplar, notebook GPU rule", exemplar_reps, 1, [&]() {
            sink = ebsd_restore::exemplar_refine(truth, mask, gpu_rule);
        }});
        stages.push_back({"NS in rotation space, radius 3", ns_reps, 1, [&]() {
            sink = ebsd_restore::inpaint_rotation_space_ns(damaged, mask, 3);
        }});

#ifdef EBSD_HAVE_NETWORK
        std::unique_ptr<ebsd_restore::NetworkRunner> network;
        ebsd_restore::PipelineOptions fuse_only;
        ebsd_restore::PipelineOptions with_paper_rule;
        ebsd_restore::PipelineOptions with_gpu_rule;
        if (!model_path.empty()) {
            network = std::make_unique<ebsd_restore::NetworkRunner>(model_path, ort_threads);
            ebsd_restore::NetworkRunner* net = network.get();
            const int rotations = std::min(tta_k, 4);
            fuse_only.rotations = rotations;
            fuse_only.refine = false;
            with_paper_rule.rotations = rotations;
            with_gpu_rule.rotations = rotations;
            with_gpu_rule.exemplar.rule = ebsd_restore::ExemplarRule::kEuclideanPatch;
            const std::string k = std::to_string(rotations);

            stages.push_back({"network, 1 forward pass", pipeline_reps, 1, [&, net]() {
                sink = net->predict(damaged, mask);
            }, false});
            stages.push_back({"restore K=" + k + ", fusion only", pipeline_reps, 1, [&, net]() {
                sink = ebsd_restore::restore(*net, damaged, mask, fuse_only).refined;
            }, false});
            stages.push_back({"restore K=" + k + ", paper rule", pipeline_reps, 1, [&, net]() {
                sink = ebsd_restore::restore(*net, damaged, mask, with_paper_rule).refined;
            }, false});
            stages.push_back({"restore K=" + k + ", GPU rule", pipeline_reps, 1, [&, net]() {
                sink = ebsd_restore::restore(*net, damaged, mask, with_gpu_rule).refined;
            }, false});
        }
#endif

        const int default_threads = cv::getNumThreads();
        std::vector<int> thread_counts = {1};
        if (default_threads > 1) {
            thread_counts.push_back(default_threads);
        }

        std::cout << "OpenCV " << cv::getVersionString() << ", CPUs "
                  << cv::getNumberOfCPUs() << ", default OpenCV threads "
                  << default_threads;
#ifdef NDEBUG
        std::cout << ", optimized build (NDEBUG)\n";
#else
        std::cout << ", NOT an optimized build\n";
#endif
        std::cout << kSize << "x" << kSize << " map, " << hole_pixels << " hole pixels ("
                  << std::fixed << std::setprecision(1)
                  << 100.0 * hole_pixels / (kSize * kSize) << "%), seed 0\n";
        if (!model_path.empty()) {
            std::cout << "network: " << model_path << ", ONNX Runtime intra-op threads "
                      << (ort_threads == 0 ? std::string("auto") : std::to_string(ort_threads))
                      << "\n";
        }
        std::cout << "\n";
        std::cout << std::left << std::setw(34) << "stage" << std::right
                  << std::setw(9) << "threads" << std::setw(12) << "median ms"
                  << std::setw(10) << "min ms" << std::setw(10) << "max ms"
                  << std::setw(6) << "reps" << std::setw(10) << "changed\n";

        for (const auto& stage : stages) {
            const std::vector<int> counts =
                stage.thread_sweep ? thread_counts : std::vector<int>{default_threads};
            for (const int threads : counts) {
                cv::setNumThreads(threads);
                std::cerr << "running " << stage.name << " with " << threads
                          << " thread(s)...\n";
                const Timing t = time_it(stage.run, stage.reps, stage.warmup);
                stage.run();
                const int changed = changed_pixels(sink, damaged, mask);
                std::cout << std::left << std::setw(34) << stage.name << std::right
                          << std::setw(9) << threads << std::setw(12)
                          << std::setprecision(2) << t.median_ms << std::setw(10)
                          << t.min_ms << std::setw(10) << t.max_ms << std::setw(6)
                          << t.reps << std::setw(9) << changed << '\n';
            }
        }
        cv::setNumThreads(default_threads);

        std::cout << "\nchanged = hole pixels whose value differs from the damaged map.\n"
                     "These are CPU times of unoptimized code. The paper's 23.5 ms "
                     "exemplar time\nwas measured with the notebook's GPU implementation.\n";
        if (!model_path.empty()) {
            std::cout << "The network stages run on the CPU through ONNX Runtime with the "
                         "random map above, so the\npredictions are meaningless but the "
                         "times are not. The OpenCV thread count does not apply to the "
                         "network.\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
