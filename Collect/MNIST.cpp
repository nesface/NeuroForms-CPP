#include "pch.h"
#include "MNIST.h"
#include <fstream>
#include <array>
#include <cstdint>
#include <vector>

static uint32_t read_be_u32(std::ifstream& f) {
    unsigned char b[4];
    f.read(reinterpret_cast<char*>(b), 4);
    return (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) | (uint32_t(b[2]) << 8) | uint32_t(b[3]);
}

static bool load_mnist_images(const char* path, std::vector<std::vector<float>>& images) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;

    uint32_t magic = read_be_u32(f);
    uint32_t count = read_be_u32(f);
    uint32_t rows = read_be_u32(f);
    uint32_t cols = read_be_u32(f);

    if (magic != 2051 || rows != 28 || cols != 28) return false;

    images.assign(count, std::vector<float>(rows * cols));
    for (uint32_t i = 0; i < count; i++) {
        for (uint32_t p = 0; p < rows * cols; p++) {
            unsigned char px = 0;
            f.read(reinterpret_cast<char*>(&px), 1);
            images[i][p] = px / 255.0f;
        }
    }
    return true;
}

static bool load_mnist_labels(const char* path, std::vector<int>& labels) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;

    uint32_t magic = read_be_u32(f);
    uint32_t count = read_be_u32(f);
    if (magic != 2049) return false;

    labels.assign(count, 0);
    for (uint32_t i = 0; i < count; i++) {
        unsigned char lb = 0;
        f.read(reinterpret_cast<char*>(&lb), 1);
        labels[i] = (int)lb;
    }
    return true;
}

bool BuildBalancedMNISTSubset(
    const char* imagesPath,
    const char* labelsPath,
    int minPerDigit,
    float*& outSamples,
    float*& outTargets,
    int& outCount
) {
    outSamples = nullptr;
    outTargets = nullptr;
    outCount = 0;

    std::vector<std::vector<float>> imgs;
    std::vector<int> labs;
    if (!load_mnist_images(imagesPath, imgs)) return false;
    if (!load_mnist_labels(labelsPath, labs)) return false;
    if (imgs.size() != labs.size()) return false;

    std::array<int, 10> cnt; cnt.fill(0);
    std::vector<int> picked;
    picked.reserve(minPerDigit * 10);

    for (size_t i = 0; i < labs.size(); i++) {
        int d = labs[i];
        if (d < 0 || d > 9) continue;

        if (cnt[d] < minPerDigit) {
            cnt[d]++;
            picked.push_back((int)i);
        }

        bool done = true;
        for (int k = 0; k < 10; k++) {
            if (cnt[k] < minPerDigit) { done = false; break; }
        }
        if (done) break;
    }

    for (int k = 0; k < 10; k++) {
        if (cnt[k] < minPerDigit) return false;
    }

    outCount = (int)picked.size();
    outSamples = new float[outCount * 784];
    outTargets = new float[outCount];

    for (int n = 0; n < outCount; n++) {
        int id = picked[n];
        outTargets[n] = (float)labs[id];
        for (int p = 0; p < 784; p++) {
            outSamples[n * 784 + p] = imgs[id][p];
        }
    }
    return true;
}
