#pragma once
#include <vector>

bool BuildBalancedMNISTSubset(
    const char* imagesPath,
    const char* labelsPath,
    int minPerDigit,
    float*& outSamples,
    float*& outTargets,
    int& outCount
);
