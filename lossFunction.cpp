#include <algorithm>
#include <iterator>
#include <vector>
#include <math.h>
#include <cmath>
#include "helper.h"

double mseLoss(std::vector<double> Desired, std::vector<double> output){
    double sum = 0;
    for(int i = 0; i<Desired.size();i++){
        sum += pow(Desired[i] - output[i], 2.0);
    }
    double loss = sum/Desired.size();
    return loss;
}

std::vector<double> mseLossDerivative(std::vector<double> Desired, std::vector<double> Output){
    std::vector<double> error = vectorSubs(Output, Desired);
    return elementWise(error, 2.0 / Desired.size());
}

// Return cross-entropy and replace the logits with its gradient.
double softmaxCrossEntropy(std::vector<double>& logits, std::size_t target) {
    const double maximum = *std::max_element(logits.begin(), logits.end());
    const double shiftedTarget = logits[target] - maximum;
    double sum = 0.0;
    for (auto& value : logits) {
        value = std::exp(value - maximum);
        sum += value;
    }
    for (auto& value : logits) {
        value /= sum;
    }
    logits[target] -= 1.0;
    return std::log(sum) - shiftedTarget;
}

