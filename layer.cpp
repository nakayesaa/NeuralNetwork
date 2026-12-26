#include <algorithm>
#include "helper.h"
#include "activationmethod.cpp"

class Layer{
    public:
    virtual ~Layer() = default;
    std::vector<double> input;
    std::vector<double> output;
    virtual std::vector<double> forward(const std::vector<double> inputData) = 0;
    virtual std::vector<double> backward(const std::vector<double> error, double lr) = 0;
};

class Sigmoid : public Layer{
    public:
    virtual std::vector<double> forward(const std::vector<double> inputData) override{
        input = inputData;
        output = vectSigmoid(input);
        return output;
    }
    virtual std::vector<double> backward(const std::vector<double> error, double) override{
        std::vector<double> derivative = ddxVectSigmoid(output);
        std::vector<double> gradientInput;
        for(int i = 0; i<derivative.size();i++){
            gradientInput.push_back(derivative[i] * error[i]);
        }
        return gradientInput;
    }
};

class Relu : public Layer{
    public :
    virtual std::vector<double> forward(const std::vector<double> InputData)override{
        input = InputData;
        output = vectReLU(input);
        return output;
    }
    virtual std::vector<double> backward(const std::vector<double> error, double)override{
        std::vector<double> derivative = ddxVectReLU(input);
        std::vector<double> gradInput;
        for(int i = 0; i<derivative.size();i++){
            gradInput.push_back(derivative[i] * error[i]);
        }
        return gradInput;
    }
};

class Linear : public Layer{
    public : 
    int inputNeuron;
    int outputNeuron;
    std::vector<std::vector<double>> weight;
    std::vector<double> bias;

    Linear(int inputNumber, int outputNumber, double weightScale = 1.0,
           std::mt19937* rng = nullptr)
        : inputNeuron(inputNumber), outputNeuron(outputNumber),
          weight(rng ? assingWeight(outputNumber, inputNumber, *rng)
                     : assingWeight(outputNumber, inputNumber)),
          bias(outputNumber, 0.0) {
        for (auto& row : weight) {
            for (auto& value : row) {
                value *= weightScale;
            }
        }
    }
    std::vector<double> forward(const std::vector<double> inputData) override{
        input = inputData;
        output.clear();
        for(int i = 0; i<outputNeuron;i++){
            output.push_back(dotProduct(weight[i], input) + bias[i]);
        }
        return output;
    }
    std::vector<double> backward(const std::vector<double> error, double lr) override{
        std::vector<double> inputError(inputNeuron, 0.0);
        for (int i = 0; i < outputNeuron; ++i) {
            const double step = lr * error[i];
            for (int j = 0; j < inputNeuron; ++j) {
                inputError[j] += weight[i][j] * error[i];
                weight[i][j] -= step * input[j];
            }
            bias[i] -= step;
        }
        return inputError;
    }
};

