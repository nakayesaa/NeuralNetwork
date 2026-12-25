#include <vector>
#include <memory>
#include <iostream>
#include "layer.cpp"
#include "lossFunction.cpp"

class NeuralNetwork{
    public :
    std::vector<std::unique_ptr<Layer>> layers;
    //a vector where each element is a smart pointer that hold one layer

    void add(std::unique_ptr<Layer> layer){
        layers.push_back(std::move(layer));
    }

    std::vector<double> runs(std::vector<double> Input){
        return forwardPropagation(Input);
    }

    std::vector<double> forwardPropagation(const std::vector<double> input){
        std::vector<double> output = input;
        for(const auto &layer : layers){
            output = layer->forward(output);
        }
        return output;
    }


    std::vector<double> backwardPropagation(const std::vector<double> &error, double lr){
        std::vector<double> grad = error;
        for(auto i = layers.rbegin(); i!=layers.rend();i++){
            grad = (*i)->backward(grad,lr);
        }
        return grad;
    }

    void fit(std::vector<std::vector<double>> &input, std::vector<std::vector<double>> &label, int epoch, double lr){
        for(int i = 0; i<epoch;++i){
            double totalLoss = 0;
            for(int j = 0; j<input.size();++j){
                std::vector<double> output = forwardPropagation(input[j]);
                double loss = mseLoss(label[j], output);
                totalLoss += loss;

                std::vector<double> ddxLoss = mseLossDerivative(label[j], output);
                backwardPropagation(ddxLoss, lr);
            }
            if (i == 0 || (i + 1) % 1000 == 0 || i + 1 == epoch) {
                std::cout << "Epoch " << i + 1 << "/" << epoch
                          << " - Loss: " << totalLoss / input.size() << '\n';
            }
        }
    }
};
