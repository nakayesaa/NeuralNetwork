#include <iostream>
#include <memory>
#include <vector>
#include "NeuralNetwork.cpp"

#include <random>

struct Dataset {
    std::vector<std::vector<double>> inputs, targets;
};

Dataset makeXor(int samplesPerPair, std::mt19937& rng) {
    Dataset data;
    std::uniform_real_distribution<double> noise(0.0, 0.1);
    auto sample = [&](int bit) { return bit ? 1.0 - noise(rng) : noise(rng); };
    for (int i = 0; i < samplesPerPair; ++i) {
        for (int a : {0, 1}) {
            for (int b : {0, 1}) {
                data.inputs.push_back({sample(a), sample(b)});
                data.targets.push_back({double(a ^ b)});
            }
        }
    }
    return data;
}

std::size_t evaluate(NeuralNetwork& network, Dataset& data, const char* name) {
    std::size_t correct = 0;
    for (std::size_t i = 0; i < data.inputs.size(); ++i) {
        const int prediction = network.runs(data.inputs[i]).front() > 0.5;
        correct += prediction == data.targets[i].front();
    }
    std::cout << name << " accuracy: " << correct << "/" << data.inputs.size() << '\n';
    return correct;
}

int main() {
    NeuralNetwork network;
    network.add(std::make_unique<Linear>(2, 4));
    network.add(std::make_unique<Sigmoid>());
    network.add(std::make_unique<Linear>(4, 1));
    network.add(std::make_unique<Sigmoid>());

    std::mt19937 rng(42);
    auto train = makeXor(100, rng);
    auto test = makeXor(25, rng);
    network.fit(train.inputs, train.targets, 20000, 0.5);
    evaluate(network, train, "Train");
    return evaluate(network, test, "Test") == test.inputs.size() ? 0 : 1;
}
