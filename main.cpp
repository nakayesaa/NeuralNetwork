#include <iostream>
#include <memory>
#include <vector>
#include "NeuralNetwork.cpp"

#include <random>
#include <numeric>
#include "mnist.h"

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

int runXor() {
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

int runMnist(const std::filesystem::path& directory, int epochs) {
    const auto train = loadMnist(directory, "train");
    const auto test = loadMnist(directory, "t10k");
    std::cout << "Loaded " << train.images.size() << " training images and "
              << test.images.size() << " test images" << std::endl;

    constexpr int hidden = 64;
    constexpr double learningRate = 0.01;
    NeuralNetwork network;
    network.add(std::make_unique<Linear>(
        MnistDataset::pixelCount, hidden, std::sqrt(6.0 / MnistDataset::pixelCount)));
    network.add(std::make_unique<Relu>());
    network.add(std::make_unique<Linear>(
        hidden, MnistDataset::classCount, std::sqrt(6.0 / (hidden + MnistDataset::classCount))));

    std::mt19937 rng(42);
    std::vector<std::size_t> order(train.images.size());
    std::iota(order.begin(), order.end(), 0);
    std::vector<double> input;
    for (int epoch = 0; epoch < epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), rng);
        double loss = 0.0;
        for (auto index : order) {
            train.normalize(index, input);
            auto logits = network.runs(input);
            loss += softmaxCrossEntropy(logits, train.labels[index]);
            network.backwardPropagation(logits, learningRate);
        }
        std::cout << "Epoch " << epoch + 1 << "/" << epochs
                  << " - Loss: " << loss / order.size() << std::endl;
    }

    std::size_t correct = 0;
    for (std::size_t index = 0; index < test.images.size(); ++index) {
        test.normalize(index, input);
        const auto logits = network.runs(input);
        const auto prediction = std::max_element(logits.begin(), logits.end()) - logits.begin();
        correct += prediction == test.labels[index];
    }
    std::cout << "Test accuracy: " << correct << "/" << test.images.size()
              << " (" << 100.0 * correct / test.images.size() << "%)\n";
    return 0;
}

int main(int argc, char* argv[]) {
    if (argc == 1) return runXor();

    try {
        if (std::string(argv[1]) != "mnist" || argc > 4) {
            throw std::invalid_argument("Usage: neural-network [mnist [directory [epochs]]]");
        }
        int epochs = 5;
        if (argc == 4) {
            const std::string value = argv[3];
            std::size_t parsed = 0;
            epochs = std::stoi(value, &parsed);
            if (parsed != value.size() || epochs < 1) {
                throw std::invalid_argument("Epochs must be a positive integer");
            }
        }
        return runMnist(argc >= 3 ? argv[2] : "mnist", epochs);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
