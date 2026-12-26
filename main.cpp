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

std::size_t countMnistCorrect(NeuralNetwork& network, const MnistDataset& data,
                              const std::vector<std::size_t>& indices) {
    std::vector<double> input;
    std::size_t correct = 0;
    for (auto index : indices) {
        data.normalize(index, input);
        const auto logits = network.runs(input);
        const auto prediction = std::max_element(logits.begin(), logits.end()) - logits.begin();
        correct += prediction == data.labels[index];
    }
    return correct;
}

struct MnistResult {
    NeuralNetwork model;
    int hidden = 0;
    int epoch = 0;
    std::size_t correct = 0;
};

MnistResult trainMnist(const MnistDataset& data, std::vector<std::size_t> order,
                       const std::vector<std::size_t>& validation, int hidden, int epochs) {
    constexpr double learningRate = 0.01;
    std::mt19937 weightRng(42);
    std::mt19937 shuffleRng(42);
    auto first = std::make_unique<Linear>(
        MnistDataset::pixelCount, hidden, std::sqrt(6.0 / MnistDataset::pixelCount), &weightRng);
    auto last = std::make_unique<Linear>(
        hidden, MnistDataset::classCount, std::sqrt(6.0 / (hidden + MnistDataset::classCount)), &weightRng);
    const auto& firstLayer = *first;
    const auto& lastLayer = *last;
    NeuralNetwork network;
    network.add(std::move(first));
    network.add(std::make_unique<Relu>());
    network.add(std::move(last));

    MnistResult best;
    best.hidden = hidden;
    std::vector<double> input;
    for (int epoch = 0; epoch < epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), shuffleRng);
        double loss = 0.0;
        for (auto index : order) {
            data.normalize(index, input);
            auto logits = network.runs(input);
            loss += softmaxCrossEntropy(logits, data.labels[index]);
            network.backwardPropagation(logits, learningRate);
        }
        const auto correct = countMnistCorrect(network, data, validation);
        std::cout << "Hidden " << hidden << ", epoch " << epoch + 1 << "/" << epochs
                  << ", training loss " << loss / order.size()
                  << ", validation " << correct << "/" << validation.size() << std::endl;
        if (epoch == 0 || correct > best.correct) {
            best.epoch = epoch + 1;
            best.correct = correct;
            best.model = NeuralNetwork{};
            best.model.add(std::make_unique<Linear>(firstLayer));
            best.model.add(std::make_unique<Relu>());
            best.model.add(std::make_unique<Linear>(lastLayer));
        }
    }
    return best;
}

int runMnist(const std::filesystem::path& directory, int epochs) {
    const auto train = loadMnist(directory, "train");
    constexpr std::size_t validationSize = 5000;
    if (train.images.size() <= validationSize) {
        throw std::runtime_error("MNIST needs more than 5000 training images for the validation split");
    }
    std::vector<std::size_t> training(train.images.size());
    std::iota(training.begin(), training.end(), 0);
    std::mt19937 splitRng(42);
    std::shuffle(training.begin(), training.end(), splitRng);
    const std::vector<std::size_t> validation(training.end() - validationSize, training.end());
    training.resize(training.size() - validationSize);
    std::cout << "Training images: " << training.size()
              << ", validation images: " << validation.size() << std::endl;

    auto narrow = trainMnist(train, training, validation, 64, epochs);
    auto wide = trainMnist(train, training, validation, 128, epochs);
    for (const auto* result : {&narrow, &wide}) {
        std::cout << "Hidden " << result->hidden << ", best epoch " << result->epoch
                  << ", validation accuracy " << 100.0 * result->correct / validation.size()
                  << "%\n";
    }
    auto& best = wide.correct > narrow.correct ? wide : narrow;
    const auto test = loadMnist(directory, "t10k");
    std::vector<std::size_t> testIndices(test.images.size());
    std::iota(testIndices.begin(), testIndices.end(), 0);
    const auto correct = countMnistCorrect(best.model, test, testIndices);
    std::cout << "Selected " << best.hidden << " hidden neurons at epoch " << best.epoch
              << ", test accuracy " << correct << "/" << testIndices.size()
              << " (" << 100.0 * correct / testIndices.size() << "%)\n";
    return 0;
}

int main(int argc, char* argv[]) {
    if (argc == 1) return runXor();

    try {
        if (std::string(argv[1]) != "mnist" || argc > 4) {
            throw std::invalid_argument("Usage: neural-network [mnist [directory [epochs]]]");
        }
        int epochs = 15;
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
