#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

struct MnistDataset {
    static constexpr int side = 28;
    static constexpr int pixelCount = side * side;
    static constexpr int classCount = 10;
    using Image = std::array<std::uint8_t, pixelCount>;

    std::vector<Image> images;
    std::vector<std::uint8_t> labels;

    void normalize(std::size_t index, std::vector<double>& input) const {
        input.resize(pixelCount);
        for (std::size_t i = 0; i < input.size(); ++i) {
            input[i] = images[index][i] / 255.0;
        }
    }
};

inline std::uint32_t readIdxNumber(std::istream& stream) {
    std::array<unsigned char, 4> bytes{};
    if (!stream.read(reinterpret_cast<char*>(bytes.data()), bytes.size())) {
        throw std::runtime_error("Incomplete MNIST IDX header");
    }
    std::uint32_t value = 0;
    for (auto byte : bytes) {
        value = (value << 8) | byte;
    }
    return value;
}

inline MnistDataset loadMnist(const std::filesystem::path& directory, const std::string& split) {
    const auto imagePath = directory / (split + "-images-idx3-ubyte");
    const auto labelPath = directory / (split + "-labels-idx1-ubyte");
    std::ifstream images(imagePath, std::ios::binary);
    std::ifstream labels(labelPath, std::ios::binary);
    if (!images) throw std::runtime_error("Cannot open " + imagePath.string());
    if (!labels) throw std::runtime_error("Cannot open " + labelPath.string());

    if (readIdxNumber(images) != 2051 || readIdxNumber(labels) != 2049) {
        throw std::runtime_error("Invalid MNIST IDX file type for " + split);
    }
    const auto count = readIdxNumber(images);
    if (count == 0 || readIdxNumber(labels) != count ||
        readIdxNumber(images) != MnistDataset::side || readIdxNumber(images) != MnistDataset::side ||
        std::filesystem::file_size(imagePath) != 16 + std::uintmax_t(count) * MnistDataset::pixelCount ||
        std::filesystem::file_size(labelPath) != 8 + std::uintmax_t(count)) {
        throw std::runtime_error("Invalid MNIST dimensions or file size for " + split);
    }

    MnistDataset data;
    data.images.resize(count);
    data.labels.resize(count);
    for (auto& image : data.images) {
        if (!images.read(reinterpret_cast<char*>(image.data()), image.size())) {
            throw std::runtime_error("Incomplete MNIST images for " + split);
        }
    }
    if (!labels.read(reinterpret_cast<char*>(data.labels.data()), data.labels.size())) {
        throw std::runtime_error("Incomplete MNIST labels for " + split);
    }
    for (auto label : data.labels) {
        if (label >= MnistDataset::classCount) {
            throw std::runtime_error("Invalid MNIST digit label for " + split);
        }
    }
    return data;
}
