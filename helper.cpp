#include <chrono>
#include <random>
#include <vector>
#include "helper.h"

double dotProduct(const std::vector<double> &v1,
                  const std::vector<double> &v2) {
  double result = 0;
  for (std::size_t i = 0; i < v1.size(); i++) {
    result += v1[i] * v2[i];
  }
  return result;
}

std::vector<double> elementWise(std::vector<double> &vector, double scalar) {
  for (std::size_t i = 0; i < vector.size(); i++) {
    vector[i] = vector[i] * scalar;
  }
  return vector;
}

std::vector<double> vectorSubs(std::vector<double> &vector1,
                               std::vector<double> &vector2) {
  std::vector<double> result(vector1.size());
  for (std::size_t i = 0; i < vector1.size(); i++) {
    result[i] = vector1[i] - vector2[i];
  }
  return result;
}

std::vector<std::vector<double>>
matrixTranspose(std::vector<std::vector<double>> &m) {
  if (m.empty()) return {};
  const auto rows = m.size();
  const auto column = m.front().size();
  std::vector<std::vector<double>> vectorTransform(column, std::vector<double>(rows));
  for (std::size_t i = 0; i < rows; i++) {
    for (std::size_t j = 0; j < column; j++) {
      vectorTransform[j][i] = m[i][j];
    }
  }
  return vectorTransform;
}

std::vector<std::vector<double>> assingWeight(int r, int c) {
  std::random_device randNum;
  std::mt19937 gen(randNum() ^
                   std::chrono::system_clock::now().time_since_epoch().count());
  return assingWeight(r, c, gen);
}

std::vector<std::vector<double>> assingWeight(int r, int c, std::mt19937& rng) {
  std::uniform_real_distribution distNum(-1.0, 1.0);

  std::vector<std::vector<double>> weight(r, std::vector<double>(c));
  for (int i = 0; i < r; i++) {
    for (int j = 0; j < c; j++) {
      weight[i][j] = distNum(rng);
    }
  }
  return weight;
}
