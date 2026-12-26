#ifndef HELPER_H
#define HELPER_H

#include <random>
#include <vector>

double dotProduct(const std::vector<double>& v1, const std::vector<double>& v2);
std::vector<double> elementWise(std::vector<double>& vector, double scalar);
std::vector<double> vectorSubs(std::vector<double>& vector1, std::vector<double>& vector2);
std::vector<std::vector<double>> matrixTranspose(std::vector<std::vector<double>>& m);
std::vector<std::vector<double>> assingWeight(int r, int c);
std::vector<std::vector<double>> assingWeight(int r, int c, std::mt19937& rng);


#endif
