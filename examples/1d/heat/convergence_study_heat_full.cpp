#include "dgsem1d.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

struct ResultRow {
  int numElements = 0;
  double error = 0.0;
  double observedOrder = std::numeric_limits<double>::quiet_NaN();
};

constexpr int kDegree = 4;

constexpr double kSineXLeft = -1.0;
constexpr double kSineXRight = 1.0;
constexpr double kSineConductivity = 0.10;
constexpr double kSineFinalTime = 0.005;
constexpr double kSineCfl = 0.02;

constexpr double kGaussianXLeft = -4.0;
constexpr double kGaussianXRight = 4.0;
constexpr double kGaussianConductivity = 0.05;
constexpr double kGaussianCenter = 0.0;
constexpr double kGaussianInitialKernelTime = 0.05;
constexpr double kGaussianFinalTime = 0.01;
constexpr double kGaussianCfl = 0.02;

double sineHeatInitial(double x) {
  const double pi = std::acos(-1.0);
  return std::sin(pi * x);
}

double sineHeatExact(double x, double timeValue) {
  const double pi = std::acos(-1.0);
  return std::exp(-kSineConductivity * pi * pi * timeValue) * sineHeatInitial(x);
}

double gaussianFundamentalSolution(double x, double timeShift, double conductivity,
                                   double center) {
  const double pi = std::acos(-1.0);
  const double spread = 4.0 * conductivity * timeShift;
  const double amplitude = 1.0 / std::sqrt(pi * spread);
  const double dx = x - center;
  return amplitude * std::exp(-(dx * dx) / spread);
}

double gaussianHeatInitial(double x) {
  return gaussianFundamentalSolution(x, kGaussianInitialKernelTime,
                                     kGaussianConductivity, kGaussianCenter);
}

double gaussianHeatExact(double x, double timeValue) {
  return gaussianFundamentalSolution(x, kGaussianInitialKernelTime + timeValue,
                                     kGaussianConductivity, kGaussianCenter);
}

double weightedL2Error(const dgsem::DGSpatialOperator1D& spatial,
                       const dgsem::Field1D& numerical,
                       const dgsem::Field1D& exact,
                       int var = 0) {
  numerical.assertCompatible(exact, "weightedL2Error");

  const auto& w = spatial.reference().weights();
  const auto& J = spatial.mesh().jacobians();

  double accum = 0.0;
  for (int e = 0; e < numerical.numElements(); ++e) {
    const Eigen::ArrayXd diff2 =
        (numerical.var(var).col(e) - exact.var(var).col(e)).array().square();
    accum += (w.array() * diff2).sum() * J(e);
  }

  return std::sqrt(accum);
}

void advanceOneStepParabolicRk4(const dgsem::DGSpatialOperator1D& spatial,
                                dgsem::Field1D& state, double dt) {
  const dgsem::Field1D k1 = spatial.computeParabolicRHS(state);
  const dgsem::Field1D k2 = spatial.computeParabolicRHS(state + 0.5 * dt * k1);
  const dgsem::Field1D k3 = spatial.computeParabolicRHS(state + 0.5 * dt * k2);
  const dgsem::Field1D k4 = spatial.computeParabolicRHS(state + dt * k3);

  state += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}

template <typename InitialFunc, typename ExactFunc>
double runHeatSolutionCase(int degree,
                           int numElements,
                           double xLeft,
                           double xRight,
                           double conductivity,
                           double tEnd,
                           double cfl,
                           InitialFunc initialFunc,
                           ExactFunc exactFunc) {
  auto mesh = std::make_shared<dgsem::SegmentMesh1D>(xLeft, xRight, numElements);
  auto equation = std::make_shared<dgsem::HeatConductionEquation1D>(conductivity);

  dgsem::DGSpatialOperator1D spatial(
      dgsem::OrthonormalLegendre1D(degree), mesh, equation,
      dgsem::BoundaryCondition1D::Periodic());

  dgsem::Field1D numerical = spatial.sampleScalar(initialFunc);
  const double dtEstimate = spatial.estimateParabolicDt(numerical, cfl);

  double time = 0.0;
  while (time < tEnd) {
    const double dt = std::min(dtEstimate, tEnd - time);
    advanceOneStepParabolicRk4(spatial, numerical, dt);
    time += dt;
  }

  const dgsem::Field1D exact = spatial.sampleScalar(
      [&](double x) { return exactFunc(x, time); });
  return weightedL2Error(spatial, numerical, exact);
}

template <typename InitialFunc, typename ExactFunc>
std::vector<ResultRow> buildStudy(const std::vector<int>& grids,
                                  int degree,
                                  double xLeft,
                                  double xRight,
                                  double conductivity,
                                  double tEnd,
                                  double cfl,
                                  InitialFunc initialFunc,
                                  ExactFunc exactFunc) {
  std::vector<ResultRow> rows;
  rows.reserve(grids.size());

  for (int K : grids) {
    ResultRow row;
    row.numElements = K;
    row.error = runHeatSolutionCase(degree, K, xLeft, xRight, conductivity, tEnd, cfl,
                                    initialFunc, exactFunc);
    rows.push_back(row);
  }

  for (std::size_t i = 1; i < rows.size(); ++i) {
    rows[i].observedOrder =
        std::log(rows[i - 1].error / rows[i].error) /
        std::log(static_cast<double>(rows[i].numElements) /
                 static_cast<double>(rows[i - 1].numElements));
  }

  return rows;
}

void printTable(const std::string& title, int degree, const std::vector<ResultRow>& rows) {
  std::cout << "\n" << title << " (degree N = " << degree << ")\n";
  std::cout << std::left << std::setw(10) << "K" << std::setw(20)
            << "Weighted L2 error" << "Observed order\n";
  for (const auto& row : rows) {
    std::cout << std::left << std::setw(10) << row.numElements << std::setw(20)
              << std::setprecision(10) << std::scientific << row.error;
    if (std::isnan(row.observedOrder)) {
      std::cout << "-\n";
    } else {
      std::cout << std::fixed << std::setprecision(6) << row.observedOrder << "\n";
    }
  }
}

void writeCsv(const std::filesystem::path& path,
              const std::string& caseName,
              int degree,
              const std::vector<ResultRow>& rows) {
  std::ofstream out(path, std::ios::app);
  if (!out) {
    throw std::runtime_error("Cannot open heat full-solution CSV: " + path.string());
  }

  for (const auto& row : rows) {
    out << caseName << "," << degree << "," << row.numElements << ","
        << std::setprecision(16) << row.error << ",";
    if (std::isnan(row.observedOrder)) {
      out << "nan";
    } else {
      out << row.observedOrder;
    }
    out << "\n";
  }
}

}  // namespace

int main() {
  const std::vector<int> grids = {8, 16, 32, 64, 128};

  const std::vector<ResultRow> sineRows =
      buildStudy(grids, kDegree, kSineXLeft, kSineXRight, kSineConductivity,
                 kSineFinalTime, kSineCfl, sineHeatInitial, sineHeatExact);
  const std::vector<ResultRow> gaussianRows =
      buildStudy(grids, kDegree, kGaussianXLeft, kGaussianXRight,
                 kGaussianConductivity, kGaussianFinalTime, kGaussianCfl,
                 gaussianHeatInitial, gaussianHeatExact);

  printTable("Heat sine-wave full-solution convergence", kDegree, sineRows);
  printTable("Heat Gaussian-pulse full-solution convergence", kDegree, gaussianRows);

  const std::filesystem::path outDir = "docs/results/1d/heat/convergence_full_solution";
  std::filesystem::create_directories(outDir);
  const std::filesystem::path csvPath = outDir / "heat_full_solution_convergence.csv";

  {
    std::ofstream out(csvPath);
    if (!out) {
      throw std::runtime_error(
          "Cannot create heat full-solution CSV: " + csvPath.string());
    }
    out << "case,degree,num_elements,weighted_l2_error,observed_order\n";
  }

  writeCsv(csvPath, "heat_sine_full_solution", kDegree, sineRows);
  writeCsv(csvPath, "heat_gaussian_full_solution", kDegree, gaussianRows);

  std::cout << "\nCSV written to: " << csvPath << "\n";
  return 0;
}
