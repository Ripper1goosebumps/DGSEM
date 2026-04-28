#include "dgsem1d.hpp"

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

constexpr int kSineMode = 1;
constexpr double kSineXLeft = -0.5;
constexpr double kSineXRight = 0.5;
constexpr double kSineConductivity = 0.10;

constexpr double kGaussianXLeft = -1.0;
constexpr double kGaussianXRight = 1.0;
constexpr double kGaussianConductivity = 0.05;
constexpr double kGaussianCenter = 0.0;
constexpr double kGaussianInitialKernelTime = 0.20;

double sineHeatInitial(double x) {
  const double pi = std::acos(-1.0);
  return std::sin(2.0 * static_cast<double>(kSineMode) * pi * x);
}

double sineHeatExactRhs(double x) {
  const double pi = std::acos(-1.0);
  const double wavenumber = 2.0 * static_cast<double>(kSineMode) * pi;
  return -kSineConductivity * wavenumber * wavenumber * sineHeatInitial(x);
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

double gaussianHeatExactRhs(double x) {
  const double tau = kGaussianInitialKernelTime;
  const double value =
      gaussianFundamentalSolution(x, tau, kGaussianConductivity, kGaussianCenter);
  const double dx = x - kGaussianCenter;
  return value *
         (-1.0 / (2.0 * tau) + (dx * dx) /
                                   (4.0 * kGaussianConductivity * tau * tau));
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

template <typename InitialFunc, typename ExactRhsFunc>
double runParabolicOperatorCase(int degree,
                                int numElements,
                                double xLeft,
                                double xRight,
                                double conductivity,
                                InitialFunc initialFunc,
                                ExactRhsFunc exactRhsFunc) {
  auto mesh = std::make_shared<dgsem::SegmentMesh1D>(xLeft, xRight, numElements);
  auto equation = std::make_shared<dgsem::HeatConductionEquation1D>(conductivity);

  dgsem::DGSpatialOperator1D spatial(
      dgsem::OrthonormalLegendre1D(degree), mesh, equation,
      dgsem::BoundaryCondition1D::Periodic());

  const dgsem::Field1D state = spatial.sampleScalar(initialFunc);
  const dgsem::Field1D numericalRhs = spatial.computeParabolicRHS(state);
  const dgsem::Field1D exactRhs = spatial.sampleScalar(exactRhsFunc);

  return weightedL2Error(spatial, numericalRhs, exactRhs);
}

template <typename InitialFunc, typename ExactRhsFunc>
std::vector<ResultRow> buildStudy(const std::vector<int>& grids,
                                  int degree,
                                  double xLeft,
                                  double xRight,
                                  double conductivity,
                                  InitialFunc initialFunc,
                                  ExactRhsFunc exactRhsFunc) {
  std::vector<ResultRow> rows;
  rows.reserve(grids.size());

  for (int K : grids) {
    ResultRow row;
    row.numElements = K;
    row.error = runParabolicOperatorCase(degree, K, xLeft, xRight, conductivity,
                                         initialFunc, exactRhsFunc);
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
    throw std::runtime_error("Cannot open heat convergence CSV: " + path.string());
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
  constexpr int degree = 4;

  const std::vector<ResultRow> sineRows =
      buildStudy(grids, degree, kSineXLeft, kSineXRight, kSineConductivity,
                 sineHeatInitial, sineHeatExactRhs);
  const std::vector<ResultRow> gaussianRows =
      buildStudy(grids, degree, kGaussianXLeft, kGaussianXRight,
                 kGaussianConductivity, gaussianHeatInitial, gaussianHeatExactRhs);

  printTable("Heat sine-wave spatial convergence", degree, sineRows);
  printTable("Heat Gaussian-pulse spatial convergence", degree, gaussianRows);

  const std::filesystem::path outDir = "docs/results/1d/heat/convergence_rhs";
  std::filesystem::create_directories(outDir);
  const std::filesystem::path csvPath = outDir / "heat_convergence_study.csv";

  {
    std::ofstream out(csvPath);
    if (!out) {
      throw std::runtime_error("Cannot create heat convergence CSV: " + csvPath.string());
    }
    out << "case,degree,num_elements,weighted_l2_error,observed_order\n";
  }

  writeCsv(csvPath, "heat_sine", degree, sineRows);
  writeCsv(csvPath, "heat_gaussian", degree, gaussianRows);

  std::cout << "\nCSV written to: " << csvPath << "\n";
  return 0;
}
