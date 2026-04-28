#include "dgsem1d.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct ConvergenceRow {
  int degree = 0;
  int numElements = 0;
  double densityL2Error = 0.0;
  double observedOrder = std::numeric_limits<double>::quiet_NaN();
  double expectedOrder = 0.0;
};

constexpr double kGamma = 1.4;
constexpr double kBackgroundDensity = 1.0;
constexpr double kDensityAmplitude = 0.2;
constexpr double kVelocity = 1.0;
constexpr double kPressure = 1.0;
constexpr double kXLeft = -0.5;
constexpr double kXRight = 0.5;
constexpr double kEndTime = 0.2;
constexpr double kCfl = 0.1;

const std::vector<int> kDegrees = {1, 2, 3, 4};
const std::vector<int> kMeshSizes = {10, 20, 40, 80, 160};

double wrapPeriodic(double x, double left, double right) {
  const double length = right - left;
  double y = std::fmod(x - left, length);
  if (y < 0.0) {
    y += length;
  }
  return y + left;
}

double entropyWaveDensity(double x) {
  const double pi = std::acos(-1.0);
  return kBackgroundDensity + kDensityAmplitude * std::sin(2.0 * pi * x);
}

double exactDensity(double x, double t) {
  const double x0 = wrapPeriodic(x - kVelocity * t, kXLeft, kXRight);
  return entropyWaveDensity(x0);
}

Eigen::Vector3d exactConservativeState(const dgsem::EulerEquation1D& equation,
                                       double x, double t) {
  return equation.primitiveToConservative(exactDensity(x, t), kVelocity, kPressure);
}

double weightedDensityL2Error(const dgsem::DGSpatialOperator1D& spatial,
                              const dgsem::Field1D& numerical,
                              const dgsem::Field1D& exact) {
  numerical.assertCompatible(exact, "weightedDensityL2Error");

  const Eigen::VectorXd& weights = spatial.reference().weights();
  const Eigen::VectorXd& jacobians = spatial.mesh().jacobians();

  double accum = 0.0;
  for (int element = 0; element < numerical.numElements(); ++element) {
    const Eigen::ArrayXd diff2 =
        (numerical.var(dgsem::EulerEquation1D::kDensityIndex).col(element) -
         exact.var(dgsem::EulerEquation1D::kDensityIndex).col(element))
            .array()
            .square();
    accum += (weights.array() * diff2).sum() * jacobians(element);
  }

  return std::sqrt(accum);
}

double runCase(int degree, int numElements) {
  auto mesh = std::make_shared<dgsem::SegmentMesh1D>(kXLeft, kXRight, numElements);
  auto equation = std::make_shared<dgsem::EulerEquation1D>(kGamma);
  auto flux = std::make_shared<dgsem::HLLCFlux1D>();
  auto boundary = std::make_shared<dgsem::PeriodicHyperbolicBoundary1D>();

  dgsem::DGSpatialOperator1D spatial(dgsem::OrthonormalLegendre1D(degree), mesh, equation,
                                     flux, boundary);
  auto integrator = std::make_shared<dgsem::RK4Integrator1D>();
  dgsem::DGSolver1D solver(spatial, integrator);

  dgsem::Field1D initialState = spatial.sample([&](double x) {
    return exactConservativeState(*equation, x, 0.0);
  });
  dgsem::Field1D numerical =
      solver.solveHyperbolicWithCfl(initialState, 0.0, kEndTime, kCfl);
  dgsem::Field1D exactOnNodes = spatial.sample([&](double x) {
    return exactConservativeState(*equation, x, kEndTime);
  });

  return weightedDensityL2Error(spatial, numerical, exactOnNodes);
}

void writeCsv(const std::filesystem::path& path, const std::vector<ConvergenceRow>& rows) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open convergence CSV output file: " + path.string());
  }

  out << "degree,num_elements,density_l2_error,observed_order,expected_order\n";
  out << std::fixed << std::setprecision(16);
  for (const auto& row : rows) {
    out << row.degree << "," << row.numElements << "," << row.densityL2Error << ",";
    if (std::isnan(row.observedOrder)) {
      out << "nan,";
    } else {
      out << row.observedOrder << ",";
    }
    out << row.expectedOrder << "\n";
  }
}

}  // namespace

int main() {
  std::vector<ConvergenceRow> rows;

  for (int degree : kDegrees) {
    double previousError = 0.0;
    int previousNumElements = 0;

    for (int numElements : kMeshSizes) {
      const double error = runCase(degree, numElements);
      double order = std::numeric_limits<double>::quiet_NaN();
      if (previousNumElements > 0) {
        order = std::log(previousError / error) /
                std::log(static_cast<double>(numElements) /
                         static_cast<double>(previousNumElements));
      }

      rows.push_back(
          {degree, numElements, error, order, static_cast<double>(degree + 1)});
      previousError = error;
      previousNumElements = numElements;
    }
  }

  const std::filesystem::path outputDir = "docs/results/1d/euler/entropy_wave_convergence";
  std::filesystem::create_directories(outputDir);
  const std::filesystem::path csvPath =
      outputDir / "euler_entropy_wave_convergence.csv";
  writeCsv(csvPath, rows);

  std::cout << "Euler smooth entropy-wave convergence study\n";
  std::cout << "Flux     : HLLC\n";
  std::cout << "Integrator: RK4\n";
  std::cout << "Boundary : periodic\n";
  std::cout << "CSV      : " << csvPath << "\n";
  for (const auto& row : rows) {
    std::cout << "Degree " << row.degree << ", K = " << row.numElements
              << ", error = " << row.densityL2Error;
    if (!std::isnan(row.observedOrder)) {
      std::cout << ", order = " << row.observedOrder;
    }
    std::cout << ", expected = " << row.expectedOrder << "\n";
  }

  return 0;
}
