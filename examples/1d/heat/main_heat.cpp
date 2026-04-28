#include "dgsem1d.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Curve = std::vector<std::pair<double, double>>;

constexpr int kMode = 1;

double sineInitial(double x) {
  const double pi = std::acos(-1.0);
  return std::sin(2.0 * static_cast<double>(kMode) * pi * x);
}

double heatExact(double x, double t, double conductivity) {
  const double pi = std::acos(-1.0);
  const double wavenumber = 2.0 * static_cast<double>(kMode) * pi;
  const double decay = std::exp(-conductivity * wavenumber * wavenumber * t);
  return decay * sineInitial(x);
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

Curve collectCurve(const dgsem::DGSpatialOperator1D& spatial,
                   const dgsem::Field1D& field,
                   int var = 0) {
  const Eigen::MatrixXd X = spatial.physicalNodes();
  const Eigen::MatrixXd& U = field.var(var);

  if (X.rows() != U.rows() || X.cols() != U.cols()) {
    throw std::runtime_error("collectCurve: X and U shape mismatch.");
  }

  Curve curve;
  curve.reserve(static_cast<std::size_t>(X.size()));
  for (int e = 0; e < X.cols(); ++e) {
    for (int i = 0; i < X.rows(); ++i) {
      curve.emplace_back(X(i, e), U(i, e));
    }
  }

  std::sort(curve.begin(), curve.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  return curve;
}

Curve sampleExactCurve(double xLeft,
                       double xRight,
                       double timeValue,
                       double conductivity,
                       int numSamples) {
  if (numSamples < 2) {
    throw std::invalid_argument("sampleExactCurve requires at least 2 samples.");
  }

  Curve curve;
  curve.reserve(static_cast<std::size_t>(numSamples));
  for (int i = 0; i < numSamples; ++i) {
    const double s = static_cast<double>(i) / static_cast<double>(numSamples - 1);
    const double x = xLeft + (xRight - xLeft) * s;
    curve.emplace_back(x, heatExact(x, timeValue, conductivity));
  }
  return curve;
}

void writeCurveCsv(const std::filesystem::path& path,
                   const Curve& curve,
                   const std::string& xName,
                   const std::string& yName) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open CSV output file: " + path.string());
  }

  out << xName << "," << yName << "\n";
  out << std::fixed << std::setprecision(16);
  for (const auto& point : curve) {
    out << point.first << "," << point.second << "\n";
  }
}

void writeMetadataCsv(const std::filesystem::path& path,
                      double xLeft,
                      double xRight,
                      double conductivity,
                      double timeValue,
                      int degree,
                      int numElements,
                      double dtEstimate,
                      double dtUsed,
                      double l2Error) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open metadata CSV file: " + path.string());
  }

  out << "parameter,value\n";
  out << std::fixed << std::setprecision(16);
  out << "x_left," << xLeft << "\n";
  out << "x_right," << xRight << "\n";
  out << "conductivity," << conductivity << "\n";
  out << "time," << timeValue << "\n";
  out << "degree," << degree << "\n";
  out << "num_elements," << numElements << "\n";
  out << "mode," << kMode << "\n";
  out << "dt_estimate," << dtEstimate << "\n";
  out << "dt_used," << dtUsed << "\n";
  out << "weighted_l2_error," << l2Error << "\n";
}

}  // namespace

int main() {
  constexpr int N = 4;
  constexpr int K = 32;
  constexpr double xLeft = -0.5;
  constexpr double xRight = 0.5;
  constexpr double conductivity = 0.10;
  constexpr double tEnd = 0.10;
  constexpr double diffusionCfl = 0.05;

  auto mesh = std::make_shared<dgsem::SegmentMesh1D>(xLeft, xRight, K);
  auto equation = std::make_shared<dgsem::HeatConductionEquation1D>(conductivity);

  dgsem::DGSpatialOperator1D spatial(
      dgsem::OrthonormalLegendre1D(N), mesh, equation,
      dgsem::BoundaryCondition1D::Periodic());

  auto integrator = std::make_shared<dgsem::BackwardEulerParabolicIntegrator1D>();
  dgsem::DGSolver1D solver(spatial, integrator);

  dgsem::Field1D initialState =
      spatial.sampleScalar([](double x) { return sineInitial(x); });

  const double dtEstimate = spatial.estimateParabolicDt(initialState, diffusionCfl);
  const double dt = std::min(20.0 * dtEstimate, tEnd);
  dgsem::Field1D numerical =
      solver.solveParabolic(initialState, 0.0, tEnd, dt);
  dgsem::Field1D exactOnNodes =
      spatial.sampleScalar([&](double x) { return heatExact(x, tEnd, conductivity); });

  const double l2Error = weightedL2Error(spatial, numerical, exactOnNodes);
  const Curve numericalCurve = collectCurve(spatial, numerical);
  const Curve exactCurve = sampleExactCurve(xLeft, xRight, tEnd, conductivity, 4001);

  const std::filesystem::path outputDir = "docs/results/1d/heat/sine_decay";
  std::filesystem::create_directories(outputDir);
  const std::filesystem::path numericalCsvPath =
      outputDir / "dgsem_heat_conduction_numerical.csv";
  const std::filesystem::path exactCsvPath =
      outputDir / "dgsem_heat_conduction_exact.csv";
  const std::filesystem::path metaCsvPath =
      outputDir / "dgsem_heat_conduction_metadata.csv";

  writeCurveCsv(numericalCsvPath, numericalCurve, "x", "u_numerical");
  writeCurveCsv(exactCsvPath, exactCurve, "x", "u_exact");
  writeMetadataCsv(metaCsvPath, xLeft, xRight, conductivity, tEnd, N, K, dtEstimate, dt,
                   l2Error);

  std::cout << "DGSEM heat-conduction example\n";
  std::cout << "Equation        : " << equation->name() << "\n";
  std::cout << "Time integrator : " << integrator->name() << "\n";
  std::cout << "Domain          : [" << xLeft << ", " << xRight << "]\n";
  std::cout << "Mode m          : " << kMode << "\n";
  std::cout << "N = " << N << ", K = " << K << ", tEnd = " << tEnd << "\n";
  std::cout << "Conductivity    : " << conductivity << "\n";
  std::cout << "Estimated dt    : " << dtEstimate << "\n";
  std::cout << "Used dt         : " << dt << "\n";
  std::cout << "Weighted L2 error = " << l2Error << "\n";
  std::cout << "Numerical CSV   : " << numericalCsvPath << "\n";
  std::cout << "Exact CSV       : " << exactCsvPath << "\n";
  std::cout << "Metadata CSV    : " << metaCsvPath << "\n";

  return 0;
}
