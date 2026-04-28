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

constexpr int kMode = 5;

double wrapPeriodic(double x, double left, double right) {
  const double length = right - left;
  double y = std::fmod(x - left, length);
  if (y < 0.0) {
    y += length;
  }
  return y + left;
}

double sineInitial(double x) {
  const double pi = std::acos(-1.0);
  return std::sin(2.0 * static_cast<double>(kMode) * pi * x);
}

double sineExact(double x, double t, double speed, double left, double right) {
  const double x0 = wrapPeriodic(x - speed * t, left, right);
  return sineInitial(x0);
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
                       double speed,
                       int numSamples) {
  if (numSamples < 2) {
    throw std::invalid_argument("sampleExactCurve requires at least 2 samples.");
  }

  Curve curve;
  curve.reserve(static_cast<std::size_t>(numSamples));
  for (int i = 0; i < numSamples; ++i) {
    const double s = static_cast<double>(i) / static_cast<double>(numSamples - 1);
    const double x = xLeft + (xRight - xLeft) * s;
    curve.emplace_back(x, sineExact(x, timeValue, speed, xLeft, xRight));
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
                      double speed,
                      double timeValue,
                      int degree,
                      int numElements,
                      double l2Error) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open metadata CSV file: " + path.string());
  }

  out << "parameter,value\n";
  out << std::fixed << std::setprecision(16);
  out << "x_left," << xLeft << "\n";
  out << "x_right," << xRight << "\n";
  out << "speed," << speed << "\n";
  out << "time," << timeValue << "\n";
  out << "degree," << degree << "\n";
  out << "num_elements," << numElements << "\n";
  out << "mode," << kMode << "\n";
  out << "weighted_l2_error," << l2Error << "\n";
}

}  // namespace

int main() {
  constexpr int N = 4;
  constexpr int K = 50;
  constexpr double xLeft = -0.5;
  constexpr double xRight = 0.5;
  constexpr double speed = 1.0;
  constexpr double tEnd = 0.20;

  auto mesh = std::make_shared<dgsem::SegmentMesh1D>(xLeft, xRight, K);
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation>(speed);

  dgsem::DGSpatialOperator1D spatial(
      dgsem::OrthonormalLegendre1D(N), mesh, equation,
      dgsem::BoundaryCondition1D::Periodic());

  auto integrator = std::make_shared<dgsem::RK4Integrator1D>();
  dgsem::DGSolver1D solver(spatial, integrator);

  dgsem::Field1D numerical =
      spatial.sampleScalar([](double x) { return sineInitial(x); });

  const double dxMin = mesh->elementSizes().minCoeff();
  const double dtCfl = 0.10 * dxMin / ((2.0 * N + 1.0) * std::abs(speed));

  double time = 0.0;
  while (time < tEnd) {
    const double dt = std::min(dtCfl, tEnd - time);
    solver.advanceOneStepHyperbolic(numerical, dt);
    time += dt;
  }

  dgsem::Field1D exactOnNodes = spatial.sampleScalar(
      [&](double x) { return sineExact(x, time, speed, xLeft, xRight); });

  const double l2Error = weightedL2Error(spatial, numerical, exactOnNodes);
  const Curve numericalCurve = collectCurve(spatial, numerical);
  const Curve exactCurve = sampleExactCurve(xLeft, xRight, time, speed, 4001);

  const std::filesystem::path outputDir = "docs/results/1d/advection/sine_wave";
  std::filesystem::create_directories(outputDir);
  const std::filesystem::path numericalCsvPath =
      outputDir / "dgsem_sine_wave_advection_numerical.csv";
  const std::filesystem::path exactCsvPath =
      outputDir / "dgsem_sine_wave_advection_exact.csv";
  const std::filesystem::path metaCsvPath =
      outputDir / "dgsem_sine_wave_advection_metadata.csv";

  writeCurveCsv(numericalCsvPath, numericalCurve, "x", "u_numerical");
  writeCurveCsv(exactCsvPath, exactCurve, "x", "u_exact");
  writeMetadataCsv(metaCsvPath, xLeft, xRight, speed, time, N, K, l2Error);

  std::cout << "DGSEM sine-wave advection example\n";
  std::cout << "Equation       : " << equation->name() << "\n";
  std::cout << "Time integrator: " << integrator->name() << "\n";
  std::cout << "Domain         : [" << xLeft << ", " << xRight << "]\n";
  std::cout << "Mode m         : " << kMode << "\n";
  std::cout << "N = " << N << ", K = " << K << ", tEnd = " << time << "\n";
  std::cout << "Weighted L2 error = " << l2Error << "\n";
  std::cout << "Numerical CSV  : " << numericalCsvPath << "\n";
  std::cout << "Exact CSV      : " << exactCsvPath << "\n";
  std::cout << "Metadata CSV   : " << metaCsvPath << "\n";

  return 0;
}
