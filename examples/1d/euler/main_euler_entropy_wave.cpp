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

constexpr double kGamma = 1.4;
constexpr double kBackgroundDensity = 1.0;
constexpr double kDensityAmplitude = 0.2;
constexpr double kVelocity = 1.0;
constexpr double kPressure = 1.0;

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

double exactDensity(double x, double t, double xLeft, double xRight) {
  const double x0 = wrapPeriodic(x - kVelocity * t, xLeft, xRight);
  return entropyWaveDensity(x0);
}

Eigen::Vector3d exactConservativeState(const dgsem::EulerEquation1D& equation,
                                       double x, double t, double xLeft,
                                       double xRight) {
  return equation.primitiveToConservative(exactDensity(x, t, xLeft, xRight), kVelocity,
                                          kPressure);
}

double weightedDensityL2Error(const dgsem::DGSpatialOperator1D& spatial,
                              const dgsem::Field1D& numerical,
                              const dgsem::Field1D& exact) {
  numerical.assertCompatible(exact, "weightedDensityL2Error");

  const auto& weights = spatial.reference().weights();
  const auto& jacobians = spatial.mesh().jacobians();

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

Curve collectDensityCurve(const dgsem::DGSpatialOperator1D& spatial,
                          const dgsem::Field1D& field) {
  const Eigen::MatrixXd x = spatial.physicalNodes();
  const Eigen::MatrixXd& density =
      field.var(dgsem::EulerEquation1D::kDensityIndex);

  if (x.rows() != density.rows() || x.cols() != density.cols()) {
    throw std::runtime_error("collectDensityCurve: x and density shape mismatch.");
  }

  Curve curve;
  curve.reserve(static_cast<std::size_t>(x.size()));
  for (int element = 0; element < x.cols(); ++element) {
    for (int node = 0; node < x.rows(); ++node) {
      curve.emplace_back(x(node, element), density(node, element));
    }
  }

  std::sort(curve.begin(), curve.end(),
            [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
  return curve;
}

Curve sampleExactDensityCurve(double xLeft, double xRight, double timeValue,
                              int numSamples) {
  if (numSamples < 2) {
    throw std::invalid_argument("sampleExactDensityCurve requires at least 2 samples.");
  }

  Curve curve;
  curve.reserve(static_cast<std::size_t>(numSamples));
  for (int i = 0; i < numSamples; ++i) {
    const double s = static_cast<double>(i) / static_cast<double>(numSamples - 1);
    const double x = xLeft + (xRight - xLeft) * s;
    curve.emplace_back(x, exactDensity(x, timeValue, xLeft, xRight));
  }
  return curve;
}

void writeCurveCsv(const std::filesystem::path& path, const Curve& curve,
                   const std::string& xName, const std::string& yName) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open CSV output file: " + path.string());
  }

  out << xName << "," << yName << "\n";
  out << std::fixed << std::setprecision(16);
  for (const auto& [x, y] : curve) {
    out << x << "," << y << "\n";
  }
}

void writeMetadataCsv(const std::filesystem::path& path, double xLeft, double xRight,
                      double timeValue, int degree, int numElements,
                      const std::string& fluxName, double densityError) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open metadata CSV output file: " + path.string());
  }

  out << "parameter,value\n";
  out << std::fixed << std::setprecision(16);
  out << "x_left," << xLeft << "\n";
  out << "x_right," << xRight << "\n";
  out << "time," << timeValue << "\n";
  out << "degree," << degree << "\n";
  out << "num_elements," << numElements << "\n";
  out << "gamma," << kGamma << "\n";
  out << "velocity," << kVelocity << "\n";
  out << "pressure," << kPressure << "\n";
  out << "flux," << fluxName << "\n";
  out << "density_l2_error," << densityError << "\n";
}

}  // namespace

int main() {
  constexpr int kDegree = 4;
  constexpr int kNumElements = 40;
  constexpr double kXLeft = -0.5;
  constexpr double kXRight = 0.5;
  constexpr double kEndTime = 0.2;
  constexpr double kCfl = 0.1;

  auto mesh = std::make_shared<dgsem::SegmentMesh1D>(kXLeft, kXRight, kNumElements);
  auto equation = std::make_shared<dgsem::EulerEquation1D>(kGamma);
  auto flux = std::make_shared<dgsem::HLLCFlux1D>();
  auto boundary = std::make_shared<dgsem::PeriodicHyperbolicBoundary1D>();

  dgsem::DGSpatialOperator1D spatial(dgsem::OrthonormalLegendre1D(kDegree), mesh, equation,
                                     flux, boundary);
  auto integrator = std::make_shared<dgsem::RK4Integrator1D>();
  dgsem::DGSolver1D solver(spatial, integrator);

  dgsem::Field1D initialState = spatial.sample([&](double x) {
    return exactConservativeState(*equation, x, 0.0, kXLeft, kXRight);
  });

  dgsem::Field1D numerical =
      solver.solveHyperbolicWithCfl(initialState, 0.0, kEndTime, kCfl);
  dgsem::Field1D exactOnNodes = spatial.sample([&](double x) {
    return exactConservativeState(*equation, x, kEndTime, kXLeft, kXRight);
  });

  const double densityError = weightedDensityL2Error(spatial, numerical, exactOnNodes);
  const Curve numericalCurve = collectDensityCurve(spatial, numerical);
  const Curve exactCurve = sampleExactDensityCurve(kXLeft, kXRight, kEndTime, 4001);

  const std::filesystem::path outputDir = "docs/results/1d/euler/entropy_wave";
  std::filesystem::create_directories(outputDir);
  const std::filesystem::path numericalCsvPath =
      outputDir / "dgsem_euler_entropy_wave_numerical.csv";
  const std::filesystem::path exactCsvPath =
      outputDir / "dgsem_euler_entropy_wave_exact.csv";
  const std::filesystem::path metadataCsvPath =
      outputDir / "dgsem_euler_entropy_wave_metadata.csv";

  writeCurveCsv(numericalCsvPath, numericalCurve, "x", "rho_numerical");
  writeCurveCsv(exactCsvPath, exactCurve, "x", "rho_exact");
  writeMetadataCsv(metadataCsvPath, kXLeft, kXRight, kEndTime, kDegree, kNumElements,
                   flux->name(), densityError);

  std::cout << "DGSEM Euler entropy-wave example\n";
  std::cout << "Equation       : " << equation->name() << "\n";
  std::cout << "Numerical flux : " << flux->name() << "\n";
  std::cout << "Time integrator: " << integrator->name() << "\n";
  std::cout << "Domain         : [" << kXLeft << ", " << kXRight << "]\n";
  std::cout << "N = " << kDegree << ", K = " << kNumElements
            << ", tEnd = " << kEndTime << "\n";
  std::cout << "Density weighted L2 error = " << densityError << "\n";
  std::cout << "Numerical CSV  : " << numericalCsvPath << "\n";
  std::cout << "Exact CSV      : " << exactCsvPath << "\n";
  std::cout << "Metadata CSV   : " << metadataCsvPath << "\n";

  return 0;
}
