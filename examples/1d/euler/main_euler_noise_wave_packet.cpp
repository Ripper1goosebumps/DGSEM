#include "dgsem1d.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct PrimitiveState {
  double density = 0.0;
  double velocity = 0.0;
  double pressure = 0.0;
};

struct CurvePoint {
  double x = 0.0;
  PrimitiveState primitive;
};

struct CaseResult {
  double k0 = 0.0;
  std::vector<CurvePoint> numerical;
  std::vector<CurvePoint> reference;
  double pressureL2Error = 0.0;
  double minDensity = std::numeric_limits<double>::infinity();
  double minPressure = std::numeric_limits<double>::infinity();
};

constexpr double kPi = 3.14159265358979323846;
constexpr double kGamma = 1.4;
constexpr double kRho0 = 1.0;
constexpr double kP0 = 1.0;
constexpr double kU0 = 0.0;
constexpr double kEpsilon = 1.0e-3;
constexpr int kDegree = 3;
constexpr int kNumElements = 128;
constexpr int kNumModes = 64;
constexpr double kXLeft = 0.0;
constexpr double kXRight = 1.0;
constexpr double kCfl = 0.20;

const std::vector<double> kWaveNumbers = {4.0, 8.0, 12.0};

double soundSpeed0() {
  return std::sqrt(kGamma * kP0 / kRho0);
}

double endTime() {
  return 1.0 / (kU0 + soundSpeed0());
}

double wrapPeriodic(double x) {
  const double length = kXRight - kXLeft;
  double shifted = std::fmod(x - kXLeft, length);
  if (shifted < 0.0) {
    shifted += length;
  }
  return shifted + kXLeft;
}

std::vector<double> makePhases() {
  std::mt19937 rng(20260422);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);

  std::vector<double> phases(kNumModes + 1, 0.0);
  for (int k = 1; k <= kNumModes; ++k) {
    phases[k] = uniform(rng);
  }
  return phases;
}

double energySpectrum(double k, double k0) {
  const double ratio = k / k0;
  return std::pow(ratio, 4.0) * std::exp(-2.0 * ratio * ratio);
}

double pressureProfile(double x, double k0, const std::vector<double>& phases) {
  double noise = 0.0;
  for (int k = 1; k <= kNumModes; ++k) {
    noise += std::sqrt(energySpectrum(static_cast<double>(k), k0)) *
             std::sin(2.0 * kPi * static_cast<double>(k) *
                      (x + phases.at(static_cast<std::size_t>(k))));
  }
  return kP0 * (1.0 + kEpsilon * noise);
}

PrimitiveState primitiveProfile(double x, double k0,
                                const std::vector<double>& phases) {
  const double pressure = pressureProfile(x, k0, phases);
  const double density = kRho0 * std::pow(pressure / kP0, 1.0 / kGamma);
  const double soundSpeed = std::sqrt(kGamma * pressure / density);
  const double velocity =
      kU0 + 2.0 * (soundSpeed - soundSpeed0()) / (kGamma - 1.0);
  return {density, velocity, pressure};
}

PrimitiveState referencePrimitive(double x, double k0, double timeValue,
                                  const std::vector<double>& phases) {
  const double x0 = wrapPeriodic(x - (kU0 + soundSpeed0()) * timeValue);
  return primitiveProfile(x0, k0, phases);
}

Eigen::Vector3d conservativeProfile(const dgsem::EulerEquation1D& equation,
                                    double x, double k0,
                                    const std::vector<double>& phases) {
  const PrimitiveState primitive = primitiveProfile(x, k0, phases);
  return equation.primitiveToConservative(primitive.density, primitive.velocity,
                                          primitive.pressure);
}

std::vector<CurvePoint> collectCurve(const dgsem::DGSpatialOperator1D& spatial,
                                     const dgsem::EulerEquation1D& equation,
                                     const dgsem::Field1D& field) {
  const Eigen::MatrixXd x = spatial.physicalNodes();

  std::vector<CurvePoint> curve;
  curve.reserve(static_cast<std::size_t>(x.size()));
  for (int element = 0; element < field.numElements(); ++element) {
    for (int node = 0; node < field.numNodesPerElement(); ++node) {
      Eigen::Vector3d conservative = Eigen::Vector3d::Zero();
      conservative(0) = field.var(dgsem::EulerEquation1D::kDensityIndex)(node, element);
      conservative(1) = field.var(dgsem::EulerEquation1D::kMomentumIndex)(node, element);
      conservative(2) = field.var(dgsem::EulerEquation1D::kEnergyIndex)(node, element);
      const Eigen::Vector3d primitive = equation.conservativeToPrimitive(conservative);
      curve.push_back({x(node, element), {primitive(0), primitive(1), primitive(2)}});
    }
  }

  std::sort(curve.begin(), curve.end(),
            [](const CurvePoint& left, const CurvePoint& right) {
              return left.x < right.x;
            });
  return curve;
}

std::vector<CurvePoint> sampleReferenceCurve(double k0,
                                             const std::vector<double>& phases,
                                             double timeValue,
                                             int numSamples) {
  std::vector<CurvePoint> curve;
  curve.reserve(static_cast<std::size_t>(numSamples));
  for (int i = 0; i < numSamples; ++i) {
    const double s = static_cast<double>(i) / static_cast<double>(numSamples - 1);
    const double x = kXLeft + (kXRight - kXLeft) * s;
    curve.push_back({x, referencePrimitive(x, k0, timeValue, phases)});
  }
  return curve;
}

double weightedPressureL2Error(const dgsem::DGSpatialOperator1D& spatial,
                               const dgsem::EulerEquation1D& equation,
                               const dgsem::Field1D& numerical,
                               double k0, double timeValue,
                               const std::vector<double>& phases) {
  const Eigen::MatrixXd x = spatial.physicalNodes();
  const Eigen::VectorXd& weights = spatial.reference().weights();
  const Eigen::VectorXd& jacobians = spatial.mesh().jacobians();

  double sum = 0.0;
  for (int element = 0; element < numerical.numElements(); ++element) {
    for (int node = 0; node < numerical.numNodesPerElement(); ++node) {
      Eigen::Vector3d conservative = Eigen::Vector3d::Zero();
      conservative(0) =
          numerical.var(dgsem::EulerEquation1D::kDensityIndex)(node, element);
      conservative(1) =
          numerical.var(dgsem::EulerEquation1D::kMomentumIndex)(node, element);
      conservative(2) =
          numerical.var(dgsem::EulerEquation1D::kEnergyIndex)(node, element);
      const double pressure = equation.pressure(conservative);
      const double referencePressure =
          referencePrimitive(x(node, element), k0, timeValue, phases).pressure;
      const double diff = pressure - referencePressure;
      sum += weights(node) * jacobians(element) * diff * diff;
    }
  }
  return std::sqrt(sum);
}

CaseResult runCase(double k0, const std::vector<double>& phases) {
  auto mesh = std::make_shared<dgsem::SegmentMesh1D>(kXLeft, kXRight, kNumElements);
  auto equation = std::make_shared<dgsem::EulerEquation1D>(kGamma);
  auto flux = std::make_shared<dgsem::HLLCFlux1D>();
  auto boundary = std::make_shared<dgsem::PeriodicHyperbolicBoundary1D>();

  dgsem::DGSpatialOperator1D spatial(dgsem::OrthonormalLegendre1D(kDegree), mesh,
                                     equation, flux, boundary);
  auto integrator = std::make_shared<dgsem::RK4Integrator1D>();
  dgsem::DGSolver1D solver(spatial, integrator);

  const dgsem::Field1D initialState = spatial.sample([&](double x) {
    return conservativeProfile(*equation, x, k0, phases);
  });
  const dgsem::Field1D numerical =
      solver.solveHyperbolicWithCfl(initialState, 0.0, endTime(), kCfl);

  CaseResult result;
  result.k0 = k0;
  result.numerical = collectCurve(spatial, *equation, numerical);
  result.reference = sampleReferenceCurve(k0, phases, endTime(), 3000);
  result.pressureL2Error =
      weightedPressureL2Error(spatial, *equation, numerical, k0, endTime(), phases);

  for (const auto& point : result.numerical) {
    result.minDensity = std::min(result.minDensity, point.primitive.density);
    result.minPressure = std::min(result.minPressure, point.primitive.pressure);
  }
  return result;
}

void writeCurveCsv(const std::filesystem::path& path,
                   const std::vector<CaseResult>& results,
                   bool writeNumerical) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open CSV output file: " + path.string());
  }

  out << "k0,x,density,velocity,pressure\n";
  out << std::fixed << std::setprecision(16);
  for (const auto& result : results) {
    const auto& curve = writeNumerical ? result.numerical : result.reference;
    for (const auto& point : curve) {
      out << result.k0 << ',' << point.x << ',' << point.primitive.density << ','
          << point.primitive.velocity << ',' << point.primitive.pressure << '\n';
    }
  }
}

void writeMetadataCsv(const std::filesystem::path& path,
                      const std::vector<CaseResult>& results) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open metadata CSV output file: " + path.string());
  }

  out << "parameter,value\n";
  out << std::fixed << std::setprecision(16);
  out << "x_left," << kXLeft << '\n';
  out << "x_right," << kXRight << '\n';
  out << "degree," << kDegree << '\n';
  out << "num_elements," << kNumElements << '\n';
  out << "num_modes," << kNumModes << '\n';
  out << "gamma," << kGamma << '\n';
  out << "rho0," << kRho0 << '\n';
  out << "p0," << kP0 << '\n';
  out << "u0," << kU0 << '\n';
  out << "c0," << soundSpeed0() << '\n';
  out << "epsilon," << kEpsilon << '\n';
  out << "time," << endTime() << '\n';
  out << "cfl," << kCfl << '\n';
  out << "flux,HLLC\n";
  for (const auto& result : results) {
    out << "pressure_l2_error_k0_" << result.k0 << ',' << result.pressureL2Error
        << '\n';
    out << "min_density_k0_" << result.k0 << ',' << result.minDensity << '\n';
    out << "min_pressure_k0_" << result.k0 << ',' << result.minPressure << '\n';
  }
}

}  // namespace

int main() {
  const std::vector<double> phases = makePhases();
  std::vector<CaseResult> results;
  results.reserve(kWaveNumbers.size());
  for (double k0 : kWaveNumbers) {
    results.push_back(runCase(k0, phases));
  }

  const std::filesystem::path outputDir = "docs/results/1d/euler/noise_wave_packet";
  std::filesystem::create_directories(outputDir);
  const std::filesystem::path numericalPath =
      outputDir / "dgsem_euler_noise_wave_packet_numerical.csv";
  const std::filesystem::path referencePath =
      outputDir / "dgsem_euler_noise_wave_packet_reference.csv";
  const std::filesystem::path metadataPath =
      outputDir / "dgsem_euler_noise_wave_packet_metadata.csv";

  writeCurveCsv(numericalPath, results, true);
  writeCurveCsv(referencePath, results, false);
  writeMetadataCsv(metadataPath, results);

  std::cout << "Euler aerodynamic noise wave-packet propagation\n";
  std::cout << "Degree = " << kDegree << ", K = " << kNumElements
            << ", modes = " << kNumModes << ", t = " << endTime() << "\n";
  std::cout << "Flux = HLLC, boundary = periodic, integrator = RK4\n";
  for (const auto& result : results) {
    std::cout << "k0 = " << result.k0
              << ", pressure L2 error = " << result.pressureL2Error
              << ", min density = " << result.minDensity
              << ", min pressure = " << result.minPressure << "\n";
  }
  std::cout << "Numerical CSV : " << numericalPath << "\n";
  std::cout << "Reference CSV : " << referencePath << "\n";
  std::cout << "Metadata CSV  : " << metadataPath << "\n";

  return 0;
}
