#include "dgsem1d.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

struct PrimitiveState {
  double density = 0.0;
  double velocity = 0.0;
  double pressure = 0.0;
};

struct NumericalSample {
  std::string fluxName;
  double x = 0.0;
  double density = 0.0;
  double velocity = 0.0;
  double pressure = 0.0;
};

struct ExactSample {
  double x = 0.0;
  double density = 0.0;
  double velocity = 0.0;
  double pressure = 0.0;
};

struct FluxRunResult {
  std::string fluxName;
  dgsem::Field1D state;
  double minDensity = 0.0;
  double minPressure = 0.0;
};

struct RiemannStarRegion {
  double pressureStar = 0.0;
  double velocityStar = 0.0;
  double densityStarLeft = 0.0;
  double densityStarRight = 0.0;
};

constexpr double kGamma = 1.4;
constexpr double kXLeft = 0.0;
constexpr double kXRight = 1.0;
constexpr double kDiscontinuity = 0.5;
constexpr double kEndTime = 0.14;
constexpr double kCfl = 0.2;
constexpr int kDegree = 0;
constexpr int kNumElements = 300;
constexpr int kExactSamples = 4001;

PrimitiveState laxLeftState() { return {0.445, 0.698, 3.528}; }

PrimitiveState laxRightState() { return {0.5, 0.0, 0.571}; }

double soundSpeed(const PrimitiveState& state) {
  return std::sqrt(kGamma * state.pressure / state.density);
}

Eigen::Vector3d toConservative(const dgsem::EulerEquation1D& equation,
                               const PrimitiveState& state) {
  return equation.primitiveToConservative(state.density, state.velocity, state.pressure);
}

Eigen::Vector3d laxInitialState(const dgsem::EulerEquation1D& equation, double x) {
  return toConservative(equation, x < kDiscontinuity ? laxLeftState() : laxRightState());
}

std::shared_ptr<dgsem::HyperbolicBoundaryCondition1D> makeLaxBoundary(
    const dgsem::EulerEquation1D& equation) {
  return std::make_shared<dgsem::DirichletHyperbolicBoundary1D>(
      toConservative(equation, laxLeftState()), toConservative(equation, laxRightState()));
}

void pressureFunction(const PrimitiveState& state, double pressure,
                      double& functionValue, double& derivativeValue) {
  const double acousticSpeed = soundSpeed(state);

  if (pressure > state.pressure) {
    const double coefficientA = 2.0 / ((kGamma + 1.0) * state.density);
    const double coefficientB =
        (kGamma - 1.0) / (kGamma + 1.0) * state.pressure;
    const double sqrtTerm = std::sqrt(coefficientA / (pressure + coefficientB));
    functionValue = (pressure - state.pressure) * sqrtTerm;
    derivativeValue =
        sqrtTerm * (1.0 - 0.5 * (pressure - state.pressure) / (pressure + coefficientB));
    return;
  }

  const double exponent = (kGamma - 1.0) / (2.0 * kGamma);
  const double pressureRatio = pressure / state.pressure;
  functionValue = 2.0 * acousticSpeed / (kGamma - 1.0) *
                  (std::pow(pressureRatio, exponent) - 1.0);
  derivativeValue = std::pow(pressureRatio, -(kGamma + 1.0) / (2.0 * kGamma)) /
                    (state.density * acousticSpeed);
}

RiemannStarRegion solveStarRegion(const PrimitiveState& left, const PrimitiveState& right) {
  const double acousticLeft = soundSpeed(left);
  const double acousticRight = soundSpeed(right);

  double pressure = std::max(
      1.0e-8,
      0.5 * (left.pressure + right.pressure) -
          0.125 * (right.velocity - left.velocity) *
              (left.density + right.density) * (acousticLeft + acousticRight));

  for (int iter = 0; iter < 100; ++iter) {
    double functionLeft = 0.0;
    double derivativeLeft = 0.0;
    double functionRight = 0.0;
    double derivativeRight = 0.0;
    pressureFunction(left, pressure, functionLeft, derivativeLeft);
    pressureFunction(right, pressure, functionRight, derivativeRight);

    const double residual =
        functionLeft + functionRight + right.velocity - left.velocity;
    const double derivative = derivativeLeft + derivativeRight;
    const double delta = residual / derivative;

    pressure = std::max(1.0e-8, pressure - delta);
    if (std::abs(delta) < 1.0e-12) {
      break;
    }
  }

  double functionLeft = 0.0;
  double derivativeLeft = 0.0;
  double functionRight = 0.0;
  double derivativeRight = 0.0;
  pressureFunction(left, pressure, functionLeft, derivativeLeft);
  pressureFunction(right, pressure, functionRight, derivativeRight);

  const double velocityStar =
      0.5 * (left.velocity + right.velocity + functionRight - functionLeft);

  double densityStarLeft = 0.0;
  if (pressure > left.pressure) {
    const double ratio = pressure / left.pressure;
    densityStarLeft =
        left.density * (ratio + (kGamma - 1.0) / (kGamma + 1.0)) /
        (((kGamma - 1.0) / (kGamma + 1.0)) * ratio + 1.0);
  } else {
    densityStarLeft = left.density * std::pow(pressure / left.pressure, 1.0 / kGamma);
  }

  double densityStarRight = 0.0;
  if (pressure > right.pressure) {
    const double ratio = pressure / right.pressure;
    densityStarRight =
        right.density * (ratio + (kGamma - 1.0) / (kGamma + 1.0)) /
        (((kGamma - 1.0) / (kGamma + 1.0)) * ratio + 1.0);
  } else {
    densityStarRight = right.density * std::pow(pressure / right.pressure, 1.0 / kGamma);
  }

  return {pressure, velocityStar, densityStarLeft, densityStarRight};
}

PrimitiveState sampleExact(double x, double timeValue, const PrimitiveState& left,
                           const PrimitiveState& right,
                           const RiemannStarRegion& starRegion) {
  if (timeValue <= 0.0) {
    return x < kDiscontinuity ? left : right;
  }

  const double xi = (x - kDiscontinuity) / timeValue;
  const double acousticLeft = soundSpeed(left);
  const double acousticRight = soundSpeed(right);
  const double acousticStarLeft =
      acousticLeft * std::pow(starRegion.pressureStar / left.pressure,
                              (kGamma - 1.0) / (2.0 * kGamma));
  const double acousticStarRight =
      acousticRight * std::pow(starRegion.pressureStar / right.pressure,
                               (kGamma - 1.0) / (2.0 * kGamma));

  if (xi <= starRegion.velocityStar) {
    if (starRegion.pressureStar > left.pressure) {
      const double shockSpeed =
          left.velocity - acousticLeft *
                              std::sqrt((kGamma + 1.0) / (2.0 * kGamma) *
                                            starRegion.pressureStar / left.pressure +
                                        (kGamma - 1.0) / (2.0 * kGamma));
      if (xi <= shockSpeed) {
        return left;
      }
      return {starRegion.densityStarLeft, starRegion.velocityStar,
              starRegion.pressureStar};
    }

    const double headSpeed = left.velocity - acousticLeft;
    const double tailSpeed = starRegion.velocityStar - acousticStarLeft;

    if (xi <= headSpeed) {
      return left;
    }
    if (xi >= tailSpeed) {
      return {starRegion.densityStarLeft, starRegion.velocityStar,
              starRegion.pressureStar};
    }

    const double velocity =
        2.0 / (kGamma + 1.0) *
        (acousticLeft + 0.5 * (kGamma - 1.0) * left.velocity + xi);
    const double acoustic =
        2.0 / (kGamma + 1.0) *
        (acousticLeft + 0.5 * (kGamma - 1.0) * (left.velocity - xi));
    const double density =
        left.density * std::pow(acoustic / acousticLeft, 2.0 / (kGamma - 1.0));
    const double pressure =
        left.pressure *
        std::pow(acoustic / acousticLeft, 2.0 * kGamma / (kGamma - 1.0));
    return {density, velocity, pressure};
  }

  if (starRegion.pressureStar > right.pressure) {
    const double shockSpeed =
        right.velocity + acousticRight *
                             std::sqrt((kGamma + 1.0) / (2.0 * kGamma) *
                                           starRegion.pressureStar / right.pressure +
                                       (kGamma - 1.0) / (2.0 * kGamma));
    if (xi >= shockSpeed) {
      return right;
    }
    return {starRegion.densityStarRight, starRegion.velocityStar,
            starRegion.pressureStar};
  }

  const double headSpeed = right.velocity + acousticRight;
  const double tailSpeed = starRegion.velocityStar + acousticStarRight;

  if (xi >= headSpeed) {
    return right;
  }
  if (xi <= tailSpeed) {
    return {starRegion.densityStarRight, starRegion.velocityStar,
            starRegion.pressureStar};
  }

  const double velocity =
      2.0 / (kGamma + 1.0) *
      (-acousticRight + 0.5 * (kGamma - 1.0) * right.velocity + xi);
  const double acoustic =
      2.0 / (kGamma + 1.0) *
      (acousticRight - 0.5 * (kGamma - 1.0) * (right.velocity - xi));
  const double density =
      right.density * std::pow(acoustic / acousticRight, 2.0 / (kGamma - 1.0));
  const double pressure =
      right.pressure *
      std::pow(acoustic / acousticRight, 2.0 * kGamma / (kGamma - 1.0));
  return {density, velocity, pressure};
}

FluxRunResult runFluxCase(
    const std::string& fluxName,
    const std::shared_ptr<dgsem::HyperbolicNumericalFlux1D>& flux) {
  auto mesh = std::make_shared<dgsem::SegmentMesh1D>(kXLeft, kXRight, kNumElements);
  auto equation = std::make_shared<dgsem::EulerEquation1D>(kGamma);
  auto boundary = makeLaxBoundary(*equation);

  dgsem::DGSpatialOperator1D spatial(dgsem::OrthonormalLegendre1D(kDegree), mesh, equation,
                                     flux, boundary);
  auto integrator = std::make_shared<dgsem::SSPRK3Integrator1D>();
  dgsem::DGSolver1D solver(spatial, integrator);

  dgsem::Field1D initialState =
      spatial.sample([&](double x) { return laxInitialState(*equation, x); });
  dgsem::Field1D numerical =
      solver.solveHyperbolicWithCfl(initialState, 0.0, kEndTime, kCfl);

  double minDensity = std::numeric_limits<double>::infinity();
  double minPressure = std::numeric_limits<double>::infinity();
  for (int element = 0; element < numerical.numElements(); ++element) {
    for (int node = 0; node < numerical.numNodesPerElement(); ++node) {
      Eigen::Vector3d state = Eigen::Vector3d::Zero();
      state(0) = numerical.var(0)(node, element);
      state(1) = numerical.var(1)(node, element);
      state(2) = numerical.var(2)(node, element);
      minDensity = std::min(minDensity, equation->density(state));
      minPressure = std::min(minPressure, equation->pressure(state));
    }
  }

  return {fluxName, std::move(numerical), minDensity, minPressure};
}

std::vector<NumericalSample> collectNumericalGridSamples(
    const dgsem::DGSpatialOperator1D& spatial, const dgsem::EulerEquation1D& equation,
    const dgsem::Field1D& state, const std::string& fluxName) {
  const Eigen::MatrixXd x = spatial.physicalNodes();
  std::vector<NumericalSample> samples;
  samples.reserve(static_cast<std::size_t>(x.size()));

  for (int element = 0; element < x.cols(); ++element) {
    for (int node = 0; node < x.rows(); ++node) {
      Eigen::Vector3d conservativeState = Eigen::Vector3d::Zero();
      conservativeState(0) = state.var(0)(node, element);
      conservativeState(1) = state.var(1)(node, element);
      conservativeState(2) = state.var(2)(node, element);
      const Eigen::Vector3d primitiveState =
          equation.conservativeToPrimitive(conservativeState);
      samples.push_back(
          {fluxName, x(node, element), primitiveState(0), primitiveState(1), primitiveState(2)});
    }
  }

  std::sort(samples.begin(), samples.end(),
            [](const NumericalSample& lhs, const NumericalSample& rhs) {
              return lhs.x < rhs.x;
            });
  return samples;
}

std::vector<ExactSample> sampleExactCurve(const PrimitiveState& left,
                                          const PrimitiveState& right,
                                          const RiemannStarRegion& starRegion) {
  std::vector<ExactSample> samples;
  samples.reserve(static_cast<std::size_t>(kExactSamples));

  for (int i = 0; i < kExactSamples; ++i) {
    const double s = static_cast<double>(i) / static_cast<double>(kExactSamples - 1);
    const double x = kXLeft + (kXRight - kXLeft) * s;
    const PrimitiveState state = sampleExact(x, kEndTime, left, right, starRegion);
    samples.push_back({x, state.density, state.velocity, state.pressure});
  }

  return samples;
}

void writeNumericalCsv(const std::filesystem::path& path,
                       const std::vector<NumericalSample>& samples) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open numerical CSV output file: " + path.string());
  }

  out << "flux,x,density,velocity,pressure\n";
  out << std::fixed << std::setprecision(16);
  for (const auto& sample : samples) {
    out << sample.fluxName << "," << sample.x << "," << sample.density << ","
        << sample.velocity << "," << sample.pressure << "\n";
  }
}

void writeExactCsv(const std::filesystem::path& path,
                   const std::vector<ExactSample>& samples) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open exact CSV output file: " + path.string());
  }

  out << "x,density,velocity,pressure\n";
  out << std::fixed << std::setprecision(16);
  for (const auto& sample : samples) {
    out << sample.x << "," << sample.density << "," << sample.velocity << ","
        << sample.pressure << "\n";
  }
}

void writeMetadataCsv(const std::filesystem::path& path,
                      const std::vector<FluxRunResult>& results,
                      const RiemannStarRegion& starRegion) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open metadata CSV output file: " + path.string());
  }

  out << "parameter,value\n";
  out << std::fixed << std::setprecision(16);
  out << "x_left," << kXLeft << "\n";
  out << "x_right," << kXRight << "\n";
  out << "discontinuity," << kDiscontinuity << "\n";
  out << "time," << kEndTime << "\n";
  out << "degree," << kDegree << "\n";
  out << "num_elements," << kNumElements << "\n";
  out << "gamma," << kGamma << "\n";
  out << "cfl," << kCfl << "\n";
  out << "left_density," << laxLeftState().density << "\n";
  out << "left_velocity," << laxLeftState().velocity << "\n";
  out << "left_pressure," << laxLeftState().pressure << "\n";
  out << "right_density," << laxRightState().density << "\n";
  out << "right_velocity," << laxRightState().velocity << "\n";
  out << "right_pressure," << laxRightState().pressure << "\n";
  out << "pressure_star," << starRegion.pressureStar << "\n";
  out << "velocity_star," << starRegion.velocityStar << "\n";
  for (const auto& result : results) {
    out << result.fluxName << "_min_density," << result.minDensity << "\n";
    out << result.fluxName << "_min_pressure," << result.minPressure << "\n";
  }
}

}  // namespace

int main() {
  auto equation = std::make_shared<dgsem::EulerEquation1D>(kGamma);
  const PrimitiveState left = laxLeftState();
  const PrimitiveState right = laxRightState();
  const std::vector<std::shared_ptr<dgsem::HyperbolicNumericalFlux1D>> fluxes = {
      std::make_shared<dgsem::RusanovFlux1D>(), std::make_shared<dgsem::HLLFlux1D>(),
      std::make_shared<dgsem::HLLCFlux1D>()};
  const RiemannStarRegion starRegion = solveStarRegion(left, right);

  std::vector<FluxRunResult> results;
  std::vector<NumericalSample> numericalSamples;

  for (const auto& flux : fluxes) {
    FluxRunResult result = runFluxCase(flux->name(), flux);

    auto mesh = std::make_shared<dgsem::SegmentMesh1D>(kXLeft, kXRight, kNumElements);
    auto boundary = makeLaxBoundary(*equation);
    dgsem::DGSpatialOperator1D spatial(dgsem::OrthonormalLegendre1D(kDegree), mesh, equation,
                                       flux, boundary);

    std::vector<NumericalSample> samples =
        collectNumericalGridSamples(spatial, *equation, result.state, flux->name());
    numericalSamples.insert(numericalSamples.end(), samples.begin(), samples.end());
    results.push_back(std::move(result));
  }

  const std::vector<ExactSample> exactSamples = sampleExactCurve(left, right, starRegion);

  const std::filesystem::path outputDir = "docs/results/1d/euler/lax_shock_tube";
  std::filesystem::create_directories(outputDir);
  const std::filesystem::path numericalCsvPath =
      outputDir / "dgsem_euler_lax_numerical.csv";
  const std::filesystem::path exactCsvPath =
      outputDir / "dgsem_euler_lax_exact.csv";
  const std::filesystem::path metadataCsvPath =
      outputDir / "dgsem_euler_lax_metadata.csv";

  writeNumericalCsv(numericalCsvPath, numericalSamples);
  writeExactCsv(exactCsvPath, exactSamples);
  writeMetadataCsv(metadataCsvPath, results, starRegion);

  std::cout << "DGSEM Lax shock-tube example\n";
  std::cout << "Equation       : " << equation->name() << "\n";
  std::cout << "Domain         : [" << kXLeft << ", " << kXRight << "]\n";
  std::cout << "Discontinuity  : x = " << kDiscontinuity << "\n";
  std::cout << "N = " << kDegree << ", K = " << kNumElements
            << ", tEnd = " << kEndTime << ", CFL = " << kCfl << "\n";
  std::cout << "Numerical CSV  : " << numericalCsvPath << "\n";
  std::cout << "Exact CSV      : " << exactCsvPath << "\n";
  std::cout << "Metadata CSV   : " << metadataCsvPath << "\n";
  for (const auto& result : results) {
    std::cout << result.fluxName << " min density = " << result.minDensity
              << ", min pressure = " << result.minPressure << "\n";
  }

  return 0;
}
