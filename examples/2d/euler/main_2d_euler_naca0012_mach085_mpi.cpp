#include "dgsem2d.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kGamma = 1.4;
constexpr double kGasConstant = 287.87;
constexpr double kPressureInf = 1.0;
constexpr double kDensityInf = kPressureInf / kGasConstant;
constexpr double kMachInf = 0.85;
constexpr double kAngleOfAttackDegrees = 1.0;
constexpr int kDegree = 3;
constexpr double kDefaultEndTime = 20.0;
constexpr double kDefaultCfl = 0.1;
constexpr double kDefaultMaximumCfl = 1.0;
constexpr double kDefaultMinimumCfl = 1.0e-8;
constexpr double kDefaultCflGrowthFactor = 1.1;
constexpr double kDefaultCflGrowthResidualFactor = 0.95;
constexpr int kDefaultCflGrowthInterval = 500;
constexpr double kDefaultCflRollbackFactor = 0.5;
constexpr int kDefaultMaximumStepRetries = 20;
constexpr double kDefaultResidualTolerance = 1.0e-6;
constexpr int kDefaultResidualInterval = 500;
constexpr int kDefaultMaximumSteps = 200000;
constexpr int kDefaultAnalysisInterval = 500;
constexpr int kDefaultSaveInterval = 500;
constexpr double kShortEndTime = 1.0e-4;
constexpr int kShortMaximumSteps = 5;
constexpr double kHgAlphaMax = 0.5;
constexpr double kHgAlphaMin = 0.001;
constexpr bool kHgAlphaSmooth = true;
constexpr double kDensityFloor = 1.0e-10 * kDensityInf;
constexpr double kPressureFloor = 1.0e-10 * kPressureInf;
constexpr double kPositivityDensityFloor = 10.0 * kDensityFloor;
constexpr double kPositivityPressureFloor = 10.0 * kPressureFloor;

const std::filesystem::path kMeshPath =
    "examples/2d/mesh/data/naca0012_refined_l1.mesh";
const std::filesystem::path kDefaultOutputDir =
    "docs/results/2d/euler/naca0012_mach085_mpi";
constexpr const char* kOutputBaseName =
    "dgsem2d_euler_naca0012_mach085_mpi";

struct RunConfig {
  double endTime = kDefaultEndTime;
  double cfl = kDefaultCfl;
  double maximumCfl = kDefaultMaximumCfl;
  double minimumCfl = kDefaultMinimumCfl;
  double cflGrowthFactor = kDefaultCflGrowthFactor;
  double cflGrowthResidualFactor = kDefaultCflGrowthResidualFactor;
  int cflGrowthInterval = kDefaultCflGrowthInterval;
  double cflRollbackFactor = kDefaultCflRollbackFactor;
  int maximumStepRetries = kDefaultMaximumStepRetries;
  double residualTolerance = kDefaultResidualTolerance;
  int residualInterval = kDefaultResidualInterval;
  int maximumSteps = kDefaultMaximumSteps;
  int analysisInterval = kDefaultAnalysisInterval;
  int saveInterval = kDefaultSaveInterval;
  std::filesystem::path outputDir = kDefaultOutputDir;
  bool rampCfl = true;
  bool runToTime = false;
  bool shortRun = false;
};

struct Diagnostics {
  double minDensity = std::numeric_limits<double>::infinity();
  double minPressure = std::numeric_limits<double>::infinity();
  double maxDensity = -std::numeric_limits<double>::infinity();
  double maxPressure = -std::numeric_limits<double>::infinity();
  double maxMach = 0.0;
};

struct HgSummary {
  double minAlpha = 0.0;
  double meanAlpha = 0.0;
  double maxAlpha = 0.0;
  int activeElements = 0;
};

struct PhysicalBounds {
  double minDensity = std::numeric_limits<double>::infinity();
  double minPressure = std::numeric_limits<double>::infinity();
};

struct ResidualNorms {
  std::array<double, 4> absolute{};
  std::array<double, 4> relative{};
  double maximumRelative = std::numeric_limits<double>::infinity();
};

struct RunSummary {
  int acceptedSteps = 0;
  int rejectedSteps = 0;
  int cflIncreases = 0;
  double finalTime = 0.0;
  double initialDt = 0.0;
  double minDt = std::numeric_limits<double>::infinity();
  double maxDt = 0.0;
  double finalCfl = 0.0;
  double minAcceptedCfl = std::numeric_limits<double>::infinity();
  double maxAcceptedCfl = 0.0;
  double elapsedSeconds = 0.0;
  bool reachedResidualTolerance = false;
  std::string stopReason;
};

RunConfig parseArguments(int argc, char* argv[]) {
  RunConfig config;
  for (int argument = 1; argument < argc; ++argument) {
    const std::string option(argv[argument]);
    const auto requireValue = [&](const char* optionName) -> const char* {
      if (argument + 1 >= argc) {
        throw std::invalid_argument(std::string("Missing value for ") +
                                    optionName);
      }
      return argv[++argument];
    };

    if (option == "--t-end") {
      config.endTime = std::stod(requireValue("--t-end"));
    } else if (option == "--cfl") {
      config.cfl = std::stod(requireValue("--cfl"));
    } else if (option == "--cfl-max") {
      config.maximumCfl = std::stod(requireValue("--cfl-max"));
    } else if (option == "--cfl-min") {
      config.minimumCfl = std::stod(requireValue("--cfl-min"));
    } else if (option == "--cfl-growth-factor") {
      config.cflGrowthFactor =
          std::stod(requireValue("--cfl-growth-factor"));
    } else if (option == "--cfl-growth-residual-factor") {
      config.cflGrowthResidualFactor =
          std::stod(requireValue("--cfl-growth-residual-factor"));
    } else if (option == "--cfl-growth-interval") {
      config.cflGrowthInterval =
          std::stoi(requireValue("--cfl-growth-interval"));
    } else if (option == "--cfl-rollback-factor") {
      config.cflRollbackFactor =
          std::stod(requireValue("--cfl-rollback-factor"));
    } else if (option == "--max-step-retries") {
      config.maximumStepRetries =
          std::stoi(requireValue("--max-step-retries"));
    } else if (option == "--fixed-cfl") {
      config.rampCfl = false;
    } else if (option == "--residual-tolerance") {
      config.residualTolerance =
          std::stod(requireValue("--residual-tolerance"));
    } else if (option == "--residual-interval") {
      config.residualInterval =
          std::stoi(requireValue("--residual-interval"));
    } else if (option == "--max-steps") {
      config.maximumSteps = std::stoi(requireValue("--max-steps"));
    } else if (option == "--run-to-time") {
      config.runToTime = true;
    } else if (option == "--analysis-interval") {
      config.analysisInterval =
          std::stoi(requireValue("--analysis-interval"));
    } else if (option == "--save-interval") {
      config.saveInterval = std::stoi(requireValue("--save-interval"));
    } else if (option == "--output-dir") {
      config.outputDir = requireValue("--output-dir");
    } else if (option == "--short") {
      config.shortRun = true;
    } else {
      throw std::invalid_argument("Unknown option: " + option);
    }
  }

  if (!std::isfinite(config.endTime) || config.endTime <= 0.0 ||
      !std::isfinite(config.cfl) || config.cfl <= 0.0 ||
      !std::isfinite(config.maximumCfl) ||
      config.maximumCfl < config.cfl ||
      !std::isfinite(config.minimumCfl) || config.minimumCfl <= 0.0 ||
      config.minimumCfl > config.cfl) {
    throw std::invalid_argument(
        "Time and CFL values must be positive with cfl_min <= cfl <= "
        "cfl_max.");
  }
  if (!std::isfinite(config.cflGrowthFactor) ||
      config.cflGrowthFactor <= 1.0 ||
      !std::isfinite(config.cflGrowthResidualFactor) ||
      config.cflGrowthResidualFactor <= 0.0 ||
      config.cflGrowthInterval <= 0 ||
      !std::isfinite(config.cflRollbackFactor) ||
      config.cflRollbackFactor <= 0.0 || config.cflRollbackFactor >= 1.0 ||
      config.maximumStepRetries <= 0 ||
      !std::isfinite(config.residualTolerance) ||
      config.residualTolerance <= 0.0 || config.residualInterval <= 0 ||
      config.maximumSteps <= 0 || config.analysisInterval <= 0 ||
      config.saveInterval <= 0) {
    throw std::invalid_argument(
        "CFL control, residual, step, and output intervals are invalid.");
  }
  if (config.shortRun) {
    config.endTime = std::min(config.endTime, kShortEndTime);
    config.maximumSteps = std::min(config.maximumSteps, kShortMaximumSteps);
    config.analysisInterval = 1;
    config.residualInterval = 1;
    config.saveInterval = config.maximumSteps;
    config.runToTime = false;
  }
  return config;
}

double angleOfAttackRadians() {
  return kAngleOfAttackDegrees * kPi / 180.0;
}

double freestreamSoundSpeed() {
  return std::sqrt(kGamma * kPressureInf / kDensityInf);
}

Eigen::Vector4d freestreamState(const dgsem::EulerEquation2D& equation) {
  const double speed = kMachInf * freestreamSoundSpeed();
  const double angle = angleOfAttackRadians();
  return equation.primitiveToConservative(
      kDensityInf, speed * std::cos(angle), speed * std::sin(angle),
      kPressureInf);
}

class TrixiFarfieldEulerBoundary2D final
    : public dgsem::HyperbolicBoundaryCondition2D {
 public:
  explicit TrixiFarfieldEulerBoundary2D(Eigen::Vector4d state)
      : state_(std::move(state)) {}

  std::string name() const override { return "TrixiEulerHLLFarfield2D"; }

  void validateForEquation(
      const dgsem::HyperbolicEquation2D& equation) const override {
    if (dynamic_cast<const dgsem::EulerEquation2D*>(&equation) == nullptr) {
      throw std::invalid_argument(
          "TrixiFarfieldEulerBoundary2D requires EulerEquation2D.");
    }
  }

  Eigen::VectorXd exteriorState(
      const dgsem::HyperbolicEquation2D& equation,
      const dgsem::HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override {
    (void)equation;
    (void)faceGeometry;
    (void)interiorState;
    (void)time;
    return state_;
  }

  Eigen::VectorXd numericalFlux(
      const dgsem::HyperbolicEquation2D& equation,
      const dgsem::HyperbolicNumericalFlux2D& defaultNumericalFlux,
      const dgsem::HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override {
    (void)defaultNumericalFlux;
    (void)time;
    return hllFlux_.evaluate(equation, interiorState, state_,
                             faceGeometry.outwardNormal);
  }

 private:
  Eigen::Vector4d state_ = Eigen::Vector4d::Zero();
  dgsem::HLLFlux2D hllFlux_;
};

class TrixiSlipWallEulerBoundary2D final
    : public dgsem::HyperbolicBoundaryCondition2D {
 public:
  std::string name() const override { return "TrixiEulerSlipWallFlux2D"; }

  void validateForEquation(
      const dgsem::HyperbolicEquation2D& equation) const override {
    reflectedStateBoundary_.validateForEquation(equation);
  }

  Eigen::VectorXd exteriorState(
      const dgsem::HyperbolicEquation2D& equation,
      const dgsem::HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override {
    return reflectedStateBoundary_.exteriorState(
        equation, faceGeometry, interiorState, time);
  }

  Eigen::VectorXd numericalFlux(
      const dgsem::HyperbolicEquation2D& equation,
      const dgsem::HyperbolicNumericalFlux2D& defaultNumericalFlux,
      const dgsem::HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override {
    (void)defaultNumericalFlux;
    (void)time;
    const auto* euler = dynamic_cast<const dgsem::EulerEquation2D*>(&equation);
    if (euler == nullptr) {
      throw std::invalid_argument(
          "TrixiSlipWallEulerBoundary2D requires EulerEquation2D.");
    }
    Eigen::Vector4d flux = Eigen::Vector4d::Zero();
    const double pressure = euler->pressure(interiorState);
    flux(dgsem::EulerEquation2D::kMomentumXIndex) =
        pressure * faceGeometry.outwardNormal.x();
    flux(dgsem::EulerEquation2D::kMomentumYIndex) =
        pressure * faceGeometry.outwardNormal.y();
    return flux;
  }

 private:
  dgsem::SlipWallEulerBoundary2D reflectedStateBoundary_;
};

std::shared_ptr<dgsem::HyperbolicBoundaryRegistry2D> makeBoundary(
    const Eigen::Vector4d& freeStream) {
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  auto farfield =
      std::make_shared<TrixiFarfieldEulerBoundary2D>(freeStream);
  auto slipWall = std::make_shared<TrixiSlipWallEulerBoundary2D>();
  boundary->registerBoundary("Left", farfield)
      .registerBoundary("Right", farfield)
      .registerBoundary("Top", farfield)
      .registerBoundary("Bottom", farfield)
      .registerBoundary("AirfoilBottom", slipWall)
      .registerBoundary("AirfoilTop", slipWall);
  return boundary;
}

std::shared_ptr<dgsem::VolumeIntegral2D> makeVolumeIntegral(
    const dgsem::HennemannGassnerShockIndicator2D& shockIndicator,
    const std::shared_ptr<dgsem::HyperbolicNumericalFlux2D>& surfaceFlux) {
  auto highOrder = std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
      std::make_shared<dgsem::EulerRanochaFlux2D>());
  return std::make_shared<dgsem::VolumeIntegralShockCapturingHG2D>(
      shockIndicator, highOrder, surfaceFlux);
}

Eigen::Vector4d nodalState(const dgsem::Field2D& state, int node,
                           int element) {
  Eigen::Vector4d value = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    value(variable) = state.var(variable)(node, element);
  }
  return value;
}

Diagnostics computeLocalDiagnostics(const dgsem::EulerEquation2D& equation,
                                    const dgsem::Field2D& state) {
  Diagnostics diagnostics;
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(state, node, element);
      const double density = equation.density(conservative);
      const double pressure = equation.pressure(conservative);
      const double mach =
          equation.velocity(conservative).norm() /
          equation.soundSpeed(conservative);
      diagnostics.minDensity = std::min(diagnostics.minDensity, density);
      diagnostics.minPressure = std::min(diagnostics.minPressure, pressure);
      diagnostics.maxDensity = std::max(diagnostics.maxDensity, density);
      diagnostics.maxPressure = std::max(diagnostics.maxPressure, pressure);
      diagnostics.maxMach = std::max(diagnostics.maxMach, mach);
    }
  }
  return diagnostics;
}

Diagnostics reduceDiagnostics(const Diagnostics& local,
                              MPI_Comm communicator) {
  Diagnostics global;
  global.minDensity =
      dgsem::mpiAllReduceMin(local.minDensity, communicator);
  global.minPressure =
      dgsem::mpiAllReduceMin(local.minPressure, communicator);
  global.maxDensity =
      dgsem::mpiAllReduceMax(local.maxDensity, communicator);
  global.maxPressure =
      dgsem::mpiAllReduceMax(local.maxPressure, communicator);
  global.maxMach = dgsem::mpiAllReduceMax(local.maxMach, communicator);
  return global;
}

PhysicalBounds computeLocalPhysicalBounds(
    const dgsem::EulerEquation2D& equation, const dgsem::Field2D& state) {
  PhysicalBounds bounds;
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(state, node, element);
      const double density =
          conservative(dgsem::EulerEquation2D::kDensityIndex);
      if (!std::isfinite(density) || density <= 0.0) {
        bounds.minDensity = -std::numeric_limits<double>::infinity();
        bounds.minPressure = -std::numeric_limits<double>::infinity();
        return bounds;
      }
      const double momentumX =
          conservative(dgsem::EulerEquation2D::kMomentumXIndex);
      const double momentumY =
          conservative(dgsem::EulerEquation2D::kMomentumYIndex);
      const double energy =
          conservative(dgsem::EulerEquation2D::kEnergyIndex);
      const double pressure =
          (equation.gamma() - 1.0) *
          (energy - 0.5 *
                        (momentumX * momentumX + momentumY * momentumY) /
                        density);
      if (!std::isfinite(momentumX) || !std::isfinite(momentumY) ||
          !std::isfinite(energy) || !std::isfinite(pressure)) {
        bounds.minDensity = -std::numeric_limits<double>::infinity();
        bounds.minPressure = -std::numeric_limits<double>::infinity();
        return bounds;
      }
      bounds.minDensity = std::min(bounds.minDensity, density);
      bounds.minPressure = std::min(bounds.minPressure, pressure);
    }
  }
  return bounds;
}

PhysicalBounds computeLocalCellAveragePhysicalBounds(
    const dgsem::EulerEquation2D& equation,
    const dgsem::DGSpatialOperator2D& spatial,
    const dgsem::Field2D& state) {
  const Eigen::VectorXd& weights = spatial.reference().weights();
  PhysicalBounds bounds;
  for (int element = 0; element < state.numElements(); ++element) {
    const Eigen::VectorXd weightedJacobians =
        weights.array() * spatial.mesh().jacobians().col(element).array();
    const double measure = weightedJacobians.sum();
    if (!std::isfinite(measure) || measure <= 0.0) {
      return {-std::numeric_limits<double>::infinity(),
              -std::numeric_limits<double>::infinity()};
    }

    Eigen::Vector4d average = Eigen::Vector4d::Zero();
    for (int variable = 0; variable < 4; ++variable) {
      average(variable) =
          weightedJacobians.dot(state.var(variable).col(element)) / measure;
    }
    const double density = average(dgsem::EulerEquation2D::kDensityIndex);
    const double momentumX =
        average(dgsem::EulerEquation2D::kMomentumXIndex);
    const double momentumY =
        average(dgsem::EulerEquation2D::kMomentumYIndex);
    const double energy = average(dgsem::EulerEquation2D::kEnergyIndex);
    if (!average.allFinite() || density <= 0.0) {
      return {-std::numeric_limits<double>::infinity(),
              -std::numeric_limits<double>::infinity()};
    }
    const double pressure =
        (equation.gamma() - 1.0) *
        (energy - 0.5 * (momentumX * momentumX + momentumY * momentumY) /
                      density);
    if (!std::isfinite(pressure)) {
      return {-std::numeric_limits<double>::infinity(),
              -std::numeric_limits<double>::infinity()};
    }
    bounds.minDensity = std::min(bounds.minDensity, density);
    bounds.minPressure = std::min(bounds.minPressure, pressure);
  }
  return bounds;
}

PhysicalBounds reducePhysicalBounds(const PhysicalBounds& local,
                                    MPI_Comm communicator) {
#if DGSEM_USE_MPI
  const std::array<double, 2> localValues = {
      local.minDensity, local.minPressure};
  std::array<double, 2> globalValues{};
  if (MPI_Allreduce(localValues.data(), globalValues.data(),
                    static_cast<int>(globalValues.size()), MPI_DOUBLE,
                    MPI_MIN, communicator) != MPI_SUCCESS) {
    throw std::runtime_error("MPI_Allreduce physical bounds failed.");
  }
  return {globalValues[0], globalValues[1]};
#else
  (void)communicator;
  return local;
#endif
}

bool isPhysical(const PhysicalBounds& bounds) {
  return std::isfinite(bounds.minDensity) &&
         std::isfinite(bounds.minPressure) &&
         bounds.minDensity > kDensityFloor &&
         bounds.minPressure > kPressureFloor;
}

class NonphysicalStageError final : public std::runtime_error {
 public:
  explicit NonphysicalStageError(PhysicalBounds bounds)
      : std::runtime_error("NACA0012 SSPRK54 stage is nonphysical."),
        bounds_(bounds) {}

  const PhysicalBounds& bounds() const noexcept { return bounds_; }

 private:
  PhysicalBounds bounds_;
};

class MPIEulerPositivityStageHook2D final
    : public dgsem::HyperbolicStageHook2D {
 public:
  explicit MPIEulerPositivityStageHook2D(
      const dgsem::EulerEquation2D& equation)
      : equation_(equation),
        positivityLimiter_(kPositivityDensityFloor,
                           kPositivityPressureFloor) {}

  std::string name() const override { return "MPIEulerPositivity"; }

  void apply(const dgsem::DGSpatialOperator2D& spatial,
             dgsem::Field2D& state) const override {
    const PhysicalBounds averageBounds =
        computeLocalCellAveragePhysicalBounds(equation_, spatial, state);
    if (!isPhysical(averageBounds)) {
      throw NonphysicalStageError(averageBounds);
    }
    positivityLimiter_.apply(spatial, state);
    checkLocalState(state);
  }

  void applyWithMPIInterfaceFaces(
      const dgsem::DGSpatialOperator2D& spatial, dgsem::Field2D& state,
      const dgsem::StaticLocalMesh2D& localMesh,
      MPI_Comm communicator) const override {
    (void)localMesh;
    applyGlobally(spatial, state, communicator);
  }

  void applyWithMPIInterfaceFaces(
      const dgsem::DGSpatialOperator2D& spatial, dgsem::Field2D& state,
      const dgsem::StaticLocalMesh2D& localMesh,
      const dgsem::MPIInterfaceExchangeCache2D& exchangeCache) const override {
    (void)localMesh;
    applyGlobally(spatial, state, exchangeCache.communicator());
  }

 private:
  void checkLocalState(const dgsem::Field2D& state) const {
    const PhysicalBounds bounds =
        computeLocalPhysicalBounds(equation_, state);
    if (!isPhysical(bounds)) {
      throw NonphysicalStageError(bounds);
    }
  }

  void applyGlobally(const dgsem::DGSpatialOperator2D& spatial,
                     dgsem::Field2D& state,
                     MPI_Comm communicator) const {
    const PhysicalBounds averageBounds = reducePhysicalBounds(
        computeLocalCellAveragePhysicalBounds(equation_, spatial, state),
        communicator);
    if (!isPhysical(averageBounds)) {
      throw NonphysicalStageError(averageBounds);
    }
    positivityLimiter_.apply(spatial, state);
    const PhysicalBounds bounds = reducePhysicalBounds(
        computeLocalPhysicalBounds(equation_, state), communicator);
    if (!isPhysical(bounds)) {
      throw NonphysicalStageError(bounds);
    }
  }

  const dgsem::EulerEquation2D& equation_;
  dgsem::EulerPositivityPreservingHook2D positivityLimiter_;
};

std::array<double, 4> globalRhsNorms(
    const dgsem::DGSpatialOperator2D& spatial,
    const dgsem::Field2D& state, double time,
    const dgsem::StaticLocalMesh2D& localMesh,
    const dgsem::MPIInterfaceExchangeCache2D& exchangeCache,
    MPI_Comm communicator) {
  const dgsem::Field2D rhs =
      spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
          state, time, localMesh, exchangeCache);
  std::array<double, 4> norms{};
  for (int variable = 0; variable < 4; ++variable) {
    norms[variable] =
        spatial.globalVariableL2Norm(rhs, variable, communicator);
  }
  return norms;
}

ResidualNorms normalizeResiduals(
    const std::array<double, 4>& absolute,
    const std::array<double, 4>& initial) {
  ResidualNorms residuals;
  residuals.absolute = absolute;
  residuals.maximumRelative = 0.0;
  for (int variable = 0; variable < 4; ++variable) {
    const double scale = std::max(initial[variable], 1.0e-30);
    residuals.relative[variable] = absolute[variable] / scale;
    residuals.maximumRelative =
        std::max(residuals.maximumRelative, residuals.relative[variable]);
  }
  return residuals;
}

std::array<double, 4> globalStateNorms(
    const dgsem::DGSpatialOperator2D& spatial,
    const dgsem::Field2D& state, MPI_Comm communicator) {
  std::array<double, 4> norms{};
  for (int variable = 0; variable < 4; ++variable) {
    norms[variable] =
        spatial.globalVariableL2Norm(state, variable, communicator);
  }
  return norms;
}

HgSummary reduceHgSummary(const Eigen::VectorXd& alpha,
                         MPI_Comm communicator) {
  const double localElements = static_cast<double>(alpha.size());
  const double globalElements =
      dgsem::mpiAllReduceSum(localElements, communicator);
  const double localMin = alpha.size() > 0 ? alpha.minCoeff() : 0.0;
  const double localMax = alpha.size() > 0 ? alpha.maxCoeff() : 0.0;
  int localActive = 0;
  for (int element = 0; element < alpha.size(); ++element) {
    if (alpha(element) > 0.0) {
      ++localActive;
    }
  }

  HgSummary summary;
  summary.minAlpha = dgsem::mpiAllReduceMin(localMin, communicator);
  summary.maxAlpha = dgsem::mpiAllReduceMax(localMax, communicator);
  summary.meanAlpha =
      globalElements > 0.0
          ? dgsem::mpiAllReduceSum(alpha.sum(), communicator) / globalElements
          : 0.0;
  summary.activeElements = static_cast<int>(dgsem::mpiAllReduceSum(
      static_cast<double>(localActive), communicator));
  return summary;
}

std::string stepQuantity(int step) {
  std::ostringstream stream;
  stream << "solution_step" << std::setw(8) << std::setfill('0') << step;
  return stream.str();
}

void writeSnapshot(const RunConfig& config, const std::string& quantity,
                   const dgsem::EulerEquation2D& equation,
                   const dgsem::DGSpatialOperator2D& spatial,
                   const dgsem::StaticLocalMesh2D& localMesh,
                   const dgsem::Field2D& state, double timeValue, int rank) {
  dgsem::writeMPIEulerStateSolutionCsv2D(
      dgsem::mpiRankCsvPath(config.outputDir, kOutputBaseName, quantity, rank),
      equation, spatial.mesh(), localMesh, state, timeValue, rank);
}

void removeOldSolutionFiles(const std::filesystem::path& outputDir) {
  if (!std::filesystem::exists(outputDir)) {
    return;
  }
  const std::string prefix =
      std::string(kOutputBaseName) + "_solution_";
  for (const std::filesystem::directory_entry& entry :
       std::filesystem::directory_iterator(outputDir)) {
    const std::string filename = entry.path().filename().string();
    if (entry.is_regular_file() && filename.rfind(prefix, 0) == 0 &&
        entry.path().extension() == ".csv") {
      std::filesystem::remove(entry.path());
    }
  }
}

void writeMetadata(const RunConfig& config, int numRanks,
                   int geometryDegree, int globalElements,
                   int partitionedElements, int maximumMpiNeighbors,
                   const RunSummary& run,
                   const ResidualNorms& residuals,
                   const std::array<double, 4>& stateNorms,
                   const Diagnostics& diagnostics,
                   const HgSummary& hgSummary) {
  const std::filesystem::path path =
      config.outputDir /
      "dgsem2d_euler_naca0012_mach085_mpi_metadata.csv";
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open NACA0012 metadata file: " +
                             path.string());
  }
  out << "degree,geometry_degree,mesh_refinement_level,amr_enabled,gamma,"
         "gas_constant,p_inf,rho_inf,mach_inf,angle_of_attack_degrees,"
         "maximum_time,maximum_steps,run_to_time,cfl_initial,cfl_final,"
         "cfl_minimum_used,cfl_maximum_used,cfl_maximum_allowed,"
         "cfl_ramp_enabled,cfl_growth_factor,cfl_growth_residual_factor,"
         "cfl_growth_interval,"
         "cfl_rollback_factor,maximum_step_retries,integrator,stage_hook,"
         "density_floor,pressure_floor,positivity_density_floor,"
         "positivity_pressure_floor,"
         "local_time_stepping,surface_flux,farfield_flux,volume_flux,"
         "volume_integral,hg_alpha_max,hg_alpha_min,hg_alpha_smooth,"
         "num_ranks,maximum_mpi_neighbors,mpi_exchange,global_elements,"
         "partitioned_elements,accepted_steps,rejected_steps,cfl_increases,"
         "final_time,initial_dt,min_dt,max_dt,stop_reason,"
         "reached_residual_tolerance,residual_tolerance,residual_interval,"
         "residual_rho_relative,residual_rhou_relative,"
         "residual_rhov_relative,residual_energy_relative,"
         "residual_max_relative,residual_rho_absolute,"
         "residual_rhou_absolute,residual_rhov_absolute,"
         "residual_energy_absolute,state_rho_l2,state_rhou_l2,"
         "state_rhov_l2,state_energy_l2,elapsed_seconds,seconds_per_step,"
         "min_density,min_pressure,max_density,"
         "max_pressure,max_mach,hg_active_elements,hg_min_alpha,"
         "hg_mean_alpha,hg_max_alpha,save_interval,analysis_interval,"
         "mesh_file\n";
  out << std::setprecision(16) << kDegree << ',' << geometryDegree
      << ",1,0," << kGamma << ',' << kGasConstant << ',' << kPressureInf
      << ',' << kDensityInf << ',' << kMachInf << ','
      << kAngleOfAttackDegrees << ',' << config.endTime << ','
      << config.maximumSteps << ',' << (config.runToTime ? 1 : 0) << ','
      << config.cfl << ',' << run.finalCfl << ',' << run.minAcceptedCfl << ','
      << run.maxAcceptedCfl << ',' << config.maximumCfl << ','
      << (config.rampCfl ? 1 : 0) << ','
      << config.cflGrowthFactor << ',' << config.cflGrowthResidualFactor
      << ',' << config.cflGrowthInterval << ','
      << config.cflRollbackFactor << ',' << config.maximumStepRetries
      << ",SSPRK54,MPIEulerPositivity," << kDensityFloor << ','
      << kPressureFloor << ',' << kPositivityDensityFloor << ','
      << kPositivityPressureFloor
      << ",0,Rusanov,HLL,EulerRanochaFlux2D,"
         "VolumeIntegralShockCapturingHG2D,"
      << kHgAlphaMax << ',' << kHgAlphaMin << ','
      << (kHgAlphaSmooth ? 1 : 0) << ',' << numRanks << ','
      << maximumMpiNeighbors << ",neighbor_nonblocking," << globalElements
      << ',' << partitionedElements << ',' << run.acceptedSteps << ','
      << run.rejectedSteps << ',' << run.cflIncreases << ',' << run.finalTime
      << ',' << run.initialDt << ',' << run.minDt << ',' << run.maxDt << ','
      << run.stopReason << ',' << (run.reachedResidualTolerance ? 1 : 0)
      << ',' << config.residualTolerance << ',' << config.residualInterval
      << ',' << residuals.relative[0] << ',' << residuals.relative[1] << ','
      << residuals.relative[2] << ',' << residuals.relative[3] << ','
      << residuals.maximumRelative << ',' << residuals.absolute[0] << ','
      << residuals.absolute[1] << ',' << residuals.absolute[2] << ','
      << residuals.absolute[3] << ',' << stateNorms[0] << ',' << stateNorms[1]
      << ',' << stateNorms[2] << ',' << stateNorms[3] << ','
      << run.elapsedSeconds << ','
      << (run.acceptedSteps > 0
              ? run.elapsedSeconds / static_cast<double>(run.acceptedSteps)
              : 0.0)
      << ',' << diagnostics.minDensity << ','
      << diagnostics.minPressure << ',' << diagnostics.maxDensity << ','
      << diagnostics.maxPressure << ',' << diagnostics.maxMach << ','
      << hgSummary.activeElements << ',' << hgSummary.minAlpha << ','
      << hgSummary.meanAlpha << ',' << hgSummary.maxAlpha << ','
      << config.saveInterval << ',' << config.analysisInterval << ','
      << kMeshPath.string() << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  try {
    dgsem::MPIEnvironment mpi(argc, argv);
    dgsem::RankAwareLogger logger(mpi);
    const RunConfig config = parseArguments(argc, argv);

    const dgsem::OrthonormalLegendre2D reference(kDegree);
    const dgsem::CurvilinearQuadMeshData2D meshData =
        dgsem::readHohqMesh2D(kMeshPath);
    auto globalMesh = std::make_shared<dgsem::CurvilinearQuadMesh2D>(
        meshData, reference);
    if (mpi.size() > globalMesh->numElements()) {
      throw std::invalid_argument(
          "MPI rank count cannot exceed the global element count.");
    }

    const dgsem::StaticElementPartition2D partition(
        globalMesh->numElements(), mpi.rank(), mpi.size());
    const dgsem::StaticLocalMesh2D localMesh =
        dgsem::buildStaticLocalCurvilinearQuadMesh2D(
            *globalMesh, partition, reference);
    if (!localMesh.hasMesh()) {
      throw std::runtime_error("MPI partition produced an empty local mesh.");
    }

    auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
    const Eigen::Vector4d freeStream = freestreamState(*equation);
    auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
    const dgsem::HennemannGassnerShockIndicator2D shockIndicator(
        kHgAlphaMax, kHgAlphaMin, kHgAlphaSmooth,
        dgsem::HennemannGassnerVariable2D::kDensityPressure);
    auto volumeIntegral = makeVolumeIntegral(shockIndicator, surfaceFlux);
    dgsem::DGSpatialOperator2D localSpatial(
        reference, localMesh.meshPtr(), equation, surfaceFlux,
        makeBoundary(freeStream), volumeIntegral);
    auto positivityStageHook =
        std::make_shared<MPIEulerPositivityStageHook2D>(*equation);
    dgsem::DGSolver2D solver(
        localSpatial, std::make_shared<dgsem::SSPRK54Integrator2D>(),
        positivityStageHook);
    dgsem::Field2D state = localSpatial.sample(
        [&](double, double) { return freeStream; });
    const dgsem::MPIInterfaceExchangeCache2D exchangeCache(
        localMesh, reference, mpi.communicator());
    const int maximumMpiNeighbors = static_cast<int>(dgsem::mpiAllReduceMax(
        static_cast<double>(exchangeCache.numNeighbors()),
        mpi.communicator()));

    std::ofstream history;
    if (mpi.isRoot()) {
      std::filesystem::create_directories(config.outputDir);
      removeOldSolutionFiles(config.outputDir);
      const std::filesystem::path historyPath =
          config.outputDir /
          "dgsem2d_euler_naca0012_mach085_mpi_history.csv";
      history.open(historyPath);
      if (!history) {
        throw std::runtime_error("Cannot open NACA0012 history file: " +
                                 historyPath.string());
      }
      history
          << "step,pseudo_time,dt,cfl,residual_rho_relative,"
             "residual_rhou_relative,residual_rhov_relative,"
             "residual_energy_relative,residual_max_relative,"
             "min_density,min_pressure,rejected_steps,elapsed_seconds,"
             "seconds_per_step\n";
      logger.root() << "2D inviscid NACA0012 Mach 0.85 MPI run\n"
                    << "  ranks              : " << mpi.size() << '\n'
                    << "  max MPI neighbors  : " << maximumMpiNeighbors
                    << '\n'
                    << "  degree/geometry    : " << kDegree << '/'
                    << meshData.geometryDegree << '\n'
                    << "  global elements    : " << globalMesh->numElements()
                    << " (uniform refinement level 1)\n"
                    << "  Mach/AoA           : " << kMachInf << "/"
                    << kAngleOfAttackDegrees << " deg\n"
                    << "  max time/steps     : " << config.endTime << '/'
                    << (config.runToTime
                            ? std::string("unlimited")
                            : std::to_string(config.maximumSteps))
                    << '\n'
                    << "  CFL initial/max    : " << config.cfl << '/'
                    << config.maximumCfl
                    << (config.rampCfl ? " (ramped)\n" : " (fixed)\n")
                    << (config.runToTime ? "  residual monitor   : "
                                         : "  residual target    : ")
                    << config.residualTolerance << " every "
                    << config.residualInterval << " steps"
                    << (config.runToTime ? " (no early stop)\n" : "\n")
                    << "  surface/farfield   : Rusanov/HLL\n"
                    << "  volume integral    : HG(Ranocha high, Rusanov low)\n"
                    << "  integrator         : SSPRK54 global pseudo-time\n"
                    << "  stage hook         : conservative Euler positivity\n"
                    << "  MPI exchange       : cached neighbor nonblocking\n"
                    << "  AMR                 : disabled\n"
                    << std::flush;
    }
#if DGSEM_USE_MPI
    MPI_Barrier(mpi.communicator());
#endif

    writeSnapshot(config, "solution_initial", *equation, localSpatial,
                  localMesh, state, 0.0, mpi.rank());
    RunSummary run;
    run.initialDt = solver.estimateGlobalHyperbolicDt(
        state, config.cfl, mpi.communicator());
    if (!std::isfinite(run.initialDt) || run.initialDt <= 0.0) {
      throw std::runtime_error("Invalid initial global time-step estimate.");
    }
    const PhysicalBounds initialBounds = reducePhysicalBounds(
        computeLocalPhysicalBounds(*equation, state), mpi.communicator());
    if (!isPhysical(initialBounds)) {
      throw std::runtime_error("Initial NACA0012 state is not physical.");
    }
    const std::array<double, 4> initialResidual = globalRhsNorms(
        localSpatial, state, 0.0, localMesh, exchangeCache,
        mpi.communicator());
    for (double value : initialResidual) {
      if (!std::isfinite(value)) {
        throw std::runtime_error("Initial NACA0012 residual is not finite.");
      }
    }
    ResidualNorms residuals =
        normalizeResiduals(initialResidual, initialResidual);
    if (mpi.isRoot()) {
      history << std::setprecision(16) << "0,0,0," << config.cfl << ','
              << residuals.relative[0] << ',' << residuals.relative[1] << ','
              << residuals.relative[2] << ',' << residuals.relative[3] << ','
              << residuals.maximumRelative << ',' << initialBounds.minDensity
              << ',' << initialBounds.minPressure << ",0,0,0\n";
    }

    double currentCfl = config.cfl;
    int stableStepsSinceCflChange = 0;
    int lastResidualStep = 0;
    int rejectedStepsAtPreviousResidual = 0;
    double previousCflControlResidual = residuals.maximumRelative;
    const auto solveStart = std::chrono::steady_clock::now();
    while (run.finalTime < config.endTime &&
           (config.runToTime ||
            run.acceptedSteps < config.maximumSteps) &&
           (config.runToTime || !run.reachedResidualTolerance)) {
      double acceptedDt = 0.0;
      double acceptedCfl = currentCfl;
      PhysicalBounds acceptedBounds;
      int retries = 0;
      while (true) {
        const double estimatedDt = solver.estimateGlobalHyperbolicDt(
            state, currentCfl, mpi.communicator());
        if (!std::isfinite(estimatedDt) || estimatedDt <= 0.0) {
          throw std::runtime_error("Invalid global time-step estimate.");
        }
        acceptedDt = std::min(estimatedDt,
                              config.endTime - run.finalTime);
        acceptedCfl = currentCfl;
        dgsem::Field2D candidate = state;
        bool allStagesPhysical = true;
        try {
          solver.advanceOneStepHyperbolicWithMPIInterfaceFaces(
              candidate, run.finalTime, acceptedDt, localMesh,
              exchangeCache);
        } catch (const NonphysicalStageError& error) {
          acceptedBounds = error.bounds();
          allStagesPhysical = false;
        }
        if (allStagesPhysical) {
          acceptedBounds = reducePhysicalBounds(
              computeLocalPhysicalBounds(*equation, candidate),
              mpi.communicator());
        }
        if (allStagesPhysical && isPhysical(acceptedBounds)) {
          state = std::move(candidate);
          break;
        }

        ++run.rejectedSteps;
        stableStepsSinceCflChange = 0;
        if (retries >= config.maximumStepRetries) {
          throw std::runtime_error(
              "NACA0012 SSPRK54 step remained nonphysical after retries.");
        }
        ++retries;
        const double reducedCfl = currentCfl * config.cflRollbackFactor;
        if (reducedCfl < config.minimumCfl) {
          throw std::runtime_error(
              "NACA0012 SSPRK54 rollback would cross the minimum CFL.");
        }
        currentCfl = std::max(reducedCfl, config.minimumCfl);
        logger.root() << std::setprecision(10)
                      << "  rejected step " << (run.acceptedSteps + 1)
                      << ": min(rho)=" << acceptedBounds.minDensity
                      << ", min(p)=" << acceptedBounds.minPressure
                      << ", retry CFL=" << currentCfl << std::endl;
      }

      run.finalTime += acceptedDt;
      ++run.acceptedSteps;
      run.minDt = std::min(run.minDt, acceptedDt);
      run.maxDt = std::max(run.maxDt, acceptedDt);
      run.minAcceptedCfl = std::min(run.minAcceptedCfl, acceptedCfl);
      run.maxAcceptedCfl = std::max(run.maxAcceptedCfl, acceptedCfl);
      ++stableStepsSinceCflChange;

      if (run.acceptedSteps % config.saveInterval == 0) {
        writeSnapshot(config, stepQuantity(run.acceptedSteps), *equation,
                      localSpatial, localMesh, state, run.finalTime,
                      mpi.rank());
      }

      const bool reachedLimit =
          run.finalTime >= config.endTime ||
          (!config.runToTime &&
           run.acceptedSteps >= config.maximumSteps);
      const bool logStatus =
          run.acceptedSteps == 1 ||
          run.acceptedSteps % config.analysisInterval == 0 || reachedLimit;
      const bool sampleResidual =
          logStatus ||
          run.acceptedSteps % config.residualInterval == 0;
      if (sampleResidual) {
        const std::array<double, 4> absoluteResidual = globalRhsNorms(
            localSpatial, state, run.finalTime, localMesh, exchangeCache,
            mpi.communicator());
        residuals = normalizeResiduals(absoluteResidual, initialResidual);
        if (!std::isfinite(residuals.maximumRelative)) {
          throw std::runtime_error("NACA0012 residual became non-finite.");
        }
        lastResidualStep = run.acceptedSteps;
        run.reachedResidualTolerance =
            residuals.maximumRelative <= config.residualTolerance;

        const bool noRecentRejection =
            run.rejectedSteps == rejectedStepsAtPreviousResidual;
        const bool residualImproved =
            residuals.maximumRelative <=
            config.cflGrowthResidualFactor * previousCflControlResidual;
        if (config.rampCfl && noRecentRejection && residualImproved &&
            stableStepsSinceCflChange >= config.cflGrowthInterval &&
            currentCfl < config.maximumCfl) {
          const double increasedCfl = std::min(
              config.maximumCfl, currentCfl * config.cflGrowthFactor);
          if (increasedCfl > currentCfl) {
            const double previousCfl = currentCfl;
            currentCfl = increasedCfl;
            ++run.cflIncreases;
            logger.root() << std::setprecision(10)
                          << "  CFL ramp after step " << run.acceptedSteps
                          << ": " << previousCfl << " -> " << currentCfl
                          << ", residual = "
                          << residuals.maximumRelative << std::endl;
          }
          stableStepsSinceCflChange = 0;
        }
        previousCflControlResidual = residuals.maximumRelative;
        rejectedStepsAtPreviousResidual = run.rejectedSteps;

        const double localElapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - solveStart).count();
        if (mpi.isRoot()) {
          history << std::setprecision(16) << run.acceptedSteps << ','
                  << run.finalTime << ',' << acceptedDt << ',' << acceptedCfl
                  << ',' << residuals.relative[0] << ','
                  << residuals.relative[1] << ',' << residuals.relative[2]
                  << ',' << residuals.relative[3] << ','
                  << residuals.maximumRelative << ','
                  << acceptedBounds.minDensity << ','
                  << acceptedBounds.minPressure << ',' << run.rejectedSteps
                  << ',' << localElapsed << ','
                  << localElapsed / static_cast<double>(run.acceptedSteps)
                  << '\n';
          history.flush();
        }
      }

      const bool residualStopReached =
          !config.runToTime && run.reachedResidualTolerance;
      if (logStatus || residualStopReached) {
        const Diagnostics diagnostics = reduceDiagnostics(
            computeLocalDiagnostics(*equation, state), mpi.communicator());
        const double localElapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - solveStart).count();
        logger.root() << std::setprecision(10) << "step "
                      << run.acceptedSteps << ", pseudo-time = "
                      << run.finalTime << " / " << config.endTime
                      << ", dt = " << acceptedDt << ", CFL = "
                      << acceptedCfl << ", residual = "
                      << residuals.maximumRelative << ", min(rho) = "
                      << diagnostics.minDensity << ", min(p) = "
                      << diagnostics.minPressure << ", rejected = "
                      << run.rejectedSteps << ", elapsed = "
                      << localElapsed << " s" << std::endl;
      }
    }

    if (lastResidualStep != run.acceptedSteps) {
      residuals = normalizeResiduals(
          globalRhsNorms(localSpatial, state, run.finalTime, localMesh,
                         exchangeCache, mpi.communicator()),
          initialResidual);
      run.reachedResidualTolerance =
          residuals.maximumRelative <= config.residualTolerance;
    }
    const double localElapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - solveStart).count();
    run.elapsedSeconds =
        dgsem::mpiAllReduceMax(localElapsed, mpi.communicator());
    run.finalCfl = currentCfl;
    if (run.acceptedSteps == 0) {
      run.minDt = 0.0;
      run.minAcceptedCfl = config.cfl;
    }
    if (!config.runToTime && run.reachedResidualTolerance) {
      run.stopReason = "residual_tolerance";
    } else if (!config.runToTime &&
               run.acceptedSteps >= config.maximumSteps) {
      run.stopReason = "maximum_steps";
    } else {
      run.stopReason = "maximum_time";
    }

    writeSnapshot(config, "solution_final", *equation, localSpatial,
                  localMesh, state, run.finalTime, mpi.rank());
    const Diagnostics diagnostics = reduceDiagnostics(
        computeLocalDiagnostics(*equation, state), mpi.communicator());
    const Eigen::VectorXd localAlpha =
        shockIndicator.computeAlphaWithMPIInterfaceFaces(
            reference, localSpatial.mesh(), *equation, state, localMesh,
            exchangeCache);
    const HgSummary hgSummary =
        reduceHgSummary(localAlpha, mpi.communicator());
    const std::array<double, 4> stateNorms =
        globalStateNorms(localSpatial, state, mpi.communicator());
    const int partitionedElements = static_cast<int>(dgsem::mpiAllReduceSum(
        static_cast<double>(localMesh.numLocalElements()),
        mpi.communicator()));

    if (mpi.isRoot()) {
      writeMetadata(config, mpi.size(), meshData.geometryDegree,
                    globalMesh->numElements(), partitionedElements,
                    maximumMpiNeighbors, run, residuals, stateNorms,
                    diagnostics, hgSummary);
      logger.root() << std::setprecision(16)
                    << "  stop reason        : " << run.stopReason << '\n'
                    << "  steps/pseudo-time  : " << run.acceptedSteps << '/'
                    << run.finalTime << '\n'
                    << "  rejected steps     : " << run.rejectedSteps << '\n'
                    << "  CFL final/min/max  : " << run.finalCfl << '/'
                    << run.minAcceptedCfl << '/' << run.maxAcceptedCfl << '\n'
                    << "  dt min/max         : " << run.minDt << '/'
                    << run.maxDt << '\n'
                    << "  residual max       : "
                    << residuals.maximumRelative << '\n'
                    << "  elapsed/step       : " << run.elapsedSeconds << '/'
                    << (run.acceptedSteps > 0
                            ? run.elapsedSeconds /
                                  static_cast<double>(run.acceptedSteps)
                            : 0.0)
                    << " s\n"
                    << "  rho min/max        : " << diagnostics.minDensity
                    << '/' << diagnostics.maxDensity << '\n'
                    << "  p min/max          : " << diagnostics.minPressure
                    << '/' << diagnostics.maxPressure << '\n'
                    << "  max Mach           : " << diagnostics.maxMach
                    << '\n'
                    << "  HG active/max      : " << hgSummary.activeElements
                    << '/' << hgSummary.maxAlpha << '\n'
                    << "  output directory   : " << config.outputDir << '\n';
    }

    const bool valid =
        partitionedElements == globalMesh->numElements() &&
        diagnostics.minDensity > kDensityFloor &&
        diagnostics.minPressure > kPressureFloor;
    if (!valid) {
      logger.rootError() << "NACA0012 Mach 0.85 MPI run failed.\n";
      return 1;
    }
    logger.root() << "  status             : completed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "NACA0012 Mach 0.85 MPI run failed: " << error.what()
              << '\n';
    return 1;
  }
}
