#include "dgsem2d.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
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

#ifndef DGSEM_NACA0012_CASE_NAME
#error "DGSEM_NACA0012_CASE_NAME must be defined by the case wrapper."
#endif
#ifndef DGSEM_NACA0012_MACH_INF
#error "DGSEM_NACA0012_MACH_INF must be defined by the case wrapper."
#endif
#ifndef DGSEM_NACA0012_ANGLE_OF_ATTACK_DEGREES
#error "DGSEM_NACA0012_ANGLE_OF_ATTACK_DEGREES must be defined by the case wrapper."
#endif
#ifndef DGSEM_NACA0012_DEFAULT_MESH
#error "DGSEM_NACA0012_DEFAULT_MESH must be defined by the case wrapper."
#endif
#ifndef DGSEM_NACA0012_DEFAULT_OUTPUT_DIRECTORY
#error "DGSEM_NACA0012_DEFAULT_OUTPUT_DIRECTORY must be defined by the case wrapper."
#endif
#ifndef DGSEM_NACA0012_DEFAULT_RUN_TO_TIME
#error "DGSEM_NACA0012_DEFAULT_RUN_TO_TIME must be defined by the case wrapper."
#endif
#ifndef DGSEM_NACA0012_DEFAULT_CFL
#define DGSEM_NACA0012_DEFAULT_CFL 1.0
#endif
#ifndef DGSEM_NACA0012_DEFAULT_COARSENING_DELAY
#define DGSEM_NACA0012_DEFAULT_COARSENING_DELAY 1
#endif
#ifndef DGSEM_NACA0012_DEFAULT_MEDIUM_COARSENING_THRESHOLD
#define DGSEM_NACA0012_DEFAULT_MEDIUM_COARSENING_THRESHOLD 0.05
#endif
#ifndef DGSEM_NACA0012_DEFAULT_MAXIMUM_COARSENING_THRESHOLD
#define DGSEM_NACA0012_DEFAULT_MAXIMUM_COARSENING_THRESHOLD 0.1
#endif

constexpr double kPi = 3.14159265358979323846;
constexpr double kGamma = 1.4;
constexpr double kGasConstant = 287.87;
constexpr double kPressureInf = 1.0;
constexpr double kDensityInf = kPressureInf / kGasConstant;
constexpr double kMachInf = DGSEM_NACA0012_MACH_INF;
constexpr double kAngleOfAttackDegrees =
    DGSEM_NACA0012_ANGLE_OF_ATTACK_DEGREES;
constexpr const char* kCaseName = DGSEM_NACA0012_CASE_NAME;
constexpr double kDefaultCfl = DGSEM_NACA0012_DEFAULT_CFL;
constexpr int kDefaultCoarseningDelay =
    DGSEM_NACA0012_DEFAULT_COARSENING_DELAY;
constexpr double kDefaultMediumCoarseningThreshold =
    DGSEM_NACA0012_DEFAULT_MEDIUM_COARSENING_THRESHOLD;
constexpr double kDefaultMaximumCoarseningThreshold =
    DGSEM_NACA0012_DEFAULT_MAXIMUM_COARSENING_THRESHOLD;

struct Configuration {
  std::filesystem::path meshPath = DGSEM_NACA0012_DEFAULT_MESH;
  std::filesystem::path outputDirectory =
      DGSEM_NACA0012_DEFAULT_OUTPUT_DIRECTORY;
  std::filesystem::path checkpoint;
  std::filesystem::path restart;
  int degree = 3;
  // The imported mesh is already Trixi's uniform level-one mesh. Thus,
  // logical levels 0/2/3 correspond to Trixi's physical levels 1/3/4.
  int mediumLevel = 2;
  int maximumLevel = 3;
  int amrInterval = 100;
  int coarseningDelay = kDefaultCoarseningDelay;
  int analysisInterval = 500;
  int residualInterval = 2000;
  int residualConsecutive = 5;
  double mediumThreshold = 0.05;
  double maximumThreshold = 0.1;
  double mediumCoarseningThreshold =
      kDefaultMediumCoarseningThreshold;
  double maximumCoarseningThreshold =
      kDefaultMaximumCoarseningThreshold;
  double waveFilter = 0.2;
  double cfl = kDefaultCfl;
  double endTime = 20.0;
  double residualTolerance = 1.0e-6;
  double residualMinimumTime = 2.0;
  double loadRemoteFaceWeight = 0.0;
  double loadMortarWeight = 0.0;
  bool dynamicLoadBalancing = true;
  bool writeOutput = true;
  bool requireAmr = false;
  bool runToTime = DGSEM_NACA0012_DEFAULT_RUN_TO_TIME;
};

int parseInteger(const std::string& text, const char* option) {
  std::size_t consumed = 0;
  const int value = std::stoi(text, &consumed);
  if (consumed != text.size()) {
    throw std::invalid_argument(std::string(option) +
                                " requires an integer.");
  }
  return value;
}

double parseDouble(const std::string& text, const char* option) {
  std::size_t consumed = 0;
  const double value = std::stod(text, &consumed);
  if (consumed != text.size() || !std::isfinite(value)) {
    throw std::invalid_argument(std::string(option) +
                                " requires a finite number.");
  }
  return value;
}

void printUsage(const char* executable) {
  std::cout
      << "Usage: " << executable << " [options]\n"
      << "MPI Euler NACA0012 " << kCaseName << " (Mach " << kMachInf
      << ", alpha=" << kAngleOfAttackDegrees
      << " deg) with dynamic AMR.\n\n"
      << "  --mesh PATH                  HOHQMesh file\n"
      << "  --degree N                   DG polynomial degree (default 3)\n"
      << "  --medium-level N             Intermediate logical AMR level (default 2)\n"
      << "  --max-level N                Maximum logical AMR level (default 3)\n"
      << "  --medium-threshold X         Lohner medium threshold (default 0.05)\n"
      << "  --max-threshold X            Lohner maximum threshold (default 0.1)\n"
      << "  --medium-coarsen X           Medium coarsening threshold (default "
      << kDefaultMediumCoarseningThreshold << ")\n"
      << "  --max-coarsen X              Maximum coarsening threshold (default "
      << kDefaultMaximumCoarseningThreshold << ")\n"
      << "  --wave-filter X              Lohner wave filter (default 0.2)\n"
      << "  --amr-interval N             Accepted steps per AMR cycle (default 100)\n"
      << "  --coarsening-delay K         Consecutive coarsen requests (default "
      << kDefaultCoarseningDelay << ")\n"
      << "  --cfl X --t-end X            CFL/end time (default "
      << kDefaultCfl << "/20)\n"
      << "  --analysis-interval N        Root log/history interval (default 500)\n"
      << "  --save-interval N            Deprecated and ignored; final output only\n"
      << "  --residual-tolerance X       Relative RHS L2 target (default 1e-6)\n"
      << "  --residual-interval N        Accepted steps per check (default 2000)\n"
      << "  --residual-consecutive N     Required passing checks (default 5)\n"
      << "  --residual-min-time X        Earliest residual stop time (default 2)\n"
      << "  --run-to-time                Monitor residual but always reach t-end\n"
      << "  --allow-residual-stop        Permit residual early termination\n"
      << "  --output-dir PATH            Final nodal CSV shards/manifest directory\n"
      << "  --checkpoint PATH            Write final collective checkpoint\n"
      << "  --restart PATH               Resume collective checkpoint\n"
      << "  --load-remote-face-weight X Remote-face cost (default 0)\n"
      << "  --load-mortar-weight X      Nonconforming mortar cost (default 0)\n"
      << "  --no-load-balancing          Keep inherited ownership after AMR\n"
      << "  --no-output                  Disable final nodal solution output\n"
      << "  --require-amr                Fail unless a mesh-changing cycle runs\n"
      << "  --help                       Show this message\n";
}

Configuration parseArguments(int argc, char** argv, int rank) {
  Configuration config;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    const auto value = [&](const char* option) {
      if (index + 1 >= argc) {
        throw std::invalid_argument(std::string(option) +
                                    " requires a value.");
      }
      return std::string(argv[++index]);
    };

    if (argument == "--mesh") {
      config.meshPath = value("--mesh");
    } else if (argument == "--degree") {
      config.degree = parseInteger(value("--degree"), "--degree");
    } else if (argument == "--medium-level") {
      config.mediumLevel =
          parseInteger(value("--medium-level"), "--medium-level");
    } else if (argument == "--max-level") {
      config.maximumLevel =
          parseInteger(value("--max-level"), "--max-level");
    } else if (argument == "--medium-threshold") {
      config.mediumThreshold = parseDouble(
          value("--medium-threshold"), "--medium-threshold");
    } else if (argument == "--max-threshold") {
      config.maximumThreshold =
          parseDouble(value("--max-threshold"), "--max-threshold");
    } else if (argument == "--medium-coarsen") {
      config.mediumCoarseningThreshold = parseDouble(
          value("--medium-coarsen"), "--medium-coarsen");
    } else if (argument == "--max-coarsen") {
      config.maximumCoarseningThreshold =
          parseDouble(value("--max-coarsen"), "--max-coarsen");
    } else if (argument == "--wave-filter") {
      config.waveFilter =
          parseDouble(value("--wave-filter"), "--wave-filter");
    } else if (argument == "--amr-interval") {
      config.amrInterval =
          parseInteger(value("--amr-interval"), "--amr-interval");
    } else if (argument == "--coarsening-delay") {
      config.coarseningDelay = parseInteger(
          value("--coarsening-delay"), "--coarsening-delay");
    } else if (argument == "--cfl") {
      config.cfl = parseDouble(value("--cfl"), "--cfl");
    } else if (argument == "--t-end") {
      config.endTime = parseDouble(value("--t-end"), "--t-end");
    } else if (argument == "--analysis-interval") {
      config.analysisInterval = parseInteger(
          value("--analysis-interval"), "--analysis-interval");
    } else if (argument == "--save-interval") {
      const int deprecatedSaveInterval =
          parseInteger(value("--save-interval"), "--save-interval");
      if (deprecatedSaveInterval < 1) {
        throw std::invalid_argument(
            "--save-interval requires a positive integer.");
      }
      if (rank == 0) {
        std::cerr
            << "Warning: --save-interval is deprecated and ignored; "
               "NACA0012 AMR MPI now writes only the final solution.\n";
      }
    } else if (argument == "--residual-tolerance") {
      config.residualTolerance = parseDouble(
          value("--residual-tolerance"), "--residual-tolerance");
    } else if (argument == "--residual-interval") {
      config.residualInterval = parseInteger(
          value("--residual-interval"), "--residual-interval");
    } else if (argument == "--residual-consecutive") {
      config.residualConsecutive = parseInteger(
          value("--residual-consecutive"), "--residual-consecutive");
    } else if (argument == "--residual-min-time") {
      config.residualMinimumTime = parseDouble(
          value("--residual-min-time"), "--residual-min-time");
    } else if (argument == "--run-to-time") {
      config.runToTime = true;
    } else if (argument == "--allow-residual-stop") {
      config.runToTime = false;
    } else if (argument == "--output-dir") {
      config.outputDirectory = value("--output-dir");
    } else if (argument == "--checkpoint") {
      config.checkpoint = value("--checkpoint");
    } else if (argument == "--restart") {
      config.restart = value("--restart");
    } else if (argument == "--load-remote-face-weight") {
      config.loadRemoteFaceWeight = parseDouble(
          value("--load-remote-face-weight"),
          "--load-remote-face-weight");
    } else if (argument == "--load-mortar-weight") {
      config.loadMortarWeight = parseDouble(
          value("--load-mortar-weight"), "--load-mortar-weight");
    } else if (argument == "--no-load-balancing") {
      config.dynamicLoadBalancing = false;
    } else if (argument == "--no-output") {
      config.writeOutput = false;
    } else if (argument == "--require-amr") {
      config.requireAmr = true;
    } else if (argument == "--help") {
      if (rank == 0) {
        printUsage(argv[0]);
      }
      std::exit(0);
    } else {
      throw std::invalid_argument("Unknown option: " + argument);
    }
  }

  if (config.meshPath.empty() || config.degree < 2 ||
      config.mediumLevel < 0 || config.maximumLevel < 1 ||
      config.mediumLevel > config.maximumLevel ||
      config.amrInterval < 1 || config.coarseningDelay < 1 ||
      config.analysisInterval < 1 ||
      config.residualInterval < 1 || config.residualConsecutive < 1 ||
      config.mediumThreshold < 0.0 ||
      config.maximumThreshold < config.mediumThreshold ||
      config.mediumCoarseningThreshold < 0.0 ||
      config.mediumCoarseningThreshold > config.mediumThreshold ||
      config.maximumCoarseningThreshold <
          config.mediumCoarseningThreshold ||
      config.maximumCoarseningThreshold > config.maximumThreshold ||
      config.waveFilter < 0.0 || !(config.cfl > 0.0) ||
      !(config.endTime > 0.0) || !(config.residualTolerance > 0.0) ||
      config.residualMinimumTime < 0.0 ||
      config.loadRemoteFaceWeight < 0.0 ||
      config.loadMortarWeight < 0.0) {
    throw std::invalid_argument("Invalid NACA0012 MPI AMR configuration.");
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
      .registerBoundary("Farfield", farfield)
      .registerBoundary("AirfoilBottom", slipWall)
      .registerBoundary("AirfoilTop", slipWall);
  return boundary;
}

std::shared_ptr<dgsem::VolumeIntegral2D> makeVolumeIntegral(
    const std::shared_ptr<dgsem::HyperbolicNumericalFlux2D>& surfaceFlux) {
  const dgsem::HennemannGassnerShockIndicator2D shockIndicator(
      0.5, 0.001, true,
      dgsem::HennemannGassnerVariable2D::kDensityPressure);
  auto highOrder = std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
      std::make_shared<dgsem::EulerRanochaFlux2D>());
  return std::make_shared<dgsem::VolumeIntegralShockCapturingHG2D>(
      shockIndicator, highOrder, surfaceFlux);
}

dgsem::AdaptiveField2D makeInitialField(
    const dgsem::QuadForest2D& forest,
    const dgsem::OrthonormalLegendre2D& reference,
    const Eigen::Vector4d& freeStream) {
  dgsem::AdaptiveField2D field(4, reference.numNodes(), forest);
  for (int variable = 0; variable < 4; ++variable) {
    field.var(variable).setConstant(freeStream(variable));
  }
  return field;
}

Eigen::Vector4d nodalState(const dgsem::Field2D& state, int node,
                           int element) {
  Eigen::Vector4d value = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    value(variable) = state.var(variable)(node, element);
  }
  return value;
}

struct Diagnostics {
  double minimumDensity = std::numeric_limits<double>::infinity();
  double minimumPressure = std::numeric_limits<double>::infinity();
  double maximumDensity = -std::numeric_limits<double>::infinity();
  double maximumPressure = -std::numeric_limits<double>::infinity();
  double maximumMach = 0.0;
};

Diagnostics computeLocalDiagnostics(const dgsem::EulerEquation2D& equation,
                                    const dgsem::Field2D& state) {
  Diagnostics diagnostics;
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(state, node, element);
      const double density = equation.density(conservative);
      const double pressure = equation.pressure(conservative);
      const double mach = equation.velocity(conservative).norm() /
                          equation.soundSpeed(conservative);
      diagnostics.minimumDensity =
          std::min(diagnostics.minimumDensity, density);
      diagnostics.minimumPressure =
          std::min(diagnostics.minimumPressure, pressure);
      diagnostics.maximumDensity =
          std::max(diagnostics.maximumDensity, density);
      diagnostics.maximumPressure =
          std::max(diagnostics.maximumPressure, pressure);
      diagnostics.maximumMach = std::max(diagnostics.maximumMach, mach);
    }
  }
  return diagnostics;
}

Diagnostics reduceDiagnostics(const Diagnostics& local,
                              MPI_Comm communicator) {
  Diagnostics global;
  global.minimumDensity =
      dgsem::mpiAllReduceMin(local.minimumDensity, communicator);
  global.minimumPressure =
      dgsem::mpiAllReduceMin(local.minimumPressure, communicator);
  global.maximumDensity =
      dgsem::mpiAllReduceMax(local.maximumDensity, communicator);
  global.maximumPressure =
      dgsem::mpiAllReduceMax(local.maximumPressure, communicator);
  global.maximumMach =
      dgsem::mpiAllReduceMax(local.maximumMach, communicator);
  return global;
}

struct AerodynamicCoefficients {
  double forceX = 0.0;
  double forceY = 0.0;
  double drag = 0.0;
  double lift = 0.0;
};

AerodynamicCoefficients aerodynamicCoefficients(
    const dgsem::EulerEquation2D& equation,
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::DistributedAdaptiveAMRState2D& state,
    MPI_Comm communicator) {
  const dgsem::Field2D& solution = state.localSolution();
  const dgsem::DistributedLeafDirectory2D& directory =
      state.directory();
  const dgsem::ElementGeometryCache2D& geometry =
      state.localMesh().ownedGeometry();
  const Eigen::MatrixXi& faceNodeIndices =
      reference.faceNodeIndices();
  const Eigen::VectorXd& weights = reference.weights1D();
  double localForceX = 0.0;
  double localForceY = 0.0;

  for (const dgsem::AdaptiveBoundaryFace2D& boundary :
       state.localMesh().connectivity().boundaryFaces) {
    if (boundary.boundaryName != "AirfoilTop" &&
        boundary.boundaryName != "AirfoilBottom") {
      continue;
    }
    const int element = directory.localIndex(boundary.face.cell);
    const int localFace = boundary.face.localFace;
    for (int localNode = 0; localNode < reference.numFaceNodes();
         ++localNode) {
      const int faceRow =
          localFace * reference.numFaceNodes() + localNode;
      const int volumeNode =
          faceNodeIndices(localFace, localNode);
      const double pressure =
          equation.pressure(nodalState(solution, volumeNode, element));
      const double pressureDifference = pressure - kPressureInf;
      const double measure =
          weights(localNode) *
          geometry.faceJacobians(faceRow, element);
      localForceX += pressureDifference *
                     geometry.faceNormalsX(faceRow, element) *
                     measure;
      localForceY += pressureDifference *
                     geometry.faceNormalsY(faceRow, element) *
                     measure;
    }
  }

  AerodynamicCoefficients coefficients;
  const double dynamicPressure =
      0.5 * kGamma * kPressureInf * kMachInf * kMachInf;
  coefficients.forceX =
      dgsem::mpiAllReduceSum(localForceX, communicator) /
      dynamicPressure;
  coefficients.forceY =
      dgsem::mpiAllReduceSum(localForceY, communicator) /
      dynamicPressure;
  const double angle = angleOfAttackRadians();
  coefficients.drag = coefficients.forceX * std::cos(angle) +
                      coefficients.forceY * std::sin(angle);
  coefficients.lift = -coefficients.forceX * std::sin(angle) +
                      coefficients.forceY * std::cos(angle);
  return coefficients;
}

struct ResidualNorms {
  std::array<double, 4> absolute{};
  std::array<double, 4> relative{};
  double maximumRelative = 0.0;
};

std::array<double, 4> globalRhsNorms(
    const dgsem::DistributedAdaptiveDGSolver2D& solver,
    const dgsem::DistributedAdaptiveAMRState2D& state, double time,
    std::size_t acceptedSteps) {
  const dgsem::Field2D rhs = solver.computeHyperbolicRHS(
      state, time,
      dgsem::AdaptiveRHSContext2D{"residual RHS", acceptedSteps});
  const dgsem::AdaptiveConservationAnalysis2D analysis =
      dgsem::analyzeDistributedAdaptiveState2D(
          solver.spatialOperator(), rhs,
          state.localMesh().ownedGeometry(), state.directory(),
          solver.communicator());
  if (analysis.l2Norms.size() != 4) {
    throw std::runtime_error(
        "NACA0012 MPI AMR residual analysis expected four variables.");
  }
  std::array<double, 4> norms{};
  for (int variable = 0; variable < 4; ++variable) {
    norms[static_cast<std::size_t>(variable)] =
        analysis.l2Norms(variable);
    if (!std::isfinite(norms[static_cast<std::size_t>(variable)])) {
      throw std::runtime_error(
          "NACA0012 MPI AMR residual norm is not finite.");
    }
  }
  return norms;
}

ResidualNorms normalizeResiduals(
    const std::array<double, 4>& absolute,
    const std::array<double, 4>& reference) {
  ResidualNorms residuals;
  residuals.absolute = absolute;
  for (std::size_t variable = 0; variable < absolute.size(); ++variable) {
    residuals.relative[variable] =
        absolute[variable] / std::max(reference[variable], 1.0e-30);
    residuals.maximumRelative =
        std::max(residuals.maximumRelative,
                 residuals.relative[variable]);
  }
  return residuals;
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  try {
    const Configuration config = parseArguments(argc, argv, mpi.rank());
    const dgsem::OrthonormalLegendre2D reference(config.degree);
    const dgsem::CurvilinearQuadMeshData2D meshData =
        dgsem::readHohqMeshDistributed2D(config.meshPath,
                                         mpi.communicator());
    const dgsem::CurvilinearQuadMesh2D rootMesh(meshData, reference);
    if (mpi.size() > rootMesh.numElements()) {
      throw std::invalid_argument(
          "MPI rank count cannot exceed the NACA0012 root element count.");
    }

    auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
    const Eigen::Vector4d freeStream = freestreamState(*equation);
    auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>(
        dgsem::RusanovWaveSpeedEstimate2D::kEulerNaive);
    dgsem::AdaptiveDGSpatialOperator2D spatial(
        reference, equation, surfaceFlux, makeBoundary(freeStream),
        makeVolumeIntegral(surfaceFlux));

    dgsem::AMRConfig2D amrConfig;
    amrConfig.minLevel = 0;
    amrConfig.maxLevel = config.maximumLevel;
    amrConfig.interval = config.amrInterval;
    amrConfig.coarseningDelay = config.coarseningDelay;
    amrConfig.adaptInitialCondition = true;
    amrConfig.adaptInitialConditionOnlyRefine = true;
    amrConfig.dynamicLoadBalancing = config.dynamicLoadBalancing;
    amrConfig.loadBalanceRemoteFaceWeight =
        config.loadRemoteFaceWeight;
    amrConfig.loadBalanceMortarWeight = config.loadMortarWeight;
    auto positivity = std::make_shared<
        dgsem::DistributedAdaptiveEulerPositivityPreservingHook2D>();
    dgsem::DistributedAdaptiveDGSolver2D solver(
        rootMesh, std::move(spatial), amrConfig,
        dgsem::DistributedAdaptiveTimeScheme2D::kSSPRK54,
        mpi.communicator(), positivity);

    dgsem::ThreeLevelAMRControllerConfig2D levelConfig;
    levelConfig.baseLevel = 0;
    levelConfig.mediumLevel = config.mediumLevel;
    levelConfig.maximumLevel = config.maximumLevel;
    levelConfig.mediumThreshold = config.mediumThreshold;
    levelConfig.maximumThreshold = config.maximumThreshold;
    levelConfig.mediumCoarseningThreshold =
        config.mediumCoarseningThreshold;
    levelConfig.maximumCoarseningThreshold =
        config.maximumCoarseningThreshold;
    const dgsem::DistributedLoehnerEulerAMRController2D loehnerController(
        reference, *equation,
        dgsem::EulerAMRIndicatorVariable2D::kDensity,
        levelConfig, config.waveFilter);
    const auto controller =
        [&](const dgsem::DistributedAdaptiveAMRState2D& current,
            double time, std::size_t acceptedSteps) {
          return loehnerController(current, time, acceptedSteps);
        };

    double startTime = 0.0;
    dgsem::DistributedAdaptiveSolveStart2D solveStart;
    dgsem::DistributedAdaptiveAMRState2D state = [&]() {
      if (!config.restart.empty()) {
        dgsem::LoadedDistributedAMRRestart2D loaded =
            dgsem::loadDistributedAMRRestart2D(config.restart, solver);
        startTime = loaded.metadata.time;
        solveStart = loaded.solveStart();
        return std::move(loaded.state);
      }
      dgsem::QuadForest2D forest(
          static_cast<std::size_t>(rootMesh.numElements()));
      const dgsem::AdaptiveField2D initial =
          makeInitialField(forest, reference, freeStream);
      return solver.createInitialState(std::move(forest), initial);
    }();
    if (startTime > config.endTime) {
      throw std::invalid_argument("Restart time exceeds --t-end.");
    }

    const std::array<double, 4> residualReference = [&]() {
      if (config.restart.empty()) {
        return globalRhsNorms(solver, state, 0.0, 0);
      }
      dgsem::QuadForest2D referenceForest(
          static_cast<std::size_t>(rootMesh.numElements()));
      const dgsem::AdaptiveField2D referenceInitial =
          makeInitialField(referenceForest, reference, freeStream);
      const dgsem::DistributedAdaptiveAMRState2D referenceState =
          solver.createInitialState(std::move(referenceForest),
                                    referenceInitial);
      return globalRhsNorms(solver, referenceState, 0.0, 0);
    }();
    ResidualNorms residuals = normalizeResiduals(
        globalRhsNorms(solver, state, startTime,
                       solveStart.acceptedSteps),
        residualReference);
    bool residualEligible =
        startTime >= config.residualMinimumTime;
    std::size_t consecutiveResidualChecks =
        residualEligible &&
                residuals.maximumRelative <= config.residualTolerance
            ? 1
            : 0;
    bool reachedResidualTolerance =
        consecutiveResidualChecks >=
        static_cast<std::size_t>(config.residualConsecutive);

    std::ofstream history;
    std::ofstream residualHistory;
    if (mpi.isRoot()) {
      std::filesystem::create_directories(config.outputDirectory);
      history.open(config.outputDirectory / "naca0012_amr_history.csv");
      if (!history) {
        throw std::runtime_error("Could not open NACA0012 AMR history CSV.");
      }
      history << "step,time,dt,leaves,mortars,min_owned,max_owned,"
                 "min_density,min_pressure,max_density,max_pressure,max_mach,"
                 "force_coefficient_x,force_coefficient_y,"
                 "drag_coefficient,lift_coefficient,"
                 "mesh_changed,ownership_changed,"
                 "load_weight_imbalance_before,"
                 "load_weight_imbalance_after\n";
      residualHistory.open(
          config.outputDirectory /
          "naca0012_amr_residual_history.csv");
      if (!residualHistory) {
        throw std::runtime_error(
            "Could not open NACA0012 AMR residual history CSV.");
      }
      residualHistory
          << "step,time,mesh_revision,leaves,"
             "residual_rho_absolute,residual_rhou_absolute,"
             "residual_rhov_absolute,residual_energy_absolute,"
             "residual_rho_relative,residual_rhou_relative,"
             "residual_rhov_relative,residual_energy_relative,"
             "residual_max_relative,eligible,consecutive,"
             "consecutive_required,tolerance,termination_requested\n";
      std::cout << "2D inviscid NACA0012 " << kCaseName
                << " MPI AMR run\n"
                << "  Mach/angle          : " << kMachInf << '/'
                << kAngleOfAttackDegrees << " deg\n"
                << "  ranks/root elements : " << mpi.size() << '/'
                << rootMesh.numElements() << '\n'
                << "  degree/geometry      : " << config.degree << '/'
                << meshData.geometryDegree << '\n'
                << "  AMR logical levels   : 0/" << config.mediumLevel
                << '/' << config.maximumLevel
                << " (Trixi physical 1/"
                << config.mediumLevel + 1 << '/'
                << config.maximumLevel + 1 << ")\n"
                << "  AMR interval/delay   : " << config.amrInterval
                << '/' << config.coarseningDelay << '\n'
                << "  log/history interval : "
                << config.analysisInterval << " accepted steps\n"
                << "  solution output      : "
                << (config.writeOutput ? "final state only\n"
                                       : "disabled\n")
                << "  CFL/end time         : " << config.cfl << '/'
                << config.endTime << '\n'
                << "  residual target      : "
                << config.residualTolerance << " every "
                << config.residualInterval << " steps, "
                << config.residualConsecutive << " consecutive after t="
                << config.residualMinimumTime
                << (config.runToTime ? " (monitor only)\n"
                                     : " (early stop enabled)\n")
                << "  mesh                 : " << config.meshPath << '\n'
                << "  surface/FV flux      : LLF(max_abs_speed_naive)\n"
                << "  volume integral      : HG(Ranocha high, naive LLF low)\n"
                << "  time integrator      : SSPRK54\n"
                << "  stage/AMR limiter    : Euler positivity "
                   "(rho,p floors=1e-12)\n"
                << "  AMR indicator        : Lohner density\n"
                << "  load balancing       : "
                << (config.dynamicLoadBalancing ? "Morton dynamic"
                                                : "disabled")
                << " (remote=" << config.loadRemoteFaceWeight
                << ", mortar=" << config.loadMortarWeight << ')'
                << std::endl;
    }

    const auto writeResidualHistory =
        [&](std::size_t acceptedSteps, double time,
            const dgsem::DistributedAdaptiveAMRState2D& current,
            bool terminationRequested) {
          if (!mpi.isRoot()) {
            return;
          }
          residualHistory
              << std::setprecision(16) << acceptedSteps << ',' << time
              << ',' << current.meshRevision() << ','
              << current.numGlobalLeaves() << ','
              << residuals.absolute[0] << ','
              << residuals.absolute[1] << ','
              << residuals.absolute[2] << ','
              << residuals.absolute[3] << ','
              << residuals.relative[0] << ','
              << residuals.relative[1] << ','
              << residuals.relative[2] << ','
              << residuals.relative[3] << ','
              << residuals.maximumRelative << ','
              << residualEligible << ','
              << consecutiveResidualChecks << ','
              << config.residualConsecutive << ','
              << config.residualTolerance << ','
              << terminationRequested << '\n';
          residualHistory.flush();
        };
    writeResidualHistory(solveStart.acceptedSteps, startTime, state,
                         false);

    const dgsem::AdaptiveConservationAnalysis2D initialAnalysis =
        dgsem::analyzeDistributedAdaptiveState2D(
            solver.spatialOperator(), state.localSolution(),
            state.localMesh().ownedGeometry(), state.directory(),
            mpi.communicator());
    const auto termination =
        [&](const dgsem::DistributedAdaptiveAMRState2D& current,
            const dgsem::DistributedAdaptiveSolveObservation2D&
                observation) {
          residuals = normalizeResiduals(
              globalRhsNorms(solver, current, observation.time,
                             observation.acceptedSteps),
              residualReference);
          residualEligible =
              observation.time >= config.residualMinimumTime;
          if (residualEligible &&
              residuals.maximumRelative <=
                  config.residualTolerance) {
            ++consecutiveResidualChecks;
          } else {
            consecutiveResidualChecks = 0;
          }
          reachedResidualTolerance =
              consecutiveResidualChecks >=
              static_cast<std::size_t>(
                  config.residualConsecutive);
          const bool terminationRequested =
              !config.runToTime && !observation.finalState &&
              reachedResidualTolerance;
          writeResidualHistory(observation.acceptedSteps,
                               observation.time, current,
                               terminationRequested);
          if (mpi.isRoot()) {
            std::cout << std::setprecision(9)
                      << "residual step=" << observation.acceptedSteps
                      << " t=" << observation.time
                      << " max_relative="
                      << residuals.maximumRelative
                      << " consecutive="
                      << consecutiveResidualChecks << '/'
                      << config.residualConsecutive
                      << (residualEligible ? ""
                                           : " (before min time)")
                      << (terminationRequested ? " stop" : "")
                      << '\n';
          }
          return terminationRequested;
        };
    const auto observer =
        [&](const dgsem::DistributedAdaptiveAMRState2D& current,
            const dgsem::DistributedAdaptiveSolveObservation2D& observation) {
          const bool report =
              observation.initialState || observation.finalState ||
              (observation.acceptedSteps > 0 &&
               observation.acceptedSteps %
                       static_cast<std::size_t>(config.analysisInterval) ==
                   0);
          if (!report) {
            return;
          }
          const Diagnostics diagnostics = reduceDiagnostics(
              computeLocalDiagnostics(*equation, current.localSolution()),
              mpi.communicator());
          const AerodynamicCoefficients coefficients =
              aerodynamicCoefficients(*equation, reference, current,
                                      mpi.communicator());
          const double localOwned =
              static_cast<double>(current.directory().numLocalLeaves());
          const int minimumOwned = static_cast<int>(dgsem::mpiAllReduceMin(
              localOwned, mpi.communicator()));
          const int maximumOwned = static_cast<int>(dgsem::mpiAllReduceMax(
              localOwned, mpi.communicator()));
          if (mpi.isRoot()) {
            history << std::setprecision(16) << observation.acceptedSteps
                    << ',' << observation.time << ',' << observation.stepSize
                    << ',' << current.numGlobalLeaves() << ','
                    << current.numGlobalMortars() << ','
                    << minimumOwned << ',' << maximumOwned << ','
                    << diagnostics.minimumDensity << ','
                    << diagnostics.minimumPressure << ','
                    << diagnostics.maximumDensity << ','
                    << diagnostics.maximumPressure << ','
                    << diagnostics.maximumMach << ','
                    << coefficients.forceX << ','
                    << coefficients.forceY << ','
                    << coefficients.drag << ','
                    << coefficients.lift << ','
                    << observation.meshChanged << ','
                    << observation.ownershipChanged << ','
                    << observation.loadWeightImbalanceBefore << ','
                    << observation.loadWeightImbalanceAfter << '\n';
            history.flush();
            std::cout << std::setprecision(9)
                      << "step=" << observation.acceptedSteps
                      << " t=" << observation.time
                      << " leaves=" << current.numGlobalLeaves()
                      << " mortars=" << current.numGlobalMortars()
                      << " owned=" << minimumOwned << ':' << maximumOwned
                      << " min(rho,p)=" << diagnostics.minimumDensity
                      << ',' << diagnostics.minimumPressure
                      << " max(M)=" << diagnostics.maximumMach
                      << " Cd/Cl=" << coefficients.drag << '/'
                      << coefficients.lift << '\n';
          }
        };

    const dgsem::DistributedAdaptiveSolveStatistics2D statistics =
        solver.solveHyperbolicWithCfl(
            state, startTime, config.endTime, config.cfl, controller,
            observer, solveStart, termination,
            static_cast<std::size_t>(config.residualInterval));
    const dgsem::AdaptiveConservationAnalysis2D finalAnalysis =
        dgsem::analyzeDistributedAdaptiveState2D(
            solver.spatialOperator(), state.localSolution(),
            state.localMesh().ownedGeometry(), state.directory(),
            mpi.communicator());
    const Diagnostics finalDiagnostics = reduceDiagnostics(
        computeLocalDiagnostics(*equation, state.localSolution()),
        mpi.communicator());
    const AerodynamicCoefficients finalCoefficients =
        aerodynamicCoefficients(*equation, reference, state,
                                mpi.communicator());
    if (!std::isfinite(finalDiagnostics.minimumDensity) ||
        !std::isfinite(finalDiagnostics.minimumPressure) ||
        finalDiagnostics.minimumDensity <= 0.0 ||
        finalDiagnostics.minimumPressure <= 0.0) {
      throw std::runtime_error(
          "NACA0012 MPI AMR final state is not Euler-admissible.");
    }
    if (config.requireAmr &&
        statistics.meshChangingAdaptationCycles == 0) {
      throw std::runtime_error("--require-amr: no mesh-changing cycle ran.");
    }

    if (!config.checkpoint.empty()) {
      dgsem::DistributedAMRRestartMetadata2D metadata;
      metadata.time = statistics.finalTime;
      metadata.stepSize = statistics.acceptedSteps == 0
                              ? 0.0
                              : statistics.lastAcceptedStepSize;
      metadata.acceptedSteps = statistics.acceptedStepsAtEnd;
      metadata.coarseningDelayHistory = statistics.coarseningDelayHistory;
      dgsem::writeDistributedAMRRestart2D(
          config.checkpoint, state, metadata, mpi.communicator());
    }

    if (config.writeOutput) {
      dgsem::writeMPIAdaptiveEulerStateSolutionCsv2D(
          config.outputDirectory, "naca0012_amr", *equation, state,
          statistics.finalTime, mpi.communicator());
    }

    if (mpi.isRoot()) {
      const Eigen::VectorXd integralChange =
          finalAnalysis.conservativeIntegrals -
          initialAnalysis.conservativeIntegrals;
      std::cout << "NACA0012 " << kCaseName << " MPI AMR complete\n"
                << "  accepted steps      : " << statistics.acceptedSteps
                << " (global " << statistics.acceptedStepsAtStart << " -> "
                << statistics.acceptedStepsAtEnd << ")\n"
                << "  stop reason         : "
                << (statistics.stoppedByTerminationCondition
                        ? "residual_tolerance"
                        : "t_end")
                << '\n'
                << "  residual max/checks : "
                << residuals.maximumRelative << " / "
                << consecutiveResidualChecks << '/'
                << config.residualConsecutive << '\n'
                << "  residual evaluations: "
                << statistics.terminationConditionEvaluations << '\n'
                << "  AMR cycles/changed  : "
                << statistics.controllerEvaluations << '/'
                << statistics.meshChangingAdaptationCycles << '\n'
                << "  ownership changes   : "
                << statistics.ownershipChangingAdaptationCycles << '\n'
                << "  migrated leaves     : "
                << statistics.totalMigratedLeaves << '\n'
                << "  max load imbalance  : "
                << statistics.maximumLoadWeightImbalanceBefore << " -> "
                << statistics.maximumLoadWeightImbalanceAfter << '\n'
                << "  final leaves/mortars: " << state.numGlobalLeaves()
                << '/' << state.numGlobalMortars() << '\n'
                << "  final min(rho,p)    : "
                << finalDiagnostics.minimumDensity << '/'
                << finalDiagnostics.minimumPressure << '\n'
                << "  final max Mach      : "
                << finalDiagnostics.maximumMach << '\n'
                << "  final Cd/Cl         : "
                << finalCoefficients.drag << '/'
                << finalCoefficients.lift << '\n'
                << "  integral change     : "
                << integralChange.transpose() << '\n'
                << "  output directory   : "
                << config.outputDirectory << '\n';
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[rank " << mpi.rank()
              << "] NACA0012 MPI AMR failed: " << error.what() << '\n';
    return 1;
  }
}
