#include "dgsem2d.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kGamma = 1.4;
constexpr double kPrandtlNumber = 0.72;
constexpr double kDensityInf = 1.0;
constexpr double kPressureInf = 1.0;
constexpr double kMachInf = 0.5;
constexpr double kReferenceChord = 1.0;
constexpr double kReynoldsChord = 5000.0;
constexpr double kReferencePressureDrag = 0.0222875;
constexpr double kReferenceViscousDrag = 0.032535;
constexpr const char* kAirfoilBoundaryName = "Airfoil";
constexpr const char* kCaseDescription =
    "fixed production-grid MPI";
constexpr const char* kOutputBaseName =
    "naca0012_laminar_re5000_fixed";

enum class SteadySolverKind {
  kLusgs,
  kForwardEulerLts,
  kSSPRK3Lts,
};

const char* steadySolverOptionName(SteadySolverKind solver) {
  switch (solver) {
    case SteadySolverKind::kLusgs:
      return "lusgs";
    case SteadySolverKind::kForwardEulerLts:
      return "forward-euler-lts";
    case SteadySolverKind::kSSPRK3Lts:
      return "ssprk3-lts";
  }
  throw std::logic_error("Unknown steady solver kind.");
}

const char* steadySolverDescription(SteadySolverKind solver) {
  switch (solver) {
    case SteadySolverKind::kLusgs:
      return "MPI LU-SGS defect correction";
    case SteadySolverKind::kForwardEulerLts:
      return "MPI Forward Euler + element-local pseudo-time stepping";
    case SteadySolverKind::kSSPRK3Lts:
      return "MPI SSPRK3 + stage-local pseudo-time stepping";
  }
  throw std::logic_error("Unknown steady solver kind.");
}

SteadySolverKind parseSteadySolver(const std::string& text) {
  if (text == "lusgs") {
    return SteadySolverKind::kLusgs;
  }
  if (text == "forward-euler-lts" || text == "fe-lts") {
    return SteadySolverKind::kForwardEulerLts;
  }
  if (text == "ssprk3-lts") {
    return SteadySolverKind::kSSPRK3Lts;
  }
  throw std::invalid_argument(
      "--steady-solver must be lusgs, forward-euler-lts, or ssprk3-lts.");
}

struct Configuration {
  SteadySolverKind steadySolver = SteadySolverKind::kLusgs;
  int degree = 3;
  int analysisInterval = 50;
  double endTime = 1.0e9;
  double densityFloor = 1.0e-10;
  double pressureFloor = 1.0e-10;
  double lusgsInitialCfl = 1.0;
  double lusgsMaximumCfl = 10.0;
  double lusgsSerMaximumGrowth = 2.0;
  double lusgsRelaxation = 0.8;
  double explicitLtsInitialCfl = 0.02;
  double explicitLtsMinimumCfl = 1.0e-4;
  double explicitLtsMaximumCfl = 0.2;
  double explicitLtsMaximumGrowth = 1.2;
  int explicitLtsMaximumBacktracks = 20;
  int maximumIterations = 100000;
  int residualCheckInterval = 50;
  double residualTolerance = 1.0e-10;
  int requiredConvergenceChecks = 3;
  bool fixedPseudoTime = false;
  bool writeOutput = true;
  bool showHelp = false;
  std::filesystem::path meshPath =
      "examples/2d/mesh/data/"
      "naca0012_laminar_re5000_fixed_reference.mesh";
  std::filesystem::path outputDirectory =
      "docs/results/2d/navier_stokes/"
      "naca0012_laminar_re5000_fixed_mpi";
  std::filesystem::path checkpoint;
  std::filesystem::path restart;
};

struct Diagnostics {
  double minDensity = std::numeric_limits<double>::infinity();
  double maxDensity = -std::numeric_limits<double>::infinity();
  double minPressure = std::numeric_limits<double>::infinity();
  double maxPressure = -std::numeric_limits<double>::infinity();
  double maxMach = 0.0;
};

struct ResidualDiagnostics {
  std::array<double, 4> componentL2{};
  double maximumL2 = 0.0;
};

struct AirfoilSurfaceSample {
  std::uint64_t rootId = 0;
  std::uint64_t mortonPath = 0;
  int level = 0;
  int localFace = 0;
  int localNode = 0;
  double x = 0.0;
  double y = 0.0;
  double normalX = 0.0;
  double normalY = 0.0;
  double pressure = 0.0;
  double pressureCoefficient = 0.0;
  double skinFrictionCoefficient = 0.0;
  double wallShearTangent = 0.0;
};

struct AirfoilDiagnostics {
  double dragCoefficient = 0.0;
  double liftCoefficient = 0.0;
  double pressureDragCoefficient = 0.0;
  double viscousDragCoefficient = 0.0;
  double pressureLiftCoefficient = 0.0;
  double viscousLiftCoefficient = 0.0;
  double maximumAbsVorticity = 0.0;
  int boundaryLeaves = 0;
  int maximumBoundaryLevel = 0;
  std::vector<AirfoilSurfaceSample> localSurfaceSamples;
};

int parseInteger(const std::string& text, const char* option) {
  std::size_t consumed = 0;
  const int value = std::stoi(text, &consumed);
  if (consumed != text.size()) {
    throw std::invalid_argument(
        std::string(option) + " requires an integer.");
  }
  return value;
}

double parseDouble(const std::string& text, const char* option) {
  std::size_t consumed = 0;
  const double value = std::stod(text, &consumed);
  if (consumed != text.size() || !std::isfinite(value)) {
    throw std::invalid_argument(
        std::string(option) + " requires a finite value.");
  }
  return value;
}

void printUsage(const char* executable) {
  std::cout
      << "Usage: " << executable << " [options]\n"
      << "Fixed-grid laminar NACA0012 M=0.5, alpha=0 deg, "
         "Re_c=5000 MPI Navier-Stokes reference calculation using "
         "BR1 and selectable steady pseudo-time advancement.\n\n"
      << "  --mesh PATH                  HOHQMesh input\n"
      << "  --degree N                   DG degree (default 3)\n"
      << "  --steady-solver NAME         lusgs (default), forward-euler-lts,"
         " or ssprk3-lts\n"
      << "  --lusgs-initial-cfl X        Initial implicit pseudo-CFL (default 1)\n"
      << "  --lusgs-max-cfl X            SER pseudo-CFL ceiling (default 10)\n"
      << "  --lusgs-ser-max-growth X     Maximum SER growth per residual check"
         " (default 2)\n"
      << "  --lusgs-relaxation X         LU-SGS correction relaxation"
         " (default 0.8)\n"
      << "  --lts-initial-cfl X          Initial explicit local pseudo-CFL"
         " (default 0.02)\n"
      << "  --lts-min-cfl X              Minimum explicit local CFL"
         " (default 1e-4)\n"
      << "  --lts-max-cfl X              SER pseudo-CFL ceiling"
         " (default 0.2)\n"
      << "  --lts-ser-max-growth X       Maximum SER growth per residual check"
         " (default 1.2)\n"
      << "  --lts-max-backtracks N       Rejected-stage CFL backtracks"
         " (default 20)\n"
      << "  --max-iterations N           Maximum steady iterations"
         " (default 100000)\n"
      << "  --residual-check-interval N  Residual/force check interval"
         " (default 50)\n"
      << "  --residual-tol X             Maximum scaled full-NS residual"
         " (default 1e-10)\n"
      << "  --convergence-checks N       Consecutive converged checks\n"
      << "  --fixed-pseudo-time          Disable steady residual early stop\n"
      << "  --t-end X                    Maximum pseudo-time\n"
      << "  --analysis-interval N        Root log interval\n"
      << "  --output-dir PATH            Final rank-sharded CSV directory\n"
      << "  --checkpoint PATH            Final MPI-IO checkpoint\n"
      << "  --restart PATH               Resume an MPI-IO checkpoint\n"
      << "  --no-output                  Disable final CSV output\n"
      << "  --help                       Show this message\n";
}

Configuration parseArguments(int argc, char** argv, int rank) {
  Configuration config;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    const auto value = [&](const char* option) {
      if (index + 1 >= argc) {
        throw std::invalid_argument(
            std::string(option) + " requires a value.");
      }
      return std::string(argv[++index]);
    };
    if (argument == "--mesh") {
      config.meshPath = value("--mesh");
    } else if (argument == "--degree") {
      config.degree =
          parseInteger(value("--degree"), "--degree");
    } else if (argument == "--steady-solver") {
      config.steadySolver =
          parseSteadySolver(value("--steady-solver"));
    } else if (argument == "--lusgs-initial-cfl") {
      config.lusgsInitialCfl = parseDouble(
          value("--lusgs-initial-cfl"), "--lusgs-initial-cfl");
    } else if (argument == "--lusgs-max-cfl") {
      config.lusgsMaximumCfl = parseDouble(
          value("--lusgs-max-cfl"), "--lusgs-max-cfl");
    } else if (argument == "--lusgs-ser-max-growth") {
      config.lusgsSerMaximumGrowth = parseDouble(
          value("--lusgs-ser-max-growth"),
          "--lusgs-ser-max-growth");
    } else if (argument == "--lusgs-relaxation") {
      config.lusgsRelaxation = parseDouble(
          value("--lusgs-relaxation"), "--lusgs-relaxation");
    } else if (argument == "--lts-initial-cfl" ||
               argument == "--lts-cfl") {
      config.explicitLtsInitialCfl = parseDouble(
          value(argument.c_str()), argument.c_str());
    } else if (argument == "--lts-min-cfl") {
      config.explicitLtsMinimumCfl = parseDouble(
          value("--lts-min-cfl"), "--lts-min-cfl");
    } else if (argument == "--lts-max-cfl") {
      config.explicitLtsMaximumCfl = parseDouble(
          value("--lts-max-cfl"), "--lts-max-cfl");
    } else if (argument == "--lts-ser-max-growth") {
      config.explicitLtsMaximumGrowth = parseDouble(
          value("--lts-ser-max-growth"),
          "--lts-ser-max-growth");
    } else if (argument == "--lts-max-backtracks") {
      config.explicitLtsMaximumBacktracks = parseInteger(
          value("--lts-max-backtracks"),
          "--lts-max-backtracks");
    } else if (argument == "--max-iterations") {
      config.maximumIterations = parseInteger(
          value("--max-iterations"), "--max-iterations");
    } else if (argument == "--residual-check-interval") {
      config.residualCheckInterval = parseInteger(
          value("--residual-check-interval"),
          "--residual-check-interval");
    } else if (argument == "--residual-tol") {
      config.residualTolerance = parseDouble(
          value("--residual-tol"), "--residual-tol");
    } else if (argument == "--convergence-checks") {
      config.requiredConvergenceChecks = parseInteger(
          value("--convergence-checks"), "--convergence-checks");
    } else if (argument == "--fixed-pseudo-time") {
      config.fixedPseudoTime = true;
    } else if (argument == "--t-end") {
      config.endTime = parseDouble(value("--t-end"), "--t-end");
    } else if (argument == "--analysis-interval") {
      config.analysisInterval = parseInteger(
          value("--analysis-interval"), "--analysis-interval");
    } else if (argument == "--output-dir") {
      config.outputDirectory = value("--output-dir");
    } else if (argument == "--checkpoint") {
      config.checkpoint = value("--checkpoint");
    } else if (argument == "--restart") {
      config.restart = value("--restart");
    } else if (argument == "--no-output") {
      config.writeOutput = false;
    } else if (argument == "--help") {
      config.showHelp = true;
      if (rank == 0) {
        printUsage(argv[0]);
      }
      return config;
    } else {
      throw std::invalid_argument("Unknown option: " + argument);
    }
  }

  if (config.meshPath.empty() || config.degree < 2 ||
      config.analysisInterval < 1 ||
      !(config.lusgsInitialCfl > 0.0) ||
      config.lusgsMaximumCfl < config.lusgsInitialCfl ||
      config.lusgsSerMaximumGrowth < 1.0 ||
      !(config.lusgsRelaxation > 0.0) ||
      config.lusgsRelaxation > 1.0 ||
      !(config.explicitLtsMinimumCfl > 0.0) ||
      config.explicitLtsInitialCfl < config.explicitLtsMinimumCfl ||
      config.explicitLtsMaximumCfl < config.explicitLtsInitialCfl ||
      config.explicitLtsMaximumGrowth < 1.0 ||
      config.explicitLtsMaximumBacktracks < 0 ||
      config.maximumIterations < 1 ||
      config.residualCheckInterval < 1 ||
      !(config.residualTolerance > 0.0) ||
      config.requiredConvergenceChecks < 1 ||
      !(config.endTime > 0.0)) {
    throw std::invalid_argument(
        "Invalid fixed-grid NACA0012 laminar MPI configuration.");
  }
  return config;
}

double nextSerCfl(double currentCfl, double previousResidual,
                  double currentResidual,
                  double minimumCfl, double maximumCfl,
                  double maximumGrowth) {
  if (!(currentCfl > 0.0) || !(previousResidual > 0.0) ||
      !(currentResidual > 0.0) ||
      !std::isfinite(currentCfl) ||
      !std::isfinite(previousResidual) ||
      !std::isfinite(currentResidual)) {
    throw std::invalid_argument(
        "SER requires positive finite CFL and residual values.");
  }
  const double residualDriven =
      currentCfl * previousResidual / currentResidual;
  const double growthLimited = std::min(
      residualDriven,
      currentCfl * maximumGrowth);
  return std::clamp(
      growthLimited, minimumCfl, maximumCfl);
}

struct SteadyIterationResult {
  double cfl = 0.0;
  double minimumLocalPseudoTimeStep = 0.0;
  double maximumLocalPseudoTimeStep = 0.0;
  double appliedRelaxation = 1.0;
  double maximumAbsoluteCorrection = 0.0;
  int rhsEvaluations = 1;
  int backtracks = 0;
};

bool isAdmissible(
    const dgsem::EulerEquation2D& equation,
    const Eigen::VectorXd& state, double densityFloor,
    double pressureFloor) {
  try {
    const double density = equation.density(state);
    const double pressure = equation.pressure(state);
    return std::isfinite(density) && std::isfinite(pressure) &&
           density > densityFloor && pressure > pressureFloor;
  } catch (const std::exception&) {
    return false;
  }
}

double soundSpeedInf() {
  return std::sqrt(kGamma * kPressureInf / kDensityInf);
}

double velocityInf() {
  return kMachInf * soundSpeedInf();
}

double dynamicViscosity() {
  return kDensityInf * velocityInf() * kReferenceChord /
         kReynoldsChord;
}

dgsem::EulerPrimitiveState2D freestreamPrimitive() {
  return {kDensityInf, velocityInf(), 0.0, kPressureInf};
}

Eigen::Vector4d freestreamConservative(
    const dgsem::EulerEquation2D& equation) {
  const dgsem::EulerPrimitiveState2D primitive =
      freestreamPrimitive();
  return equation.primitiveToConservative(
      primitive.density, primitive.velocityX, primitive.velocityY,
      primitive.pressure);
}

std::shared_ptr<dgsem::HyperbolicBoundaryRegistry2D>
makeHyperbolicBoundaries(const dgsem::Mesh2D& mesh) {
  auto registry =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  auto wall = std::make_shared<dgsem::SlipWallEulerBoundary2D>();
  auto farfield = std::make_shared<
      dgsem::SubsonicCharacteristicFarfieldEulerBoundary2D>(
      freestreamPrimitive());
  std::set<std::string> names;
  for (const std::string& name : mesh.faceBoundaryNames()) {
    if (!name.empty()) {
      names.insert(name);
    }
  }
  for (const std::string& name : names) {
    if (name == kAirfoilBoundaryName) {
      registry->registerBoundary(name, wall);
    } else {
      registry->registerBoundary(name, farfield);
    }
  }
  return registry;
}

std::shared_ptr<dgsem::ParabolicBoundaryRegistry2D>
makeParabolicBoundaries(const dgsem::Mesh2D& mesh) {
  auto registry =
      std::make_shared<dgsem::ParabolicBoundaryRegistry2D>();
  auto wall = std::make_shared<
      dgsem::NoSlipAdiabaticWallNavierStokesBoundary2D>(
      Eigen::Vector2d::Zero());
  auto farfield = std::make_shared<
      dgsem::VelocityDirichletAdiabaticFarfieldNavierStokesBoundary2D>(
      Eigen::Vector2d(velocityInf(), 0.0));
  std::set<std::string> names;
  for (const std::string& name : mesh.faceBoundaryNames()) {
    if (!name.empty()) {
      names.insert(name);
    }
  }
  for (const std::string& name : names) {
    if (name == kAirfoilBoundaryName) {
      registry->registerBoundary(name, wall);
    } else {
      registry->registerBoundary(name, farfield);
    }
  }
  return registry;
}

Diagnostics computeDiagnostics(
    const dgsem::EulerEquation2D& equation,
    const dgsem::DistributedAdaptiveAMRState2D& state,
    MPI_Comm communicator) {
  Diagnostics local;
  for (int element = 0;
       element < state.localSolution().numElements(); ++element) {
    for (int node = 0;
         node < state.localSolution().numNodesPerElement(); ++node) {
      Eigen::Vector4d conservative;
      for (int variable = 0; variable < 4; ++variable) {
        conservative(variable) =
            state.localSolution().var(variable)(node, element);
      }
      const double density = equation.density(conservative);
      const double pressure = equation.pressure(conservative);
      const double mach =
          equation.velocity(conservative).norm() /
          equation.soundSpeed(conservative);
      local.minDensity = std::min(local.minDensity, density);
      local.maxDensity = std::max(local.maxDensity, density);
      local.minPressure = std::min(local.minPressure, pressure);
      local.maxPressure = std::max(local.maxPressure, pressure);
      local.maxMach = std::max(local.maxMach, mach);
    }
  }
  Diagnostics global;
  global.minDensity =
      dgsem::mpiAllReduceMin(local.minDensity, communicator);
  global.maxDensity =
      dgsem::mpiAllReduceMax(local.maxDensity, communicator);
  global.minPressure =
      dgsem::mpiAllReduceMin(local.minPressure, communicator);
  global.maxPressure =
      dgsem::mpiAllReduceMax(local.maxPressure, communicator);
  global.maxMach = dgsem::mpiAllReduceMax(local.maxMach, communicator);
  return global;
}

ResidualDiagnostics computeResidualDiagnostics(
    const dgsem::DistributedAdaptiveDGSolver2D& solver,
    const dgsem::DistributedAdaptiveAMRState2D& state,
    const dgsem::EulerEquation2D& equation, double time,
    std::size_t iteration, MPI_Comm communicator) {
  const dgsem::Field2D rhs = solver.computeNavierStokesRHS(
      state, time,
      dgsem::AdaptiveRHSContext2D{
          "NACA0012 steady convergence residual", iteration});
  const Eigen::VectorXd& weights =
      solver.spatialOperator().reference().weights();
  const dgsem::ElementGeometryCache2D& geometry =
      state.localMesh().ownedGeometry();
  std::array<double, 4> localSquares{};
  double localMeasure = 0.0;
  for (int element = 0; element < rhs.numElements(); ++element) {
    for (int node = 0; node < rhs.numNodesPerElement(); ++node) {
      const double measure =
          weights(node) * geometry.jacobian(node, element);
      if (!(measure > 0.0) || !std::isfinite(measure)) {
        throw std::runtime_error(
            "NACA0012 residual norm requires positive finite "
            "quadrature measures.");
      }
      localMeasure += measure;
      for (int variable = 0; variable < 4; ++variable) {
        const double value = rhs.var(variable)(node, element);
        localSquares[static_cast<std::size_t>(variable)] +=
            measure * value * value;
      }
    }
  }
  const double globalMeasure =
      dgsem::mpiAllReduceSum(localMeasure, communicator);
  if (!(globalMeasure > 0.0) || !std::isfinite(globalMeasure)) {
    throw std::runtime_error(
        "NACA0012 residual norm requires positive global measure.");
  }
  const Eigen::Vector4d freeStream =
      freestreamConservative(equation);
  const std::array<double, 4> scales = {
      kDensityInf,
      std::max(std::abs(freeStream(
                   dgsem::EulerEquation2D::kMomentumXIndex)),
               kDensityInf * soundSpeedInf()),
      kDensityInf * soundSpeedInf(),
      std::max(std::abs(freeStream(
                   dgsem::EulerEquation2D::kEnergyIndex)),
               kPressureInf)};
  ResidualDiagnostics result;
  for (int variable = 0; variable < 4; ++variable) {
    const double globalSquare = dgsem::mpiAllReduceSum(
        localSquares[static_cast<std::size_t>(variable)],
        communicator);
    const double l2 =
        std::sqrt(std::max(0.0, globalSquare) / globalMeasure) /
        scales[static_cast<std::size_t>(variable)];
    if (!std::isfinite(l2)) {
      throw std::runtime_error(
          "NACA0012 steady solver produced a non-finite scaled "
          "residual.");
    }
    result.componentL2[static_cast<std::size_t>(variable)] = l2;
    result.maximumL2 = std::max(result.maximumL2, l2);
  }
  return result;
}

AirfoilDiagnostics computeAirfoilDiagnostics(
    const dgsem::EulerEquation2D& equation,
    const dgsem::AdaptiveBR1ParabolicOperator2D& parabolic,
    const dgsem::DistributedAdaptiveAMRState2D& state, double time,
    MPI_Comm communicator) {
  const dgsem::ParabolicGradient2D gradient =
      parabolic.computeDistributedGradient(
          state.localSolution(), state.localMesh(), state.directory(),
          state.traceExchange(), time);
  const dgsem::ElementGeometryCache2D& geometry =
      state.localMesh().ownedGeometry();
  const Eigen::MatrixXi& faceNodeIndices =
      parabolic.reference().faceNodeIndices();
  const Eigen::VectorXd& faceWeights =
      parabolic.reference().weights1D();
  double localPressureForceX = 0.0;
  double localPressureForceY = 0.0;
  double localViscousForceX = 0.0;
  double localViscousForceY = 0.0;
  double localMaximumAbsVorticity = 0.0;
  int localMaximumBoundaryLevel = 0;
  std::set<dgsem::CellId2D> localBoundaryLeaves;
  std::vector<AirfoilSurfaceSample> localSurfaceSamples;
  const double dynamicPressure =
      0.5 * kDensityInf * velocityInf() * velocityInf();

  for (const dgsem::AdaptiveBoundaryFace2D& boundary :
       state.localMesh().connectivity().boundaryFaces) {
    if (boundary.boundaryName != kAirfoilBoundaryName ||
        !state.directory().owns(boundary.face.cell)) {
      continue;
    }
    localBoundaryLeaves.insert(boundary.face.cell);
    localMaximumBoundaryLevel = std::max(
        localMaximumBoundaryLevel, boundary.face.cell.level());
    const int element =
        state.directory().localIndex(boundary.face.cell);
    const int localFace = boundary.face.localFace;
    for (int faceNode = 0;
         faceNode < parabolic.numFaceNodes(); ++faceNode) {
      const int volumeNode =
          faceNodeIndices(localFace, faceNode);
      const int faceRow =
          localFace * parabolic.numFaceNodes() + faceNode;
      Eigen::Vector4d conservative;
      Eigen::Vector4d gradientVariablesX;
      Eigen::Vector4d gradientVariablesY;
      for (int variable = 0; variable < 4; ++variable) {
        conservative(variable) =
            state.localSolution().var(variable)(
                volumeNode, element);
        gradientVariablesX(variable) =
            gradient.dWdx().var(variable)(volumeNode, element);
        gradientVariablesY(variable) =
            gradient.dWdy().var(variable)(volumeNode, element);
      }
      const Eigen::Vector4d gradientVariables =
          parabolic.diffusion().gradientVariables(conservative);
      dgsem::ParabolicFaceGeometry2D faceGeometry;
      faceGeometry.boundaryName = kAirfoilBoundaryName;
      faceGeometry.element = element;
      faceGeometry.localFace = localFace;
      faceGeometry.localNode = faceNode;
      faceGeometry.coordinate = Eigen::Vector2d(
          geometry.faceNodeX(faceRow, element),
          geometry.faceNodeY(faceRow, element));
      faceGeometry.outwardNormal = Eigen::Vector2d(
          geometry.faceNormalsX(faceRow, element),
          geometry.faceNormalsY(faceRow, element));
      faceGeometry.surfaceJacobian =
          geometry.faceJacobians(faceRow, element);
      const Eigen::VectorXd viscousNormalFlux =
          parabolic.parabolicBoundary().normalViscousFlux(
              parabolic.diffusion(), faceGeometry,
              gradientVariables, gradientVariablesX,
              gradientVariablesY, time);
      const double pressure = equation.pressure(conservative);
      const double quadratureWeight =
          faceWeights(faceNode) * faceGeometry.surfaceJacobian;
      // The geometry normal points out of the fluid and into the airfoil.
      // Pressure*n - tau*n is therefore the force exerted on the body.
      localPressureForceX +=
          quadratureWeight * pressure *
          faceGeometry.outwardNormal(0);
      localPressureForceY +=
          quadratureWeight * pressure *
          faceGeometry.outwardNormal(1);
      localViscousForceX -=
          quadratureWeight *
          viscousNormalFlux(
              dgsem::EulerEquation2D::kMomentumXIndex);
      localViscousForceY -=
          quadratureWeight *
          viscousNormalFlux(
              dgsem::EulerEquation2D::kMomentumYIndex);
      Eigen::Vector2d tangent(
          -faceGeometry.outwardNormal(1),
          faceGeometry.outwardNormal(0));
      if (tangent(0) < 0.0) {
        tangent = -tangent;
      }
      const Eigen::Vector2d viscousBodyTraction(
          -viscousNormalFlux(
              dgsem::EulerEquation2D::kMomentumXIndex),
          -viscousNormalFlux(
              dgsem::EulerEquation2D::kMomentumYIndex));
      AirfoilSurfaceSample sample;
      sample.rootId = boundary.face.cell.rootId();
      sample.mortonPath = boundary.face.cell.mortonPath();
      sample.level = boundary.face.cell.level();
      sample.localFace = localFace;
      sample.localNode = faceNode;
      sample.x = faceGeometry.coordinate(0);
      sample.y = faceGeometry.coordinate(1);
      sample.normalX = faceGeometry.outwardNormal(0);
      sample.normalY = faceGeometry.outwardNormal(1);
      sample.pressure = pressure;
      sample.pressureCoefficient =
          (pressure - kPressureInf) / dynamicPressure;
      sample.wallShearTangent = viscousBodyTraction.dot(tangent);
      sample.skinFrictionCoefficient =
          sample.wallShearTangent / dynamicPressure;
      localSurfaceSamples.push_back(sample);
      const double vorticity =
          gradientVariablesX(
              dgsem::CompressibleNavierStokesDiffusion2D::
                  kVelocityYIndex) -
          gradientVariablesY(
              dgsem::CompressibleNavierStokesDiffusion2D::
                  kVelocityXIndex);
      localMaximumAbsVorticity =
          std::max(localMaximumAbsVorticity,
                   std::abs(vorticity));
    }
  }

  const double pressureForceX =
      dgsem::mpiAllReduceSum(localPressureForceX, communicator);
  const double pressureForceY =
      dgsem::mpiAllReduceSum(localPressureForceY, communicator);
  const double viscousForceX =
      dgsem::mpiAllReduceSum(localViscousForceX, communicator);
  const double viscousForceY =
      dgsem::mpiAllReduceSum(localViscousForceY, communicator);
  const double coefficientScale =
      dynamicPressure * kReferenceChord;
  AirfoilDiagnostics diagnostics;
  diagnostics.dragCoefficient =
      (pressureForceX + viscousForceX) / coefficientScale;
  diagnostics.liftCoefficient =
      (pressureForceY + viscousForceY) / coefficientScale;
  diagnostics.pressureDragCoefficient =
      pressureForceX / coefficientScale;
  diagnostics.viscousDragCoefficient =
      viscousForceX / coefficientScale;
  diagnostics.pressureLiftCoefficient =
      pressureForceY / coefficientScale;
  diagnostics.viscousLiftCoefficient =
      viscousForceY / coefficientScale;
  diagnostics.maximumAbsVorticity =
      dgsem::mpiAllReduceMax(
          localMaximumAbsVorticity, communicator);
  diagnostics.boundaryLeaves = static_cast<int>(
      dgsem::mpiAllReduceSum(
          static_cast<double>(localBoundaryLeaves.size()),
          communicator));
  diagnostics.maximumBoundaryLevel = static_cast<int>(
      dgsem::mpiAllReduceMax(
          static_cast<double>(localMaximumBoundaryLevel),
          communicator));
  diagnostics.localSurfaceSamples =
      std::move(localSurfaceSamples);
  return diagnostics;
}

void createParentDirectory(
    const std::filesystem::path& path,
    const dgsem::MPIEnvironment& mpi) {
  if (path.empty()) {
    return;
  }
  if (mpi.isRoot() && !path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path());
  }
#if DGSEM_USE_MPI
  MPI_Barrier(mpi.communicator());
#endif
}

void writeAirfoilSurfaceCsv(
    const std::filesystem::path& outputDirectory,
    const AirfoilDiagnostics& diagnostics, double time,
    const dgsem::MPIEnvironment& mpi) {
  constexpr int kValuesPerSample = 13;
  std::vector<double> localValues;
  localValues.reserve(
      diagnostics.localSurfaceSamples.size() * kValuesPerSample);
  for (const AirfoilSurfaceSample& sample :
       diagnostics.localSurfaceSamples) {
    localValues.push_back(static_cast<double>(sample.rootId));
    localValues.push_back(static_cast<double>(sample.mortonPath));
    localValues.push_back(static_cast<double>(sample.level));
    localValues.push_back(static_cast<double>(sample.localFace));
    localValues.push_back(static_cast<double>(sample.localNode));
    localValues.push_back(sample.x);
    localValues.push_back(sample.y);
    localValues.push_back(sample.normalX);
    localValues.push_back(sample.normalY);
    localValues.push_back(sample.pressure);
    localValues.push_back(sample.pressureCoefficient);
    localValues.push_back(sample.skinFrictionCoefficient);
    localValues.push_back(sample.wallShearTangent);
  }
  const int localCount = static_cast<int>(localValues.size());
  std::vector<int> counts(
      mpi.isRoot() ? static_cast<std::size_t>(mpi.size()) : 0U);
#if DGSEM_USE_MPI
  MPI_Gather(&localCount, 1, MPI_INT,
             mpi.isRoot() ? counts.data() : nullptr, 1, MPI_INT, 0,
             mpi.communicator());
#else
  counts[0] = localCount;
#endif

  std::vector<int> displacements;
  std::vector<double> globalValues;
  if (mpi.isRoot()) {
    displacements.resize(static_cast<std::size_t>(mpi.size()), 0);
    int total = 0;
    for (int rank = 0; rank < mpi.size(); ++rank) {
      displacements[static_cast<std::size_t>(rank)] = total;
      total += counts[static_cast<std::size_t>(rank)];
    }
    globalValues.resize(static_cast<std::size_t>(total));
  }
#if DGSEM_USE_MPI
  MPI_Gatherv(localValues.data(), localCount, MPI_DOUBLE,
              mpi.isRoot() ? globalValues.data() : nullptr,
              mpi.isRoot() ? counts.data() : nullptr,
              mpi.isRoot() ? displacements.data() : nullptr,
              MPI_DOUBLE, 0, mpi.communicator());
#else
  globalValues = localValues;
#endif

  if (mpi.isRoot()) {
    std::filesystem::create_directories(outputDirectory);
    const std::filesystem::path path =
        outputDirectory /
        (std::string(kOutputBaseName) + "_surface.csv");
    std::ofstream output(path);
    if (!output) {
      throw std::runtime_error(
          "Cannot open NACA0012 surface CSV: " + path.string());
    }
    output
        << "time,root_id,morton_path,level,local_face,local_node,"
           "x,y,nx,ny,p,cp,cf_tangent,wall_shear_tangent\n"
        << std::setprecision(17);
    if (globalValues.size() % kValuesPerSample != 0U) {
      throw std::runtime_error(
          "Gathered NACA0012 surface data has an invalid size.");
    }
    for (std::size_t offset = 0; offset < globalValues.size();
         offset += kValuesPerSample) {
      output << time;
      for (int field = 0; field < kValuesPerSample; ++field) {
        output << ',' << globalValues[
            offset + static_cast<std::size_t>(field)];
      }
      output << '\n';
    }
  }
#if DGSEM_USE_MPI
  MPI_Barrier(mpi.communicator());
#endif
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  try {
    const Configuration config =
        parseArguments(argc, argv, mpi.rank());
    if (config.showHelp) {
      return 0;
    }
    const dgsem::OrthonormalLegendre2D reference(config.degree);
    dgsem::CurvilinearQuadMeshData2D meshData =
        dgsem::readHohqMeshDistributed2D(
            config.meshPath, mpi.communicator());
    const int geometryDegree = meshData.geometryDegree;
    const int curvedFaces =
        static_cast<int>(meshData.curvedFaces.size());
    dgsem::CurvilinearQuadMesh2D rootMesh(
        std::move(meshData), reference);
    if (mpi.size() > rootMesh.numElements()) {
      throw std::invalid_argument(
          "MPI rank count cannot exceed the root element count.");
    }
    auto equation =
        std::make_shared<dgsem::EulerEquation2D>(kGamma);
    const Eigen::Vector4d freeStream =
        freestreamConservative(*equation);
    auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
    auto volumeIntegral =
        std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
            std::make_shared<dgsem::EulerRanochaFlux2D>());
    auto diffusion = std::make_shared<
        dgsem::CompressibleNavierStokesDiffusion2D>(
        *equation, dynamicViscosity(), kPrandtlNumber);
    auto parabolic = std::make_shared<
        dgsem::AdaptiveBR1ParabolicOperator2D>(
        reference, diffusion,
        makeParabolicBoundaries(rootMesh));
    dgsem::AdaptiveDGSpatialOperator2D hyperbolic(
        reference, equation, surfaceFlux,
        makeHyperbolicBoundaries(rootMesh), volumeIntegral);

    // Both steady advancement paths use the distributed forest storage API.
    // Setting min=max=0 and disabling every topology transaction makes this
    // a strictly fixed-grid publication.
    dgsem::AMRConfig2D fixedTopology;
    fixedTopology.minLevel = 0;
    fixedTopology.maxLevel = 0;
    fixedTopology.adaptInitialCondition = false;
    fixedTopology.adaptInitialConditionOnlyRefine = false;
    fixedTopology.dynamicLoadBalancing = false;
    auto positivity = std::make_shared<
        dgsem::DistributedAdaptiveEulerPositivityPreservingHook2D>(
        config.densityFloor, config.pressureFloor);
    dgsem::DistributedAdaptiveDGSolver2D solver(
        rootMesh, std::move(hyperbolic), fixedTopology,
        dgsem::DistributedAdaptiveTimeScheme2D::kSSPRK54,
        mpi.communicator(), positivity, parabolic);

    double startTime = 0.0;
    dgsem::DistributedAdaptiveSolveStart2D solveStart;
    dgsem::DistributedAdaptiveAMRState2D state = [&]() {
      if (!config.restart.empty()) {
        dgsem::LoadedDistributedAMRRestart2D loaded =
            dgsem::loadDistributedAMRRestart2D(
                config.restart, solver);
        startTime = loaded.metadata.time;
        solveStart = loaded.solveStart();
        return std::move(loaded.state);
      }
      dgsem::QuadForest2D forest(
          static_cast<std::size_t>(rootMesh.numElements()));
      dgsem::AdaptiveField2D initial(
          equation->numVars(), reference.numNodes(), forest);
      for (int variable = 0; variable < initial.numVars();
           ++variable) {
        initial.var(variable).setConstant(freeStream(variable));
      }
      return solver.createInitialState(
          std::move(forest), initial);
    }();
    if (startTime > config.endTime) {
      throw std::invalid_argument(
          "Restart time exceeds --t-end.");
    }

    std::ofstream history;
    if (config.writeOutput) {
      const std::filesystem::path historyPath =
          config.outputDirectory /
          (std::string(kOutputBaseName) + "_history.csv");
      createParentDirectory(historyPath, mpi);
      if (mpi.isRoot()) {
        const bool appendHistory =
            !config.restart.empty() &&
            std::filesystem::exists(historyPath) &&
            std::filesystem::file_size(historyPath) > 0U;
        const std::string expectedHeader =
            "iteration,pseudo_time,pseudo_dt,elements,min_owned,max_owned,"
            "min_density,min_pressure,max_density,max_pressure,max_mach,"
            "drag_coefficient,lift_coefficient,max_abs_vorticity";
        if (appendHistory) {
          std::ifstream existing(historyPath);
          std::string existingHeader;
          if (!existing || !std::getline(existing, existingHeader) ||
              existingHeader != expectedHeader) {
            throw std::runtime_error(
                "Existing NACA0012 history CSV uses an incompatible "
                "schema. Preserve it and select a new --output-dir for "
                "this restart: " +
                historyPath.string());
          }
        }
        history.open(
            historyPath,
            appendHistory
                ? (std::ios::out | std::ios::app)
                : (std::ios::out | std::ios::trunc));
        if (!history) {
          throw std::runtime_error(
              "Cannot open NACA0012 history CSV: " +
              historyPath.string());
        }
        if (!appendHistory) {
          history << expectedHeader << '\n';
        }
        history << std::setprecision(17);
      }
    }

    const dgsem::AdaptiveConservationAnalysis2D initialAnalysis =
        dgsem::analyzeDistributedAdaptiveState2D(
            solver.spatialOperator(), state.localSolution(),
            state.localMesh().ownedGeometry(), state.directory(),
            mpi.communicator());
    if (mpi.isRoot()) {
      std::cout
          << "2D laminar NACA0012 Navier-Stokes "
          << kCaseDescription << " run\n"
          << "  Mach/angle/Re       : " << kMachInf << "/0 deg/"
          << kReynoldsChord << '\n'
          << "  ranks/root elements : " << mpi.size() << '/'
          << rootMesh.numElements() << '\n'
          << "  degree/geometry      : " << config.degree << '/'
          << geometryDegree << '\n'
          << "  grid topology        : fixed (no refinement, "
             "coarsening, or repartition)\n"
          << "  log/history interval : " << config.analysisInterval
          << " iterations\n"
          << "  solution output      : "
          << (config.writeOutput ? "final state only\n"
                                 : "disabled\n")
          << "  steady solver        : "
          << steadySolverDescription(config.steadySolver) << '\n'
          << "  max pseudo time      : " << config.endTime << '\n'
          << "  mesh                 : " << config.meshPath << '\n'
          << "  surface flux         : Rusanov\n"
          << "  volume integral      : Ranocha flux differencing\n"
          << "  viscous operator     : BR1 (Pr=" << kPrandtlNumber
          << ", mu=" << dynamicViscosity() << ")\n"
          << "  admissibility guard  : Euler positivity "
          << "(rho,p floors=" << config.densityFloor << ','
          << config.pressureFloor << ")\n"
          << "  load balancing       : "
          << "static Morton partition\n";
      if (config.steadySolver == SteadySolverKind::kLusgs) {
        std::cout
            << "  LU-SGS CFL control   : residual-driven SER, bounds "
            << config.lusgsInitialCfl << " -> "
            << config.lusgsMaximumCfl << '\n'
            << "  SER max growth/check : "
            << config.lusgsSerMaximumGrowth << '\n'
            << "  LU-SGS relaxation    : "
            << config.lusgsRelaxation << '\n';
      } else {
        std::cout
            << "  explicit LTS CFL     : residual-driven SER, bounds "
            << config.explicitLtsMinimumCfl << " -> "
            << config.explicitLtsMaximumCfl
            << " (initial " << config.explicitLtsInitialCfl
            << ")\n"
            << "  SER max growth/check : "
            << config.explicitLtsMaximumGrowth << '\n'
            << "  local time step      : per element, hyperbolic + "
               "viscous DG spectral radii\n"
            << "  stage step estimate  : "
            << (config.steadySolver == SteadySolverKind::kSSPRK3Lts
                    ? "recomputed at every SSPRK3 stage\n"
                    : "one Forward Euler stage\n")
            << "  rejected-step retries: "
            << config.explicitLtsMaximumBacktracks << '\n';
      }
      std::cout
          << "  max iterations       : "
          << config.maximumIterations << '\n'
          << "  residual check/tol   : "
          << config.residualCheckInterval << '/'
          << config.residualTolerance << '\n'
          << "  convergence checks   : "
          << config.requiredConvergenceChecks << '\n'
          << "  stopping mode        : "
          << (config.fixedPseudoTime
                  ? "fixed pseudo-time"
                  : "residual + force stationarity")
          << '\n';
      std::cout << std::flush;
    }

    const auto wallStart = std::chrono::steady_clock::now();
    const auto observer =
        [&](const dgsem::DistributedAdaptiveAMRState2D& current,
            const dgsem::DistributedAdaptiveSolveObservation2D&
                observation) {
          const bool report =
              observation.initialState || observation.finalState ||
              (observation.acceptedSteps > 0 &&
               observation.acceptedSteps %
                       static_cast<std::size_t>(
                           config.analysisInterval) ==
                   0);
          if (!report) {
            return;
          }
          const Diagnostics currentDiagnostics =
              computeDiagnostics(
                  *equation, current, mpi.communicator());
          const AirfoilDiagnostics currentAirfoil =
              computeAirfoilDiagnostics(
                  *equation, *parabolic, current,
                  observation.time, mpi.communicator());
          const double localOwned = static_cast<double>(
              current.directory().numLocalLeaves());
          const int minimumOwned = static_cast<int>(
              dgsem::mpiAllReduceMin(
                  localOwned, mpi.communicator()));
          const int maximumOwned = static_cast<int>(
              dgsem::mpiAllReduceMax(
                  localOwned, mpi.communicator()));
          if (mpi.isRoot()) {
            std::cout
                << std::setprecision(9)
                << "iteration=" << observation.acceptedSteps
                << " pseudo_t=" << observation.time
                << " elements=" << current.numGlobalLeaves()
                << " owned=" << minimumOwned << ':'
                << maximumOwned
                << " min(rho,p)="
                << currentDiagnostics.minDensity << ','
                << currentDiagnostics.minPressure
                << " max(M)=" << currentDiagnostics.maxMach
                << " Cd/Cl=" << currentAirfoil.dragCoefficient
                << '/' << currentAirfoil.liftCoefficient << '\n';
            if (history) {
              history
                  << observation.acceptedSteps << ','
                  << observation.time << ','
                  << observation.stepSize << ','
                  << current.numGlobalLeaves() << ','
                  << minimumOwned << ',' << maximumOwned << ','
                  << currentDiagnostics.minDensity << ','
                  << currentDiagnostics.minPressure << ','
                  << currentDiagnostics.maxDensity << ','
                  << currentDiagnostics.maxPressure << ','
                  << currentDiagnostics.maxMach << ','
                  << currentAirfoil.dragCoefficient << ','
                  << currentAirfoil.liftCoefficient << ','
                  << currentAirfoil.maximumAbsVorticity << '\n';
              history.flush();
            }
          }
        };
    dgsem::DistributedAdaptiveSolveStatistics2D statistics;
    statistics.acceptedStepsAtStart = solveStart.acceptedSteps;
    statistics.acceptedStepsAtEnd = solveStart.acceptedSteps;
    statistics.finalTime = startTime;
    statistics.meshRevisionBefore = state.meshRevision();

    dgsem::DistributedAdaptiveSolveObservation2D initialObservation;
    initialObservation.time = startTime;
    initialObservation.acceptedSteps = solveStart.acceptedSteps;
    initialObservation.initialState = true;
    observer(state, initialObservation);

    dgsem::LUSGSOptions2D lusgsOptions;
    lusgsOptions.cfl = config.lusgsInitialCfl;
    lusgsOptions.relaxation = config.lusgsRelaxation;
    lusgsOptions.stateIsAdmissible =
        [equation, &config](const Eigen::VectorXd& value) {
          return isAdmissible(
              *equation, value, config.densityFloor,
              config.pressureFloor);
        };
    dgsem::DistributedAdaptiveNavierStokesLUSGSSteadySolver2D
        lusgsSolver(solver, lusgsOptions);

    dgsem::ExplicitLTSOptions2D explicitLtsOptions;
    explicitLtsOptions.scheme =
        config.steadySolver == SteadySolverKind::kSSPRK3Lts
            ? dgsem::ExplicitLTSScheme2D::kSSPRK3
            : dgsem::ExplicitLTSScheme2D::kForwardEuler;
    explicitLtsOptions.cfl = config.explicitLtsInitialCfl;
    explicitLtsOptions.maximumBacktracks =
        config.explicitLtsMaximumBacktracks;
    explicitLtsOptions.stateIsAdmissible =
        [equation, &config](const Eigen::VectorXd& value) {
          return isAdmissible(
              *equation, value, config.densityFloor,
              config.pressureFloor);
        };
    dgsem::DistributedAdaptiveNavierStokesExplicitLTSSteadySolver2D
        explicitLtsSolver(solver, explicitLtsOptions);

    std::string solverHistorySuffix = "_lusgs_history.csv";
    if (config.steadySolver == SteadySolverKind::kForwardEulerLts) {
      solverHistorySuffix = "_forward_euler_lts_history.csv";
    } else if (config.steadySolver == SteadySolverKind::kSSPRK3Lts) {
      solverHistorySuffix = "_ssprk3_lts_history.csv";
    }
    std::ofstream steadyHistory;
    if (config.writeOutput) {
      const std::filesystem::path steadyHistoryPath =
          config.outputDirectory /
          (std::string(kOutputBaseName) + solverHistorySuffix);
      createParentDirectory(steadyHistoryPath, mpi);
      if (mpi.isRoot()) {
        const bool appendHistory =
            !config.restart.empty() &&
            std::filesystem::exists(steadyHistoryPath) &&
            std::filesystem::file_size(steadyHistoryPath) > 0U;
        const std::string expectedHeader =
            "iteration,pseudo_time,requested_cfl,accepted_cfl,next_cfl,"
            "relaxation,local_dt_min,local_dt_max,max_correction,"
            "backtracks,iteration_rhs_evaluations,"
            "residual_rho,residual_rho_u,residual_rho_v,"
            "residual_energy,residual_max,drag_coefficient,"
            "lift_coefficient,consecutive_convergence_checks";
        if (appendHistory) {
          std::ifstream existing(steadyHistoryPath);
          std::string existingHeader;
          if (!existing ||
              !std::getline(existing, existingHeader) ||
              existingHeader != expectedHeader) {
            throw std::runtime_error(
                "Existing NACA0012 steady history CSV uses an "
                "incompatible schema. Select a new --output-dir: " +
                steadyHistoryPath.string());
          }
        }
        steadyHistory.open(
            steadyHistoryPath,
            appendHistory
                ? (std::ios::out | std::ios::app)
                : (std::ios::out | std::ios::trunc));
        if (!steadyHistory) {
          throw std::runtime_error(
              "Cannot open NACA0012 steady history CSV: " +
              steadyHistoryPath.string());
        }
        if (!appendHistory) {
          steadyHistory << expectedHeader << '\n';
        }
        steadyHistory << std::setprecision(17);
      }
    }

    double pseudoTime = startTime;
    int consecutiveConvergenceChecks = 0;
    bool hasPreviousForces = false;
    double previousDrag = 0.0;
    double previousLift = 0.0;
    bool converged = false;
    double activeCfl =
        config.steadySolver == SteadySolverKind::kLusgs
            ? config.lusgsInitialCfl
            : config.explicitLtsInitialCfl;
    double appliedRelaxation =
        config.steadySolver == SteadySolverKind::kLusgs
            ? config.lusgsRelaxation
            : 1.0;
    double minimumLocalPseudoDt = 0.0;
    double maximumLocalPseudoDt = 0.0;
    double maximumCorrection = 0.0;
    ResidualDiagnostics residual = computeResidualDiagnostics(
        solver, state, *equation, pseudoTime,
        solveStart.acceptedSteps, mpi.communicator());
    double previousCflResidual = residual.maximumL2;
    ++statistics.rhsEvaluations;
    AirfoilDiagnostics convergenceAirfoil =
        computeAirfoilDiagnostics(
            *equation, *parabolic, state, pseudoTime,
            mpi.communicator());
    if (mpi.isRoot() && steadyHistory) {
      steadyHistory
          << solveStart.acceptedSteps << ',' << pseudoTime << ','
          << activeCfl << ',' << activeCfl << ',' << activeCfl << ','
          << appliedRelaxation << ',' << minimumLocalPseudoDt << ','
          << maximumLocalPseudoDt << ',' << maximumCorrection
          << ",0,0";
      for (double component : residual.componentL2) {
        steadyHistory << ',' << component;
      }
      steadyHistory
          << ',' << residual.maximumL2 << ','
          << convergenceAirfoil.dragCoefficient << ','
          << convergenceAirfoil.liftCoefficient << ','
          << consecutiveConvergenceChecks << '\n';
      steadyHistory.flush();
    }

    while (pseudoTime < config.endTime &&
           statistics.acceptedSteps <
               static_cast<std::size_t>(
                   config.maximumIterations) &&
           !converged) {
      const double iterationCfl = activeCfl;
      const std::size_t globalIteration =
          solveStart.acceptedSteps +
          statistics.acceptedSteps + 1;
      SteadyIterationResult iteration;
      if (config.steadySolver == SteadySolverKind::kLusgs) {
        lusgsSolver.setCfl(iterationCfl);
        const dgsem::LUSGSIterationResult2D lusgsIteration =
            lusgsSolver.iterate(
                state, pseudoTime, globalIteration);
        iteration.cfl = lusgsIteration.cfl;
        iteration.minimumLocalPseudoTimeStep =
            lusgsIteration.minimumLocalPseudoTimeStep;
        iteration.maximumLocalPseudoTimeStep =
            lusgsIteration.maximumLocalPseudoTimeStep;
        iteration.appliedRelaxation =
            lusgsIteration.appliedRelaxation;
        iteration.maximumAbsoluteCorrection =
            lusgsIteration.maximumAbsoluteCorrection;
      } else {
        explicitLtsSolver.setCfl(iterationCfl);
        const dgsem::ExplicitLTSIterationResult2D
            explicitLtsIteration = explicitLtsSolver.iterate(
                state, pseudoTime, globalIteration);
        iteration.cfl = explicitLtsIteration.cfl;
        iteration.minimumLocalPseudoTimeStep =
            explicitLtsIteration.minimumLocalPseudoTimeStep;
        iteration.maximumLocalPseudoTimeStep =
            explicitLtsIteration.maximumLocalPseudoTimeStep;
        iteration.maximumAbsoluteCorrection =
            explicitLtsIteration.maximumAbsoluteCorrection;
        iteration.rhsEvaluations =
            explicitLtsIteration.rhsEvaluations;
        iteration.backtracks = explicitLtsIteration.backtracks;
      }
      statistics.rhsEvaluations += iteration.rhsEvaluations;
      const double pseudoDt =
          iteration.minimumLocalPseudoTimeStep;
      if (!(pseudoDt > 0.0) || !std::isfinite(pseudoDt) ||
          iteration.maximumLocalPseudoTimeStep < pseudoDt ||
          !std::isfinite(
              iteration.maximumLocalPseudoTimeStep)) {
        throw std::runtime_error(
            "NACA0012 steady solver produced an invalid local "
            "pseudo-time-step range.");
      }
      const double remaining = config.endTime - pseudoTime;
      pseudoTime += std::min(pseudoDt, remaining);
      ++statistics.acceptedSteps;
      statistics.acceptedStepsAtEnd = globalIteration;
      statistics.finalTime = pseudoTime;
      statistics.lastAcceptedStepSize = pseudoDt;
      minimumLocalPseudoDt =
          iteration.minimumLocalPseudoTimeStep;
      maximumLocalPseudoDt =
          iteration.maximumLocalPseudoTimeStep;
      if (statistics.acceptedSteps == 1) {
        statistics.minimumAcceptedStepSize =
            minimumLocalPseudoDt;
        statistics.maximumAcceptedStepSize =
            maximumLocalPseudoDt;
      } else {
        statistics.minimumAcceptedStepSize = std::min(
            statistics.minimumAcceptedStepSize,
            minimumLocalPseudoDt);
        statistics.maximumAcceptedStepSize = std::max(
            statistics.maximumAcceptedStepSize,
            maximumLocalPseudoDt);
      }
      appliedRelaxation = iteration.appliedRelaxation;
      maximumCorrection =
          iteration.maximumAbsoluteCorrection;
      if (config.steadySolver == SteadySolverKind::kLusgs &&
          iteration.appliedRelaxation + 1.0e-14 <
              config.lusgsRelaxation) {
        // Couple the implicit pseudo-time controller to the physicality
        // line search.
        activeCfl = std::max(
            config.lusgsInitialCfl,
            iterationCfl * iteration.appliedRelaxation /
                config.lusgsRelaxation);
        if (mpi.isRoot()) {
          std::cout
              << "LU-SGS positivity backtrack at iteration "
              << globalIteration << " (relaxation "
              << iteration.appliedRelaxation << "); reducing next CFL "
              << "from " << iterationCfl << " to " << activeCfl
              << ".\n";
        }
      } else if (config.steadySolver != SteadySolverKind::kLusgs &&
                 iteration.cfl + 1.0e-14 < iterationCfl) {
        activeCfl = iteration.cfl;
        if (mpi.isRoot()) {
          std::cout
              << "Explicit LTS stage rejection at iteration "
              << globalIteration << " (backtracks "
              << iteration.backtracks << "); reducing next CFL "
              << "from " << iterationCfl << " to " << activeCfl
              << ".\n";
        }
      }

      const bool residualCheck =
          globalIteration %
                  static_cast<std::size_t>(
                      config.residualCheckInterval) ==
              0 ||
          pseudoTime >= config.endTime ||
          statistics.acceptedSteps >=
              static_cast<std::size_t>(
                  config.maximumIterations);
      if (residualCheck) {
        residual = computeResidualDiagnostics(
            solver, state, *equation, pseudoTime,
            globalIteration, mpi.communicator());
        ++statistics.rhsEvaluations;
        const double nextCfl =
            config.steadySolver == SteadySolverKind::kLusgs
                ? nextSerCfl(
                      activeCfl, previousCflResidual,
                      residual.maximumL2,
                      config.lusgsInitialCfl,
                      config.lusgsMaximumCfl,
                      config.lusgsSerMaximumGrowth)
                : nextSerCfl(
                      activeCfl, previousCflResidual,
                      residual.maximumL2,
                      config.explicitLtsMinimumCfl,
                      config.explicitLtsMaximumCfl,
                      config.explicitLtsMaximumGrowth);
        previousCflResidual = residual.maximumL2;
        convergenceAirfoil = computeAirfoilDiagnostics(
            *equation, *parabolic, state, pseudoTime,
            mpi.communicator());
        bool forcesStable = false;
        if (hasPreviousForces) {
          const double dragRelativeChange =
              std::abs(
                  convergenceAirfoil.dragCoefficient -
                  previousDrag) /
              std::max(
                  std::abs(
                      convergenceAirfoil.dragCoefficient),
                  1.0e-12);
          const double liftAbsoluteChange =
              std::abs(
                  convergenceAirfoil.liftCoefficient -
                  previousLift);
          forcesStable =
              dragRelativeChange < 1.0e-4 &&
              liftAbsoluteChange < 1.0e-6;
        }
        previousDrag =
            convergenceAirfoil.dragCoefficient;
        previousLift =
            convergenceAirfoil.liftCoefficient;
        hasPreviousForces = true;
        const bool convergenceSatisfied =
            residual.maximumL2 <
                config.residualTolerance &&
            forcesStable;
        consecutiveConvergenceChecks =
            convergenceSatisfied
                ? consecutiveConvergenceChecks + 1
                : 0;
        converged =
            !config.fixedPseudoTime &&
            consecutiveConvergenceChecks >=
                config.requiredConvergenceChecks;

        if (mpi.isRoot()) {
          std::cout
              << std::setprecision(9)
              << steadySolverOptionName(config.steadySolver)
              << " iteration=" << globalIteration
              << " pseudo_t=" << pseudoTime
              << " CFL=" << iterationCfl
              << " accepted_CFL=" << iteration.cfl
              << " next_CFL=" << nextCfl
              << " relax=" << appliedRelaxation
              << " dt[min,max]=" << minimumLocalPseudoDt
              << ',' << maximumLocalPseudoDt
              << " max|dU|=" << maximumCorrection
              << " backtracks=" << iteration.backtracks
              << " iter_RHS=" << iteration.rhsEvaluations;
          std::cout
              << " Rmax=" << residual.maximumL2 << " Cd/Cl="
              << convergenceAirfoil.dragCoefficient << '/'
              << convergenceAirfoil.liftCoefficient
              << " convergence_checks="
              << consecutiveConvergenceChecks << '\n';
          if (steadyHistory) {
            steadyHistory
                << globalIteration << ',' << pseudoTime << ','
                << iterationCfl << ',' << iteration.cfl << ','
                << nextCfl << ','
                << appliedRelaxation << ','
                << minimumLocalPseudoDt << ','
                << maximumLocalPseudoDt << ','
                << maximumCorrection << ',' << iteration.backtracks << ','
                << iteration.rhsEvaluations;
            for (double component :
                 residual.componentL2) {
              steadyHistory << ',' << component;
            }
            steadyHistory
                << ',' << residual.maximumL2 << ','
                << convergenceAirfoil.dragCoefficient << ','
                << convergenceAirfoil.liftCoefficient << ','
                << consecutiveConvergenceChecks << '\n';
            steadyHistory.flush();
          }
        }
        activeCfl = nextCfl;
      }

      dgsem::DistributedAdaptiveSolveObservation2D observation;
      observation.time = pseudoTime;
      observation.stepSize = pseudoDt;
      observation.acceptedSteps = globalIteration;
      observation.finalState =
          converged || pseudoTime >= config.endTime ||
          statistics.acceptedSteps >=
              static_cast<std::size_t>(
                  config.maximumIterations);
      observer(state, observation);
    }
    statistics.stoppedByTerminationCondition = converged;
    statistics.meshRevisionAfter = state.meshRevision();
    const double elapsedSeconds =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wallStart)
            .count();

    const Diagnostics diagnostics =
        computeDiagnostics(*equation, state, mpi.communicator());
    if (!(diagnostics.minDensity > config.densityFloor) ||
        !(diagnostics.minPressure > config.pressureFloor) ||
        !std::isfinite(diagnostics.maxDensity) ||
        !std::isfinite(diagnostics.maxPressure) ||
        !std::isfinite(diagnostics.maxMach)) {
      throw std::runtime_error(
          "NACA0012 fixed-grid MPI Navier-Stokes solution is not "
          "admissible.");
    }

    const AirfoilDiagnostics airfoil =
        computeAirfoilDiagnostics(
            *equation, *parabolic, state, statistics.finalTime,
            mpi.communicator());
    if (!std::isfinite(airfoil.dragCoefficient) ||
        !std::isfinite(airfoil.liftCoefficient) ||
        !std::isfinite(airfoil.pressureDragCoefficient) ||
        !std::isfinite(airfoil.viscousDragCoefficient) ||
        !std::isfinite(airfoil.pressureLiftCoefficient) ||
        !std::isfinite(airfoil.viscousLiftCoefficient) ||
        !std::isfinite(airfoil.maximumAbsVorticity) ||
        airfoil.boundaryLeaves <= 0 ||
        airfoil.maximumBoundaryLevel != 0) {
      throw std::runtime_error(
          "NACA0012 surface diagnostics are invalid.");
    }

    if (!config.checkpoint.empty()) {
      createParentDirectory(config.checkpoint, mpi);
      dgsem::DistributedAMRRestartMetadata2D metadata;
      metadata.time = statistics.finalTime;
      metadata.stepSize =
          statistics.acceptedSteps == 0
              ? 0.0
              : statistics.lastAcceptedStepSize;
      metadata.acceptedSteps = statistics.acceptedStepsAtEnd;
      dgsem::writeDistributedAMRRestart2D(
          config.checkpoint, state, metadata, mpi.communicator());
    }
    if (config.writeOutput) {
      dgsem::writeMPIAdaptiveEulerStateSolutionCsv2D(
          config.outputDirectory, kOutputBaseName, *equation, state,
          statistics.finalTime, mpi.communicator());
      writeAirfoilSurfaceCsv(
          config.outputDirectory, airfoil, statistics.finalTime, mpi);
    }

    const dgsem::AdaptiveConservationAnalysis2D finalAnalysis =
        dgsem::analyzeDistributedAdaptiveState2D(
            solver.spatialOperator(), state.localSolution(),
            state.localMesh().ownedGeometry(), state.directory(),
            mpi.communicator());
    const Eigen::VectorXd conservationDrift =
        finalAnalysis.conservativeIntegrals -
        initialAnalysis.conservativeIntegrals;
    if (mpi.isRoot()) {
      std::cout
          << "MPI NACA0012 laminar Navier-Stokes "
          << kCaseDescription << " complete\n"
          << "  ranks                 : " << mpi.size() << '\n'
          << "  roots/curved faces    : " << rootMesh.numElements()
          << " / " << curvedFaces << '\n'
          << "  degree/geometry       : " << config.degree << " / "
          << geometryDegree << '\n'
          << "  steady solver         : "
          << steadySolverDescription(config.steadySolver) << '\n'
          << "  grid topology         : fixed\n"
          << "  Re_c / Ma / Pr / mu   : " << kReynoldsChord
          << " / " << kMachInf << " / " << kPrandtlNumber
          << " / " << dynamicViscosity() << '\n'
          << "  accepted iterations   : " << statistics.acceptedSteps
          << " (global " << statistics.acceptedStepsAtStart << " -> "
          << statistics.acceptedStepsAtEnd << ")\n"
          << "  RHS evaluations       : " << statistics.rhsEvaluations
          << '\n'
          << "  stop reason           : "
          << (statistics.stoppedByTerminationCondition
                  ? "steady convergence criteria"
                  : (statistics.finalTime >= config.endTime
                         ? "maximum pseudo-time"
                         : "maximum iterations"))
          << '\n'
          << "  local pseudo-dt range : "
          << statistics.minimumAcceptedStepSize << " / "
          << statistics.maximumAcceptedStepSize << '\n'
          << "  fixed elements        : " << state.numGlobalLeaves()
          << '\n'
          << "  nonconforming mortars : " << state.numGlobalMortars()
          << '\n'
          << "  airfoil leaves/level  : " << airfoil.boundaryLeaves
          << " / " << airfoil.maximumBoundaryLevel << '\n'
          << "  Cd / Cl               : "
          << airfoil.dragCoefficient << " / "
          << airfoil.liftCoefficient << '\n'
          << "  Cd pressure/viscous   : "
          << airfoil.pressureDragCoefficient << " / "
          << airfoil.viscousDragCoefficient << '\n'
          << "  Cl pressure/viscous   : "
          << airfoil.pressureLiftCoefficient << " / "
          << airfoil.viscousLiftCoefficient << '\n'
          << "  max wall |vorticity|  : "
          << airfoil.maximumAbsVorticity << '\n'
          << "  density min/max       : " << diagnostics.minDensity
          << " / " << diagnostics.maxDensity << '\n'
          << "  pressure min/max      : " << diagnostics.minPressure
          << " / " << diagnostics.maxPressure << '\n'
          << "  max Mach              : " << diagnostics.maxMach << '\n'
          << "  conservation drift    : "
          << conservationDrift.transpose() << '\n'
          << "  elapsed seconds       : " << elapsedSeconds << '\n'
          << "  accepted steps/second : "
          << (elapsedSeconds > 0.0
                  ? static_cast<double>(statistics.acceptedSteps) /
                        elapsedSeconds
                  : 0.0)
          << '\n'
          << "  pseudo-time/hour      : "
          << (elapsedSeconds > 0.0
                  ? 3600.0 * (statistics.finalTime - startTime) /
                        elapsedSeconds
                  : 0.0)
          << '\n';
      const double referenceTotalDrag =
          kReferencePressureDrag + kReferenceViscousDrag;
      std::cout
          << "  reference Cd_p/Cd_f   : "
          << kReferencePressureDrag << " / "
          << kReferenceViscousDrag << '\n'
          << "  reference total Cd    : "
          << referenceTotalDrag << '\n'
          << "  relative Cd error     : "
          << std::abs(
                 airfoil.dragCoefficient - referenceTotalDrag) /
                 referenceTotalDrag
          << '\n';
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[rank " << mpi.rank() << "] "
              << error.what() << '\n';
    return 1;
  }
}
