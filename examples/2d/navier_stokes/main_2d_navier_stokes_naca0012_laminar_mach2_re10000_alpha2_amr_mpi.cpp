#include "dgsem2d.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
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
constexpr double kMachInf = 2.0;
constexpr double kAlphaDegrees = 2.0;
constexpr double kAlphaRadians =
    kAlphaDegrees * 3.14159265358979323846 / 180.0;
constexpr double kReferenceChord = 1.0;
constexpr double kReynoldsChord = 10000.0;
constexpr double kDefaultCfl = 0.4;
constexpr double kDefaultParabolicCfl = 0.25;
constexpr const char* kAirfoilBoundaryName = "Airfoil";
constexpr const char* kOutputBaseName =
    "naca0012_laminar_mach2_re10000_alpha2_amr";

struct Configuration {
  int degree = 3;
  int mediumLevel = 1;
  int maximumLevel = 2;
  int minimumAirfoilLevel = 0;
  int maximumAirfoilLevel = 1;
  int amrInterval = 500;
  int coarseningDelay = 5;
  int analysisInterval = 500;
  double mediumThreshold = 0.01;
  double maximumThreshold = 0.05;
  double cfl = kDefaultCfl;
  double parabolicCfl = kDefaultParabolicCfl;
  double endTime = 1.0e9;
  double absoluteTolerance = 1.0e-7;
  double relativeTolerance = 1.0e-7;
  double minimumTimeStep = 1.0e-12;
  double maximumTimeStep = std::numeric_limits<double>::infinity();
  double adaptiveSafetyFactor = 0.9;
  double adaptiveMinimumFactor = 0.2;
  double adaptiveMaximumFactor = 5.0;
  int adaptiveMaximumAttempts = 20;
  double densityFloor = 1.0e-10;
  double pressureFloor = 1.0e-10;
  std::string solver = "ssprk3-lts";
  std::string timeIntegrator = "ssprk54";
  double lusgsInitialCfl = 1.0;
  double lusgsMaximumCfl = 10.0;
  int lusgsRampIterations = 1000;
  double lusgsRelaxation = 0.8;
  double ltsInitialCfl = 0.005;
  double ltsMinimumCfl = 1.0e-4;
  double ltsMaximumCfl = 0.1;
  double ltsSerMaximumGrowth = 1.2;
  int ltsMaximumBacktracks = 20;
  int maximumIterations = 20000000;
  int residualCheckInterval = 500;
  double residualTolerance = 1.0e-8;
  int requiredConvergenceChecks = 5;
  int requiredStableAmrCycles = 5;
  bool fixedPseudoTime = false;
  bool freezeAmr = false;
  bool writeOutput = true;
  bool requireAmr = false;
  bool requireNonconforming = false;
  dgsem::EulerAMRIndicatorVariable2D indicator =
      dgsem::EulerAMRIndicatorVariable2D::kDensityPressure;
  std::filesystem::path meshPath =
      "examples/2d/mesh/data/"
      "naca0012_laminar_mach2_re10000_alpha2_boundary_layer.mesh";
  std::filesystem::path outputDirectory =
      "docs/results/2d/navier_stokes/"
      "naca0012_laminar_mach2_re10000_alpha2_amr_mpi";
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

double parsePositiveDoubleAllowInfinity(
    const std::string& text, const char* option) {
  std::size_t consumed = 0;
  const double value = std::stod(text, &consumed);
  if (consumed != text.size() || std::isnan(value) || !(value > 0.0)) {
    throw std::invalid_argument(
        std::string(option) + " requires a positive number.");
  }
  return value;
}

dgsem::EulerAMRIndicatorVariable2D parseIndicator(
    const std::string& name) {
  if (name == "vorticity") {
    return dgsem::EulerAMRIndicatorVariable2D::kVorticity;
  }
  if (name == "density-pressure") {
    return dgsem::EulerAMRIndicatorVariable2D::kDensityPressure;
  }
  if (name == "density") {
    return dgsem::EulerAMRIndicatorVariable2D::kDensity;
  }
  if (name == "pressure") {
    return dgsem::EulerAMRIndicatorVariable2D::kPressure;
  }
  if (name == "entropy") {
    return dgsem::EulerAMRIndicatorVariable2D::kEntropy;
  }
  if (name == "velocity-x") {
    return dgsem::EulerAMRIndicatorVariable2D::kVelocityX;
  }
  if (name == "velocity-magnitude") {
    return dgsem::EulerAMRIndicatorVariable2D::kVelocityMagnitude;
  }
  throw std::invalid_argument(
      "--indicator must be vorticity, density-pressure, density, "
      "pressure, entropy, velocity-x, or velocity-magnitude.");
}

void printUsage(const char* executable) {
  std::cout
      << "Usage: " << executable << " [options]\n"
      << "Laminar NACA0012 MPI Navier-Stokes AMR case (M="
      << kMachInf << ", alpha=" << kAlphaDegrees
      << " deg, Re_c=" << kReynoldsChord << ") using BR1 with "
         "explicit "
         "SSPRK3/SSPRK54/RDPK3SpFSAL49 or implicit steady "
         "LU-SGS advancement.\n\n"
      << "  --mesh PATH                  HOHQMesh input\n"
      << "  --degree N                   DG degree (default 3)\n"
      << "  --medium-level N             Intermediate AMR level\n"
      << "  --max-level N                Maximum AMR level\n"
      << "  --min-airfoil-level N        Minimum airfoil-wall level\n"
      << "  --max-airfoil-level N        Maximum wall-root level; the "
         "boundary-layer root cells\n"
      << "                               default to level 0 while AMR "
         "acts outside them\n"
      << "  --indicator NAME             vorticity (default), "
         "density-pressure,\n"
      << "                               density, pressure, entropy,\n"
      << "                               velocity-x, or velocity-magnitude\n"
      << "  --medium-threshold X         Lohner medium threshold\n"
      << "  --max-threshold X            Lohner maximum threshold\n"
      << "  --amr-interval N             Steps between AMR cycles\n"
      << "  --coarsening-delay K         Consecutive coarsen requests\n"
      << "  --cfl X                      Hyperbolic CFL (default 0.4)\n"
      << "  --cfl-parabolic X            Parabolic CFL (default 0.25)\n"
      << "  --solver NAME                explicit, lusgs, or ssprk3-lts\n"
      << "  --time-integrator NAME       ssprk3, ssprk54 (default), or "
         "rdpk3spfsal49\n"
      << "  --lusgs-initial-cfl X        Initial implicit pseudo-CFL (default 1)\n"
      << "  --lusgs-max-cfl X            Maximum implicit pseudo-CFL (default 10)\n"
      << "  --lusgs-ramp-iterations N    Iterations used for geometric CFL ramp\n"
      << "  --lusgs-relaxation X         LU-SGS correction relaxation\n"
      << "  --lts-initial-cfl X          Initial SSPRK3-LTS pseudo-CFL\n"
      << "  --lts-min-cfl X              Minimum SSPRK3-LTS pseudo-CFL\n"
      << "  --lts-max-cfl X              Maximum SSPRK3-LTS pseudo-CFL\n"
      << "  --lts-ser-max-growth X       Maximum SER CFL growth per check\n"
      << "  --lts-max-backtracks N       Maximum rejected SSPRK3 stages\n"
      << "  --max-iterations N           Maximum steady iterations\n"
      << "  --residual-check-interval N  Steady residual/force check interval"
         " (default 500)\n"
      << "  --residual-tol X             Maximum scaled full-NS residual\n"
      << "  --convergence-checks N       Consecutive converged checks\n"
      << "  --stable-amr-cycles N        Unchanged AMR cycles before stopping\n"
      << "  --fixed-pseudo-time          Disable LU-SGS residual early stop\n"
      << "  --freeze-amr                 Keep the loaded/current AMR topology fixed\n"
      << "  --abstol X                   RDPK absolute tolerance\n"
      << "  --reltol X                   RDPK relative tolerance\n"
      << "  --min-dt X                   RDPK minimum time step\n"
      << "  --max-dt X                   RDPK maximum time step\n"
      << "  --adaptive-safety X          RDPK safety factor\n"
      << "  --adaptive-min-factor X      RDPK minimum step factor\n"
      << "  --adaptive-max-factor X      RDPK maximum step factor\n"
      << "  --adaptive-max-attempts N    RDPK attempts per accepted step\n"
      << "  --t-end X                    Final time\n"
      << "  --analysis-interval N        Root log interval\n"
      << "  --output-dir PATH            Final rank-sharded CSV directory\n"
      << "  --checkpoint PATH            Final MPI-IO checkpoint\n"
      << "  --restart PATH               Resume an MPI-IO checkpoint\n"
      << "  --no-output                  Disable final CSV output\n"
      << "  --require-amr                Fail unless the mesh changes\n"
      << "  --require-nonconforming      Fail unless a mortar exists\n"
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
    } else if (argument == "--medium-level") {
      config.mediumLevel =
          parseInteger(value("--medium-level"), "--medium-level");
    } else if (argument == "--max-level") {
      config.maximumLevel =
          parseInteger(value("--max-level"), "--max-level");
    } else if (argument == "--min-airfoil-level") {
      config.minimumAirfoilLevel = parseInteger(
          value("--min-airfoil-level"), "--min-airfoil-level");
    } else if (argument == "--max-airfoil-level") {
      config.maximumAirfoilLevel = parseInteger(
          value("--max-airfoil-level"), "--max-airfoil-level");
    } else if (argument == "--indicator") {
      config.indicator = parseIndicator(value("--indicator"));
    } else if (argument == "--medium-threshold") {
      config.mediumThreshold = parseDouble(
          value("--medium-threshold"), "--medium-threshold");
    } else if (argument == "--max-threshold") {
      config.maximumThreshold = parseDouble(
          value("--max-threshold"), "--max-threshold");
    } else if (argument == "--amr-interval") {
      config.amrInterval =
          parseInteger(value("--amr-interval"), "--amr-interval");
    } else if (argument == "--coarsening-delay") {
      config.coarseningDelay = parseInteger(
          value("--coarsening-delay"), "--coarsening-delay");
    } else if (argument == "--cfl") {
      config.cfl = parseDouble(value("--cfl"), "--cfl");
    } else if (argument == "--cfl-parabolic") {
      config.parabolicCfl = parseDouble(
          value("--cfl-parabolic"), "--cfl-parabolic");
    } else if (argument == "--solver" ||
               argument == "--steady-solver") {
      config.solver = value("--solver");
    } else if (argument == "--time-integrator") {
      config.timeIntegrator = value("--time-integrator");
    } else if (argument == "--lusgs-initial-cfl") {
      config.lusgsInitialCfl = parseDouble(
          value("--lusgs-initial-cfl"), "--lusgs-initial-cfl");
    } else if (argument == "--lusgs-max-cfl") {
      config.lusgsMaximumCfl = parseDouble(
          value("--lusgs-max-cfl"), "--lusgs-max-cfl");
    } else if (argument == "--lusgs-ramp-iterations") {
      config.lusgsRampIterations = parseInteger(
          value("--lusgs-ramp-iterations"),
          "--lusgs-ramp-iterations");
    } else if (argument == "--lusgs-relaxation") {
      config.lusgsRelaxation = parseDouble(
          value("--lusgs-relaxation"), "--lusgs-relaxation");
    } else if (argument == "--lts-initial-cfl") {
      config.ltsInitialCfl = parseDouble(
          value("--lts-initial-cfl"), "--lts-initial-cfl");
    } else if (argument == "--lts-min-cfl") {
      config.ltsMinimumCfl = parseDouble(
          value("--lts-min-cfl"), "--lts-min-cfl");
    } else if (argument == "--lts-max-cfl") {
      config.ltsMaximumCfl = parseDouble(
          value("--lts-max-cfl"), "--lts-max-cfl");
    } else if (argument == "--lts-ser-max-growth") {
      config.ltsSerMaximumGrowth = parseDouble(
          value("--lts-ser-max-growth"),
          "--lts-ser-max-growth");
    } else if (argument == "--lts-max-backtracks") {
      config.ltsMaximumBacktracks = parseInteger(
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
    } else if (argument == "--stable-amr-cycles") {
      config.requiredStableAmrCycles = parseInteger(
          value("--stable-amr-cycles"), "--stable-amr-cycles");
    } else if (argument == "--fixed-pseudo-time") {
      config.fixedPseudoTime = true;
    } else if (argument == "--freeze-amr") {
      config.freezeAmr = true;
    } else if (argument == "--abstol") {
      config.absoluteTolerance =
          parseDouble(value("--abstol"), "--abstol");
    } else if (argument == "--reltol") {
      config.relativeTolerance =
          parseDouble(value("--reltol"), "--reltol");
    } else if (argument == "--min-dt") {
      config.minimumTimeStep =
          parseDouble(value("--min-dt"), "--min-dt");
    } else if (argument == "--max-dt") {
      config.maximumTimeStep = parsePositiveDoubleAllowInfinity(
          value("--max-dt"), "--max-dt");
    } else if (argument == "--adaptive-safety") {
      config.adaptiveSafetyFactor = parseDouble(
          value("--adaptive-safety"), "--adaptive-safety");
    } else if (argument == "--adaptive-min-factor") {
      config.adaptiveMinimumFactor = parseDouble(
          value("--adaptive-min-factor"), "--adaptive-min-factor");
    } else if (argument == "--adaptive-max-factor") {
      config.adaptiveMaximumFactor = parseDouble(
          value("--adaptive-max-factor"), "--adaptive-max-factor");
    } else if (argument == "--adaptive-max-attempts") {
      config.adaptiveMaximumAttempts = parseInteger(
          value("--adaptive-max-attempts"),
          "--adaptive-max-attempts");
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
    } else if (argument == "--require-amr") {
      config.requireAmr = true;
    } else if (argument == "--require-nonconforming") {
      config.requireNonconforming = true;
    } else if (argument == "--help") {
      if (rank == 0) {
        printUsage(argv[0]);
      }
      std::exit(0);
    } else {
      throw std::invalid_argument("Unknown option: " + argument);
    }
  }

  if (config.timeIntegrator != "ssprk3" &&
      config.timeIntegrator != "ssprk54" &&
      config.timeIntegrator != "rdpk3spfsal49") {
    throw std::invalid_argument(
        "--time-integrator must be ssprk3, ssprk54, or "
        "rdpk3spfsal49.");
  }
  if (config.solver != "explicit" && config.solver != "lusgs" &&
      config.solver != "ssprk3-lts") {
    throw std::invalid_argument(
        "--solver must be explicit, lusgs, or ssprk3-lts.");
  }
  if (config.meshPath.empty() || config.degree < 2 ||
      config.mediumLevel < 0 ||
      config.maximumLevel < config.mediumLevel ||
      config.minimumAirfoilLevel < 0 ||
      config.minimumAirfoilLevel > config.maximumLevel ||
      config.maximumAirfoilLevel < config.minimumAirfoilLevel ||
      config.maximumAirfoilLevel > config.maximumLevel ||
      config.amrInterval < 1 || config.coarseningDelay < 1 ||
      config.analysisInterval < 1 ||
      config.mediumThreshold < 0.0 ||
      config.maximumThreshold < config.mediumThreshold ||
      !(config.cfl > 0.0) || !(config.parabolicCfl > 0.0) ||
      !(config.lusgsInitialCfl > 0.0) ||
      config.lusgsMaximumCfl < config.lusgsInitialCfl ||
      config.lusgsRampIterations < 1 ||
      !(config.lusgsRelaxation > 0.0) ||
      config.lusgsRelaxation > 1.0 ||
      !(config.ltsInitialCfl > 0.0) ||
      !(config.ltsMinimumCfl > 0.0) ||
      config.ltsInitialCfl < config.ltsMinimumCfl ||
      config.ltsMaximumCfl < config.ltsInitialCfl ||
      config.ltsSerMaximumGrowth < 1.0 ||
      config.ltsMaximumBacktracks < 0 ||
      config.maximumIterations < 1 ||
      config.residualCheckInterval < 1 ||
      !(config.residualTolerance > 0.0) ||
      config.requiredConvergenceChecks < 1 ||
      config.requiredStableAmrCycles < 1 ||
      !(config.endTime > 0.0) ||
      !(config.absoluteTolerance > 0.0) ||
      !(config.relativeTolerance > 0.0) ||
      !(config.minimumTimeStep > 0.0) ||
      config.maximumTimeStep < config.minimumTimeStep ||
      !(config.adaptiveSafetyFactor > 0.0) ||
      !(config.adaptiveSafetyFactor < 1.0) ||
      !(config.adaptiveMinimumFactor > 0.0) ||
      config.adaptiveMaximumFactor < config.adaptiveMinimumFactor ||
      config.adaptiveMaximumAttempts < 1) {
    throw std::invalid_argument(
        "Invalid NACA0012 laminar MPI Navier-Stokes AMR configuration.");
  }
  if (config.freezeAmr && config.requireAmr) {
    throw std::invalid_argument(
        "--freeze-amr and --require-amr cannot be used together.");
  }
  return config;
}

const char* timeIntegratorDisplayName(
    const std::string& timeIntegrator) {
  if (timeIntegrator == "ssprk3") {
    return "SSPRK3";
  }
  if (timeIntegrator == "ssprk54") {
    return "SSPRK54";
  }
  if (timeIntegrator == "rdpk3spfsal49") {
    return "RDPK3SpFSAL49 adaptive";
  }
  throw std::invalid_argument(
      "Cannot name an unsupported time integrator.");
}

dgsem::DistributedAdaptiveTimeScheme2D timeSchemeFor(
    const std::string& timeIntegrator) {
  if (timeIntegrator == "ssprk3") {
    return dgsem::DistributedAdaptiveTimeScheme2D::kSSPRK3;
  }
  if (timeIntegrator == "ssprk54") {
    return dgsem::DistributedAdaptiveTimeScheme2D::kSSPRK54;
  }
  if (timeIntegrator == "rdpk3spfsal49") {
    return dgsem::DistributedAdaptiveTimeScheme2D::
        kRDPK3SpFSAL49Adaptive;
  }
  throw std::invalid_argument(
      "Cannot select an unsupported time integrator.");
}

double nextSerCfl(double currentCfl, double previousResidual,
                  double currentResidual, double minimumCfl,
                  double maximumCfl, double maximumGrowth) {
  if (!(currentCfl > 0.0) || !(previousResidual > 0.0) ||
      !(currentResidual > 0.0) || !std::isfinite(currentCfl) ||
      !std::isfinite(previousResidual) ||
      !std::isfinite(currentResidual)) {
    throw std::invalid_argument(
        "SER requires positive finite CFL and residual values.");
  }
  return std::clamp(
      std::min(currentCfl * previousResidual / currentResidual,
               currentCfl * maximumGrowth),
      minimumCfl, maximumCfl);
}

bool isAdmissible(const dgsem::EulerEquation2D& equation,
                  const Eigen::VectorXd& state,
                  double densityFloor, double pressureFloor) {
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
  return {kDensityInf,
          velocityInf() * std::cos(kAlphaRadians),
          velocityInf() * std::sin(kAlphaRadians),
          kPressureInf};
}

Eigen::Vector4d freestreamConservative(
    const dgsem::EulerEquation2D& equation) {
  const dgsem::EulerPrimitiveState2D primitive =
      freestreamPrimitive();
  return equation.primitiveToConservative(
      primitive.density, primitive.velocityX, primitive.velocityY,
      primitive.pressure);
}

std::set<dgsem::CellId2D::RootId> airfoilRootIds(
    const dgsem::Mesh2D& mesh) {
  std::set<dgsem::CellId2D::RootId> roots;
  for (int face = 0; face < mesh.numFaces(); ++face) {
    if (mesh.faceBoundaryNames()[static_cast<std::size_t>(face)] !=
        kAirfoilBoundaryName) {
      continue;
    }
    const int element = mesh.faceToElement()(0, face);
    if (element < 0) {
      throw std::runtime_error(
          "Airfoil boundary face has no owning root element.");
    }
    roots.insert(static_cast<dgsem::CellId2D::RootId>(element));
  }
  if (roots.empty()) {
    throw std::runtime_error(
        "ISM-V2 input has no 'Airfoil' boundary.");
  }
  return roots;
}

std::shared_ptr<dgsem::HyperbolicBoundaryRegistry2D>
makeHyperbolicBoundaries(const dgsem::Mesh2D& mesh) {
  auto registry =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  auto wall = std::make_shared<dgsem::SlipWallEulerBoundary2D>();
  auto farfield = std::make_shared<
      dgsem::SupersonicFreestreamEulerBoundary2D>(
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
      Eigen::Vector2d(
          velocityInf() * std::cos(kAlphaRadians),
          velocityInf() * std::sin(kAlphaRadians)));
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
          "NACA0012 steady solver produced a non-finite scaled residual.");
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
  double localForceX = 0.0;
  double localForceY = 0.0;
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
      localForceX +=
          quadratureWeight *
          (pressure * faceGeometry.outwardNormal(0) -
           viscousNormalFlux(
               dgsem::EulerEquation2D::kMomentumXIndex));
      localForceY +=
          quadratureWeight *
          (pressure * faceGeometry.outwardNormal(1) -
           viscousNormalFlux(
               dgsem::EulerEquation2D::kMomentumYIndex));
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

  const double forceX =
      dgsem::mpiAllReduceSum(localForceX, communicator);
  const double forceY =
      dgsem::mpiAllReduceSum(localForceY, communicator);
  AirfoilDiagnostics diagnostics;
  diagnostics.dragCoefficient =
      (forceX * std::cos(kAlphaRadians) +
       forceY * std::sin(kAlphaRadians)) /
      (dynamicPressure * kReferenceChord);
  diagnostics.liftCoefficient =
      (-forceX * std::sin(kAlphaRadians) +
       forceY * std::cos(kAlphaRadians)) /
      (dynamicPressure * kReferenceChord);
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

std::vector<int> globalLevelCounts(
    const dgsem::DistributedAdaptiveAMRState2D& state,
    int maximumLevel, MPI_Comm communicator) {
  std::vector<int> counts(
      static_cast<std::size_t>(maximumLevel + 1), 0);
  for (const dgsem::DistributedLeafRecord2D& leaf :
       state.directory().localRecords()) {
    ++counts[static_cast<std::size_t>(leaf.cell.level())];
  }
  for (int& count : counts) {
    count = static_cast<int>(
        dgsem::mpiAllReduceSum(
            static_cast<double>(count), communicator));
  }
  return counts;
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
    const std::set<dgsem::CellId2D::RootId> airfoilRoots =
        airfoilRootIds(rootMesh);

    auto equation =
        std::make_shared<dgsem::EulerEquation2D>(kGamma);
    const Eigen::Vector4d freeStream =
        freestreamConservative(*equation);
    auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
    const dgsem::HennemannGassnerShockIndicator2D shockIndicator(
        0.5, 0.001, true,
        dgsem::HennemannGassnerVariable2D::kDensityPressure);
    auto volumeIntegral =
        std::make_shared<dgsem::VolumeIntegralShockCapturingHG2D>(
            shockIndicator,
            std::make_shared<
                dgsem::FluxDifferencingVolumeIntegral2D>(
                std::make_shared<dgsem::EulerRanochaFlux2D>()),
            surfaceFlux);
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

    dgsem::AMRConfig2D amrConfig;
    amrConfig.minLevel = 0;
    amrConfig.maxLevel = config.maximumLevel;
    amrConfig.interval = config.amrInterval;
    amrConfig.coarseningDelay = config.coarseningDelay;
    amrConfig.adaptInitialCondition = true;
    amrConfig.adaptInitialConditionOnlyRefine = true;
    amrConfig.dynamicLoadBalancing = true;
    amrConfig.loadBalanceRemoteFaceWeight = 0.25;
    amrConfig.loadBalanceMortarWeight = 0.5;
    auto positivity = std::make_shared<
        dgsem::DistributedAdaptiveEulerPositivityPreservingHook2D>(
        config.densityFloor, config.pressureFloor);
    dgsem::RDPK3SpFSAL49Options2D adaptiveTimeOptions;
    adaptiveTimeOptions.absoluteTolerance =
        config.absoluteTolerance;
    adaptiveTimeOptions.relativeTolerance =
        config.relativeTolerance;
    adaptiveTimeOptions.minTimeStep = config.minimumTimeStep;
    adaptiveTimeOptions.maxTimeStep = config.maximumTimeStep;
    adaptiveTimeOptions.safetyFactor =
        config.adaptiveSafetyFactor;
    adaptiveTimeOptions.minFactor =
        config.adaptiveMinimumFactor;
    adaptiveTimeOptions.maxFactor =
        config.adaptiveMaximumFactor;
    adaptiveTimeOptions.maxAttempts =
        config.adaptiveMaximumAttempts;
    const dgsem::DistributedAdaptiveTimeScheme2D timeScheme =
        timeSchemeFor(config.timeIntegrator);
    dgsem::DistributedAdaptiveDGSolver2D solver(
        rootMesh, std::move(hyperbolic), amrConfig,
        timeScheme, mpi.communicator(), positivity, parabolic,
        adaptiveTimeOptions);

    dgsem::ThreeLevelAMRControllerConfig2D levelConfig;
    levelConfig.baseLevel = 0;
    levelConfig.mediumLevel = config.mediumLevel;
    levelConfig.maximumLevel = config.maximumLevel;
    levelConfig.mediumThreshold = config.mediumThreshold;
    levelConfig.maximumThreshold = config.maximumThreshold;
    levelConfig.mediumCoarseningThreshold =
        0.6 * config.mediumThreshold;
    levelConfig.maximumCoarseningThreshold =
        std::max(*levelConfig.mediumCoarseningThreshold,
                 0.65 * config.maximumThreshold);
    const dgsem::DistributedLoehnerEulerAMRController2D
        indicatorController(
            reference, *equation, config.indicator, levelConfig, 0.2);
    const double vorticityActivationFloor =
        1.0e-8 * velocityInf() / kReferenceChord;
    const auto controller =
        [&indicatorController, &airfoilRoots, &config,
         vorticityActivationFloor](
            const dgsem::DistributedAdaptiveAMRState2D& state,
            double time, std::size_t acceptedSteps) {
          std::vector<dgsem::AMRDecision> decisions =
              indicatorController(state, time, acceptedSteps);
          if (config.indicator ==
              dgsem::EulerAMRIndicatorVariable2D::kVorticity) {
            const Eigen::MatrixXd scalarValues =
                indicatorController.scalarNodalValues(state);
            for (const dgsem::DistributedLeafRecord2D& leaf :
                 state.directory().localRecords()) {
              const int localIndex = leaf.ownerLocalIndex;
              if (scalarValues.col(localIndex)
                      .cwiseAbs()
                      .maxCoeff() >= vorticityActivationFloor) {
                continue;
              }
              decisions[static_cast<std::size_t>(localIndex)] =
                  leaf.cell.level() > 0
                      ? dgsem::AMRDecision::kCoarsen
                      : dgsem::AMRDecision::kKeep;
            }
          }
          for (const dgsem::DistributedLeafRecord2D& leaf :
               state.directory().localRecords()) {
            if (airfoilRoots.find(leaf.cell.rootId()) ==
                airfoilRoots.end()) {
              continue;
            }
            dgsem::AMRDecision& decision =
                decisions[static_cast<std::size_t>(
                    leaf.ownerLocalIndex)];
            if (leaf.cell.level() <
                config.minimumAirfoilLevel) {
              decision = dgsem::AMRDecision::kRefine;
            } else if (
                leaf.cell.level() >
                    config.maximumAirfoilLevel) {
              decision = dgsem::AMRDecision::kCoarsen;
            } else if (
                leaf.cell.level() >=
                    config.maximumAirfoilLevel &&
                decision == dgsem::AMRDecision::kRefine) {
              decision = dgsem::AMRDecision::kKeep;
            } else if (
                leaf.cell.level() <=
                    config.minimumAirfoilLevel &&
                decision == dgsem::AMRDecision::kCoarsen) {
              decision = dgsem::AMRDecision::kKeep;
            }
          }
          return decisions;
        };
    dgsem::DistributedAdaptiveAMRControllerFunction2D
        activeController;
    if (!config.freezeAmr) {
      activeController = controller;
    }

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
            "step,time,dt,leaves,mortars,min_owned,max_owned,"
            "min_density,min_pressure,max_density,max_pressure,max_mach,"
            "drag_coefficient,lift_coefficient,max_abs_vorticity,"
            "mesh_changed,ownership_changed,"
            "load_weight_imbalance_before,"
            "load_weight_imbalance_after";
        if (appendHistory) {
          std::ifstream existing(historyPath);
          std::string existingHeader;
          if (!existing || !std::getline(existing, existingHeader) ||
              existingHeader != expectedHeader) {
            throw std::runtime_error(
                "Existing NACA0012 history CSV uses an incompatible "
                "schema or AMR maximum level. Preserve it and select a "
                "new --output-dir for this restart: " +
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
          << "2D laminar NACA0012 Navier-Stokes MPI AMR run\n"
          << "  Mach/angle/Re       : " << kMachInf << '/'
          << kAlphaDegrees << " deg/"
          << kReynoldsChord << '\n'
          << "  ranks/root elements : " << mpi.size() << '/'
          << rootMesh.numElements() << '\n'
          << "  degree/geometry      : " << config.degree << '/'
          << geometryDegree << '\n'
          << "  AMR logical levels   : 0/" << config.mediumLevel << '/'
          << config.maximumLevel << '\n'
          << "  AMR interval/delay   : " << config.amrInterval << '/'
          << config.coarseningDelay << '\n'
          << "  AMR evolution        : "
          << (config.freezeAmr
                  ? "frozen (no adaptation or repartition)\n"
                  : "adaptive\n")
          << "  wall root levels     : " << config.minimumAirfoilLevel
          << '/' << config.maximumAirfoilLevel << '\n'
          << "  log/history interval : " << config.analysisInterval
          << " accepted steps\n"
          << "  solution output      : "
          << (config.writeOutput ? "final state only\n"
                                 : "disabled\n")
          << "  steady solver        : " << config.solver << '\n'
          << "  max physical/pseudo t: " << config.endTime << '\n'
          << "  mesh                 : " << config.meshPath << '\n'
          << "  surface flux         : Rusanov\n"
          << "  volume integral      : " << volumeIntegral->name()
          << '\n'
          << "  viscous operator     : BR1 (Pr=" << kPrandtlNumber
          << ", mu=" << dynamicViscosity() << ")\n"
          << "  time integrator      : "
          << (config.solver == "explicit"
                  ? timeIntegratorDisplayName(config.timeIntegrator)
                  : (config.solver == "lusgs"
                         ? "LU-SGS defect correction"
                         : "SSPRK3 element-local pseudo-time stepping"))
          << '\n'
          << "  stage/AMR limiter    : Euler positivity "
          << "(rho,p floors=" << config.densityFloor << ','
          << config.pressureFloor << ")\n"
          << "  AMR indicator        : Lohner "
          << dgsem::eulerAMRIndicatorVariableName(config.indicator)
          << '\n'
          << "  load balancing       : "
          << (config.freezeAmr
                  ? "restart repartition only; disabled thereafter\n"
                  : "Morton dynamic (remote=0.25, mortar=0.5)\n");
      if (config.solver == "explicit") {
        std::cout << "  CFL(h/p)             : " << config.cfl << '/'
                  << config.parabolicCfl << '\n';
      } else if (config.solver == "lusgs") {
        std::cout
            << "  LU-SGS CFL ramp      : "
            << config.lusgsInitialCfl << " -> "
            << config.lusgsMaximumCfl << " over "
            << config.lusgsRampIterations << " iterations\n"
            << "  LU-SGS relaxation    : "
            << config.lusgsRelaxation << '\n'
            << "  max iterations       : "
            << config.maximumIterations << '\n'
            << "  residual check/tol   : "
            << config.residualCheckInterval << '/'
            << config.residualTolerance << '\n'
            << "  convergence checks   : "
            << config.requiredConvergenceChecks << '\n'
            << "  stable AMR cycles    : "
            << config.requiredStableAmrCycles << '\n'
            << "  stopping mode        : "
            << (config.fixedPseudoTime
                    ? "fixed pseudo-time"
                    : "residual + forces + stable AMR")
            << '\n';
      } else {
        std::cout
            << "  SSPRK3-LTS CFL       : " << config.ltsInitialCfl
            << " -> " << config.ltsMaximumCfl
            << " (minimum " << config.ltsMinimumCfl << ")\n"
            << "  SER max growth       : "
            << config.ltsSerMaximumGrowth << '\n'
            << "  stage backtracks     : "
            << config.ltsMaximumBacktracks << '\n'
            << "  max iterations       : "
            << config.maximumIterations << '\n'
            << "  residual check/tol   : "
            << config.residualCheckInterval << '/'
            << config.residualTolerance << '\n'
            << "  convergence checks   : "
            << config.requiredConvergenceChecks << '\n'
            << "  stable AMR cycles    : "
            << config.requiredStableAmrCycles << '\n'
            << "  stopping mode        : "
            << (config.fixedPseudoTime
                    ? "fixed pseudo-time"
                    : "residual + forces + stable AMR")
            << '\n';
      }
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
                << "step=" << observation.acceptedSteps
                << " t=" << observation.time
                << " leaves=" << current.numGlobalLeaves()
                << " mortars=" << current.numGlobalMortars()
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
                  << current.numGlobalMortars() << ','
                  << minimumOwned << ',' << maximumOwned << ','
                  << currentDiagnostics.minDensity << ','
                  << currentDiagnostics.minPressure << ','
                  << currentDiagnostics.maxDensity << ','
                  << currentDiagnostics.maxPressure << ','
                  << currentDiagnostics.maxMach << ','
                  << currentAirfoil.dragCoefficient << ','
                  << currentAirfoil.liftCoefficient << ','
                  << currentAirfoil.maximumAbsVorticity << ','
                  << observation.meshChanged << ','
                  << observation.ownershipChanged << ','
                  << observation.loadWeightImbalanceBefore << ','
                  << observation.loadWeightImbalanceAfter << '\n';
              history.flush();
            }
          }
        };
    dgsem::DistributedAdaptiveSolveStatistics2D statistics;
    if (config.solver == "explicit") {
      statistics = solver.solveNavierStokesWithCfl(
          state, startTime, config.endTime, config.cfl,
          config.parabolicCfl, activeController, observer, solveStart);
    } else {
      statistics.acceptedStepsAtStart = solveStart.acceptedSteps;
      statistics.acceptedStepsAtEnd = solveStart.acceptedSteps;
      statistics.finalTime = startTime;
      statistics.meshRevisionBefore = state.meshRevision();
      std::vector<std::pair<dgsem::CellId2D, std::size_t>>
          coarseningDelayHistory =
              solveStart.coarseningDelayHistory;

      const auto accumulateAdaptation =
          [&](const dgsem::DistributedAdaptiveAMRCycleResult2D&
                  adaptation) {
            statistics.totalRequestedRefinedParents +=
                adaptation.requestedRefinedParents;
            statistics.totalBalanceRefinedParents +=
                adaptation.balanceRefinedParents;
            statistics.totalControllerRequestedCoarsenedLeaves +=
                adaptation.controllerRequestedCoarsenedLeaves;
            statistics.totalDelayedCoarsenedLeaves +=
                adaptation.delayedCoarsenedLeaves;
            statistics.totalRequestedCoarsenedLeaves +=
                adaptation.requestedCoarsenedLeaves;
            statistics.totalCandidateCoarsenedParents +=
                adaptation.candidateCoarsenedParents;
            statistics.totalCoarsenedParents +=
                adaptation.coarsenedParents;
            statistics.totalSkippedCoarsenedParents +=
                adaptation.skippedCoarsenedParents;
            statistics.totalMigratedLeaves +=
                adaptation.migratedLeaves;
            statistics.totalMigratedWeight +=
                adaptation.migratedWeight;
            statistics.maximumLoadWeightImbalanceBefore = std::max(
                statistics.maximumLoadWeightImbalanceBefore,
                adaptation.loadWeightImbalanceBefore);
            statistics.maximumLoadWeightImbalanceAfter = std::max(
                statistics.maximumLoadWeightImbalanceAfter,
                adaptation.loadWeightImbalanceAfter);
            if (adaptation.meshChanged) {
              ++statistics.meshChangingAdaptationCycles;
              ++statistics.communicationCacheRebuilds;
            }
            if (adaptation.ownershipChanged) {
              ++statistics.ownershipChangingAdaptationCycles;
            }
          };

      if (!config.freezeAmr &&
          solveStart.runInitialConditionAdaptation) {
        statistics.initialAdaptationConverged = false;
        const int maximumInitialCycles =
            std::max(10, config.maximumLevel + 1);
        for (int cycle = 0; cycle < maximumInitialCycles; ++cycle) {
          ++statistics.initialAdaptationCycles;
          ++statistics.controllerEvaluations;
          const dgsem::DistributedAdaptiveAMRCycleResult2D
              adaptation = solver.adaptSteadyStateOnce(
                  state, startTime, solveStart.acceptedSteps,
                  controller, false, false,
                  coarseningDelayHistory);
          accumulateAdaptation(adaptation);
          if (!adaptation.meshChanged) {
            statistics.initialAdaptationConverged = true;
            break;
          }
        }
      }

      dgsem::DistributedAdaptiveSolveObservation2D initialObservation;
      initialObservation.time = startTime;
      initialObservation.acceptedSteps = solveStart.acceptedSteps;
      initialObservation.initialState = true;
      initialObservation.meshChanged =
          state.meshRevision() != statistics.meshRevisionBefore;
      observer(state, initialObservation);

      dgsem::LUSGSOptions2D lusgsOptions;
      lusgsOptions.cfl = config.lusgsInitialCfl;
      lusgsOptions.relaxation = config.lusgsRelaxation;
      lusgsOptions.stateIsAdmissible =
          [equation, &config](const Eigen::VectorXd& value) {
            try {
              return equation->density(value) >
                         config.densityFloor &&
                     equation->pressure(value) >
                         config.pressureFloor;
            } catch (const std::exception&) {
              return false;
            }
          };
      dgsem::DistributedAdaptiveNavierStokesLUSGSSteadySolver2D
          lusgsSolver(solver, lusgsOptions);

      dgsem::ExplicitLTSOptions2D ltsOptions;
      ltsOptions.scheme = dgsem::ExplicitLTSScheme2D::kSSPRK3;
      ltsOptions.cfl = config.ltsInitialCfl;
      ltsOptions.maximumBacktracks = config.ltsMaximumBacktracks;
      ltsOptions.stateIsAdmissible =
          [equation, &config](const Eigen::VectorXd& value) {
            return isAdmissible(
                *equation, value, config.densityFloor,
                config.pressureFloor);
          };
      dgsem::DistributedAdaptiveNavierStokesExplicitLTSSteadySolver2D
          ltsSolver(solver, ltsOptions);

      std::ofstream lusgsHistory;
      if (config.writeOutput) {
        const std::string steadyHistorySuffix =
            config.solver == "ssprk3-lts"
                ? "_ssprk3_lts_history.csv"
                : "_lusgs_history.csv";
        const std::filesystem::path lusgsHistoryPath =
            config.outputDirectory /
            (std::string(kOutputBaseName) + steadyHistorySuffix);
        createParentDirectory(lusgsHistoryPath, mpi);
        if (mpi.isRoot()) {
          const bool appendHistory =
              !config.restart.empty() &&
              std::filesystem::exists(lusgsHistoryPath) &&
              std::filesystem::file_size(lusgsHistoryPath) > 0U;
          const std::string expectedHeader =
              "iteration,pseudo_time,mesh_revision,cfl,relaxation,"
              "max_correction,residual_rho,residual_rho_u,"
              "residual_rho_v,residual_energy,residual_max,"
              "drag_coefficient,lift_coefficient,stable_amr_cycles,"
              "consecutive_convergence_checks,mesh_changed,"
              "ownership_changed";
          if (appendHistory) {
            std::ifstream existing(lusgsHistoryPath);
            std::string existingHeader;
            if (!existing ||
                !std::getline(existing, existingHeader) ||
                existingHeader != expectedHeader) {
              throw std::runtime_error(
                  "Existing NACA0012 steady history CSV uses an "
                  "incompatible schema. Select a new --output-dir: " +
                  lusgsHistoryPath.string());
            }
          }
          lusgsHistory.open(
              lusgsHistoryPath,
              appendHistory
                  ? (std::ios::out | std::ios::app)
                  : (std::ios::out | std::ios::trunc));
          if (!lusgsHistory) {
            throw std::runtime_error(
                "Cannot open NACA0012 steady history CSV: " +
                lusgsHistoryPath.string());
          }
          if (!appendHistory) {
            lusgsHistory << expectedHeader << '\n';
          }
          lusgsHistory << std::setprecision(17);
        }
      }

      double pseudoTime = startTime;
      std::size_t iterationsSinceMeshChange = 0;
      int stableAmrCycles =
          config.freezeAmr
              ? config.requiredStableAmrCycles
              : 0;
      int consecutiveConvergenceChecks = 0;
      bool hasPreviousForces = false;
      double previousDrag = 0.0;
      double previousLift = 0.0;
      bool converged = false;
      double activeCfl =
          config.solver == "ssprk3-lts"
              ? config.ltsInitialCfl
              : config.lusgsInitialCfl;
      double appliedRelaxation =
          config.solver == "ssprk3-lts"
              ? 1.0
              : config.lusgsRelaxation;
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
      if (mpi.isRoot() && lusgsHistory) {
        lusgsHistory
            << solveStart.acceptedSteps << ',' << pseudoTime << ','
            << state.meshRevision() << ',' << activeCfl << ','
            << appliedRelaxation << ',' << maximumCorrection;
        for (double component : residual.componentL2) {
          lusgsHistory << ',' << component;
        }
        lusgsHistory
            << ',' << residual.maximumL2 << ','
            << convergenceAirfoil.dragCoefficient << ','
            << convergenceAirfoil.liftCoefficient << ','
            << stableAmrCycles << ','
            << consecutiveConvergenceChecks << ",0,0\n";
        lusgsHistory.flush();
      }

      while (pseudoTime < config.endTime &&
             statistics.acceptedSteps <
                 static_cast<std::size_t>(
                     config.maximumIterations) &&
             !converged) {
        if (config.solver == "lusgs") {
          const double rampFraction = std::min(
              1.0,
              static_cast<double>(iterationsSinceMeshChange) /
                  static_cast<double>(
                      config.lusgsRampIterations));
          activeCfl = config.lusgsInitialCfl * std::pow(
              config.lusgsMaximumCfl /
                  config.lusgsInitialCfl,
              rampFraction);
        }
        const double requestedCfl = activeCfl;
        const std::size_t globalIteration =
            solveStart.acceptedSteps +
            statistics.acceptedSteps + 1;
        double acceptedCfl = requestedCfl;
        double minimumLocalPseudoDt = 0.0;
        int iterationBacktracks = 0;
        int iterationRhsEvaluations = 1;
        if (config.solver == "ssprk3-lts") {
          ltsSolver.setCfl(requestedCfl);
          const dgsem::ExplicitLTSIterationResult2D iteration =
              ltsSolver.iterate(state, pseudoTime, globalIteration);
          acceptedCfl = iteration.cfl;
          minimumLocalPseudoDt =
              iteration.minimumLocalPseudoTimeStep;
          maximumLocalPseudoDt =
              iteration.maximumLocalPseudoTimeStep;
          maximumCorrection =
              iteration.maximumAbsoluteCorrection;
          iterationBacktracks = iteration.backtracks;
          iterationRhsEvaluations = iteration.rhsEvaluations;
          appliedRelaxation = 1.0;
          if (acceptedCfl + 1.0e-14 < requestedCfl) {
            activeCfl = acceptedCfl;
            if (mpi.isRoot()) {
              std::cout
                  << "SSPRK3-LTS stage rejection at iteration "
                  << globalIteration << " (backtracks "
                  << iterationBacktracks << "); reducing CFL from "
                  << requestedCfl << " to " << activeCfl << ".\n";
            }
          }
        } else {
          lusgsSolver.setCfl(requestedCfl);
          const dgsem::LUSGSIterationResult2D iteration =
              lusgsSolver.iterate(
                  state, pseudoTime, globalIteration);
          acceptedCfl = iteration.cfl;
          minimumLocalPseudoDt =
              iteration.minimumLocalPseudoTimeStep;
          maximumLocalPseudoDt =
              iteration.maximumLocalPseudoTimeStep;
          maximumCorrection =
              iteration.maximumAbsoluteCorrection;
          appliedRelaxation = iteration.appliedRelaxation;
        }
        statistics.rhsEvaluations += iterationRhsEvaluations;
        const double pseudoDt = minimumLocalPseudoDt;
        if (!(pseudoDt > 0.0) || !std::isfinite(pseudoDt) ||
            maximumLocalPseudoDt < pseudoDt ||
            !std::isfinite(maximumLocalPseudoDt)) {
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
        if (statistics.acceptedSteps == 1) {
          statistics.minimumAcceptedStepSize = pseudoDt;
          statistics.maximumAcceptedStepSize = maximumLocalPseudoDt;
        } else {
          statistics.minimumAcceptedStepSize = std::min(
              statistics.minimumAcceptedStepSize, pseudoDt);
          statistics.maximumAcceptedStepSize = std::max(
              statistics.maximumAcceptedStepSize,
              maximumLocalPseudoDt);
        }
        ++iterationsSinceMeshChange;

        bool amrEvaluated = false;
        dgsem::DistributedAdaptiveAMRCycleResult2D adaptation;
        if (!config.freezeAmr &&
            globalIteration %
                static_cast<std::size_t>(
                    config.amrInterval) ==
            0) {
          ++statistics.runtimeAdaptationCycles;
          ++statistics.controllerEvaluations;
          amrEvaluated = true;
          adaptation = solver.adaptSteadyStateOnce(
              state, pseudoTime, globalIteration, controller,
              true, true, coarseningDelayHistory);
          accumulateAdaptation(adaptation);
          const bool noPendingChange =
              !adaptation.meshChanged &&
              !adaptation.ownershipChanged &&
              adaptation.requestedRefinedParents == 0 &&
              adaptation.controllerRequestedCoarsenedLeaves == 0;
          stableAmrCycles =
              noPendingChange ? stableAmrCycles + 1 : 0;
          if (adaptation.meshChanged ||
              adaptation.ownershipChanged) {
            iterationsSinceMeshChange = 0;
            consecutiveConvergenceChecks = 0;
            hasPreviousForces = false;
            if (config.solver == "ssprk3-lts") {
              activeCfl = config.ltsInitialCfl;
            }
          }
        }

        const bool topologyChanged =
            adaptation.meshChanged || adaptation.ownershipChanged;

        const bool residualCheck =
            globalIteration %
                    static_cast<std::size_t>(
                        config.residualCheckInterval) ==
                0 ||
            topologyChanged ||
            pseudoTime >= config.endTime ||
            statistics.acceptedSteps >=
                static_cast<std::size_t>(
                    config.maximumIterations);
        if (residualCheck) {
          residual = computeResidualDiagnostics(
              solver, state, *equation, pseudoTime,
              globalIteration, mpi.communicator());
          ++statistics.rhsEvaluations;
          double nextCfl = activeCfl;
          if (config.solver == "ssprk3-lts") {
            nextCfl = topologyChanged
                          ? config.ltsInitialCfl
                          : nextSerCfl(
                                activeCfl, previousCflResidual,
                                residual.maximumL2,
                                config.ltsMinimumCfl,
                                config.ltsMaximumCfl,
                                config.ltsSerMaximumGrowth);
          }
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
            const double liftRelativeChange =
                liftAbsoluteChange /
                std::max(
                    std::abs(
                        convergenceAirfoil.liftCoefficient),
                    1.0e-12);
            forcesStable =
                dragRelativeChange < 1.0e-4 &&
                (std::abs(kAlphaDegrees) > 1.0e-12
                     ? liftRelativeChange < 1.0e-4
                     : liftAbsoluteChange < 1.0e-6);
          }
          previousDrag =
              convergenceAirfoil.dragCoefficient;
          previousLift =
              convergenceAirfoil.liftCoefficient;
          hasPreviousForces = true;
          const bool convergenceSatisfied =
              residual.maximumL2 <
                  config.residualTolerance &&
              forcesStable &&
              stableAmrCycles >=
                  config.requiredStableAmrCycles;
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
                << (config.solver == "ssprk3-lts"
                        ? "SSPRK3-LTS iteration="
                        : "LU-SGS iteration=")
                << globalIteration
                << " pseudo_t=" << pseudoTime
                << " CFL=" << requestedCfl
                << " accepted_CFL=" << acceptedCfl
                << " next_CFL=" << nextCfl
                << " relax=" << appliedRelaxation
                << " dt[min,max]=" << minimumLocalPseudoDt
                << ',' << maximumLocalPseudoDt
                << " max|dU|=" << maximumCorrection
                << " backtracks=" << iterationBacktracks
                << " iter_RHS=" << iterationRhsEvaluations
                << " Rmax=" << residual.maximumL2
                << " Cd/Cl="
                << convergenceAirfoil.dragCoefficient << '/'
                << convergenceAirfoil.liftCoefficient
                << " stable_amr=" << stableAmrCycles
                << " convergence_checks="
                << consecutiveConvergenceChecks << '\n';
            if (lusgsHistory) {
              lusgsHistory
                  << globalIteration << ',' << pseudoTime << ','
                  << state.meshRevision() << ',' << activeCfl
                  << ',' << appliedRelaxation << ','
                  << maximumCorrection;
              for (double component :
                   residual.componentL2) {
                lusgsHistory << ',' << component;
              }
              lusgsHistory
                  << ',' << residual.maximumL2 << ','
                  << convergenceAirfoil.dragCoefficient << ','
                  << convergenceAirfoil.liftCoefficient << ','
                  << stableAmrCycles << ','
                  << consecutiveConvergenceChecks << ','
                  << adaptation.meshChanged << ','
                  << adaptation.ownershipChanged << '\n';
              lusgsHistory.flush();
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
        observation.amrEvaluated = amrEvaluated;
        observation.meshChanged = adaptation.meshChanged;
        observation.ownershipChanged =
            adaptation.ownershipChanged;
        observation.controllerRequestedCoarsenedLeaves =
            adaptation.controllerRequestedCoarsenedLeaves;
        observation.delayedCoarsenedLeaves =
            adaptation.delayedCoarsenedLeaves;
        observation.coarsenedParents =
            adaptation.coarsenedParents;
        observation.loadWeightImbalanceBefore =
            adaptation.loadWeightImbalanceBefore;
        observation.loadWeightImbalanceAfter =
            adaptation.loadWeightImbalanceAfter;
        observer(state, observation);
      }
      statistics.stoppedByTerminationCondition = converged;
      statistics.meshRevisionAfter = state.meshRevision();
      statistics.coarseningDelayHistory =
          std::move(coarseningDelayHistory);
    }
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
          "NACA0012 MPI Navier-Stokes AMR solution is not "
          "admissible.");
    }
    if (config.requireAmr &&
        statistics.meshChangingAdaptationCycles == 0) {
      throw std::runtime_error(
          "--require-amr: no mesh-changing cycle ran.");
    }
    if (config.requireNonconforming &&
        state.numGlobalMortars() == 0) {
      throw std::runtime_error(
          "--require-nonconforming: final mesh has no 2:1 mortar.");
    }

    const AirfoilDiagnostics airfoil =
        computeAirfoilDiagnostics(
            *equation, *parabolic, state, statistics.finalTime,
            mpi.communicator());
    if (!std::isfinite(airfoil.dragCoefficient) ||
        !std::isfinite(airfoil.liftCoefficient) ||
        !std::isfinite(airfoil.maximumAbsVorticity) ||
        airfoil.boundaryLeaves <= 0 ||
        airfoil.maximumBoundaryLevel <
            config.minimumAirfoilLevel) {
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
      metadata.coarseningDelayHistory =
          statistics.coarseningDelayHistory;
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
    const std::vector<int> levelCounts =
        globalLevelCounts(
            state, config.maximumLevel, mpi.communicator());
    if (mpi.isRoot()) {
      std::cout
          << "MPI NACA0012 laminar Navier-Stokes AMR complete\n"
          << "  ranks                 : " << mpi.size() << '\n'
          << "  roots/curved faces    : " << rootMesh.numElements()
          << " / " << curvedFaces << '\n'
          << "  degree/geometry       : " << config.degree << " / "
          << geometryDegree << '\n'
          << "  steady solver         : " << config.solver << '\n'
          << "  time integrator       : "
          << (config.solver == "explicit"
                  ? timeIntegratorDisplayName(config.timeIntegrator)
                  : (config.solver == "lusgs"
                         ? "LU-SGS defect correction"
                         : "SSPRK3 element-local pseudo-time stepping"))
          << '\n'
          << "  Re_c / Ma / Pr / mu   : " << kReynoldsChord
          << " / " << kMachInf << " / " << kPrandtlNumber
          << " / " << dynamicViscosity() << '\n'
          << "  AMR indicator         : "
          << dgsem::eulerAMRIndicatorVariableName(config.indicator)
          << '\n'
          << "  accepted steps        : " << statistics.acceptedSteps
          << " (global " << statistics.acceptedStepsAtStart << " -> "
          << statistics.acceptedStepsAtEnd << ")\n"
          << "  rejected steps / RHS  : " << statistics.rejectedSteps
          << " / " << statistics.rhsEvaluations << '\n'
          << "  FSAL resets           : "
          << statistics.adaptiveFsalResets << '\n'
          << "  stop reason           : "
          << (statistics.stoppedByTerminationCondition
                  ? "steady convergence criteria"
                  : (statistics.finalTime >= config.endTime
                         ? (config.solver == "explicit"
                                ? "final physical time"
                                : "maximum pseudo-time")
                         : "maximum iterations"))
          << '\n'
          << "  last error / next dt  : "
          << statistics.lastErrorEstimate << " / "
          << statistics.nextSuggestedStepSize << '\n'
          << "  dt min/max            : "
          << statistics.minimumAcceptedStepSize << " / "
          << statistics.maximumAcceptedStepSize << '\n'
          << "  AMR cycles/changed    : "
          << statistics.controllerEvaluations << " / "
          << statistics.meshChangingAdaptationCycles << '\n'
          << "  migrated leaves       : "
          << statistics.totalMigratedLeaves << '\n'
          << "  final leaves/mortars  : " << state.numGlobalLeaves()
          << " / " << state.numGlobalMortars() << '\n'
          << "  level counts          :";
      for (int level = 0; level <= config.maximumLevel; ++level) {
        std::cout << " L" << level << "="
                  << levelCounts[static_cast<std::size_t>(level)];
      }
      std::cout
          << '\n'
          << "  airfoil leaves/level  : " << airfoil.boundaryLeaves
          << " / " << airfoil.maximumBoundaryLevel << '\n'
          << "  Cd / Cl               : "
          << airfoil.dragCoefficient << " / "
          << airfoil.liftCoefficient << '\n'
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
          << (config.solver == "explicit"
                  ? "  simulated time/hour   : "
                  : "  pseudo-time/hour      : ")
          << (elapsedSeconds > 0.0
                  ? 3600.0 * (statistics.finalTime - startTime) /
                        elapsedSeconds
                  : 0.0)
          << '\n';
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[rank " << mpi.rank() << "] "
              << error.what() << '\n';
    return 1;
  }
}
