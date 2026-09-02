#include "dgsem2d.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <chrono>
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
#include <vector>

namespace {

// Physical, discretization, AMR, and time-integration defaults follow
// Trixi.jl's official
// tree_2d_dgsem/elixir_navierstokes_shearlayer_amr.jl example.
constexpr double kGamma = 1.4;
constexpr double kPrandtlNumber = 0.72;
constexpr double kDynamicViscosity = 1.0e-4 / 3.0;
constexpr double kShearLayerSlope = 80.0;
constexpr double kPerturbationAmplitude = 0.05;
constexpr double kStreamwiseSpeed = 1.0;
constexpr double kShearMach = 0.1;
constexpr const char* kOutputBaseName =
    "dgsem2d_navier_stokes_shear_layer_amr_mpi";
constexpr const char* kAnalysisCsvHeader =
    "step,time,dt,rhs_evaluations,mesh_revision,leaves,mortars,"
    "kinetic_energy,enstrophy,vorticity_squared_integral,"
    "max_abs_vorticity,mass,total_energy,min_density,max_density,"
    "min_pressure,max_pressure,max_mach,mesh_changed,ownership_changed";

struct Configuration {
  std::string amrPreset = "trixi";
  int rootNx = 1;
  int rootNy = 1;
  int degree = 3;
  int initialLevel = 4;
  int baseLevel = 3;
  int mediumLevel = 5;
  int maximumLevel = 7;
  int amrInterval = 50;
  int analysisInterval = 2000;
  double mediumThreshold = 0.2;
  double maximumThreshold = 0.5;
  double cfl = 1.3;
  double parabolicCfl = 1.3;
  double endTime = 1.0;
  bool writeOutput = true;
  bool writeAnalysisCsv = true;
  bool requireAmr = false;
  bool requireNonconforming = false;
  std::filesystem::path outputDirectory =
      "docs/results/2d/navier_stokes/shear_layer_amr_mpi";
  std::filesystem::path analysisFile;
  std::filesystem::path checkpoint;
  std::filesystem::path restart;
};

struct ShearLayerAnalysis {
  double kineticEnergy = 0.0;
  // Matches Trixi: 0.5 * integral(rho * omega^2).
  double enstrophy = 0.0;
  double vorticitySquaredIntegral = 0.0;
  double maxAbsVorticity = 0.0;
  double mass = 0.0;
  double totalEnergy = 0.0;
  double minDensity = std::numeric_limits<double>::infinity();
  double maxDensity = -std::numeric_limits<double>::infinity();
  double minPressure = std::numeric_limits<double>::infinity();
  double maxPressure = -std::numeric_limits<double>::infinity();
  double maxMach = 0.0;
};

struct AnalysisCsvTail {
  bool hasRecord = false;
  std::size_t step = 0;
  double time = 0.0;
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
        std::string(option) + " requires a finite number.");
  }
  return value;
}

void applyAmrPreset(Configuration& config, const std::string& preset) {
  if (preset == "trixi") {
    config.amrPreset = preset;
    config.initialLevel = 4;
    config.baseLevel = 3;
    config.mediumLevel = 5;
    config.maximumLevel = 7;
    config.mediumThreshold = 0.2;
    config.maximumThreshold = 0.5;
    return;
  }
  if (preset == "l7-accuracy") {
    config.amrPreset = preset;
    // Keep the official velocity-x Lohner sensor, but use an L6 floor and
    // promote detected structure to L7. This preset deliberately favors
    // agreement with uniform L7 over the aggressive L3/L5/L7 compression.
    config.initialLevel = 6;
    config.baseLevel = 6;
    config.mediumLevel = 7;
    config.maximumLevel = 7;
    config.mediumThreshold = 0.1;
    config.maximumThreshold = 0.5;
    return;
  }
  throw std::invalid_argument(
      "--amr-preset must be trixi or l7-accuracy.");
}

std::filesystem::path analysisCsvPath(
    const Configuration& config) {
  if (!config.analysisFile.empty()) {
    return config.analysisFile;
  }
  return config.outputDirectory /
         (std::string(kOutputBaseName) + "_analysis.csv");
}

bool sameAnalysisTime(double lhs, double rhs) {
  return std::abs(lhs - rhs) <=
         64.0 * std::numeric_limits<double>::epsilon() *
             std::max({1.0, std::abs(lhs), std::abs(rhs)});
}

AnalysisCsvTail inspectAnalysisCsv(
    const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error(
        "Cannot open shear-layer analysis CSV for restart: " +
        path.string());
  }
  std::string line;
  if (!std::getline(input, line) || line != kAnalysisCsvHeader) {
    throw std::runtime_error(
        "Shear-layer analysis CSV header is incompatible: " +
        path.string());
  }

  AnalysisCsvTail result;
  while (std::getline(input, line)) {
    if (line.empty()) {
      continue;
    }
    const std::size_t firstComma = line.find(',');
    const std::size_t secondComma =
        firstComma == std::string::npos
            ? std::string::npos
            : line.find(',', firstComma + 1);
    if (firstComma == std::string::npos ||
        secondComma == std::string::npos) {
      throw std::runtime_error(
          "Shear-layer analysis CSV contains a malformed row: " +
          path.string());
    }
    std::size_t stepConsumed = 0;
    std::size_t timeConsumed = 0;
    const std::string stepText = line.substr(0, firstComma);
    const std::string timeText =
        line.substr(firstComma + 1,
                    secondComma - firstComma - 1);
    const unsigned long long step =
        std::stoull(stepText, &stepConsumed);
    const double time = std::stod(timeText, &timeConsumed);
    if (stepConsumed != stepText.size() ||
        timeConsumed != timeText.size() ||
        !std::isfinite(time)) {
      throw std::runtime_error(
          "Shear-layer analysis CSV contains an invalid step/time: " +
          path.string());
    }
    result.hasRecord = true;
    result.step = static_cast<std::size_t>(step);
    result.time = time;
  }
  return result;
}

void printUsage(const char* executable) {
  std::cout
      << "Usage: " << executable << " [options]\n"
      << "Trixi-style periodic double shear-layer MPI Navier-Stokes AMR "
         "with\n"
         "P3 HLLC/Ranocha DGSEM, BR1, velocity-x Lohner AMR, and "
         "CarpenterKennedy2N54.\n\n"
      << "  --amr-preset NAME            trixi (default) or "
         "l7-accuracy\n"
      << "  --root-nx N --root-ny N      Root mesh (default 1 x 1)\n"
      << "  --degree N                   Polynomial degree (default 3)\n"
      << "  --initial-level N            Uniform initial level (default 4)\n"
      << "  --base-level N               Controller base level (default 3)\n"
      << "  --medium-level N             Controller medium level (default 5)\n"
      << "  --max-level N                Controller maximum level (default 7)\n"
      << "  --medium-threshold X         Velocity-x threshold (default 0.2)\n"
      << "  --max-threshold X            Velocity-x threshold (default 0.5)\n"
      << "  --amr-interval N             Accepted steps between AMR cycles "
         "(default 50)\n"
      << "  --cfl X                      Hyperbolic CFL (default 1.3)\n"
      << "  --cfl-parabolic X            Parabolic CFL safety cap "
         "(default 1.3)\n"
      << "  --t-end X                    Final time (default 1.0)\n"
      << "  --analysis-interval N        Root log interval (default 2000)\n"
      << "  --output-dir PATH            Final rank-sharded CSV directory\n"
      << "  --analysis-file PATH         Physical-analysis time-series CSV\n"
      << "  --checkpoint PATH            Write final MPI-IO checkpoint\n"
      << "  --restart PATH               Resume from MPI-IO checkpoint\n"
      << "  --no-output                  Disable final CSV output\n"
      << "  --no-analysis-csv            Disable analysis time-series CSV\n"
      << "  --require-amr                Fail unless the mesh changes\n"
      << "  --require-nonconforming      Fail unless the final mesh has a "
         "mortar\n"
      << "Preset values are applied before explicit level/threshold "
         "options.\n"
      << "  --help                       Show this message\n";
}

Configuration parseArguments(int argc, char** argv, int rank) {
  Configuration config;
  // Apply the last requested preset first. The normal pass below then lets
  // every explicit level/threshold option override the preset regardless of
  // command-line order.
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--amr-preset") {
      if (index + 1 >= argc) {
        throw std::invalid_argument(
            "--amr-preset requires a value.");
      }
      applyAmrPreset(config, argv[++index]);
    }
  }
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    const auto value = [&](const char* option) {
      if (index + 1 >= argc) {
        throw std::invalid_argument(
            std::string(option) + " requires a value.");
      }
      return std::string(argv[++index]);
    };
    if (argument == "--amr-preset") {
      ++index;
    } else if (argument == "--root-nx") {
      config.rootNx = parseInteger(value("--root-nx"), "--root-nx");
    } else if (argument == "--root-ny") {
      config.rootNy = parseInteger(value("--root-ny"), "--root-ny");
    } else if (argument == "--degree") {
      config.degree = parseInteger(value("--degree"), "--degree");
    } else if (argument == "--initial-level") {
      config.initialLevel =
          parseInteger(value("--initial-level"), "--initial-level");
    } else if (argument == "--base-level") {
      config.baseLevel =
          parseInteger(value("--base-level"), "--base-level");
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
      config.maximumThreshold = parseDouble(
          value("--max-threshold"), "--max-threshold");
    } else if (argument == "--amr-interval") {
      config.amrInterval =
          parseInteger(value("--amr-interval"), "--amr-interval");
    } else if (argument == "--analysis-interval") {
      config.analysisInterval = parseInteger(
          value("--analysis-interval"), "--analysis-interval");
    } else if (argument == "--cfl") {
      config.cfl = parseDouble(value("--cfl"), "--cfl");
    } else if (argument == "--cfl-parabolic") {
      config.parabolicCfl = parseDouble(
          value("--cfl-parabolic"), "--cfl-parabolic");
    } else if (argument == "--t-end") {
      config.endTime = parseDouble(value("--t-end"), "--t-end");
    } else if (argument == "--output-dir") {
      config.outputDirectory = value("--output-dir");
    } else if (argument == "--analysis-file") {
      config.analysisFile = value("--analysis-file");
    } else if (argument == "--checkpoint") {
      config.checkpoint = value("--checkpoint");
    } else if (argument == "--restart") {
      config.restart = value("--restart");
    } else if (argument == "--no-output") {
      config.writeOutput = false;
    } else if (argument == "--no-analysis-csv") {
      config.writeAnalysisCsv = false;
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

  if (config.rootNx < 1 || config.rootNy < 1 ||
      config.degree < 2 || config.baseLevel < 0 ||
      config.initialLevel < config.baseLevel ||
      config.mediumLevel < config.baseLevel ||
      config.maximumLevel < config.mediumLevel ||
      config.initialLevel > config.maximumLevel ||
      config.amrInterval < 1 || config.analysisInterval < 1 ||
      config.mediumThreshold < 0.0 ||
      config.maximumThreshold < config.mediumThreshold ||
      !(config.cfl > 0.0) || !(config.parabolicCfl > 0.0) ||
      config.endTime < 0.0) {
    throw std::invalid_argument(
        "Invalid Trixi shear-layer MPI Navier-Stokes AMR "
        "configuration.");
  }
  return config;
}

Eigen::Vector4d initialState(
    const dgsem::EulerEquation2D& equation, double x, double y) {
  const double velocityX =
      y <= 0.5
          ? kStreamwiseSpeed *
                std::tanh(kShearLayerSlope * (y - 0.25))
          : kStreamwiseSpeed *
                std::tanh(kShearLayerSlope * (0.75 - y));
  const double pi = std::acos(-1.0);
  const double velocityY =
      kStreamwiseSpeed * kPerturbationAmplitude *
      std::sin(2.0 * pi * (x + 0.25));
  const double density = 1.0;
  const double pressure =
      (kStreamwiseSpeed / kShearMach) *
      (kStreamwiseSpeed / kShearMach) * density /
      equation.gamma();
  return equation.primitiveToConservative(
      density, velocityX, velocityY, pressure);
}

dgsem::AdaptiveField2D makeInitialField(
    const dgsem::Mesh2D& rootMesh, const dgsem::QuadForest2D& forest,
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::EulerEquation2D& equation) {
  const dgsem::DGSEMAMRTransfer2D transfer(reference);
  const dgsem::AdaptiveLeafGeometry2D geometry =
      dgsem::buildAdaptiveLeafGeometry2D(
          rootMesh, forest, reference, transfer);
  dgsem::AdaptiveField2D field(
      equation.numVars(), reference.numNodes(), forest);
  for (int element = 0; element < field.numElements(); ++element) {
    for (int node = 0; node < field.numNodesPerElement(); ++node) {
      const Eigen::Vector4d value = initialState(
          equation, geometry.elements().x(node, element),
          geometry.elements().y(node, element));
      for (int variable = 0; variable < field.numVars(); ++variable) {
        field.var(variable)(node, element) = value(variable);
      }
    }
  }
  return field;
}

ShearLayerAnalysis computeShearLayerAnalysis(
    const dgsem::EulerEquation2D& equation,
    const dgsem::AdaptiveBR1ParabolicOperator2D& parabolic,
    const dgsem::DistributedAdaptiveAMRState2D& state,
    double time, MPI_Comm communicator) {
  const dgsem::ParabolicGradient2D gradient =
      parabolic.computeDistributedGradient(
          state.localSolution(), state.localMesh(), state.directory(),
          state.traceExchange(), time);
  const dgsem::ElementGeometryCache2D& geometry =
      state.localMesh().ownedGeometry();
  const dgsem::OrthonormalLegendre2D& reference =
      parabolic.reference();

  ShearLayerAnalysis local;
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
      const Eigen::Vector2d velocity =
          equation.velocity(conservative);
      const double velocitySquared = velocity.squaredNorm();
      const double mach = std::sqrt(velocitySquared) /
          equation.soundSpeed(conservative);
      const double vorticity =
          gradient.dWdx().var(
              dgsem::CompressibleNavierStokesDiffusion2D::
                  kVelocityYIndex)(node, element) -
          gradient.dWdy().var(
              dgsem::CompressibleNavierStokesDiffusion2D::
                  kVelocityXIndex)(node, element);
      const double jacobian = geometry.jacobian(node, element);
      const double weight =
          reference.weights()(node) * jacobian;
      if (!(density > 0.0) || !(pressure > 0.0) ||
          !(jacobian > 0.0) || !(weight > 0.0) ||
          !std::isfinite(vorticity)) {
        throw std::runtime_error(
            "Shear-layer physical analysis encountered an invalid "
            "nodal value.");
      }
      local.kineticEnergy +=
          weight * 0.5 * density * velocitySquared;
      local.enstrophy +=
          weight * 0.5 * density * vorticity * vorticity;
      local.vorticitySquaredIntegral +=
          weight * vorticity * vorticity;
      local.maxAbsVorticity =
          std::max(local.maxAbsVorticity, std::abs(vorticity));
      local.mass += weight * density;
      local.totalEnergy +=
          weight * conservative(
                       dgsem::EulerEquation2D::kEnergyIndex);
      local.minDensity = std::min(local.minDensity, density);
      local.maxDensity = std::max(local.maxDensity, density);
      local.minPressure = std::min(local.minPressure, pressure);
      local.maxPressure = std::max(local.maxPressure, pressure);
      local.maxMach = std::max(local.maxMach, mach);
    }
  }

  ShearLayerAnalysis global;
  global.kineticEnergy =
      dgsem::mpiAllReduceSum(local.kineticEnergy, communicator);
  global.enstrophy =
      dgsem::mpiAllReduceSum(local.enstrophy, communicator);
  global.vorticitySquaredIntegral =
      dgsem::mpiAllReduceSum(
          local.vorticitySquaredIntegral, communicator);
  global.maxAbsVorticity =
      dgsem::mpiAllReduceMax(local.maxAbsVorticity, communicator);
  global.mass =
      dgsem::mpiAllReduceSum(local.mass, communicator);
  global.totalEnergy =
      dgsem::mpiAllReduceSum(local.totalEnergy, communicator);
  global.minDensity =
      dgsem::mpiAllReduceMin(local.minDensity, communicator);
  global.maxDensity =
      dgsem::mpiAllReduceMax(local.maxDensity, communicator);
  global.minPressure =
      dgsem::mpiAllReduceMin(local.minPressure, communicator);
  global.maxPressure =
      dgsem::mpiAllReduceMax(local.maxPressure, communicator);
  global.maxMach =
      dgsem::mpiAllReduceMax(local.maxMach, communicator);
  return global;
}

void writeAnalysisCsvRow(
    std::ofstream& output,
    const dgsem::DistributedAdaptiveAMRState2D& state,
    const dgsem::DistributedAdaptiveSolveObservation2D& observation,
    const ShearLayerAnalysis& analysis) {
  output << std::setprecision(16)
         << observation.acceptedSteps << ','
         << observation.time << ','
         << observation.stepSize << ','
         << observation.rhsEvaluations << ','
         << state.meshRevision() << ','
         << state.numGlobalLeaves() << ','
         << state.numGlobalMortars() << ','
         << analysis.kineticEnergy << ','
         << analysis.enstrophy << ','
         << analysis.vorticitySquaredIntegral << ','
         << analysis.maxAbsVorticity << ','
         << analysis.mass << ','
         << analysis.totalEnergy << ','
         << analysis.minDensity << ','
         << analysis.maxDensity << ','
         << analysis.minPressure << ','
         << analysis.maxPressure << ','
         << analysis.maxMach << ','
         << (observation.meshChanged ? 1 : 0) << ','
         << (observation.ownershipChanged ? 1 : 0) << '\n';
  output.flush();
  if (!output) {
    throw std::runtime_error(
        "Failed while writing shear-layer analysis CSV.");
  }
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

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  try {
    const Configuration config =
        parseArguments(argc, argv, mpi.rank());
    const dgsem::OrthonormalLegendre2D reference(config.degree);
    const dgsem::CartesianQuadMesh2D rootMesh(
        0.0, 1.0, 0.0, 1.0, config.rootNx, config.rootNy,
        reference, dgsem::CartesianPeriodicFaces2D{true, true});

    auto equation =
        std::make_shared<dgsem::EulerEquation2D>(kGamma);
    auto diffusion = std::make_shared<
        dgsem::CompressibleNavierStokesDiffusion2D>(
        *equation, kDynamicViscosity, kPrandtlNumber);
    auto volumeIntegral =
        std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
            std::make_shared<dgsem::EulerRanochaFlux2D>());
    auto hyperbolicBoundaries =
        std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    auto parabolicBoundaries =
        std::make_shared<dgsem::ParabolicBoundaryRegistry2D>();
    dgsem::AdaptiveDGSpatialOperator2D hyperbolic(
        reference, equation, std::make_shared<dgsem::HLLCFlux2D>(),
        hyperbolicBoundaries, volumeIntegral);
    auto parabolic = std::make_shared<
        dgsem::AdaptiveBR1ParabolicOperator2D>(
        reference, diffusion, parabolicBoundaries);

    dgsem::AMRConfig2D amrConfig;
    amrConfig.minLevel = config.baseLevel;
    amrConfig.maxLevel = config.maximumLevel;
    amrConfig.interval = config.amrInterval;
    amrConfig.coarseningDelay = 1;
    amrConfig.adaptInitialCondition = true;
    amrConfig.adaptInitialConditionOnlyRefine = true;
    amrConfig.dynamicLoadBalancing = true;
    dgsem::DistributedAdaptiveDGSolver2D solver(
        rootMesh, std::move(hyperbolic), amrConfig,
        dgsem::DistributedAdaptiveTimeScheme2D::
            kCarpenterKennedy2N54,
        mpi.communicator(),
        std::make_shared<
            dgsem::NoOpDistributedAdaptiveHyperbolicStageHook2D>(),
        parabolic);

    dgsem::ThreeLevelAMRControllerConfig2D levelConfig;
    levelConfig.baseLevel = config.baseLevel;
    levelConfig.mediumLevel = config.mediumLevel;
    levelConfig.maximumLevel = config.maximumLevel;
    levelConfig.mediumThreshold = config.mediumThreshold;
    levelConfig.maximumThreshold = config.maximumThreshold;
    const dgsem::DistributedLoehnerEulerAMRController2D
        indicatorController(
            reference, *equation,
            dgsem::EulerAMRIndicatorVariable2D::kVelocityX,
            levelConfig);
    const auto controller =
        [&indicatorController](
            const dgsem::DistributedAdaptiveAMRState2D& state,
            double time, std::size_t acceptedSteps) {
          return indicatorController(state, time, acceptedSteps);
        };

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
      forest.refineUniformly(config.initialLevel);
      dgsem::AdaptiveField2D initial = makeInitialField(
          rootMesh, forest, reference, *equation);
      return solver.createInitialState(
          std::move(forest), initial);
    }();
    if (startTime > config.endTime) {
      throw std::invalid_argument(
          "Restart time exceeds --t-end.");
    }

    std::filesystem::path resolvedAnalysisPath;
    std::ofstream analysisCsv;
    AnalysisCsvTail analysisCsvTail;
    std::string analysisSetupError;
    if (config.writeAnalysisCsv && mpi.isRoot()) {
      try {
        resolvedAnalysisPath = analysisCsvPath(config);
        if (!resolvedAnalysisPath.parent_path().empty()) {
          std::filesystem::create_directories(
              resolvedAnalysisPath.parent_path());
        }
        const bool appendRestartHistory =
            !config.restart.empty() &&
            std::filesystem::exists(resolvedAnalysisPath) &&
            std::filesystem::file_size(resolvedAnalysisPath) > 0;
        if (appendRestartHistory) {
          analysisCsvTail =
              inspectAnalysisCsv(resolvedAnalysisPath);
          if (analysisCsvTail.hasRecord) {
            const bool historyAhead =
                analysisCsvTail.step > solveStart.acceptedSteps ||
                (analysisCsvTail.time > startTime &&
                 !sameAnalysisTime(
                     analysisCsvTail.time, startTime));
            const bool inconsistentSameStep =
                analysisCsvTail.step == solveStart.acceptedSteps &&
                !sameAnalysisTime(
                    analysisCsvTail.time, startTime);
            if (historyAhead || inconsistentSameStep) {
              throw std::runtime_error(
                  "Analysis CSV is ahead of or inconsistent with the "
                  "restart checkpoint; select a new --analysis-file.");
            }
          }
          analysisCsv.open(
              resolvedAnalysisPath, std::ios::app);
        } else {
          analysisCsv.open(
              resolvedAnalysisPath, std::ios::trunc);
          if (analysisCsv) {
            analysisCsv << kAnalysisCsvHeader << '\n';
          }
        }
        if (!analysisCsv) {
          throw std::runtime_error(
              "Cannot open shear-layer analysis CSV: " +
              resolvedAnalysisPath.string());
        }
      } catch (const std::exception& error) {
        analysisSetupError = error.what();
      }
    }
    const bool analysisSetupReady =
        dgsem::mpiAllReduceMin(
            config.writeAnalysisCsv && mpi.isRoot() &&
                    !analysisSetupError.empty()
                ? 0.0
                : 1.0,
            mpi.communicator()) > 0.5;
    if (!analysisSetupReady) {
      throw std::runtime_error(
          mpi.isRoot()
              ? analysisSetupError
              : "Root rank could not prepare the shear-layer analysis "
                "CSV.");
    }

    const dgsem::AdaptiveConservationAnalysis2D initialAnalysis =
        dgsem::analyzeDistributedAdaptiveState2D(
            solver.spatialOperator(), state.localSolution(),
            state.localMesh().ownedGeometry(), state.directory(),
            mpi.communicator());
    ShearLayerAnalysis latestPhysicalAnalysis;
    bool hasLatestPhysicalAnalysis = false;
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
          latestPhysicalAnalysis = computeShearLayerAnalysis(
              *equation, *parabolic, current, observation.time,
              mpi.communicator());
          hasLatestPhysicalAnalysis = true;
          std::string analysisWriteError;
          if (mpi.isRoot()) {
            try {
              const bool duplicateRestartRecord =
                  analysisCsvTail.hasRecord &&
                  analysisCsvTail.step == observation.acceptedSteps &&
                  sameAnalysisTime(
                      analysisCsvTail.time, observation.time);
              if (config.writeAnalysisCsv &&
                  !duplicateRestartRecord) {
                writeAnalysisCsvRow(
                    analysisCsv, current, observation,
                    latestPhysicalAnalysis);
                analysisCsvTail.hasRecord = true;
                analysisCsvTail.step = observation.acceptedSteps;
                analysisCsvTail.time = observation.time;
              }
            } catch (const std::exception& error) {
              analysisWriteError = error.what();
            }
          }
          const bool analysisWriteReady =
              dgsem::mpiAllReduceMin(
                  mpi.isRoot() && !analysisWriteError.empty()
                      ? 0.0
                      : 1.0,
                  mpi.communicator()) > 0.5;
          if (!analysisWriteReady) {
            throw std::runtime_error(
                mpi.isRoot()
                    ? analysisWriteError
                    : "Root rank failed while writing the shear-layer "
                      "analysis CSV.");
          }
          if (mpi.isRoot()) {
            std::cout
                << std::setprecision(10)
                << "t=" << observation.time
                << " step=" << observation.acceptedSteps
                << " dt=" << observation.stepSize
                << " rhs=" << observation.rhsEvaluations
                << " leaves=" << current.numGlobalLeaves()
                << " mortars=" << current.numGlobalMortars()
                << " revision=" << current.meshRevision()
                << " kinetic="
                << latestPhysicalAnalysis.kineticEnergy
                << " enstrophy="
                << latestPhysicalAnalysis.enstrophy
                << " max|omega|="
                << latestPhysicalAnalysis.maxAbsVorticity
                << '\n';
          }
        };

    const auto wallStart = std::chrono::steady_clock::now();
    const dgsem::DistributedAdaptiveSolveStatistics2D statistics =
        solver.solveNavierStokesWithCfl(
            state, startTime, config.endTime, config.cfl,
            config.parabolicCfl, controller, observer, solveStart);
    const double elapsedSeconds =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wallStart)
            .count();

    if (!hasLatestPhysicalAnalysis) {
      latestPhysicalAnalysis = computeShearLayerAnalysis(
          *equation, *parabolic, state, statistics.finalTime,
          mpi.communicator());
      hasLatestPhysicalAnalysis = true;
    }
    const ShearLayerAnalysis& diagnostics =
        latestPhysicalAnalysis;
    if (!(diagnostics.minDensity > 0.0) ||
        !(diagnostics.minPressure > 0.0) ||
        !std::isfinite(diagnostics.maxDensity) ||
        !std::isfinite(diagnostics.maxPressure) ||
        !std::isfinite(diagnostics.maxMach)) {
      throw std::runtime_error(
          "Trixi shear-layer MPI Navier-Stokes AMR solution is not "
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
          << "Trixi double shear-layer MPI Navier-Stokes AMR complete\n"
          << "  ranks                 : " << mpi.size() << '\n'
          << "  AMR preset            : " << config.amrPreset << '\n'
          << "  AMR levels i/b/m/x    : " << config.initialLevel << " / "
          << config.baseLevel << " / " << config.mediumLevel << " / "
          << config.maximumLevel << '\n'
          << "  AMR thresholds m/x    : " << config.mediumThreshold
          << " / " << config.maximumThreshold << '\n'
          << "  integrator            : CarpenterKennedy2N54\n"
          << "  degree / fluxes       : P" << config.degree
          << " / HLLC / Ranocha\n"
          << "  mu / Pr / Mach        : " << kDynamicViscosity
          << " / " << kPrandtlNumber << " / " << kShearMach << '\n'
          << "  CFL hyperbolic/parab. : " << config.cfl << " / "
          << config.parabolicCfl << '\n'
          << "  accepted / RHS        : " << statistics.acceptedSteps
          << " / " << statistics.rhsEvaluations << '\n'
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
          << "  density min/max       : " << diagnostics.minDensity
          << " / " << diagnostics.maxDensity << '\n'
          << "  pressure min/max      : " << diagnostics.minPressure
          << " / " << diagnostics.maxPressure << '\n'
          << "  maximum Mach          : " << diagnostics.maxMach << '\n'
          << "  kinetic energy        : "
          << diagnostics.kineticEnergy << '\n'
          << "  enstrophy             : "
          << diagnostics.enstrophy << '\n'
          << "  integral omega^2      : "
          << diagnostics.vorticitySquaredIntegral << '\n'
          << "  maximum |omega|       : "
          << diagnostics.maxAbsVorticity << '\n'
          << "  segment drift         : "
          << conservationDrift.transpose() << '\n'
          << "  level counts          :";
      for (std::size_t level = 0; level < levelCounts.size(); ++level) {
        std::cout << " L" << level << "=" << levelCounts[level];
      }
      std::cout << '\n'
                << "  analysis CSV          : "
                << (config.writeAnalysisCsv
                        ? resolvedAnalysisPath.string()
                        : std::string("disabled"))
                << '\n'
                << "  elapsed seconds       : "
                << elapsedSeconds << '\n';
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[rank " << mpi.rank() << "] "
              << error.what() << '\n';
    return 1;
  }
}
