#include "dgsem2d.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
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
#include <vector>

namespace {

constexpr double kDomainXMinimum = 0.0;
constexpr double kDomainXMaximum = 0.25;
constexpr double kDomainYMinimum = 0.0;
constexpr double kDomainYMaximum = 1.0;

struct Configuration {
  int rootNx = 2;
  int rootNy = 8;
  int degree = 3;
  int maximumLevel = 5;
  int amrInterval = 20;
  int analysisInterval = 500;
  double gamma = 1.4;
  double gravity = -1.0;
  double perturbation = 0.025;
  double densitySmoothingSlope = 1000.0;
  bool smoothInitialInterface = true;
  int subcellFiniteVolumeOrder = 1;
  double cfl = 0.9;
  double absoluteTolerance = 1.0e-6;
  double relativeTolerance = 1.0e-6;
  double endTime = 3.0;
  double densityFloor = 1.0e-12;
  double pressureFloor = 1.0e-12;
  bool writeOutput = true;
  bool requireAmr = false;
  std::filesystem::path outputDirectory =
      "docs/results/2d/euler/rayleigh_taylor_amr_mpi";
  std::filesystem::path checkpoint;
  std::filesystem::path restart;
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
      << "MPI/AMR Rayleigh--Taylor instability following Doehring et al.\n"
         "(2026) and its Trixi v0.15.8 reproducibility elixir.\n\n"
      << "  --root-nx N --root-ny N      Root mesh (default 2 x 8)\n"
      << "  --degree N                   Polynomial degree (default 3)\n"
      << "  --max-level N                Maximum forest level (default 5)\n"
      << "  --amr-interval N             AMR interval (default 20 steps)\n"
      << "  --analysis-interval N        Log interval (default 500 steps)\n"
      << "  --gamma X                    Heat-capacity ratio (default 1.4)\n"
      << "  --gravity X                  Vertical acceleration (default -1)\n"
      << "  --perturbation X             Initial vy coefficient (default +0.025)\n"
      << "  --density-slope X            Tanh interface slope (default 1000)\n"
      << "  --sharp-interface            Use the paper's discontinuous density\n"
      << "  --subcell-fv-order N         HLL subcell FV order: 1 or 2 (default 1)\n"
      << "  --cfl X                      CFL cap (default 0.9)\n"
      << "  --abs-tol X --rel-tol X      Adaptive RK tolerances (default 1e-6)\n"
      << "  --t-end X                    Final time (default 3)\n"
      << "  --output-dir PATH            Final rank-sharded CSV directory\n"
      << "  --checkpoint PATH            Write final MPI restart\n"
      << "  --restart PATH               Resume an MPI restart\n"
      << "  --no-output                  Disable final CSV output\n"
      << "  --require-amr                Fail unless the mesh changes\n"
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
    if (argument == "--root-nx") {
      config.rootNx = parseInteger(value("--root-nx"), "--root-nx");
    } else if (argument == "--root-ny") {
      config.rootNy = parseInteger(value("--root-ny"), "--root-ny");
    } else if (argument == "--degree") {
      config.degree = parseInteger(value("--degree"), "--degree");
    } else if (argument == "--max-level") {
      config.maximumLevel =
          parseInteger(value("--max-level"), "--max-level");
    } else if (argument == "--amr-interval") {
      config.amrInterval =
          parseInteger(value("--amr-interval"), "--amr-interval");
    } else if (argument == "--analysis-interval") {
      config.analysisInterval = parseInteger(
          value("--analysis-interval"), "--analysis-interval");
    } else if (argument == "--gamma") {
      config.gamma = parseDouble(value("--gamma"), "--gamma");
    } else if (argument == "--gravity") {
      config.gravity = parseDouble(value("--gravity"), "--gravity");
    } else if (argument == "--perturbation") {
      config.perturbation =
          parseDouble(value("--perturbation"), "--perturbation");
    } else if (argument == "--density-slope") {
      config.densitySmoothingSlope =
          parseDouble(value("--density-slope"), "--density-slope");
    } else if (argument == "--sharp-interface") {
      config.smoothInitialInterface = false;
    } else if (argument == "--subcell-fv-order") {
      config.subcellFiniteVolumeOrder = parseInteger(
          value("--subcell-fv-order"), "--subcell-fv-order");
    } else if (argument == "--cfl") {
      config.cfl = parseDouble(value("--cfl"), "--cfl");
    } else if (argument == "--abs-tol") {
      config.absoluteTolerance =
          parseDouble(value("--abs-tol"), "--abs-tol");
    } else if (argument == "--rel-tol") {
      config.relativeTolerance =
          parseDouble(value("--rel-tol"), "--rel-tol");
    } else if (argument == "--t-end") {
      config.endTime = parseDouble(value("--t-end"), "--t-end");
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
    } else if (argument == "--help") {
      if (rank == 0) {
        printUsage(argv[0]);
      }
      std::exit(0);
    } else {
      throw std::invalid_argument("Unknown option: " + argument);
    }
  }

  if (config.rootNx < 1 || config.rootNy < 1 || config.degree < 2 ||
      config.maximumLevel < 0 ||
      config.maximumLevel > dgsem::CellId2D::kMaxLevel ||
      config.amrInterval < 1 || config.analysisInterval < 1 ||
      !(config.gamma > 1.0) || !(config.cfl > 0.0) ||
      !(config.absoluteTolerance > 0.0) ||
      !(config.relativeTolerance > 0.0) || config.endTime < 0.0 ||
      !(config.densitySmoothingSlope > 0.0) ||
      (config.subcellFiniteVolumeOrder != 1 &&
       config.subcellFiniteVolumeOrder != 2) ||
      !(config.densityFloor > 0.0) || !(config.pressureFloor > 0.0)) {
    throw std::invalid_argument(
        "Invalid MPI Rayleigh--Taylor AMR configuration.");
  }
  return config;
}

const dgsem::EulerEquation2D& requireEuler(
    const dgsem::HyperbolicEquation2D& equation, const char* context) {
  const auto* euler = dynamic_cast<const dgsem::EulerEquation2D*>(&equation);
  if (euler == nullptr) {
    throw std::logic_error(std::string(context) +
                           " requires EulerEquation2D.");
  }
  return *euler;
}

double hydrostaticPressure(double y) {
  return y >= 0.5 ? 3.0 - 2.0 * y : 2.5 - y;
}

double initialDensity(double y, const Configuration& config) {
  if (!config.smoothInitialInterface) {
    return y >= 0.5 ? 2.0 : 1.0;
  }
  return 1.0 + 0.5 *
                   (1.0 + std::tanh(
                              config.densitySmoothingSlope * (y - 0.5)));
}

Eigen::Vector4d initialState(const dgsem::EulerEquation2D& equation,
                             double x, double y,
                             const Configuration& config) {
  const double density = initialDensity(y, config);
  const double pressure = hydrostaticPressure(y);
  const double soundSpeed =
      std::sqrt(equation.gamma() * pressure / density);
  const double pi = std::acos(-1.0);
  const double velocityY =
      config.perturbation * soundSpeed * std::cos(8.0 * pi * x) *
      std::pow(std::sin(pi * y), 6);
  return equation.primitiveToConservative(
      density, 0.0, velocityY, pressure);
}

class RayleighTaylorBottomBoundary2D final
    : public dgsem::HyperbolicBoundaryCondition2D {
 public:
  explicit RayleighTaylorBottomBoundary2D(Configuration config)
      : config_(std::move(config)) {}

  std::string name() const override {
    return "RayleighTaylorBottomDirichlet2D";
  }
  void validateForEquation(
      const dgsem::HyperbolicEquation2D& equation) const override {
    (void)requireEuler(equation, name().c_str());
  }
  Eigen::VectorXd exteriorState(
      const dgsem::HyperbolicEquation2D& equation,
      const dgsem::HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override {
    (void)interiorState;
    (void)time;
    return initialState(requireEuler(equation, name().c_str()),
                        faceGeometry.coordinate(0),
                        faceGeometry.coordinate(1), config_);
  }

 private:
  Configuration config_;
};

class RayleighTaylorTopPressureBoundary2D final
    : public dgsem::HyperbolicBoundaryCondition2D {
 public:
  std::string name() const override {
    return "RayleighTaylorTopPressure2D";
  }
  void validateForEquation(
      const dgsem::HyperbolicEquation2D& equation) const override {
    (void)requireEuler(equation, name().c_str());
  }
  Eigen::VectorXd exteriorState(
      const dgsem::HyperbolicEquation2D& equation,
      const dgsem::HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override {
    (void)time;
    const auto& euler = requireEuler(equation, name().c_str());
    const Eigen::Vector2d velocity = euler.velocity(interiorState);
    return euler.primitiveToConservative(
        euler.density(interiorState), velocity(0), velocity(1),
        hydrostaticPressure(faceGeometry.coordinate(1)));
  }
  Eigen::VectorXd numericalFlux(
      const dgsem::HyperbolicEquation2D& equation,
      const dgsem::HyperbolicNumericalFlux2D& defaultNumericalFlux,
      const dgsem::HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override {
    (void)defaultNumericalFlux;
    return equation.normalFlux(
        exteriorState(equation, faceGeometry, interiorState, time),
        faceGeometry.outwardNormal);
  }
};

dgsem::AdaptiveField2D makeInitialField(
    const dgsem::Mesh2D& rootMesh, const dgsem::QuadForest2D& forest,
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::EulerEquation2D& equation,
    const Configuration& config) {
  const dgsem::DGSEMAMRTransfer2D transfer(reference);
  const dgsem::AdaptiveLeafGeometry2D geometry =
      dgsem::buildAdaptiveLeafGeometry2D(rootMesh, forest, reference,
                                         transfer);
  dgsem::AdaptiveField2D field(4, reference.numNodes(), forest);
  for (int element = 0; element < field.numElements(); ++element) {
    for (int node = 0; node < field.numNodesPerElement(); ++node) {
      const Eigen::Vector4d value = initialState(
          equation, geometry.elements().x(node, element),
          geometry.elements().y(node, element), config);
      for (int variable = 0; variable < 4; ++variable) {
        field.var(variable)(node, element) = value(variable);
      }
    }
  }
  return field;
}

void createDirectoryCollectively(const std::filesystem::path& directory,
                                 const dgsem::MPIEnvironment& mpi) {
  if (directory.empty()) {
    throw std::invalid_argument("Output directory must not be empty.");
  }
  if (mpi.isRoot()) {
    std::filesystem::create_directories(directory);
  }
#if DGSEM_USE_MPI
  MPI_Barrier(mpi.communicator());
#endif
}

std::string rankFileName(int rank) {
  std::ostringstream stream;
  stream << "rayleigh_taylor_amr_solution_rank" << std::setw(4)
         << std::setfill('0') << rank << ".csv";
  return stream.str();
}

std::pair<double, double> globalEulerMinima(
    const dgsem::DistributedAdaptiveAMRState2D& state,
    const dgsem::EulerEquation2D& equation, MPI_Comm communicator) {
  double localDensity = std::numeric_limits<double>::infinity();
  double localPressure = std::numeric_limits<double>::infinity();
  for (int element = 0;
       element < state.localSolution().numElements(); ++element) {
    for (int node = 0;
         node < state.localSolution().numNodesPerElement(); ++node) {
      Eigen::Vector4d conservative;
      for (int variable = 0; variable < 4; ++variable) {
        conservative(variable) =
            state.localSolution().var(variable)(node, element);
      }
      localDensity = std::min(localDensity,
                              equation.density(conservative));
      localPressure = std::min(localPressure,
                               equation.pressure(conservative));
    }
  }
  return {dgsem::mpiAllReduceMin(localDensity, communicator),
          dgsem::mpiAllReduceMin(localPressure, communicator)};
}

void writeOutput(
    const std::filesystem::path& directory,
    const dgsem::DistributedAdaptiveAMRState2D& state,
    const dgsem::EulerEquation2D& equation,
    const dgsem::OrthonormalLegendre2D& reference,
    const Eigen::VectorXd& alpha, double time,
    const Configuration& config, const dgsem::MPIEnvironment& mpi) {
  if (alpha.size() != state.directory().numLocalLeaves()) {
    throw std::invalid_argument(
        "Rayleigh--Taylor output alpha/local-leaf mismatch.");
  }
  createDirectoryCollectively(directory, mpi);
  std::ofstream output(directory / rankFileName(mpi.rank()));
  if (!output) {
    throw std::runtime_error(
        "Could not open Rayleigh--Taylor MPI rank output.");
  }
  output << std::setprecision(17)
         << "time,mesh_revision,rank,global_leaf_index,owner_local_index,"
            "root_id,morton_path,level,node,x,y,density,velocity_x,"
            "velocity_y,pressure,alpha\n";
  const dgsem::Field2D& solution = state.localSolution();
  const dgsem::ElementGeometryCache2D& geometry =
      state.localMesh().ownedGeometry();
  for (const dgsem::DistributedLeafRecord2D& leaf :
       state.directory().localRecords()) {
    for (int node = 0; node < solution.numNodesPerElement(); ++node) {
      Eigen::Vector4d conservative;
      for (int variable = 0; variable < 4; ++variable) {
        conservative(variable) =
            solution.var(variable)(node, leaf.ownerLocalIndex);
      }
      const Eigen::Vector4d primitive =
          equation.conservativeToPrimitive(conservative);
      output << time << ',' << state.meshRevision() << ',' << mpi.rank()
             << ',' << leaf.globalLeafIndex << ',' << leaf.ownerLocalIndex
             << ',' << leaf.cell.rootId() << ',' << leaf.cell.mortonPath()
             << ',' << leaf.cell.level() << ',' << node << ','
             << geometry.x(node, leaf.ownerLocalIndex) << ','
             << geometry.y(node, leaf.ownerLocalIndex) << ','
             << primitive(0) << ',' << primitive(1) << ','
             << primitive(2) << ',' << primitive(3) << ','
             << alpha(leaf.ownerLocalIndex) << '\n';
    }
  }
  output.close();
  if (!output) {
    throw std::runtime_error(
        "Failed while writing Rayleigh--Taylor MPI rank output.");
  }

  const int localLeaves = state.directory().numLocalLeaves();
  std::vector<int> leafCounts(
      mpi.isRoot() ? static_cast<std::size_t>(mpi.size()) : 0, 0);
#if DGSEM_USE_MPI
  MPI_Gather(&localLeaves, 1, MPI_INT,
             mpi.isRoot() ? leafCounts.data() : nullptr, 1, MPI_INT, 0,
             mpi.communicator());
#else
  leafCounts[0] = localLeaves;
#endif
  if (mpi.isRoot()) {
    std::ofstream manifest(
        directory / "rayleigh_taylor_amr_solution_manifest.csv");
    if (!manifest) {
      throw std::runtime_error(
          "Could not open Rayleigh--Taylor output manifest.");
    }
    manifest << std::setprecision(17)
             << "format_version,time,mesh_revision,num_ranks,"
                "num_global_leaves,degree,root_nx,root_ny,max_level,"
                "gamma,gravity,perturbation,smoothed_interface,"
                "density_smoothing_slope,subcell_fv_order,rank,"
                "owned_leaves,file\n";
    for (int rank = 0; rank < mpi.size(); ++rank) {
      manifest << 2 << ',' << time << ',' << state.meshRevision() << ','
               << mpi.size() << ',' << state.numGlobalLeaves() << ','
               << reference.degree() << ',' << config.rootNx << ','
               << config.rootNy << ',' << config.maximumLevel << ','
               << config.gamma << ',' << config.gravity << ','
               << config.perturbation << ','
               << (config.smoothInitialInterface ? 1 : 0) << ','
               << config.densitySmoothingSlope << ','
               << config.subcellFiniteVolumeOrder << ',' << rank << ','
               << leafCounts[static_cast<std::size_t>(rank)] << ','
               << rankFileName(rank) << '\n';
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  try {
    const Configuration config = parseArguments(argc, argv, mpi.rank());
    const dgsem::OrthonormalLegendre2D reference(config.degree);
    const dgsem::CartesianQuadMesh2D rootMesh(
        kDomainXMinimum, kDomainXMaximum, kDomainYMinimum,
        kDomainYMaximum, config.rootNx, config.rootNy, reference,
        dgsem::CartesianPeriodicFaces2D{true, false});
    auto equation =
        std::make_shared<dgsem::EulerEquation2D>(config.gamma);
    auto surfaceFlux = std::make_shared<dgsem::HLLFlux2D>();
    const auto subcellReconstruction =
        config.subcellFiniteVolumeOrder == 2
            ? dgsem::SubcellFiniteVolumeReconstruction2D::
                  kMUSCLMonotonizedCentralPrimitiveInner
            : dgsem::SubcellFiniteVolumeReconstruction2D::kFirstOrder;
    auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    boundary->registerBoundary(
        "bottom",
        std::make_shared<RayleighTaylorBottomBoundary2D>(config));
    boundary->registerBoundary(
        "top", std::make_shared<RayleighTaylorTopPressureBoundary2D>());

    const dgsem::HennemannGassnerShockIndicator2D shockIndicator(
        0.5, 0.001, false,
        dgsem::HennemannGassnerVariable2D::kDensity);
    auto volumeIntegral =
        std::make_shared<dgsem::VolumeIntegralShockCapturingHG2D>(
            shockIndicator,
            std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
                std::make_shared<dgsem::EulerRanochaFlux2D>()),
            surfaceFlux,
            std::make_shared<dgsem::StandardVolumeIntegral2D>(),
            subcellReconstruction);
    const dgsem::AdaptiveSourceTermFunction2D gravitySource =
        [gravity = config.gravity](
            const dgsem::HyperbolicEquation2D& genericEquation,
            const Eigen::VectorXd& state, double x, double y, double time) {
          (void)x;
          (void)y;
          (void)time;
          const auto& euler = requireEuler(
              genericEquation, "Rayleigh--Taylor gravity source");
          Eigen::Vector4d source = Eigen::Vector4d::Zero();
          source(dgsem::EulerEquation2D::kMomentumYIndex) =
              gravity * euler.density(state);
          source(dgsem::EulerEquation2D::kEnergyIndex) =
              gravity * euler.momentumY(state);
          return Eigen::VectorXd(source);
        };
    dgsem::AdaptiveDGSpatialOperator2D spatial(
        reference, equation, surfaceFlux, boundary, volumeIntegral,
        gravitySource);

    dgsem::AMRConfig2D amrConfig;
    amrConfig.minLevel = 0;
    amrConfig.maxLevel = config.maximumLevel;
    amrConfig.interval = config.amrInterval;
    amrConfig.coarseningDelay = 1;
    amrConfig.adaptInitialCondition = true;
    amrConfig.adaptInitialConditionOnlyRefine = true;
    amrConfig.dynamicLoadBalancing = true;
    dgsem::RDPK3SpFSAL49Options2D adaptiveOptions;
    adaptiveOptions.absoluteTolerance = config.absoluteTolerance;
    adaptiveOptions.relativeTolerance = config.relativeTolerance;
    auto positivity = std::make_shared<
        dgsem::DistributedAdaptiveEulerPositivityPreservingHook2D>(
        config.densityFloor, config.pressureFloor);
    dgsem::DistributedAdaptiveDGSolver2D solver(
        rootMesh, std::move(spatial), amrConfig,
        dgsem::DistributedAdaptiveTimeScheme2D::kRDPK3SpFSAL49Adaptive,
        mpi.communicator(), positivity, nullptr, adaptiveOptions);

    dgsem::ThreeLevelAMRControllerConfig2D levelConfig;
    levelConfig.baseLevel = 0;
    levelConfig.mediumLevel = 0;
    levelConfig.maximumLevel = config.maximumLevel;
    levelConfig.mediumThreshold = 0.0;
    levelConfig.maximumThreshold = 0.1;
    const dgsem::DistributedLoehnerDensityAMRController2D amrController(
        reference, levelConfig, 0.2);
    const auto controller =
        [&amrController](const dgsem::DistributedAdaptiveAMRState2D& state,
                         double time, std::size_t acceptedSteps) {
          return amrController(state, time, acceptedSteps);
        };

    double startTime = 0.0;
    dgsem::DistributedAdaptiveSolveStart2D solveStart;
    dgsem::DistributedAdaptiveAMRState2D state = [&]() {
      if (!config.restart.empty()) {
        dgsem::LoadedDistributedAMRRestart2D loaded =
            dgsem::loadDistributedAMRRestart2D(config.restart, solver);
        startTime = loaded.metadata.time;
        solveStart.acceptedSteps = loaded.metadata.acceptedSteps;
        solveStart.runInitialConditionAdaptation = false;
        solveStart.coarseningDelayHistory =
            std::move(loaded.metadata.coarseningDelayHistory);
        return std::move(loaded.state);
      }
      dgsem::QuadForest2D forest(
          static_cast<std::size_t>(rootMesh.numElements()));
      dgsem::AdaptiveField2D initial = makeInitialField(
          rootMesh, forest, reference, *equation, config);
      return solver.createInitialState(std::move(forest), initial);
    }();
    if (startTime > config.endTime) {
      throw std::invalid_argument("Restart time exceeds --t-end.");
    }

    const dgsem::AdaptiveConservationAnalysis2D initialAnalysis =
        dgsem::analyzeDistributedAdaptiveState2D(
            solver.spatialOperator(), state.localSolution(),
            state.localMesh().ownedGeometry(), state.directory(),
            mpi.communicator());
    if (mpi.isRoot()) {
      std::cout << "Rayleigh--Taylor MPI AMR configuration\n"
                << "  ranks/root mesh    : " << mpi.size() << " / "
                << config.rootNx << " x " << config.rootNy << '\n'
                << "  degree/levels      : " << config.degree << " / 0.."
                << config.maximumLevel << '\n'
                << "  gamma/gravity      : " << config.gamma << " / "
                << config.gravity << '\n'
                << "  perturbation       : " << config.perturbation << '\n'
                << "  interface          : "
                << (config.smoothInitialInterface ? "tanh, slope="
                                                   : "sharp")
                << (config.smoothInitialInterface
                        ? std::to_string(config.densitySmoothingSlope)
                        : std::string{})
                << '\n'
                << "  subcell FV / flux  : O"
                << config.subcellFiniteVolumeOrder
                << (config.subcellFiniteVolumeOrder == 2
                        ? " MUSCL-MC primitive inner / HLL\n"
                        : " piecewise constant / HLL\n")
                << "  RK tolerances      : " << config.absoluteTolerance
                << " / " << config.relativeTolerance << '\n'
                << "  CFL cap / t_end    : " << config.cfl << " / "
                << config.endTime << '\n';
    }

    const auto observer =
        [&](const dgsem::DistributedAdaptiveAMRState2D& current,
            const dgsem::DistributedAdaptiveSolveObservation2D& observation) {
          const bool report = observation.initialState ||
                              observation.finalState ||
                              (observation.acceptedSteps > 0 &&
                               observation.acceptedSteps %
                                       static_cast<std::size_t>(
                                           config.analysisInterval) ==
                                   0);
          if (!report) {
            return;
          }
          const auto [minimumDensity, minimumPressure] =
              globalEulerMinima(current, *equation, mpi.communicator());
          if (mpi.isRoot()) {
            std::cout << std::setprecision(8)
                      << "t=" << observation.time
                      << " step=" << observation.acceptedSteps
                      << " dt=" << observation.stepSize
                      << " leaves=" << current.numGlobalLeaves()
                      << " mortars=" << current.numGlobalMortars()
                      << " level_max="
                      << current.maximumGlobalLeafLevel()
                      << " rho_min=" << minimumDensity
                      << " p_min=" << minimumPressure
                      << " amr=" << (observation.amrEvaluated ? 1 : 0)
                      << '\n';
          }
        };
    const dgsem::DistributedAdaptiveSolveStatistics2D statistics =
        solver.solveHyperbolicWithCfl(
            state, startTime, config.endTime, config.cfl, controller,
            observer, solveStart);

    const dgsem::AdaptiveConservationAnalysis2D finalAnalysis =
        dgsem::analyzeDistributedAdaptiveState2D(
            solver.spatialOperator(), state.localSolution(),
            state.localMesh().ownedGeometry(), state.directory(),
            mpi.communicator());
    const double massChange = std::abs(
        finalAnalysis.conservativeIntegrals(
            dgsem::EulerEquation2D::kDensityIndex) -
        initialAnalysis.conservativeIntegrals(
            dgsem::EulerEquation2D::kDensityIndex));
    if (config.requireAmr &&
        statistics.meshChangingAdaptationCycles == 0) {
      throw std::runtime_error("--require-amr: no mesh-changing cycle ran.");
    }

    if (!config.checkpoint.empty()) {
      if (!config.checkpoint.parent_path().empty()) {
        createDirectoryCollectively(config.checkpoint.parent_path(), mpi);
      }
      dgsem::DistributedAMRRestartMetadata2D metadata;
      metadata.time = statistics.finalTime;
      metadata.stepSize = statistics.lastAcceptedStepSize;
      metadata.acceptedSteps = statistics.acceptedStepsAtEnd;
      metadata.coarseningDelayHistory =
          statistics.coarseningDelayHistory;
      dgsem::writeDistributedAMRRestart2D(
          config.checkpoint, state, metadata, mpi.communicator());
    }

    if (config.writeOutput) {
      const Eigen::VectorXd alpha =
          shockIndicator.computeAlphaDistributedAdaptive(
              reference, state.localMesh().connectivity(), *equation,
              state.localSolution(), state.directory(),
              state.traceExchange());
      writeOutput(config.outputDirectory, state, *equation, reference,
                  alpha, statistics.finalTime, config, mpi);
    }

    if (mpi.isRoot()) {
      std::cout << "Rayleigh--Taylor MPI AMR complete\n"
                << "  accepted/rejected steps: "
                << statistics.acceptedSteps << " / "
                << statistics.rejectedSteps << '\n'
                << "  RHS evaluations     : "
                << statistics.rhsEvaluations << '\n'
                << "  AMR initial/runtime : "
                << statistics.initialAdaptationCycles << " / "
                << statistics.runtimeAdaptationCycles << '\n'
                << "  AMR changed/ownership: "
                << statistics.meshChangingAdaptationCycles << " / "
                << statistics.ownershipChangingAdaptationCycles << '\n'
                << "  refined/coarsened parents: "
                << statistics.totalRequestedRefinedParents +
                       statistics.totalBalanceRefinedParents
                << " / " << statistics.totalCoarsenedParents << '\n'
                << "  migrated leaves     : "
                << statistics.totalMigratedLeaves << '\n'
                << "  final leaves/mortars: " << state.numGlobalLeaves()
                << " / " << state.numGlobalMortars() << '\n'
                << std::setprecision(12)
                << "  absolute mass change: " << massChange << '\n';
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[rank " << mpi.rank() << "] " << error.what() << '\n';
    return 1;
  }
}
