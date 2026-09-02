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

constexpr double kXMinimum = 0.0;
constexpr double kXMaximum = 0.325;
constexpr double kYMinimum = 0.0;
constexpr double kYMaximum = 0.089;
constexpr double kBubbleCenterX = 0.175;
constexpr double kBubbleCenterY = 0.0445;
constexpr double kBubbleRadius = 0.025;
constexpr double kShockX = 0.225;

constexpr double kAirGamma = 1.4;
constexpr double kHeliumGamma = 1.648;
constexpr double kAirGasConstant = 287.0;
// This effective value makes p/(rho R) equal for the published air and
// helium states. It represents the contaminated-helium experimental bubble.
constexpr double kHeliumGasConstant = 1578.0;

constexpr double kPreShockAirDensity = 1.2900;
constexpr double kPreShockPressure = 100000.0;
constexpr double kPostShockAirDensity = 1.7756;
constexpr double kPostShockVelocityX = -110.62;
constexpr double kPostShockPressure = 156980.0;
constexpr double kHeliumDensity = 0.2347;

struct Configuration {
  int rootNx = 156;
  int rootNy = 44;
  int degree = 3;
  int initialLevel = 0;
  int mediumLevel = 1;
  int maximumLevel = 1;
  int amrInterval = 5;
  int coarseningDelay = 3;
  int analysisInterval = 100;
  double mediumThreshold = 0.02;
  double maximumThreshold = 0.10;
  double mediumCoarseningThreshold = 0.01;
  double maximumCoarseningThreshold = 0.05;
  double loehnerWaveFilter = 0.2;
  double cfl = 0.3;
  double endTime = 674.0e-6;
  double interfaceEpsilon = 2.5e-4;
  double partialDensityFloor = 1.0e-12;
  double pressureFloor = 1.0e-8;
  double absentSpeciesDensity = 1.0e-10;
  bool writeOutput = true;
  bool requireAmr = false;
  std::vector<double> saveTimes = {
      32.0e-6, 62.0e-6, 102.0e-6,
      240.0e-6, 427.0e-6, 674.0e-6};
  std::filesystem::path outputDirectory =
      "output/helium_bubble_amr_mpi";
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

std::vector<double> parseMicrosecondList(const std::string& text) {
  std::vector<double> result;
  std::istringstream input(text);
  std::string token;
  while (std::getline(input, token, ',')) {
    if (token.empty()) {
      throw std::invalid_argument(
          "--save-times-us requires a comma-separated number list.");
    }
    result.push_back(parseDouble(token, "--save-times-us") * 1.0e-6);
  }
  if (result.empty()) {
    throw std::invalid_argument("--save-times-us list cannot be empty.");
  }
  return result;
}

void printUsage(const char* executable) {
  std::cout
      << "Usage: " << executable << " [options]\n"
      << "Two-species helium/air shock-bubble interaction using MPI, "
         "quadtree AMR, DGSEM split form, HG/FV shock capturing, and "
         "species/pressure positivity. SI units are used throughout.\n\n"
      << "  --root-nx N --root-ny N      Root mesh (default 156 x 44)\n"
      << "  --degree N                   DG degree (default 3)\n"
      << "  --initial-level N            Uniform starting level (default 0)\n"
      << "  --medium-level N             Intermediate AMR level (default 1)\n"
      << "  --max-level N                Maximum AMR level (default 1)\n"
      << "  --medium-threshold X         Composite Lohner threshold (0.02)\n"
      << "  --max-threshold X            Finest-level threshold (0.10)\n"
      << "  --medium-coarsen X           Medium coarsening threshold (0.01)\n"
      << "  --max-coarsen X              Finest coarsening threshold (0.05)\n"
      << "  --amr-interval N             Adapt every N steps (default 5)\n"
      << "  --coarsening-delay N         Consecutive coarsen requests (3)\n"
      << "  --cfl X                      Hyperbolic CFL (default 0.3)\n"
      << "  --t-end X                    End time in seconds (674e-6)\n"
      << "  --save-times-us LIST         Comma-separated output times in us\n"
      << "  --interface-epsilon X        Bubble tanh epsilon in m (2.5e-4)\n"
      << "  --sharp-interface            Disable bubble-interface smoothing\n"
      << "  --partial-density-floor X    Positivity floor in kg/m^3 (1e-12)\n"
      << "  --pressure-floor X           Positivity floor in Pa (1e-8)\n"
      << "  --absent-species-density X   Trace species density (1e-10)\n"
      << "  --analysis-interval N        Root log interval (default 100)\n"
      << "  --output-dir PATH            Rank-sharded CSV output directory\n"
      << "  --checkpoint PATH            Write final collective MPI restart\n"
      << "  --restart PATH               Resume a collective MPI restart\n"
      << "  --no-output                  Disable CSV snapshots\n"
      << "  --require-amr                Fail unless at least one mesh changes\n"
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
    } else if (argument == "--initial-level") {
      config.initialLevel =
          parseInteger(value("--initial-level"), "--initial-level");
    } else if (argument == "--medium-level") {
      config.mediumLevel =
          parseInteger(value("--medium-level"), "--medium-level");
    } else if (argument == "--max-level") {
      config.maximumLevel =
          parseInteger(value("--max-level"), "--max-level");
    } else if (argument == "--medium-threshold") {
      config.mediumThreshold =
          parseDouble(value("--medium-threshold"), "--medium-threshold");
    } else if (argument == "--max-threshold") {
      config.maximumThreshold =
          parseDouble(value("--max-threshold"), "--max-threshold");
    } else if (argument == "--medium-coarsen") {
      config.mediumCoarseningThreshold =
          parseDouble(value("--medium-coarsen"), "--medium-coarsen");
    } else if (argument == "--max-coarsen") {
      config.maximumCoarseningThreshold =
          parseDouble(value("--max-coarsen"), "--max-coarsen");
    } else if (argument == "--amr-interval") {
      config.amrInterval =
          parseInteger(value("--amr-interval"), "--amr-interval");
    } else if (argument == "--coarsening-delay") {
      config.coarseningDelay = parseInteger(
          value("--coarsening-delay"), "--coarsening-delay");
    } else if (argument == "--analysis-interval") {
      config.analysisInterval = parseInteger(
          value("--analysis-interval"), "--analysis-interval");
    } else if (argument == "--cfl") {
      config.cfl = parseDouble(value("--cfl"), "--cfl");
    } else if (argument == "--t-end") {
      config.endTime = parseDouble(value("--t-end"), "--t-end");
    } else if (argument == "--save-times-us") {
      config.saveTimes = parseMicrosecondList(value("--save-times-us"));
    } else if (argument == "--interface-epsilon") {
      config.interfaceEpsilon = parseDouble(
          value("--interface-epsilon"), "--interface-epsilon");
    } else if (argument == "--sharp-interface") {
      config.interfaceEpsilon = 0.0;
    } else if (argument == "--partial-density-floor") {
      config.partialDensityFloor = parseDouble(
          value("--partial-density-floor"), "--partial-density-floor");
    } else if (argument == "--pressure-floor") {
      config.pressureFloor =
          parseDouble(value("--pressure-floor"), "--pressure-floor");
    } else if (argument == "--absent-species-density") {
      config.absentSpeciesDensity = parseDouble(
          value("--absent-species-density"),
          "--absent-species-density");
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
      config.initialLevel < 0 ||
      config.mediumLevel < config.initialLevel ||
      config.maximumLevel < config.mediumLevel ||
      config.maximumLevel > dgsem::CellId2D::kMaxLevel ||
      config.amrInterval < 1 || config.coarseningDelay < 1 ||
      config.analysisInterval < 1 || config.mediumThreshold < 0.0 ||
      config.maximumThreshold < config.mediumThreshold ||
      config.mediumCoarseningThreshold < 0.0 ||
      config.mediumCoarseningThreshold > config.mediumThreshold ||
      config.maximumCoarseningThreshold < 0.0 ||
      config.maximumCoarseningThreshold > config.maximumThreshold ||
      !(config.cfl > 0.0) || config.endTime < 0.0 ||
      config.interfaceEpsilon < 0.0 ||
      !(config.partialDensityFloor > 0.0) ||
      !(config.pressureFloor > 0.0) ||
      !(config.absentSpeciesDensity > config.partialDensityFloor) ||
      config.absentSpeciesDensity >= kHeliumDensity) {
    throw std::invalid_argument("Invalid helium-bubble AMR/MPI configuration.");
  }
  for (double time : config.saveTimes) {
    if (!(time >= 0.0) || !std::isfinite(time)) {
      throw std::invalid_argument("Save times must be finite and nonnegative.");
    }
  }
  return config;
}

const dgsem::MulticomponentEulerEquation2D& requireMulticomponentEuler(
    const dgsem::HyperbolicEquation2D& equation, const char* context) {
  const auto* multicomponent =
      dynamic_cast<const dgsem::MulticomponentEulerEquation2D*>(&equation);
  if (multicomponent == nullptr) {
    throw std::logic_error(std::string(context) +
                           " requires MulticomponentEulerEquation2D.");
  }
  return *multicomponent;
}

Eigen::VectorXd airPartialDensities(double density,
                                    const Configuration& config) {
  Eigen::Vector2d partial;
  partial << density - config.absentSpeciesDensity,
      config.absentSpeciesDensity;
  return partial;
}

Eigen::VectorXd heliumPartialDensities(const Configuration& config) {
  Eigen::Vector2d partial;
  partial << config.absentSpeciesDensity,
      kHeliumDensity - config.absentSpeciesDensity;
  return partial;
}

Eigen::VectorXd postShockState(
    const dgsem::MulticomponentEulerEquation2D& equation,
    const Configuration& config) {
  return equation.primitiveToConservative(
      kPostShockVelocityX, 0.0, kPostShockPressure,
      airPartialDensities(kPostShockAirDensity, config));
}

Eigen::VectorXd preShockState(
    const dgsem::MulticomponentEulerEquation2D& equation,
    const Configuration& config) {
  return equation.primitiveToConservative(
      0.0, 0.0, kPreShockPressure,
      airPartialDensities(kPreShockAirDensity, config));
}

Eigen::VectorXd initialState(
    const dgsem::MulticomponentEulerEquation2D& equation,
    double x, double y, const Configuration& config) {
  if (x >= kShockX) {
    return postShockState(equation, config);
  }

  const double signedDistance =
      std::hypot(x - kBubbleCenterX, y - kBubbleCenterY) - kBubbleRadius;
  const double heliumFraction =
      config.interfaceEpsilon > 0.0
          ? 0.5 * (1.0 -
                   std::tanh(signedDistance / config.interfaceEpsilon))
          : (signedDistance <= 0.0 ? 1.0 : 0.0);
  const Eigen::VectorXd partialDensities =
      (1.0 - heliumFraction) *
          airPartialDensities(kPreShockAirDensity, config) +
      heliumFraction * heliumPartialDensities(config);
  return equation.primitiveToConservative(
      0.0, 0.0, kPreShockPressure, partialDensities);
}

class FixedStateBoundary2D final
    : public dgsem::HyperbolicBoundaryCondition2D {
 public:
  explicit FixedStateBoundary2D(Eigen::VectorXd state)
      : state_(std::move(state)) {}

  std::string name() const override { return "FixedMulticomponentState2D"; }
  void validateForEquation(
      const dgsem::HyperbolicEquation2D& equation) const override {
    const auto& multicomponent =
        requireMulticomponentEuler(equation, name().c_str());
    if (state_.size() != multicomponent.numVars() || !state_.allFinite()) {
      throw std::invalid_argument(name() + ": fixed state shape mismatch.");
    }
  }
  Eigen::VectorXd exteriorState(
      const dgsem::HyperbolicEquation2D& equation,
      const dgsem::HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override {
    (void)faceGeometry;
    (void)interiorState;
    (void)time;
    validateForEquation(equation);
    return state_;
  }

 private:
  Eigen::VectorXd state_;
};

class SlipWallBoundary2D final
    : public dgsem::HyperbolicBoundaryCondition2D {
 public:
  std::string name() const override {
    return "MulticomponentSlipWall2D";
  }
  void validateForEquation(
      const dgsem::HyperbolicEquation2D& equation) const override {
    (void)requireMulticomponentEuler(equation, name().c_str());
  }
  Eigen::VectorXd exteriorState(
      const dgsem::HyperbolicEquation2D& genericEquation,
      const dgsem::HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override {
    (void)time;
    const auto& equation =
        requireMulticomponentEuler(genericEquation, name().c_str());
    const double normalLength = faceGeometry.outwardNormal.norm();
    if (!(normalLength > 0.0)) {
      throw std::invalid_argument(name() + ": wall normal is zero.");
    }
    const Eigen::Vector2d normal =
        faceGeometry.outwardNormal / normalLength;
    const Eigen::Vector2d velocity = equation.velocity(interiorState);
    const Eigen::Vector2d reflected =
        velocity - 2.0 * velocity.dot(normal) * normal;
    return equation.primitiveToConservative(
        reflected(0), reflected(1), equation.pressure(interiorState),
        equation.partialDensities(interiorState));
  }
};

dgsem::AdaptiveField2D makeInitialField(
    const dgsem::Mesh2D& rootMesh, const dgsem::QuadForest2D& forest,
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::MulticomponentEulerEquation2D& equation,
    const Configuration& config) {
  const dgsem::DGSEMAMRTransfer2D transfer(reference);
  const dgsem::AdaptiveLeafGeometry2D geometry =
      dgsem::buildAdaptiveLeafGeometry2D(rootMesh, forest, reference,
                                         transfer);
  dgsem::AdaptiveField2D field(equation.numVars(), reference.numNodes(),
                               forest);
  for (int element = 0; element < field.numElements(); ++element) {
    for (int node = 0; node < field.numNodesPerElement(); ++node) {
      const Eigen::VectorXd value = initialState(
          equation, geometry.elements().x(node, element),
          geometry.elements().y(node, element), config);
      for (int variable = 0; variable < equation.numVars(); ++variable) {
        field.var(variable)(node, element) = value(variable);
      }
    }
  }
  return field;
}

Eigen::VectorXd localAMRIndicator(
    const dgsem::DistributedAdaptiveAMRState2D& state,
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::MulticomponentEulerEquation2D& equation,
    const Configuration& config, double time) {
  const int numLocal = state.directory().numLocalLeaves();
  if (numLocal == 0) {
    return {};
  }
  Eigen::MatrixXd pressure(reference.numNodes(), numLocal);
  Eigen::MatrixXd heliumMassFraction(reference.numNodes(), numLocal);
  for (int element = 0; element < numLocal; ++element) {
    for (int node = 0; node < reference.numNodes(); ++node) {
      Eigen::VectorXd conservative(equation.numVars());
      for (int variable = 0; variable < equation.numVars(); ++variable) {
        conservative(variable) =
            state.localSolution().var(variable)(node, element);
      }
      pressure(node, element) = equation.pressure(conservative);
      heliumMassFraction(node, element) =
          equation.partialDensity(conservative, 1) /
          equation.density(conservative);
    }
  }
  const Eigen::VectorXd pressureIndicator = dgsem::computeLoehnerIndicator2D(
      reference, pressure, config.loehnerWaveFilter);
  const Eigen::VectorXd heliumIndicator = dgsem::computeLoehnerIndicator2D(
      reference, heliumMassFraction, config.loehnerWaveFilter);
  Eigen::VectorXd result = pressureIndicator.cwiseMax(heliumIndicator);

  // An exactly face-aligned shock has no element-interior Lohner content.
  // During initial adaptation, explicitly mark every leaf touching x_s;
  // after the first step the pressure sensor follows the moving shock.
  if (std::abs(time) <= 64.0 * std::numeric_limits<double>::epsilon()) {
    const auto& x = state.localMesh().ownedGeometry().x;
    const double tolerance =
        64.0 * std::numeric_limits<double>::epsilon() * kXMaximum;
    for (int element = 0; element < numLocal; ++element) {
      if (x.col(element).minCoeff() <= kShockX + tolerance &&
          x.col(element).maxCoeff() >= kShockX - tolerance) {
        result(element) = 1.0;
      }
    }
  }
  return result;
}

std::vector<double> outputTargets(const Configuration& config,
                                  double startTime) {
  std::vector<double> targets;
  for (double time : config.saveTimes) {
    if (time > startTime + 1.0e-15 &&
        time <= config.endTime + 1.0e-15) {
      targets.push_back(std::min(time, config.endTime));
    }
  }
  if (config.endTime > startTime + 1.0e-15) {
    targets.push_back(config.endTime);
  }
  std::sort(targets.begin(), targets.end());
  targets.erase(
      std::unique(targets.begin(), targets.end(), [](double left, double right) {
        return std::abs(left - right) <= 1.0e-15;
      }),
      targets.end());
  return targets;
}

std::string snapshotStem(double time) {
  std::ostringstream name;
  name << "helium_bubble_t" << std::setw(6) << std::setfill('0')
       << std::llround(time * 1.0e6) << "us";
  return name.str();
}

void writeSnapshot(
    const std::filesystem::path& directory,
    const dgsem::DistributedAdaptiveAMRState2D& state,
    const dgsem::MulticomponentEulerEquation2D& equation,
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::HennemannGassnerShockIndicator2D& shockIndicator,
    const Configuration& config, double time, int rank, int size,
    MPI_Comm communicator) {
  if (rank == 0) {
    std::filesystem::create_directories(directory);
  }
#if DGSEM_USE_MPI
  MPI_Barrier(communicator);
#endif

  const Eigen::VectorXd amrIndicator =
      localAMRIndicator(state, reference, equation, config, time);
  const Eigen::VectorXd hgAlpha =
      shockIndicator.computeAlphaDistributedAdaptive(
          reference, state.localMesh().connectivity(), equation,
          state.localSolution(), state.directory(), state.traceExchange());

  std::ostringstream rankSuffix;
  rankSuffix << snapshotStem(time) << "_rank" << std::setw(5)
             << std::setfill('0') << rank << ".csv";
  std::ofstream output(directory / rankSuffix.str());
  if (!output) {
    throw std::runtime_error("Could not open helium-bubble snapshot CSV.");
  }
  output << std::setprecision(17)
         << "time_s,mesh_revision,rank,global_leaf,local_leaf,root_id,"
            "morton_path,level,node,x_m,y_m,rho_kg_m3,u_m_s,v_m_s,p_pa,"
            "rho_air_kg_m3,rho_he_kg_m3,Y_he,gamma_mix,T_K,"
            "amr_indicator,hg_alpha\n";
  for (const dgsem::DistributedLeafRecord2D& leaf :
       state.directory().localRecords()) {
    const int local = leaf.ownerLocalIndex;
    for (int node = 0; node < reference.numNodes(); ++node) {
      Eigen::VectorXd conservative(equation.numVars());
      for (int variable = 0; variable < equation.numVars(); ++variable) {
        conservative(variable) =
            state.localSolution().var(variable)(node, local);
      }
      const double density = equation.density(conservative);
      const double rhoAir = equation.partialDensity(conservative, 0);
      const double rhoHelium = equation.partialDensity(conservative, 1);
      output << time << ',' << state.meshRevision() << ',' << rank << ','
             << leaf.globalLeafIndex << ',' << local << ','
             << leaf.cell.rootId() << ',' << leaf.cell.mortonPath() << ','
             << leaf.cell.level() << ',' << node << ','
             << state.localMesh().ownedGeometry().x(node, local) << ','
             << state.localMesh().ownedGeometry().y(node, local) << ','
             << density << ',' << equation.velocityX(conservative) << ','
             << equation.velocityY(conservative) << ','
             << equation.pressure(conservative) << ',' << rhoAir << ','
             << rhoHelium << ',' << rhoHelium / density << ','
             << equation.totalGamma(conservative) << ','
             << equation.temperature(conservative) << ','
             << amrIndicator(local) << ',' << hgAlpha(local) << '\n';
    }
  }
  output.close();
  if (!output) {
    throw std::runtime_error("Failed while writing helium-bubble CSV.");
  }

  const int localLeaves = state.directory().numLocalLeaves();
  std::vector<int> leafCounts(rank == 0 ? static_cast<std::size_t>(size) : 0);
#if DGSEM_USE_MPI
  MPI_Gather(&localLeaves, 1, MPI_INT,
             rank == 0 ? leafCounts.data() : nullptr, 1, MPI_INT, 0,
             communicator);
#else
  leafCounts = {localLeaves};
#endif
  if (rank == 0) {
    std::ofstream manifest(directory / (snapshotStem(time) + "_manifest.csv"));
    if (!manifest) {
      throw std::runtime_error("Could not open helium-bubble manifest.");
    }
    manifest << "time_s," << std::setprecision(17) << time << '\n'
             << "global_leaves," << state.numGlobalLeaves() << '\n'
             << "global_mortars," << state.numGlobalMortars() << '\n'
             << "mesh_revision," << state.meshRevision() << '\n'
             << "degree," << config.degree << '\n'
             << "root_mesh," << config.rootNx << 'x' << config.rootNy << '\n'
             << "medium_level," << config.mediumLevel << '\n'
             << "maximum_level," << config.maximumLevel << '\n'
             << "rank,owned_leaves,file\n";
    for (int owner = 0; owner < size; ++owner) {
      std::ostringstream file;
      file << snapshotStem(time) << "_rank" << std::setw(5)
           << std::setfill('0') << owner << ".csv";
      manifest << owner << ','
               << leafCounts[static_cast<std::size_t>(owner)] << ','
               << file.str() << '\n';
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
        kXMinimum, kXMaximum, kYMinimum, kYMaximum,
        config.rootNx, config.rootNy, reference);

    Eigen::Vector2d gammas;
    gammas << kAirGamma, kHeliumGamma;
    Eigen::Vector2d gasConstants;
    gasConstants << kAirGasConstant, kHeliumGasConstant;
    auto equation =
        std::make_shared<dgsem::MulticomponentEulerEquation2D>(
            gammas, gasConstants);
    auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();

    auto boundary =
        std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    auto slipWall = std::make_shared<SlipWallBoundary2D>();
    boundary->registerBoundary(
        "left",
        std::make_shared<
            dgsem::MulticomponentCharacteristicFarfieldBoundary2D>(
            preShockState(*equation, config)))
        .registerBoundary(
            "right", std::make_shared<FixedStateBoundary2D>(
                         postShockState(*equation, config)))
        .registerBoundary("bottom", slipWall)
        .registerBoundary("top", slipWall);

    const dgsem::HennemannGassnerShockIndicator2D shockIndicator(
        0.5, 0.001, true,
        dgsem::HennemannGassnerVariable2D::kDensityPressure);
    auto highOrderVolume =
        std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
            std::make_shared<dgsem::MulticomponentEulerRanochaFlux2D>());
    auto volumeIntegral =
        std::make_shared<dgsem::VolumeIntegralShockCapturingHG2D>(
            shockIndicator, highOrderVolume, surfaceFlux, highOrderVolume,
            dgsem::SubcellFiniteVolumeReconstruction2D::kFirstOrder);
    dgsem::AdaptiveDGSpatialOperator2D spatial(
        reference, equation, surfaceFlux, boundary, volumeIntegral);

    dgsem::AMRConfig2D amrConfig;
    amrConfig.minLevel = config.initialLevel;
    amrConfig.maxLevel = config.maximumLevel;
    amrConfig.interval = config.amrInterval;
    amrConfig.coarseningDelay = config.coarseningDelay;
    amrConfig.adaptInitialCondition = true;
    amrConfig.adaptInitialConditionOnlyRefine = true;
    amrConfig.dynamicLoadBalancing = true;
    auto positivity = std::make_shared<
        dgsem::DistributedAdaptiveMulticomponentEulerPositivityPreservingHook2D>(
        config.partialDensityFloor, config.pressureFloor);
    dgsem::DistributedAdaptiveDGSolver2D solver(
        rootMesh, std::move(spatial), amrConfig,
        dgsem::DistributedAdaptiveTimeScheme2D::kSSPRK3,
        mpi.communicator(), positivity);

    dgsem::ThreeLevelAMRControllerConfig2D levelConfig;
    levelConfig.baseLevel = config.initialLevel;
    levelConfig.mediumLevel = config.mediumLevel;
    levelConfig.maximumLevel = config.maximumLevel;
    levelConfig.mediumThreshold = config.mediumThreshold;
    levelConfig.maximumThreshold = config.maximumThreshold;
    levelConfig.mediumCoarseningThreshold =
        config.mediumCoarseningThreshold;
    levelConfig.maximumCoarseningThreshold =
        config.maximumCoarseningThreshold;
    const dgsem::ThreeLevelAMRController2D levelController(levelConfig);
    const auto controller =
        [&](const dgsem::DistributedAdaptiveAMRState2D& state, double time,
            std::size_t acceptedSteps) {
          (void)acceptedSteps;
          const Eigen::VectorXd indicator = localAMRIndicator(
              state, reference, *equation, config, time);
          std::vector<dgsem::AMRDecision> decisions;
          decisions.reserve(
              static_cast<std::size_t>(state.directory().numLocalLeaves()));
          for (const dgsem::DistributedLeafRecord2D& leaf :
               state.directory().localRecords()) {
            decisions.push_back(levelController.decision(
                leaf.cell, indicator(leaf.ownerLocalIndex)));
          }
          return decisions;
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
      forest.refineUniformly(config.initialLevel);
      dgsem::AdaptiveField2D initial = makeInitialField(
          rootMesh, forest, reference, *equation, config);
      return solver.createInitialState(std::move(forest), initial);
    }();
    if (startTime > config.endTime + 1.0e-15) {
      throw std::invalid_argument("Restart time exceeds --t-end.");
    }

    const dgsem::AdaptiveConservationAnalysis2D initialAnalysis =
        dgsem::analyzeDistributedAdaptiveState2D(
            solver.spatialOperator(), state.localSolution(),
            state.localMesh().ownedGeometry(), state.directory(),
            mpi.communicator());

    if (mpi.isRoot()) {
      const double finestDx = rootMesh.dx() /
                              std::ldexp(1.0, config.maximumLevel);
      const double finestDy = rootMesh.dy() /
                              std::ldexp(1.0, config.maximumLevel);
      const double shockFaceIndex =
          (kShockX - kXMinimum) / rootMesh.dx();
      std::cout << std::setprecision(10)
                << "Helium/air shock-bubble AMR/MPI case\n"
                << "  domain [m]         : [0, 0.325] x [0, 0.089]\n"
                << "  root mesh / p      : " << config.rootNx << " x "
                << config.rootNy << " / " << config.degree << '\n'
                << "  levels             : " << config.initialLevel << " / "
                << config.mediumLevel << " / " << config.maximumLevel
                << '\n'
                << "  finest D/hx,D/hy   : "
                << 2.0 * kBubbleRadius / finestDx << ", "
                << 2.0 * kBubbleRadius / finestDy << '\n'
                << "  shock root-face id : " << shockFaceIndex
                << (std::abs(shockFaceIndex - std::round(shockFaceIndex)) <
                            1.0e-12
                        ? " (aligned)\n"
                        : " (not aligned)\n")
                << "  left boundary      : characteristic non-reflecting\n"
                << "  ranks / CFL        : " << mpi.size() << " / "
                << config.cfl << '\n';
    }

    std::size_t totalAcceptedSteps = 0;
    std::size_t totalAdaptationCycles = 0;
    std::size_t totalMeshChangingCycles = 0;
    std::size_t totalMigratedLeaves = 0;
    double currentTime = startTime;
    double lastStepSize = 0.0;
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
          if (report && mpi.isRoot()) {
            std::cout << std::setprecision(9)
                      << "t_us=" << observation.time * 1.0e6
                      << " step=" << observation.acceptedSteps
                      << " leaves=" << current.numGlobalLeaves()
                      << " mortars=" << current.numGlobalMortars()
                      << " revision=" << current.meshRevision() << '\n';
          }
        };

    for (double targetTime : outputTargets(config, startTime)) {
      const dgsem::DistributedAdaptiveSolveStatistics2D statistics =
          solver.solveHyperbolicWithCfl(
              state, currentTime, targetTime, config.cfl, controller,
              observer, solveStart);
      currentTime = statistics.finalTime;
      lastStepSize = statistics.lastAcceptedStepSize;
      totalAcceptedSteps += statistics.acceptedSteps;
      totalAdaptationCycles += statistics.controllerEvaluations;
      totalMeshChangingCycles += statistics.meshChangingAdaptationCycles;
      totalMigratedLeaves += statistics.totalMigratedLeaves;
      solveStart.acceptedSteps = statistics.acceptedStepsAtEnd;
      solveStart.runInitialConditionAdaptation = false;
      solveStart.coarseningDelayHistory =
          statistics.coarseningDelayHistory;
      if (config.writeOutput) {
        writeSnapshot(config.outputDirectory, state, *equation, reference,
                      shockIndicator, config, currentTime, mpi.rank(),
                      mpi.size(), mpi.communicator());
      }
    }

    if (config.requireAmr && totalMeshChangingCycles == 0) {
      throw std::runtime_error("--require-amr: no mesh-changing cycle ran.");
    }

    const dgsem::AdaptiveConservationAnalysis2D finalAnalysis =
        dgsem::analyzeDistributedAdaptiveState2D(
            solver.spatialOperator(), state.localSolution(),
            state.localMesh().ownedGeometry(), state.directory(),
            mpi.communicator());
    const double conservationDrift =
        (finalAnalysis.conservativeIntegrals -
         initialAnalysis.conservativeIntegrals)
            .cwiseAbs()
            .maxCoeff();

    if (!config.checkpoint.empty()) {
      if (mpi.isRoot() && config.checkpoint.has_parent_path()) {
        std::filesystem::create_directories(config.checkpoint.parent_path());
      }
#if DGSEM_USE_MPI
      MPI_Barrier(mpi.communicator());
#endif
      dgsem::DistributedAMRRestartMetadata2D metadata;
      metadata.time = currentTime;
      metadata.stepSize = lastStepSize;
      metadata.acceptedSteps = solveStart.acceptedSteps;
      metadata.coarseningDelayHistory = solveStart.coarseningDelayHistory;
      dgsem::writeDistributedAMRRestart2D(
          config.checkpoint, state, metadata, mpi.communicator());
    }

    if (mpi.isRoot()) {
      std::cout << "Helium/air shock-bubble run complete\n"
                << "  final time [us]    : " << std::setprecision(12)
                << currentTime * 1.0e6 << '\n'
                << "  accepted steps     : " << totalAcceptedSteps << '\n'
                << "  AMR cycles/changed : " << totalAdaptationCycles << " / "
                << totalMeshChangingCycles << '\n'
                << "  migrated leaves    : " << totalMigratedLeaves << '\n'
                << "  final leaves       : " << state.numGlobalLeaves()
                << " (mortars " << state.numGlobalMortars() << ")\n"
                << "  max conservation drift: " << conservationDrift << '\n';
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[rank " << mpi.rank() << "] " << error.what() << '\n';
    return 1;
  }
}
