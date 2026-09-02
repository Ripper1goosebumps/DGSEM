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

// Bagabir & Drikakis, Shock Waves 11 (2001), 209--218,
// doi:10.1007/PL00004076.  The paper solves a single-component ideal-gas
// Euler model with gamma = 1.4 and represents the helium bubble solely by a
// density jump.  This program reconstructs the complete circular bubble and
// the complete 89 mm-high shock tube instead of computing only one half.
constexpr double kXMinimum = 0.0;
constexpr double kXMaximum = 0.250;
constexpr double kYMinimum = 0.0;
constexpr double kYMaximum = 0.089;
constexpr double kBubbleCenterX = 0.125;
constexpr double kBubbleCenterY = 0.0445;
constexpr double kBubbleRadius = 0.025;

// The paper states that the incident shock is placed upstream of the bubble
// to let the initially discontinuous shock settle before impact, but does not
// tabulate its absolute x coordinate.  Here the initial shock is one bubble
// radius upstream of the nearest bubble interface.  Thus the first contact
// occurs after one paper time scale r/(a_1 M_s).
constexpr double kShockX = 0.075;

constexpr double kGamma = 1.4;
constexpr double kShockMach = 1.22;
constexpr double kAmbientDensity = 1.29;
constexpr double kBubbleDensity = 0.214;
constexpr double kAmbientPressure = 101325.0;  // 1 atm, Pa
constexpr double kMicrosecondsPerSecond = 1.0e6;

struct PrimitiveState {
  double density = 0.0;
  double velocityX = 0.0;
  double velocityY = 0.0;
  double pressure = 0.0;
};

double ambientSoundSpeed() {
  return std::sqrt(kGamma * kAmbientPressure / kAmbientDensity);
}

double incidentShockSpeed() {
  return kShockMach * ambientSoundSpeed();
}

double paperTimeScale() {
  return kBubbleRadius / incidentShockSpeed();
}

double firstContactTime() {
  const double initialGap =
      (kBubbleCenterX - kBubbleRadius) - kShockX;
  return initialGap / incidentShockSpeed();
}

double secondsToMicroseconds(double seconds) {
  return seconds * kMicrosecondsPerSecond;
}

double microsecondsToSeconds(double microseconds) {
  return microseconds / kMicrosecondsPerSecond;
}

PrimitiveState postShockState() {
  const double machSquared = kShockMach * kShockMach;
  const double pressureRatio =
      1.0 + 2.0 * kGamma / (kGamma + 1.0) * (machSquared - 1.0);
  const double densityRatio =
      (kGamma + 1.0) * machSquared /
      ((kGamma - 1.0) * machSquared + 2.0);
  const double postShockDensity = kAmbientDensity * densityRatio;
  const double postShockVelocity =
      incidentShockSpeed() *
      (1.0 - kAmbientDensity / postShockDensity);
  return PrimitiveState{postShockDensity, postShockVelocity, 0.0,
                        kAmbientPressure * pressureRatio};
}

std::vector<double> defaultSaveTimes() {
  // Paper dimensionless times used in the M_s = 1.22 density/vorticity
  // sequences.  Solver time zero precedes first contact by one time scale.
  constexpr double paperTimes[] = {
      0.0, 0.6, 1.2, 1.8, 3.0, 4.6,
      6.2, 7.8, 9.4, 12.6, 17.4, 19.0};
  std::vector<double> times;
  times.reserve(sizeof(paperTimes) / sizeof(paperTimes[0]));
  for (double paperTime : paperTimes) {
    times.push_back(firstContactTime() + paperTime * paperTimeScale());
  }
  return times;
}

struct Configuration {
  int rootNx = 30;
  int rootNy = 12;
  int degree = 3;
  int initialLevel = 0;
  int mediumLevel = 2;
  int maximumLevel = 4;
  int amrInterval = 5;
  int coarseningDelay = 3;
  int analysisInterval = 100;
  double mediumThreshold = 0.02;
  double maximumThreshold = 0.10;
  double mediumCoarseningThreshold = 0.01;
  double maximumCoarseningThreshold = 0.05;
  double loehnerWaveFilter = 0.2;
  double cfl = 0.30;
  double endTime = firstContactTime() + 19.0 * paperTimeScale();
  double interfaceEpsilon = 0.0;
  double densityFloor = 1.0e-12;
  double pressureFloor = 1.0e-8;
  bool writeOutput = true;
  bool requireAmr = false;
  std::vector<double> saveTimes = defaultSaveTimes();
  std::filesystem::path outputDirectory =
      "output/bagabir_drikakis_shock_bubble_amr_mpi";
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
    result.push_back(microsecondsToSeconds(
        parseDouble(token, "--save-times-us")));
  }
  if (result.empty()) {
    throw std::invalid_argument("--save-times-us list cannot be empty.");
  }
  return result;
}

void printUsage(const char* executable) {
  std::cout
      << "Usage: " << executable << " [options]\n"
      << "Bagabir--Drikakis M_s=1.22 single-gas Euler shock interaction "
         "with a complete circular density bubble.  The solver uses MPI, "
         "quadtree AMR, DGSEM/Ranocha split form, Rusanov surfaces, HG/FV "
         "shock capturing, positivity limiting, and SSPRK3.  All lengths "
         "are SI units and all physical times are expressed in microseconds.\n\n"
      << "  --root-nx N --root-ny N      Root mesh (default 30 x 12)\n"
      << "  --degree N                   DG polynomial degree (default 3)\n"
      << "  --initial-level N            Uniform starting AMR level (0)\n"
      << "  --medium-level N             Intermediate AMR level (2)\n"
      << "  --max-level N                Maximum AMR level (4)\n"
      << "  --medium-threshold X         Composite Lohner threshold (0.02)\n"
      << "  --max-threshold X            Finest-level threshold (0.10)\n"
      << "  --medium-coarsen X           Medium coarsening threshold (0.01)\n"
      << "  --max-coarsen X              Finest coarsening threshold (0.05)\n"
      << "  --amr-interval N             Adapt every N accepted steps (5)\n"
      << "  --coarsening-delay N         Consecutive coarsen requests (3)\n"
      << "  --cfl X                      Hyperbolic CFL (0.30)\n"
      << "  --t-end-us X                 End time in microseconds\n"
      << "  --save-times-us LIST         Comma-separated microseconds\n"
      << "  --interface-epsilon X        Optional tanh width in metres (0)\n"
      << "  --sharp-interface            Set the interface width to zero\n"
      << "  --density-floor X            Positivity density floor (1e-12)\n"
      << "  --pressure-floor X           Positivity pressure floor (1e-8)\n"
      << "  --analysis-interval N        Root log interval (100)\n"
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
    } else if (argument == "--t-end-us") {
      config.endTime = microsecondsToSeconds(
          parseDouble(value("--t-end-us"), "--t-end-us"));
    } else if (argument == "--save-times-us") {
      config.saveTimes =
          parseMicrosecondList(value("--save-times-us"));
    } else if (argument == "--interface-epsilon") {
      config.interfaceEpsilon = parseDouble(
          value("--interface-epsilon"), "--interface-epsilon");
    } else if (argument == "--sharp-interface") {
      config.interfaceEpsilon = 0.0;
    } else if (argument == "--density-floor") {
      config.densityFloor =
          parseDouble(value("--density-floor"), "--density-floor");
    } else if (argument == "--pressure-floor") {
      config.pressureFloor =
          parseDouble(value("--pressure-floor"), "--pressure-floor");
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
      config.maximumLevel < config.mediumLevel || config.amrInterval < 1 ||
      config.coarseningDelay < 1 || config.analysisInterval < 1 ||
      config.mediumThreshold < 0.0 ||
      config.maximumThreshold < config.mediumThreshold ||
      config.mediumCoarseningThreshold < 0.0 ||
      config.mediumCoarseningThreshold > config.mediumThreshold ||
      config.maximumCoarseningThreshold < 0.0 ||
      config.maximumCoarseningThreshold > config.maximumThreshold ||
      !(config.cfl > 0.0) || config.endTime < 0.0 ||
      config.interfaceEpsilon < 0.0 || !(config.densityFloor > 0.0) ||
      !(config.pressureFloor > 0.0)) {
    throw std::invalid_argument(
        "Invalid Bagabir--Drikakis shock-bubble configuration.");
  }
  for (double time : config.saveTimes) {
    if (!std::isfinite(time) || time < 0.0) {
      throw std::invalid_argument(
          "--save-times-us values must be finite and non-negative.");
    }
  }
  return config;
}

Eigen::Vector4d conservativeState(
    const dgsem::EulerEquation2D& equation,
    const PrimitiveState& primitive) {
  return equation.primitiveToConservative(
      primitive.density, primitive.velocityX, primitive.velocityY,
      primitive.pressure);
}

Eigen::Vector4d initialState(const dgsem::EulerEquation2D& equation,
                             double x, double y,
                             const Configuration& config) {
  if (x <= kShockX) {
    return conservativeState(equation, postShockState());
  }

  const double signedDistance =
      std::hypot(x - kBubbleCenterX, y - kBubbleCenterY) - kBubbleRadius;
  const double bubbleFraction =
      config.interfaceEpsilon > 0.0
          ? 0.5 * (1.0 -
                   std::tanh(signedDistance / config.interfaceEpsilon))
          : (signedDistance <= 0.0 ? 1.0 : 0.0);
  const double density =
      (1.0 - bubbleFraction) * kAmbientDensity +
      bubbleFraction * kBubbleDensity;
  return equation.primitiveToConservative(
      density, 0.0, 0.0, kAmbientPressure);
}

dgsem::AdaptiveField2D makeInitialField(
    const dgsem::Mesh2D& rootMesh, const dgsem::QuadForest2D& forest,
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::EulerEquation2D& equation,
    const Configuration& config) {
  const dgsem::DGSEMAMRTransfer2D transfer(reference);
  const dgsem::AdaptiveLeafGeometry2D geometry =
      dgsem::buildAdaptiveLeafGeometry2D(rootMesh, forest, reference,
                                         transfer);
  dgsem::AdaptiveField2D field(equation.numVars(), reference.numNodes(),
                               forest);
  for (int element = 0; element < field.numElements(); ++element) {
    for (int node = 0; node < field.numNodesPerElement(); ++node) {
      const Eigen::Vector4d value = initialState(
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
    const dgsem::EulerEquation2D& equation,
    const Configuration& config, double time) {
  const int numLocal = state.directory().numLocalLeaves();
  if (numLocal == 0) {
    return {};
  }

  Eigen::MatrixXd density(reference.numNodes(), numLocal);
  Eigen::MatrixXd pressure(reference.numNodes(), numLocal);
  for (int element = 0; element < numLocal; ++element) {
    for (int node = 0; node < reference.numNodes(); ++node) {
      Eigen::Vector4d conservative;
      for (int variable = 0; variable < equation.numVars(); ++variable) {
        conservative(variable) =
            state.localSolution().var(variable)(node, element);
      }
      density(node, element) = equation.density(conservative);
      pressure(node, element) = equation.pressure(conservative);
    }
  }

  const Eigen::VectorXd densityIndicator =
      dgsem::computeLoehnerIndicator2D(
          reference, density, config.loehnerWaveFilter);
  const Eigen::VectorXd pressureIndicator =
      dgsem::computeLoehnerIndicator2D(
          reference, pressure, config.loehnerWaveFilter);
  Eigen::VectorXd result = densityIndicator.cwiseMax(pressureIndicator);

  // The planar shock is aligned with a root-mesh face for the default mesh.
  // Such a discontinuity has no element-interior Lohner content, so mark all
  // leaves touching it during the initial refinement pass.
  if (std::abs(time) <=
      64.0 * std::numeric_limits<double>::epsilon()) {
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
      std::unique(targets.begin(), targets.end(),
                  [](double left, double right) {
                    return std::abs(left - right) <= 1.0e-15;
                  }),
      targets.end());
  return targets;
}

std::string snapshotStem(double time) {
  std::ostringstream name;
  name << "bagabir_drikakis_t" << std::fixed << std::setprecision(6)
       << std::setw(13) << std::setfill('0')
       << secondsToMicroseconds(time) << "us";
  return name.str();
}

void writeSnapshot(
    const std::filesystem::path& directory,
    const dgsem::DistributedAdaptiveAMRState2D& state,
    const dgsem::EulerEquation2D& equation,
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
  const double timeSinceContact = time - firstContactTime();
  const double paperTime = timeSinceContact / paperTimeScale();
  const double timeMicroseconds = secondsToMicroseconds(time);
  const double timeSinceContactMicroseconds =
      secondsToMicroseconds(timeSinceContact);

  std::ostringstream rankSuffix;
  rankSuffix << snapshotStem(time) << "_rank" << std::setw(5)
             << std::setfill('0') << rank << ".csv";
  std::ofstream output(directory / rankSuffix.str());
  if (!output) {
    throw std::runtime_error(
        "Could not open Bagabir--Drikakis snapshot CSV.");
  }
  output << std::setprecision(17)
         << "time_us,time_since_contact_us,paper_t_star,mesh_revision,rank,"
            "global_leaf,local_leaf,root_id,morton_path,level,node,x_m,y_m,"
            "rho_kg_m3,u_m_s,v_m_s,p_pa,sound_speed_m_s,mach,"
            "specific_total_energy_j_kg,amr_indicator,hg_alpha\n";
  for (const dgsem::DistributedLeafRecord2D& leaf :
       state.directory().localRecords()) {
    const int local = leaf.ownerLocalIndex;
    for (int node = 0; node < reference.numNodes(); ++node) {
      Eigen::Vector4d conservative;
      for (int variable = 0; variable < equation.numVars(); ++variable) {
        conservative(variable) =
            state.localSolution().var(variable)(node, local);
      }
      const double density = equation.density(conservative);
      const double velocityX = equation.velocityX(conservative);
      const double velocityY = equation.velocityY(conservative);
      const double soundSpeed = equation.soundSpeed(conservative);
      const double mach =
          std::hypot(velocityX, velocityY) / soundSpeed;
      output << timeMicroseconds << ',' << timeSinceContactMicroseconds << ','
             << paperTime << ','
             << state.meshRevision() << ',' << rank << ','
             << leaf.globalLeafIndex << ',' << local << ','
             << leaf.cell.rootId() << ',' << leaf.cell.mortonPath() << ','
             << leaf.cell.level() << ',' << node << ','
             << state.localMesh().ownedGeometry().x(node, local) << ','
             << state.localMesh().ownedGeometry().y(node, local) << ','
             << density << ',' << velocityX << ',' << velocityY << ','
             << equation.pressure(conservative) << ',' << soundSpeed << ','
             << mach << ',' << equation.totalEnergy(conservative) / density
             << ',' << amrIndicator(local) << ',' << hgAlpha(local) << '\n';
    }
  }
  output.close();
  if (!output) {
    throw std::runtime_error(
        "Failed while writing Bagabir--Drikakis snapshot CSV.");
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
    const PrimitiveState postShock = postShockState();
    std::ofstream manifest(directory /
                           (snapshotStem(time) + "_manifest.csv"));
    if (!manifest) {
      throw std::runtime_error(
          "Could not open Bagabir--Drikakis manifest.");
    }
    manifest << std::setprecision(17)
             << "time_us," << timeMicroseconds << '\n'
             << "time_since_contact_us," << timeSinceContactMicroseconds
             << '\n'
             << "paper_t_star," << paperTime << '\n'
             << "paper_time_scale_us,"
             << secondsToMicroseconds(paperTimeScale()) << '\n'
             << "first_contact_time_us,"
             << secondsToMicroseconds(firstContactTime()) << '\n'
             << "shock_mach," << kShockMach << '\n'
             << "shock_speed_m_s," << incidentShockSpeed() << '\n'
             << "pre_shock_density_kg_m3," << kAmbientDensity << '\n'
             << "pre_shock_pressure_pa," << kAmbientPressure << '\n'
             << "post_shock_density_kg_m3," << postShock.density << '\n'
             << "post_shock_velocity_m_s," << postShock.velocityX << '\n'
             << "post_shock_pressure_pa," << postShock.pressure << '\n'
             << "bubble_density_kg_m3," << kBubbleDensity << '\n'
             << "left_boundary,zero_gradient_extrapolation\n"
             << "right_boundary,zero_gradient_extrapolation\n"
             << "bottom_boundary,perfectly_reflecting_wall\n"
             << "top_boundary,perfectly_reflecting_wall\n"
             << "global_leaves," << state.numGlobalLeaves() << '\n'
             << "global_mortars," << state.numGlobalMortars() << '\n'
             << "mesh_revision," << state.meshRevision() << '\n'
             << "degree," << config.degree << '\n'
             << "root_mesh," << config.rootNx << 'x' << config.rootNy
             << '\n'
             << "initial_level," << config.initialLevel << '\n'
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

    auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
    auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();

    const PrimitiveState postShock = postShockState();
    auto boundary =
        std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    auto slipWall = std::make_shared<dgsem::SlipWallEulerBoundary2D>();
    auto extrapolatingBoundary =
        std::make_shared<dgsem::SupersonicOutflowEulerBoundary2D>();

    // Bagabir--Drikakis extrapolate every variable from the interior at the
    // left boundary and impose zero gradients at the right boundary.  The
    // paper's upper shock-tube wall and lower symmetry axis are both perfectly
    // reflecting.  In this complete-tube calculation, the symmetry half is
    // mirrored, so the bottom and top boundaries are the two reflecting walls.
    boundary
        ->registerBoundary("left", extrapolatingBoundary)
        .registerBoundary("right", extrapolatingBoundary)
        .registerBoundary("bottom", slipWall)
        .registerBoundary("top", slipWall);

    const dgsem::HennemannGassnerShockIndicator2D shockIndicator(
        0.5, 0.001, true,
        dgsem::HennemannGassnerVariable2D::kDensityPressure);
    auto highOrderVolume =
        std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
            std::make_shared<dgsem::EulerRanochaFlux2D>());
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
        dgsem::DistributedAdaptiveEulerPositivityPreservingHook2D>(
        config.densityFloor, config.pressureFloor);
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
        [&](const dgsem::DistributedAdaptiveAMRState2D& state,
            double time, std::size_t acceptedSteps) {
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
      throw std::invalid_argument("Restart time exceeds --t-end-us.");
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
      std::cout << std::setprecision(12)
                << "Bagabir--Drikakis single-gas shock-bubble AMR/MPI\n"
                << "  domain [m]           : [0, 0.250] x [0, 0.089]\n"
                << "  bubble (xc,yc,r) [m] : " << kBubbleCenterX << ", "
                << kBubbleCenterY << ", " << kBubbleRadius << '\n'
                << "  M_s / gamma          : " << kShockMach << " / "
                << kGamma << '\n'
                << "  shock speed [m/s]    : " << incidentShockSpeed()
                << '\n'
                << "  post shock rho,u,p   : " << postShock.density << ", "
                << postShock.velocityX << ", " << postShock.pressure
                << '\n'
                << "  contact/time scale[us]: "
                << secondsToMicroseconds(firstContactTime()) << " / "
                << secondsToMicroseconds(paperTimeScale()) << '\n'
                << "  root mesh / p        : " << config.rootNx << " x "
                << config.rootNy << " / " << config.degree << '\n'
                << "  levels               : " << config.initialLevel << " / "
                << config.mediumLevel << " / " << config.maximumLevel
                << '\n'
                << "  finest D/hx,D/hy     : "
                << 2.0 * kBubbleRadius / finestDx << ", "
                << 2.0 * kBubbleRadius / finestDy << '\n'
                << "  shock root-face id   : " << shockFaceIndex
                << (std::abs(shockFaceIndex - std::round(shockFaceIndex)) <
                            1.0e-12
                        ? " (aligned)\n"
                        : " (not aligned)\n")
                << "  ranks / CFL          : " << mpi.size() << " / "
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
            std::cout << std::setprecision(12)
                      << "t_us="
                      << secondsToMicroseconds(observation.time)
                      << " t_after_contact_us="
                      << secondsToMicroseconds(
                             observation.time - firstContactTime())
                      << " paper_t="
                      << (observation.time - firstContactTime()) /
                             paperTimeScale()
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
      std::cout << "Bagabir--Drikakis shock-bubble run complete\n"
                << "  final time [us]      : " << std::setprecision(12)
                << secondsToMicroseconds(currentTime) << '\n'
                << "  after contact [us]   : "
                << secondsToMicroseconds(currentTime - firstContactTime())
                << '\n'
                << "  paper t*             : "
                << (currentTime - firstContactTime()) /
                       paperTimeScale()
                << '\n'
                << "  accepted steps       : " << totalAcceptedSteps << '\n'
                << "  AMR cycles/changed   : " << totalAdaptationCycles
                << " / " << totalMeshChangingCycles << '\n'
                << "  migrated leaves      : " << totalMigratedLeaves << '\n'
                << "  final leaves         : " << state.numGlobalLeaves()
                << " (mortars " << state.numGlobalMortars() << ")\n"
                << "  max conservation drift: " << conservationDrift
                << '\n';
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[rank " << mpi.rank() << "] " << error.what() << '\n';
    return 1;
  }
}
