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

using Equation =
    dgsem::PressureEquilibriumMulticomponentEulerEquation2D;
using ThetaInterfaceSpeed =
    dgsem::PressureEquilibriumThetaInterfaceSpeed2D;

constexpr double kXMinimum = 0.0;
constexpr double kXMaximum = 0.325;
constexpr double kYMinimum = 0.0;
constexpr double kYMaximum = 0.089;
constexpr double kBubbleCenterX = 0.175;
constexpr double kBubbleCenterY = 0.0445;
constexpr double kBubbleRadius = 0.025;
constexpr double kShockX = 0.225;

constexpr double kAirGamma = 1.4;
constexpr double kHeliumGamma = 5.0 / 3.0;
constexpr double kAirGasConstant = 287.0;
constexpr double kHeliumGasConstant = 2077.0;
constexpr double kShockMach = 1.22;
constexpr double kPreShockAirDensity = 1.29;
constexpr double kPreShockPressure = 100000.0;

struct PrimitiveState {
  double density = 0.0;
  double velocityX = 0.0;
  double velocityY = 0.0;
  double pressure = 0.0;
};

enum class VolumeForm {
  kStandard,
  kFluxDifferencing,
};

const char* volumeFormName(VolumeForm form) {
  switch (form) {
    case VolumeForm::kStandard:
      return "standard";
    case VolumeForm::kFluxDifferencing:
      return "flux-differencing";
  }
  throw std::invalid_argument("Unsupported volume-integral form.");
}

const char* thetaVolumeFormName(VolumeForm form) {
  return form == VolumeForm::kStandard
             ? "standard-advective"
             : "flux-differencing-split";
}

const char* volumeFluxName(VolumeForm form) {
  return form == VolumeForm::kStandard
             ? "physical-nodal-flux"
             : "pressure-equilibrium-split";
}

VolumeForm parseVolumeForm(const std::string& value) {
  if (value == "standard") {
    return VolumeForm::kStandard;
  }
  if (value == "flux-differencing") {
    return VolumeForm::kFluxDifferencing;
  }
  throw std::invalid_argument(
      "--volume-integral requires standard or flux-differencing.");
}

const char* thetaInterfaceSpeedName(ThetaInterfaceSpeed speed) {
  switch (speed) {
    case ThetaInterfaceSpeed::kArithmeticMean:
      return "arithmetic-mean";
    case ThetaInterfaceSpeed::kHLLCContact:
      return "hllc-contact";
  }
  throw std::invalid_argument("Unsupported theta interface speed.");
}

ThetaInterfaceSpeed parseThetaInterfaceSpeed(const std::string& value) {
  if (value == "arithmetic-mean") {
    return ThetaInterfaceSpeed::kArithmeticMean;
  }
  if (value == "hllc-contact") {
    return ThetaInterfaceSpeed::kHLLCContact;
  }
  throw std::invalid_argument(
      "--theta-interface-speed requires arithmetic-mean or hllc-contact.");
}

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
  double cfl = 0.2;
  double endTime = 674.0e-6;
  double partialDensityFloor = 0.0;
  double densityFloor = 1.0e-12;
  double pressureFloor = 1.0e-8;
  double thetaFloor = 1.0e-10;
  VolumeForm volumeForm = VolumeForm::kStandard;
  ThetaInterfaceSpeed thetaInterfaceSpeed =
      ThetaInterfaceSpeed::kArithmeticMean;
  bool dynamicLoadBalancing = false;
  bool writeOutput = true;
  bool requireAmr = false;
  std::vector<double> saveTimes = {
      32.0e-6, 62.0e-6, 102.0e-6,
      240.0e-6, 427.0e-6, 674.0e-6};
  std::filesystem::path outputDirectory =
      "output/pressure_equilibrium_helium_bubble_amr_mpi";
  std::filesystem::path checkpoint;
  std::filesystem::path restart;
};

double parseDouble(const std::string& text, const char* option) {
  std::size_t consumed = 0;
  const double value = std::stod(text, &consumed);
  if (consumed != text.size() || !std::isfinite(value)) {
    throw std::invalid_argument(
        std::string(option) + " requires a finite number.");
  }
  return value;
}

int parseInteger(const std::string& text, const char* option) {
  std::size_t consumed = 0;
  const int value = std::stoi(text, &consumed);
  if (consumed != text.size()) {
    throw std::invalid_argument(
        std::string(option) + " requires an integer.");
  }
  return value;
}

std::vector<double> parseMicrosecondList(const std::string& text) {
  std::vector<double> times;
  std::istringstream input(text);
  std::string token;
  while (std::getline(input, token, ',')) {
    if (token.empty()) {
      throw std::invalid_argument(
          "--save-times-us requires comma-separated values.");
    }
    times.push_back(parseDouble(token, "--save-times-us") * 1.0e-6);
  }
  if (times.empty()) {
    throw std::invalid_argument("--save-times-us cannot be empty.");
  }
  return times;
}

void printUsage(const char* executable) {
  std::cout
      << "Usage: " << executable << " [options]\n"
      << "Pressure-equilibrium air/pure-helium shock-bubble interaction "
         "with a sharp material interface, DGSEM, HG/FV, quadtree AMR, "
         "MPI, positivity limiting, and SSPRK3. SI units are used.\n\n"
      << "  --root-nx N --root-ny N      Root mesh (156 x 44)\n"
      << "  --degree N                   DG degree (3)\n"
      << "  --initial-level N            Initial AMR level (0)\n"
      << "  --medium-level N             Intermediate AMR level (1)\n"
      << "  --max-level N                Maximum AMR level (1)\n"
      << "  --medium-threshold X         AMR medium threshold (0.02)\n"
      << "  --max-threshold X            AMR maximum threshold (0.10)\n"
      << "  --medium-coarsen X           AMR medium coarsening (0.01)\n"
      << "  --max-coarsen X              AMR maximum coarsening (0.05)\n"
      << "  --amr-interval N             Adapt every N steps (5)\n"
      << "  --coarsening-delay N         Coarsening delay (3)\n"
      << "  --cfl X                      Hyperbolic CFL (0.2)\n"
      << "  --volume-integral FORM       standard (default) or "
         "flux-differencing\n"
      << "  --theta-interface-speed FORM arithmetic-mean (default) or "
         "hllc-contact\n"
      << "  --t-end X                    End time in seconds (674e-6)\n"
      << "  --save-times-us LIST         Output times in microseconds\n"
      << "  --density-floor X            Total density floor in kg/m^3 (1e-12)\n"
      << "  --pressure-floor X           Pressure floor in Pa (1e-8)\n"
      << "  --theta-floor X              Theta floor (1e-10)\n"
      << "  --analysis-interval N        Log interval (100)\n"
      << "  --dynamic-load-balancing     Enable AMR Morton repartition/migration\n"
      << "  --output-dir PATH            Rank-sharded CSV directory\n"
      << "  --checkpoint PATH            Final collective restart file\n"
      << "  --restart PATH               Resume collective restart\n"
      << "  --no-output                  Disable CSV snapshots\n"
      << "  --require-amr                Require a mesh-changing cycle\n"
      << "  --help                       Show this help\n\n"
      << "The bubble interface is always sharp. There is no interface-width "
         "or trace-species option.\n";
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
      config.mediumThreshold = parseDouble(
          value("--medium-threshold"), "--medium-threshold");
    } else if (argument == "--max-threshold") {
      config.maximumThreshold = parseDouble(
          value("--max-threshold"), "--max-threshold");
    } else if (argument == "--medium-coarsen") {
      config.mediumCoarseningThreshold = parseDouble(
          value("--medium-coarsen"), "--medium-coarsen");
    } else if (argument == "--max-coarsen") {
      config.maximumCoarseningThreshold = parseDouble(
          value("--max-coarsen"), "--max-coarsen");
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
    } else if (argument == "--volume-integral") {
      config.volumeForm =
          parseVolumeForm(value("--volume-integral"));
    } else if (argument == "--theta-interface-speed") {
      config.thetaInterfaceSpeed = parseThetaInterfaceSpeed(
          value("--theta-interface-speed"));
    } else if (argument == "--t-end") {
      config.endTime = parseDouble(value("--t-end"), "--t-end");
    } else if (argument == "--save-times-us") {
      config.saveTimes =
          parseMicrosecondList(value("--save-times-us"));
    } else if (argument == "--pressure-floor") {
      config.pressureFloor = parseDouble(
          value("--pressure-floor"), "--pressure-floor");
    } else if (argument == "--density-floor") {
      config.densityFloor = parseDouble(
          value("--density-floor"), "--density-floor");
    } else if (argument == "--theta-floor") {
      config.thetaFloor =
          parseDouble(value("--theta-floor"), "--theta-floor");
    } else if (argument == "--dynamic-load-balancing") {
      config.dynamicLoadBalancing = true;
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
      config.partialDensityFloor < 0.0 ||
      !(config.densityFloor > 0.0) ||
      !(config.pressureFloor > 0.0) || !(config.thetaFloor > 0.0)) {
    throw std::invalid_argument(
        "Invalid pressure-equilibrium helium-bubble configuration.");
  }
  for (double time : config.saveTimes) {
    if (time < 0.0 || !std::isfinite(time)) {
      throw std::invalid_argument(
          "Save times must be finite and nonnegative.");
    }
  }
  return config;
}

std::filesystem::path volumeFormSidecar(
    const std::filesystem::path& checkpoint) {
  return std::filesystem::path(
      checkpoint.string() + ".volume_form");
}

void validateRestartVolumeForm(const Configuration& config) {
  if (config.restart.empty()) {
    return;
  }
  std::ifstream input(volumeFormSidecar(config.restart));
  if (!input) {
    if (config.volumeForm == VolumeForm::kStandard) {
      return;
    }
    throw std::invalid_argument(
        "A legacy restart without a volume-form sidecar can only be "
        "continued with --volume-integral standard.");
  }
  std::string savedForm;
  std::getline(input, savedForm);
  if (savedForm != volumeFormName(config.volumeForm)) {
    throw std::invalid_argument(
        "Restart volume form does not match --volume-integral; start the "
        "A/B comparison from t=0 instead of switching discretizations.");
  }
  std::string savedThetaSpeed;
  if (!std::getline(input, savedThetaSpeed) || savedThetaSpeed.empty()) {
    savedThetaSpeed = "arithmetic-mean";
  }
  if (savedThetaSpeed !=
      thetaInterfaceSpeedName(config.thetaInterfaceSpeed)) {
    throw std::invalid_argument(
        "Restart theta interface speed does not match "
        "--theta-interface-speed; start the A/B comparison from t=0.");
  }
}

void writeVolumeFormSidecar(
    const std::filesystem::path& checkpoint,
    const Configuration& config) {
  std::ofstream output(volumeFormSidecar(checkpoint));
  if (!output) {
    throw std::runtime_error(
        "Could not write checkpoint volume-form sidecar.");
  }
  output << volumeFormName(config.volumeForm) << '\n'
         << thetaInterfaceSpeedName(config.thetaInterfaceSpeed) << '\n';
}

void writeRunConfiguration(const Configuration& config) {
  std::filesystem::create_directories(config.outputDirectory);
  std::ofstream output(config.outputDirectory / "run_config.csv");
  if (!output) {
    throw std::runtime_error(
        "Could not write pressure-equilibrium run configuration.");
  }
  output << std::setprecision(17)
         << "parameter,value\n"
         << "volume_integral," << volumeFormName(config.volumeForm) << '\n'
         << "volume_flux," << volumeFluxName(config.volumeForm) << '\n'
         << "theta_volume_form," << thetaVolumeFormName(config.volumeForm)
         << '\n'
         << "theta_interface_speed,"
         << thetaInterfaceSpeedName(config.thetaInterfaceSpeed) << '\n'
         << "surface_flux,pressure-equilibrium-hllc\n"
         << "subcell_flux,pressure-equilibrium-hllc\n"
         << "subcell_reconstruction,first-order\n"
         << "root_mesh," << config.rootNx << 'x' << config.rootNy << '\n'
         << "degree," << config.degree << '\n'
         << "initial_level," << config.initialLevel << '\n'
         << "medium_level," << config.mediumLevel << '\n'
         << "maximum_level," << config.maximumLevel << '\n'
         << "cfl," << config.cfl << '\n'
         << "end_time_s," << config.endTime << '\n'
         << "amr_interval," << config.amrInterval << '\n'
         << "coarsening_delay," << config.coarseningDelay << '\n'
         << "medium_threshold," << config.mediumThreshold << '\n'
         << "maximum_threshold," << config.maximumThreshold << '\n'
         << "medium_coarsening_threshold,"
         << config.mediumCoarseningThreshold << '\n'
         << "maximum_coarsening_threshold,"
         << config.maximumCoarseningThreshold << '\n'
         << "loehner_wave_filter," << config.loehnerWaveFilter << '\n'
         << "hg_variable,density-pressure\n"
         << "hg_alpha_max,0.5\n"
         << "hg_alpha_min,0.001\n"
         << "dynamic_load_balancing,"
         << (config.dynamicLoadBalancing ? "on" : "off") << '\n'
         << "interface,sharp\n"
         << "helium,pure\n"
         << "shock_mach," << kShockMach << '\n';
}

double preShockTemperature() {
  return kPreShockPressure /
         (kPreShockAirDensity * kAirGasConstant);
}

double heliumDensity() {
  return kPreShockPressure /
         (kHeliumGasConstant * preShockTemperature());
}

double preShockSoundSpeed() {
  return std::sqrt(
      kAirGamma * kPreShockPressure / kPreShockAirDensity);
}

double incidentShockSpeed() {
  return -kShockMach * preShockSoundSpeed();
}

PrimitiveState postShockPrimitive() {
  const double machSquared = kShockMach * kShockMach;
  const double pressureRatio =
      1.0 + 2.0 * kAirGamma / (kAirGamma + 1.0) *
                (machSquared - 1.0);
  const double densityRatio =
      (kAirGamma + 1.0) * machSquared /
      ((kAirGamma - 1.0) * machSquared + 2.0);
  const double density = kPreShockAirDensity * densityRatio;
  const double velocityX =
      incidentShockSpeed() *
      (1.0 - kPreShockAirDensity / density);
  return {density, velocityX, 0.0,
          kPreShockPressure * pressureRatio};
}

Eigen::Vector2d pureAirPartialDensities(double density) {
  Eigen::Vector2d partialDensities;
  partialDensities << density, 0.0;
  return partialDensities;
}

Eigen::Vector2d pureHeliumPartialDensities() {
  Eigen::Vector2d partialDensities;
  partialDensities << 0.0, heliumDensity();
  return partialDensities;
}

Eigen::VectorXd preShockState(const Equation& equation) {
  return equation.primitiveToConservative(
      0.0, 0.0, kPreShockPressure,
      pureAirPartialDensities(kPreShockAirDensity));
}

Eigen::VectorXd postShockState(const Equation& equation) {
  const PrimitiveState post = postShockPrimitive();
  return equation.primitiveToConservative(
      post.velocityX, post.velocityY, post.pressure,
      pureAirPartialDensities(post.density));
}

Eigen::VectorXd heliumState(const Equation& equation) {
  return equation.primitiveToConservative(
      0.0, 0.0, kPreShockPressure,
      pureHeliumPartialDensities());
}

Eigen::VectorXd initialState(const Equation& equation,
                             double x, double y) {
  if (x >= kShockX) {
    return postShockState(equation);
  }
  const double radius =
      std::hypot(x - kBubbleCenterX, y - kBubbleCenterY);
  return radius <= kBubbleRadius
             ? heliumState(equation)
             : preShockState(equation);
}

dgsem::AdaptiveField2D makeInitialField(
    const dgsem::Mesh2D& rootMesh,
    const dgsem::QuadForest2D& forest,
    const dgsem::OrthonormalLegendre2D& reference,
    const Equation& equation) {
  const dgsem::DGSEMAMRTransfer2D transfer(reference);
  const dgsem::AdaptiveLeafGeometry2D geometry =
      dgsem::buildAdaptiveLeafGeometry2D(
          rootMesh, forest, reference, transfer);
  dgsem::AdaptiveField2D field(
      equation.numVars(), reference.numNodes(), forest);
  for (int element = 0; element < field.numElements(); ++element) {
    for (int node = 0; node < field.numNodesPerElement(); ++node) {
      const Eigen::VectorXd value = initialState(
          equation, geometry.elements().x(node, element),
          geometry.elements().y(node, element));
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
    const Equation& equation, const Configuration& config,
    double time) {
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
      const double density = equation.density(conservative);
      pressure(node, element) = equation.pressure(conservative);
      heliumMassFraction(node, element) =
          equation.partialDensity(conservative, 1) / density;
    }
  }
  Eigen::VectorXd indicator =
      dgsem::computeLoehnerIndicator2D(
          reference, pressure, config.loehnerWaveFilter)
          .cwiseMax(dgsem::computeLoehnerIndicator2D(
              reference, heliumMassFraction,
              config.loehnerWaveFilter));

  if (std::abs(time) <=
      64.0 * std::numeric_limits<double>::epsilon()) {
    const auto& x = state.localMesh().ownedGeometry().x;
    const double tolerance =
        64.0 * std::numeric_limits<double>::epsilon() * kXMaximum;
    for (int element = 0; element < numLocal; ++element) {
      if (x.col(element).minCoeff() <= kShockX + tolerance &&
          x.col(element).maxCoeff() >= kShockX - tolerance) {
        indicator(element) = 1.0;
      }
    }
  }
  return indicator;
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
  name << "pressure_equilibrium_helium_bubble_t"
       << std::setw(6) << std::setfill('0')
       << std::llround(time * 1.0e6) << "us";
  return name.str();
}

void writeSnapshot(
    const std::filesystem::path& directory,
    const dgsem::DistributedAdaptiveAMRState2D& state,
    const Equation& equation,
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::HennemannGassnerShockIndicator2D& shockIndicator,
    const dgsem::PressureEquilibriumHLLCFlux2D& surfaceFlux,
    const Configuration& config, double time, int rank, int size,
    MPI_Comm communicator) {
  if (rank == 0) {
    std::filesystem::create_directories(directory);
  }
#if DGSEM_USE_MPI
  MPI_Barrier(communicator);
#endif

  const Eigen::VectorXd amrIndicator = localAMRIndicator(
      state, reference, equation, config, time);
  const Eigen::VectorXd hgAlpha =
      shockIndicator.computeAlphaDistributedAdaptive(
          reference, state.localMesh().connectivity(), equation,
          state.localSolution(), state.directory(), state.traceExchange());
  const std::size_t globalHllcFallbackCount =
      static_cast<std::size_t>(std::llround(dgsem::mpiAllReduceSum(
          static_cast<double>(surfaceFlux.fallbackCount()), communicator)));

  std::ostringstream rankFile;
  rankFile << snapshotStem(time) << "_rank" << std::setw(5)
           << std::setfill('0') << rank << ".csv";
  std::ofstream output(directory / rankFile.str());
  if (!output) {
    throw std::runtime_error(
        "Could not open pressure-equilibrium snapshot CSV.");
  }
  output << std::setprecision(17)
         << "time_s,mesh_revision,rank,global_leaf,local_leaf,root_id,"
            "morton_path,level,node,x_m,y_m,rho_kg_m3,u_m_s,v_m_s,"
            "p_theta_pa,p_eos_pa,p_mismatch_pa,rho_air_kg_m3,"
            "rho_he_kg_m3,Y_he,theta,gamma_mix,T_K,"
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
      output
          << time << ',' << state.meshRevision() << ',' << rank << ','
          << leaf.globalLeafIndex << ',' << local << ','
          << leaf.cell.rootId() << ',' << leaf.cell.mortonPath() << ','
          << leaf.cell.level() << ',' << node << ','
          << state.localMesh().ownedGeometry().x(node, local) << ','
          << state.localMesh().ownedGeometry().y(node, local) << ','
          << density << ',' << equation.velocityX(conservative) << ','
          << equation.velocityY(conservative) << ','
          << equation.pressure(conservative) << ','
          << equation.equationOfStatePressure(conservative) << ','
          << equation.pressureClosureMismatch(conservative) << ','
          << rhoAir << ',' << rhoHelium << ',' << rhoHelium / density << ','
          << equation.theta(conservative) << ','
          << equation.mixtureGamma(conservative) << ','
          << equation.temperature(conservative) << ','
          << amrIndicator(local) << ',' << hgAlpha(local) << '\n';
    }
  }
  output.close();
  if (!output) {
    throw std::runtime_error(
        "Failed while writing pressure-equilibrium snapshot CSV.");
  }

  const int localLeaves = state.directory().numLocalLeaves();
  std::vector<int> counts(rank == 0 ? static_cast<std::size_t>(size) : 0);
#if DGSEM_USE_MPI
  MPI_Gather(&localLeaves, 1, MPI_INT,
             rank == 0 ? counts.data() : nullptr, 1, MPI_INT,
             0, communicator);
#else
  counts = {localLeaves};
#endif
  if (rank == 0) {
    std::ofstream manifest(
        directory / (snapshotStem(time) + "_manifest.csv"));
    if (!manifest) {
      throw std::runtime_error(
          "Could not open pressure-equilibrium manifest.");
    }
    manifest << "time_s," << std::setprecision(17) << time << '\n'
             << "global_leaves," << state.numGlobalLeaves() << '\n'
             << "global_mortars," << state.numGlobalMortars() << '\n'
             << "mesh_revision," << state.meshRevision() << '\n'
             << "degree," << config.degree << '\n'
             << "root_mesh," << config.rootNx << 'x' << config.rootNy
             << '\n'
             << "interface,sharp\n"
             << "helium,pure\n"
             << "shock_mach," << kShockMach << '\n'
             << "volume_integral," << volumeFormName(config.volumeForm)
             << '\n'
             << "volume_flux," << volumeFluxName(config.volumeForm) << '\n'
             << "theta_volume_form,"
             << thetaVolumeFormName(config.volumeForm) << '\n'
             << "theta_interface_speed,"
             << thetaInterfaceSpeedName(config.thetaInterfaceSpeed) << '\n'
             << "surface_flux,pressure-equilibrium-hllc\n"
             << "subcell_flux,pressure-equilibrium-hllc\n"
             << "subcell_reconstruction,first-order\n"
             << "hg_variable,density-pressure\n"
             << "hg_alpha_max,0.5\n"
             << "hg_alpha_min,0.001\n"
             << "hllc_fallback_count," << globalHllcFallbackCount << '\n'
             << "rank,owned_leaves,file\n";
    for (int owner = 0; owner < size; ++owner) {
      std::ostringstream file;
      file << snapshotStem(time) << "_rank" << std::setw(5)
           << std::setfill('0') << owner << ".csv";
      manifest << owner << ','
               << counts[static_cast<std::size_t>(owner)] << ','
               << file.str() << '\n';
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  try {
    const Configuration config = parseArguments(argc, argv, mpi.rank());
    validateRestartVolumeForm(config);
    if (config.writeOutput && mpi.isRoot()) {
      writeRunConfiguration(config);
    }
    const dgsem::OrthonormalLegendre2D reference(config.degree);
    const dgsem::CartesianQuadMesh2D rootMesh(
        kXMinimum, kXMaximum, kYMinimum, kYMaximum,
        config.rootNx, config.rootNy, reference);

    Eigen::Vector2d gammas;
    gammas << kAirGamma, kHeliumGamma;
    Eigen::Vector2d gasConstants;
    gasConstants << kAirGasConstant, kHeliumGasConstant;
    auto equation = std::make_shared<Equation>(
        gammas, gasConstants, config.thetaInterfaceSpeed);
    auto surfaceFlux =
        std::make_shared<dgsem::PressureEquilibriumHLLCFlux2D>();

    auto boundaries =
        std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    auto slipWall =
        std::make_shared<dgsem::PressureEquilibriumSlipWallBoundary2D>();
    boundaries
        ->registerBoundary(
            "left",
            std::make_shared<
                dgsem::PressureEquilibriumCharacteristicFarfieldBoundary2D>(
                preShockState(*equation)))
        .registerBoundary(
            "right",
            std::make_shared<
                dgsem::PressureEquilibriumFixedStateBoundary2D>(
                postShockState(*equation)))
        .registerBoundary("bottom", slipWall)
        .registerBoundary("top", slipWall);

    const dgsem::HennemannGassnerShockIndicator2D shockIndicator(
        0.5, 0.001, true,
        dgsem::HennemannGassnerVariable2D::kDensityPressure);
    std::shared_ptr<dgsem::VolumeIntegral2D> highOrderVolume;
    dgsem::PressureEquilibriumThetaVolumeForm2D thetaVolumeForm;
    if (config.volumeForm == VolumeForm::kStandard) {
      highOrderVolume =
          std::make_shared<dgsem::StandardVolumeIntegral2D>();
      thetaVolumeForm =
          dgsem::PressureEquilibriumThetaVolumeForm2D::kStandardAdvective;
    } else {
      highOrderVolume =
          std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
              std::make_shared<
                  dgsem::PressureEquilibriumSplitVolumeFlux2D>());
      thetaVolumeForm =
          dgsem::PressureEquilibriumThetaVolumeForm2D::
              kFluxDifferencingSplit;
    }
    auto conservativeHG =
        std::make_shared<dgsem::VolumeIntegralShockCapturingHG2D>(
            shockIndicator, highOrderVolume, surfaceFlux,
            highOrderVolume,
            dgsem::SubcellFiniteVolumeReconstruction2D::kFirstOrder);
    auto volumeIntegral =
        std::make_shared<dgsem::PressureEquilibriumVolumeIntegral2D>(
            conservativeHG, thetaVolumeForm);
    dgsem::AdaptiveDGSpatialOperator2D spatial(
        reference, equation, surfaceFlux, boundaries, volumeIntegral);

    dgsem::AMRConfig2D amrConfig;
    amrConfig.minLevel = config.initialLevel;
    amrConfig.maxLevel = config.maximumLevel;
    amrConfig.interval = config.amrInterval;
    amrConfig.coarseningDelay = config.coarseningDelay;
    amrConfig.adaptInitialCondition = true;
    amrConfig.adaptInitialConditionOnlyRefine = true;
    amrConfig.dynamicLoadBalancing = config.dynamicLoadBalancing;
    auto positivity = std::make_shared<
        dgsem::DistributedAdaptivePressureEquilibriumPositivityHook2D>(
        config.partialDensityFloor, config.pressureFloor,
        config.thetaFloor, config.densityFloor);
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
          decisions.reserve(static_cast<std::size_t>(
              state.directory().numLocalLeaves()));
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
          rootMesh, forest, reference, *equation);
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
      const PrimitiveState post = postShockPrimitive();
      const double finestDx =
          rootMesh.dx() / std::ldexp(1.0, config.maximumLevel);
      const double finestDy =
          rootMesh.dy() / std::ldexp(1.0, config.maximumLevel);
      const double impactTime =
          (kShockX - (kBubbleCenterX + kBubbleRadius)) /
          std::abs(incidentShockSpeed());
      std::cout << std::setprecision(12)
                << "Pressure-equilibrium pure-helium shock-bubble AMR/MPI\n"
                << "  state              : (rho*u,rho*v,rho*E,rho_air,"
                   "rho_He,theta)\n"
                << "  domain [m]         : [0,0.325] x [0,0.089]\n"
                << "  root mesh / degree : " << config.rootNx << " x "
                << config.rootNy << " / " << config.degree << '\n'
                << "  AMR levels         : " << config.initialLevel << " / "
                << config.mediumLevel << " / " << config.maximumLevel
                << '\n'
                << "  finest D/dx,D/dy   : "
                << 2.0 * kBubbleRadius / finestDx << ", "
                << 2.0 * kBubbleRadius / finestDy << '\n'
                << "  interface          : sharp, exact zero absent species\n"
                << "  helium rho [kg/m3] : " << heliumDensity() << '\n'
                << "  pre-shock T [K]    : " << preShockTemperature() << '\n'
                << "  shock speed [m/s]  : " << incidentShockSpeed() << '\n'
                << "  post rho,u,p       : " << post.density << ", "
                << post.velocityX << ", " << post.pressure << '\n'
                << "  impact time [us]   : " << impactTime * 1.0e6 << '\n'
                << "  ranks / CFL        : " << mpi.size() << " / "
                << config.cfl << '\n'
                << "  volume integral    : "
                << volumeFormName(config.volumeForm) << '\n'
                << "  volume flux        : "
                << volumeFluxName(config.volumeForm) << '\n'
                << "  theta volume form  : "
                << thetaVolumeFormName(config.volumeForm) << '\n'
                << "  theta face speed   : "
                << thetaInterfaceSpeedName(config.thetaInterfaceSpeed) << '\n'
                << "  rho/p/theta floors : " << config.densityFloor
                << " / " << config.pressureFloor << " / "
                << config.thetaFloor << '\n'
                << "  dynamic load balance: "
                << (config.dynamicLoadBalancing ? "on" : "off")
                << '\n';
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
          const bool report =
              observation.initialState || observation.finalState ||
              (observation.acceptedSteps > 0 &&
               observation.acceptedSteps %
                       static_cast<std::size_t>(config.analysisInterval) ==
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
              state, currentTime, targetTime, config.cfl,
              controller, observer, solveStart);
      currentTime = statistics.finalTime;
      lastStepSize = statistics.lastAcceptedStepSize;
      totalAcceptedSteps += statistics.acceptedSteps;
      totalAdaptationCycles += statistics.controllerEvaluations;
      totalMeshChangingCycles +=
          statistics.meshChangingAdaptationCycles;
      totalMigratedLeaves += statistics.totalMigratedLeaves;
      solveStart.acceptedSteps = statistics.acceptedStepsAtEnd;
      solveStart.runInitialConditionAdaptation = false;
      solveStart.coarseningDelayHistory =
          statistics.coarseningDelayHistory;
      if (config.writeOutput) {
        writeSnapshot(
            config.outputDirectory, state, *equation, reference,
            shockIndicator, *surfaceFlux, config, currentTime, mpi.rank(),
            mpi.size(), mpi.communicator());
      }
    }

    if (config.requireAmr && totalMeshChangingCycles == 0) {
      throw std::runtime_error(
          "--require-amr: no mesh-changing cycle occurred.");
    }

    const dgsem::AdaptiveConservationAnalysis2D finalAnalysis =
        dgsem::analyzeDistributedAdaptiveState2D(
            solver.spatialOperator(), state.localSolution(),
            state.localMesh().ownedGeometry(), state.directory(),
            mpi.communicator());
    const Eigen::VectorXd drift =
        (finalAnalysis.conservativeIntegrals -
         initialAnalysis.conservativeIntegrals)
            .cwiseAbs();
    const double conservativeBlockDrift =
        drift.head(equation->thetaIndex()).maxCoeff();
    const double thetaIntegralChange = drift(equation->thetaIndex());

    if (!config.checkpoint.empty()) {
      if (mpi.isRoot() && config.checkpoint.has_parent_path()) {
        std::filesystem::create_directories(
            config.checkpoint.parent_path());
      }
#if DGSEM_USE_MPI
      MPI_Barrier(mpi.communicator());
#endif
      dgsem::DistributedAMRRestartMetadata2D metadata;
      metadata.time = currentTime;
      metadata.stepSize = lastStepSize;
      metadata.acceptedSteps = solveStart.acceptedSteps;
      metadata.coarseningDelayHistory =
          solveStart.coarseningDelayHistory;
      dgsem::writeDistributedAMRRestart2D(
          config.checkpoint, state, metadata, mpi.communicator());
      if (mpi.isRoot()) {
        writeVolumeFormSidecar(config.checkpoint, config);
      }
    }

    const std::size_t globalHllcFallbackCount =
        static_cast<std::size_t>(std::llround(dgsem::mpiAllReduceSum(
            static_cast<double>(surfaceFlux->fallbackCount()),
            mpi.communicator())));
    if (mpi.isRoot()) {
      std::cout << "Pressure-equilibrium helium-bubble run complete\n"
                << "  final time [us]          : "
                << std::setprecision(12) << currentTime * 1.0e6 << '\n'
                << "  accepted steps           : "
                << totalAcceptedSteps << '\n'
                << "  AMR cycles/changed       : "
                << totalAdaptationCycles << " / "
                << totalMeshChangingCycles << '\n'
                << "  migrated leaves          : "
                << totalMigratedLeaves << '\n'
                << "  final leaves/mortars     : "
                << state.numGlobalLeaves() << " / "
                << state.numGlobalMortars() << '\n'
                << "  HLLC fallback count      : "
                << globalHllcFallbackCount << '\n'
                << "  raw conservative change  : "
                << conservativeBlockDrift << '\n'
                << "  theta integral change    : "
                << thetaIntegralChange
                << " (theta is nonconservative)\n";
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[rank " << mpi.rank() << "] "
              << error.what() << '\n';
    return 1;
  }
}
