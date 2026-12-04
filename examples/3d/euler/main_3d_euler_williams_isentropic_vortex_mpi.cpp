#include "dgsem3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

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
#include <vector>

namespace {

constexpr int kNumVariables = 5;
constexpr double kGamma = 1.4;
constexpr double kDensity0 = 1.0;
constexpr double kPressure0 = 1.0 / kGamma;
constexpr double kDefaultVortexStrength = 0.4;
constexpr double kVortexRadius = 1.0;
constexpr double kLeft = -10.0;
constexpr double kRight = 10.0;
constexpr double kDefaultEndTime = 20.0;
constexpr double kDefaultBaseCfl = 0.15;
const Eigen::Vector3d kVelocity0(1.0, 1.0, 1.0);
const Eigen::Vector3d kCenter0(0.0, 0.0, 0.0);
const Eigen::Vector3d kOrientation(0.0, 0.0, 1.0);

enum class VolumeForm { kStandard, kRanocha };

struct Config {
  int degree = 3;
  std::vector<int> meshSizes{16, 32};
  double endTime = kDefaultEndTime;
  double baseCfl = kDefaultBaseCfl;
  double vortexStrength = kDefaultVortexStrength;
  long long analysisInterval = 1000;
  VolumeForm volumeForm = VolumeForm::kStandard;
  bool writeVtk = false;
  bool showHelp = false;
  std::filesystem::path outputDirectory =
      "docs/results/3d/euler/williams_isentropic_vortex_mpi";
  std::filesystem::path csvPath;
};

struct ExactState {
  dgsem::EulerState3D conservative = dgsem::EulerState3D::Zero();
  double vortexAmplitude = 0.0;
};

struct ErrorDiagnostics {
  double energyRmsL2 = 0.0;
  double energyLinf = 0.0;
  double densityRmsL2 = 0.0;
  double densityLinf = 0.0;
};

struct FlowDiagnostics {
  double minimumDensity = std::numeric_limits<double>::infinity();
  double maximumDensity = -std::numeric_limits<double>::infinity();
  double minimumPressure = std::numeric_limits<double>::infinity();
  double maximumPressure = -std::numeric_limits<double>::infinity();
  double entropyLinfError = 0.0;
};

struct AnalysisRow {
  long long step = 0;
  double time = 0.0;
  double wallTimeSeconds = 0.0;
  ErrorDiagnostics errors;
  FlowDiagnostics flow;
  std::array<double, kNumVariables> conservedChanges{};
};

struct CaseResult {
  int numElements1D = 0;
  long long numElements = 0;
  long long degreesOfFreedom = 0;
  double meshSize = 0.0;
  double effectiveCfl = 0.0;
  double minimumJacobian = 0.0;
  double maximumJacobian = 0.0;
  double metricResidual = 0.0;
  double energyRmsL2ObservedOrder =
      std::numeric_limits<double>::quiet_NaN();
  double energyLinfObservedOrder =
      std::numeric_limits<double>::quiet_NaN();
  double densityRmsL2ObservedOrder =
      std::numeric_limits<double>::quiet_NaN();
  double densityLinfObservedOrder =
      std::numeric_limits<double>::quiet_NaN();
  AnalysisRow final;
};

double parseFinitePositiveDouble(const std::string& value,
                                 const char* option) {
  std::size_t consumed = 0;
  const double parsed = std::stod(value, &consumed);
  if (consumed != value.size() || !std::isfinite(parsed) ||
      !(parsed > 0.0)) {
    throw std::invalid_argument(std::string(option) +
                                " requires a finite positive value.");
  }
  return parsed;
}

long long parsePositiveInteger(const std::string& value,
                               const char* option) {
  std::size_t consumed = 0;
  const long long parsed = std::stoll(value, &consumed);
  if (consumed != value.size() || parsed < 1) {
    throw std::invalid_argument(std::string(option) +
                                " requires a positive integer.");
  }
  return parsed;
}

std::vector<int> parsePositiveIntegerList(const std::string& input,
                                          const char* option) {
  std::vector<int> values;
  std::istringstream stream(input);
  std::string token;
  while (std::getline(stream, token, ',')) {
    if (token.empty()) {
      throw std::invalid_argument(std::string(option) +
                                  " contains an empty entry.");
    }
    values.push_back(
        static_cast<int>(parsePositiveInteger(token, option)));
  }
  if (values.size() < 2) {
    throw std::invalid_argument(std::string(option) +
                                " requires at least two mesh sizes.");
  }
  std::sort(values.begin(), values.end());
  if (std::adjacent_find(values.begin(), values.end()) != values.end()) {
    throw std::invalid_argument(std::string(option) +
                                " contains duplicate mesh sizes.");
  }
  return values;
}

std::string joinIntegerList(const std::vector<int>& values) {
  std::ostringstream out;
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index > 0) {
      out << ',';
    }
    out << values[index];
  }
  return out.str();
}

std::string requireOptionValue(int argc, char** argv, int& index,
                               const char* option) {
  if (index + 1 >= argc) {
    throw std::invalid_argument(std::string(option) +
                                " requires a value.");
  }
  return argv[++index];
}

Config parseConfig(int argc, char** argv) {
  Config config;
  for (int index = 1; index < argc; ++index) {
    const std::string option = argv[index];
    if (option == "--degree") {
      config.degree = static_cast<int>(parsePositiveInteger(
          requireOptionValue(argc, argv, index, "--degree"),
          "--degree"));
    } else if (option == "--elements") {
      config.meshSizes = parsePositiveIntegerList(
          requireOptionValue(argc, argv, index, "--elements"),
          "--elements");
    } else if (option == "--t-end") {
      config.endTime = parseFinitePositiveDouble(
          requireOptionValue(argc, argv, index, "--t-end"),
          "--t-end");
    } else if (option == "--base-cfl") {
      config.baseCfl = parseFinitePositiveDouble(
          requireOptionValue(argc, argv, index, "--base-cfl"),
          "--base-cfl");
    } else if (option == "--vortex-strength") {
      config.vortexStrength = parseFinitePositiveDouble(
          requireOptionValue(argc, argv, index, "--vortex-strength"),
          "--vortex-strength");
    } else if (option == "--analysis-interval") {
      config.analysisInterval = parsePositiveInteger(
          requireOptionValue(argc, argv, index, "--analysis-interval"),
          "--analysis-interval");
    } else if (option == "--volume-integral") {
      const std::string value =
          requireOptionValue(argc, argv, index, "--volume-integral");
      if (value == "standard") {
        config.volumeForm = VolumeForm::kStandard;
      } else if (value == "ranocha") {
        config.volumeForm = VolumeForm::kRanocha;
      } else {
        throw std::invalid_argument(
            "--volume-integral must be 'standard' or 'ranocha'.");
      }
    } else if (option == "--output-dir") {
      config.outputDirectory =
          requireOptionValue(argc, argv, index, "--output-dir");
    } else if (option == "--csv") {
      config.csvPath = requireOptionValue(argc, argv, index, "--csv");
    } else if (option == "--vtk") {
      config.writeVtk = true;
    } else if (option == "--no-vtk") {
      config.writeVtk = false;
    } else if (option == "--help" || option == "-h") {
      config.showHelp = true;
    } else {
      throw std::invalid_argument("Unknown option: " + option);
    }
  }

  if (config.degree < 1 || config.degree > 12) {
    throw std::invalid_argument("--degree must lie in [1, 12].");
  }
  const double maximumAdmissibleStrength =
      std::sqrt(2.0 / ((kGamma - 1.0) * std::exp(1.0)));
  if (!(config.vortexStrength < maximumAdmissibleStrength)) {
    std::ostringstream message;
    message << "--vortex-strength must be less than "
            << maximumAdmissibleStrength
            << " so the analytic density and pressure remain positive.";
    throw std::invalid_argument(message.str());
  }
  if (config.csvPath.empty()) {
    config.csvPath = config.outputDirectory /
                     "williams_isentropic_vortex_3d_mpi_convergence.csv";
  }
  return config;
}

void printUsage(std::ostream& out, const char* program) {
  out << "Usage: " << program << " [options]\n"
      << "  --degree N                 polynomial degree (default 3)\n"
      << "  --elements LIST            comma-separated K values "
         "(default 16,32)\n"
      << "  --t-end T                  final time (default 20: one period)\n"
      << "  --base-cfl C               base CFL (default 0.15)\n"
      << "  --vortex-strength S        Pi_max (default 0.4; must be "
         "positive and below the analytic positivity limit)\n"
      << "  --analysis-interval S      diagnostics every S steps "
         "(default 1000)\n"
      << "  --volume-integral MODE     standard or ranocha "
         "(default standard)\n"
      << "  --output-dir PATH          result directory\n"
      << "  --csv PATH                 convergence CSV path\n"
      << "  --vtk                      write initial/final VTU/PVTU\n"
      << "  --no-vtk                   disable VTU/PVTU (default)\n"
      << "  -h, --help                 show this help\n";
}

double periodicDifference(double coordinate, double center) {
  constexpr double length = kRight - kLeft;
  double difference = coordinate - center;
  difference -= length * std::round(difference / length);
  return difference;
}

ExactState exactState(const dgsem::EulerEquation3D& equation,
                      double x, double y, double z, double timeValue,
                      double vortexStrength) {
  // Williams & Jameson (AIAA 2013-2830), equations (72)-(79). The
  // minimum-image displacement supplies the periodic continuation on the
  // cubic domain while preserving the paper's z-aligned vortex tube.
  const Eigen::Vector3d center = kCenter0 + kVelocity0 * timeValue;
  const Eigen::Vector3d displacement(
      periodicDifference(x, center.x()),
      periodicDifference(y, center.y()),
      periodicDifference(z, center.z()));
  const Eigen::Vector3d radiusVector =
      kOrientation.cross(displacement);
  const double scaledRadiusSquared =
      radiusVector.squaredNorm() / (kVortexRadius * kVortexRadius);
  const double vortexAmplitude =
      vortexStrength * std::exp(0.5 * (1.0 - scaledRadiusSquared));
  const double thermodynamicBase =
      1.0 - 0.5 * (kGamma - 1.0) *
                vortexAmplitude * vortexAmplitude;
  if (!(thermodynamicBase > 0.0) ||
      !std::isfinite(thermodynamicBase)) {
    throw std::runtime_error(
        "Williams isentropic vortex produced a non-positive "
        "thermodynamic base.");
  }

  const double soundSpeed0 =
      std::sqrt(kGamma * kPressure0 / kDensity0);
  const double density =
      kDensity0 * std::pow(thermodynamicBase,
                           1.0 / (kGamma - 1.0));
  const double pressure =
      kPressure0 * std::pow(thermodynamicBase,
                            kGamma / (kGamma - 1.0));
  const Eigen::Vector3d velocity =
      kVelocity0 + soundSpeed0 * vortexAmplitude * radiusVector;

  ExactState result;
  result.conservative = equation.primitiveToConservative(
      density, velocity.x(), velocity.y(), velocity.z(), pressure);
  result.vortexAmplitude = vortexAmplitude;
  return result;
}

double accuracyCfl(const Config& config, int numElements1D) {
  const double exponent =
      std::max(0.0,
               (static_cast<double>(config.degree) - 2.0) / 4.0);
  return config.baseCfl *
         std::pow(1.0 / static_cast<double>(numElements1D),
                  exponent);
}

Eigen::MatrixXd nodalToModalMatrix(
    const dgsem::OrthonormalLegendre3D& reference) {
  Eigen::MatrixXd vandermonde(reference.numNodes(), reference.numNodes());
  for (int node = 0; node < reference.numNodes(); ++node) {
    vandermonde.row(node) =
        reference
            .evalBasis(reference.rNodes()(node), reference.sNodes()(node),
                       reference.tNodes()(node))
            .transpose();
  }
  return vandermonde.colPivHouseholderQr().solve(
      Eigen::MatrixXd::Identity(reference.numNodes(),
                                reference.numNodes()));
}

struct AnalysisOperators {
  dgsem::OrthonormalLegendre3D reference;
  Eigen::MatrixXd interpolation;
  Eigen::MatrixXd derivativeR;
  Eigen::MatrixXd derivativeS;
  Eigen::MatrixXd derivativeT;

  explicit AnalysisOperators(
      const dgsem::OrthonormalLegendre3D& solutionReference)
      : reference(2 * solutionReference.degree() + 3),
        interpolation(reference.numNodes(), solutionReference.numNodes()),
        derivativeR(reference.numNodes(), solutionReference.numNodes()),
        derivativeS(reference.numNodes(), solutionReference.numNodes()),
        derivativeT(reference.numNodes(), solutionReference.numNodes()) {
    const Eigen::MatrixXd nodalToModal =
        nodalToModalMatrix(solutionReference);
    for (int node = 0; node < reference.numNodes(); ++node) {
      const double r = reference.rNodes()(node);
      const double s = reference.sNodes()(node);
      const double t = reference.tNodes()(node);
      interpolation.row(node) =
          solutionReference.evalBasis(r, s, t).transpose() * nodalToModal;
      derivativeR.row(node) =
          solutionReference.evalBasisDerivativeR(r, s, t).transpose() *
          nodalToModal;
      derivativeS.row(node) =
          solutionReference.evalBasisDerivativeS(r, s, t).transpose() *
          nodalToModal;
      derivativeT.row(node) =
          solutionReference.evalBasisDerivativeT(r, s, t).transpose() *
          nodalToModal;
    }
  }
};

double determinantAt(int node, const Eigen::VectorXd& xr,
                     const Eigen::VectorXd& xs,
                     const Eigen::VectorXd& xt,
                     const Eigen::VectorXd& yr,
                     const Eigen::VectorXd& ys,
                     const Eigen::VectorXd& yt,
                     const Eigen::VectorXd& zr,
                     const Eigen::VectorXd& zs,
                     const Eigen::VectorXd& zt) {
  return xr(node) * (ys(node) * zt(node) - yt(node) * zs(node)) -
         xs(node) * (yr(node) * zt(node) - yt(node) * zr(node)) +
         xt(node) * (yr(node) * zs(node) - ys(node) * zr(node));
}

ErrorDiagnostics computeGlobalErrors(
    const dgsem::OrthonormalLegendre3D& solutionReference,
    const dgsem::StaticLocalMesh3D& localMesh,
    const dgsem::EulerEquation3D& equation,
    const dgsem::Field3D& numerical, double timeValue,
    double vortexStrength,
    MPI_Comm communicator) {
  const AnalysisOperators analysis(solutionReference);
  const dgsem::Mesh3D& mesh = localMesh.mesh();
  double localEnergyL2Squared = 0.0;
  double localDensityL2Squared = 0.0;
  double localEnergyLinf = 0.0;
  double localDensityLinf = 0.0;
  double localVolume = 0.0;

  for (int element = 0; element < localMesh.numLocalElements(); ++element) {
    const Eigen::VectorXd postX =
        analysis.interpolation * mesh.x().col(element);
    const Eigen::VectorXd postY =
        analysis.interpolation * mesh.y().col(element);
    const Eigen::VectorXd postZ =
        analysis.interpolation * mesh.z().col(element);
    const Eigen::VectorXd postDensity =
        analysis.interpolation *
        numerical.var(dgsem::EulerEquation3D::kDensityIndex).col(element);
    const Eigen::VectorXd postEnergy =
        analysis.interpolation *
        numerical.var(dgsem::EulerEquation3D::kEnergyIndex).col(element);

    const Eigen::VectorXd xr = analysis.derivativeR * mesh.x().col(element);
    const Eigen::VectorXd xs = analysis.derivativeS * mesh.x().col(element);
    const Eigen::VectorXd xt = analysis.derivativeT * mesh.x().col(element);
    const Eigen::VectorXd yr = analysis.derivativeR * mesh.y().col(element);
    const Eigen::VectorXd ys = analysis.derivativeS * mesh.y().col(element);
    const Eigen::VectorXd yt = analysis.derivativeT * mesh.y().col(element);
    const Eigen::VectorXd zr = analysis.derivativeR * mesh.z().col(element);
    const Eigen::VectorXd zs = analysis.derivativeS * mesh.z().col(element);
    const Eigen::VectorXd zt = analysis.derivativeT * mesh.z().col(element);

    for (int node = 0; node < analysis.reference.numNodes(); ++node) {
      const double jacobian = determinantAt(
          node, xr, xs, xt, yr, ys, yt, zr, zs, zt);
      if (!(jacobian > 0.0) || !std::isfinite(jacobian)) {
        throw std::runtime_error(
            "Williams vortex analysis found a non-positive Jacobian.");
      }
      const dgsem::EulerState3D exact =
          exactState(equation, postX(node), postY(node), postZ(node),
                     timeValue, vortexStrength)
              .conservative;
      const double densityError =
          postDensity(node) - exact(dgsem::EulerEquation3D::kDensityIndex);
      const double energyError =
          postEnergy(node) - exact(dgsem::EulerEquation3D::kEnergyIndex);
      const double weight = analysis.reference.weights()(node) * jacobian;
      localDensityL2Squared += weight * densityError * densityError;
      localEnergyL2Squared += weight * energyError * energyError;
      localDensityLinf =
          std::max(localDensityLinf, std::abs(densityError));
      localEnergyLinf =
          std::max(localEnergyLinf, std::abs(energyError));
      localVolume += weight;
    }
  }

  const double globalEnergyL2Squared =
      dgsem::mpiAllReduceSum(localEnergyL2Squared, communicator);
  const double globalDensityL2Squared =
      dgsem::mpiAllReduceSum(localDensityL2Squared, communicator);
  const double globalVolume =
      dgsem::mpiAllReduceSum(localVolume, communicator);
  if (!(globalVolume > 0.0) || !std::isfinite(globalVolume)) {
    throw std::runtime_error(
        "Williams vortex analysis produced an invalid domain volume.");
  }

  ErrorDiagnostics result;
  result.energyRmsL2 = std::sqrt(globalEnergyL2Squared / globalVolume);
  result.energyLinf =
      dgsem::mpiAllReduceMax(localEnergyLinf, communicator);
  result.densityRmsL2 =
      std::sqrt(globalDensityL2Squared / globalVolume);
  result.densityLinf =
      dgsem::mpiAllReduceMax(localDensityLinf, communicator);
  return result;
}

std::array<double, kNumVariables> globalConservedTotals(
    const dgsem::DGSpatialOperator3D& spatial,
    const dgsem::Field3D& state, MPI_Comm communicator) {
  std::array<double, kNumVariables> totals{};
  for (int variable = 0; variable < kNumVariables; ++variable) {
    double local = 0.0;
    for (int element = 0; element < spatial.numElements(); ++element) {
      for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
        local += spatial.reference().weights()(node) *
                 spatial.mesh().jacobians()(node, element) *
                 state.var(variable)(node, element);
      }
    }
    totals[static_cast<std::size_t>(variable)] =
        dgsem::mpiAllReduceSum(local, communicator);
  }
  return totals;
}

FlowDiagnostics computeGlobalFlowDiagnostics(
    const dgsem::EulerEquation3D& equation,
    const dgsem::Field3D& state, MPI_Comm communicator) {
  constexpr double entropyReference = kPressure0;
  FlowDiagnostics local;
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      Eigen::VectorXd conservative(kNumVariables);
      for (int variable = 0; variable < kNumVariables; ++variable) {
        conservative(variable) = state.var(variable)(node, element);
      }
      const double density = equation.density(conservative);
      const double pressure = equation.pressure(conservative);
      if (!(density > 0.0) || !(pressure > 0.0) ||
          !std::isfinite(density) || !std::isfinite(pressure)) {
        throw std::runtime_error(
            "Williams vortex diagnostics require positive finite rho "
            "and p.");
      }
      local.minimumDensity = std::min(local.minimumDensity, density);
      local.maximumDensity = std::max(local.maximumDensity, density);
      local.minimumPressure = std::min(local.minimumPressure, pressure);
      local.maximumPressure = std::max(local.maximumPressure, pressure);
      const double entropyError =
          pressure /
              (entropyReference * std::pow(density, equation.gamma())) -
          1.0;
      local.entropyLinfError =
          std::max(local.entropyLinfError, std::abs(entropyError));
    }
  }

  FlowDiagnostics global;
  global.minimumDensity =
      dgsem::mpiAllReduceMin(local.minimumDensity, communicator);
  global.maximumDensity =
      dgsem::mpiAllReduceMax(local.maximumDensity, communicator);
  global.minimumPressure =
      dgsem::mpiAllReduceMin(local.minimumPressure, communicator);
  global.maximumPressure =
      dgsem::mpiAllReduceMax(local.maximumPressure, communicator);
  global.entropyLinfError =
      dgsem::mpiAllReduceMax(local.entropyLinfError, communicator);
  return global;
}

AnalysisRow analyze(
    long long step, double timeValue, double wallTimeSeconds,
    const dgsem::OrthonormalLegendre3D& reference,
    const dgsem::StaticLocalMesh3D& localMesh,
    const dgsem::DGSpatialOperator3D& spatial,
    const dgsem::EulerEquation3D& equation,
    const dgsem::Field3D& state,
    const std::array<double, kNumVariables>& initialTotals,
    double vortexStrength, MPI_Comm communicator) {
  AnalysisRow row;
  row.step = step;
  row.time = timeValue;
  row.wallTimeSeconds =
      dgsem::mpiAllReduceMax(wallTimeSeconds, communicator);
  row.errors = computeGlobalErrors(reference, localMesh, equation, state,
                                   timeValue, vortexStrength,
                                   communicator);
  row.flow =
      computeGlobalFlowDiagnostics(equation, state, communicator);
  const std::array<double, kNumVariables> totals =
      globalConservedTotals(spatial, state, communicator);
  for (int variable = 0; variable < kNumVariables; ++variable) {
    row.conservedChanges[static_cast<std::size_t>(variable)] =
        totals[static_cast<std::size_t>(variable)] -
        initialTotals[static_cast<std::size_t>(variable)];
  }
  return row;
}

void writeConvergenceCsv(const std::filesystem::path& path,
                         const Config& config, int mpiRanks,
                         const std::vector<CaseResult>& results) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open Williams vortex CSV: " +
                             path.string());
  }
  out << "degree,mpi_ranks,num_elements_x,num_elements_y,"
         "num_elements_z,num_elements,dofs,mesh_size,effective_cfl,"
         "time_steps,end_time,vortex_strength,energy_rms_l2_error,"
         "energy_linf_error,energy_rms_l2_observed_order,"
         "energy_linf_observed_order,density_rms_l2_error,"
         "density_linf_error,density_rms_l2_observed_order,"
         "density_linf_observed_order,expected_order,mass_change,"
         "momentum_x_change,momentum_y_change,momentum_z_change,"
         "total_energy_change,min_density,max_density,min_pressure,"
         "max_pressure,entropy_linf_error,min_jacobian,max_jacobian,"
         "metric_identity_residual,wall_time_seconds,volume_integral\n";
  out << std::setprecision(16);
  for (const CaseResult& result : results) {
    const AnalysisRow& row = result.final;
    out << config.degree << ',' << mpiRanks << ','
        << result.numElements1D << ',' << result.numElements1D << ','
        << result.numElements1D << ',' << result.numElements << ','
        << result.degreesOfFreedom << ',' << result.meshSize << ','
        << result.effectiveCfl << ',' << row.step << ',' << row.time << ','
        << config.vortexStrength << ',' << row.errors.energyRmsL2 << ','
        << row.errors.energyLinf << ','
        << result.energyRmsL2ObservedOrder << ','
        << result.energyLinfObservedOrder << ','
        << row.errors.densityRmsL2 << ',' << row.errors.densityLinf << ','
        << result.densityRmsL2ObservedOrder << ','
        << result.densityLinfObservedOrder << ',' << config.degree + 1
        << ',' << row.conservedChanges[0] << ','
        << row.conservedChanges[1] << ',' << row.conservedChanges[2] << ','
        << row.conservedChanges[3] << ',' << row.conservedChanges[4] << ','
        << row.flow.minimumDensity << ',' << row.flow.maximumDensity << ','
        << row.flow.minimumPressure << ',' << row.flow.maximumPressure
        << ',' << row.flow.entropyLinfError << ','
        << result.minimumJacobian << ',' << result.maximumJacobian << ','
        << result.metricResidual << ',' << row.wallTimeSeconds << ','
        << (config.volumeForm == VolumeForm::kStandard ? "standard"
                                                       : "ranocha")
        << '\n';
  }
}

void printAnalysisRow(std::ostream& out, const Config& config,
                      int mpiRanks, int numElements1D,
                      const AnalysisRow& row) {
  out << "Step " << row.step << ", degree = " << config.degree
      << ", MPI ranks = " << mpiRanks
      << ", Kx = " << numElements1D
      << ", Ky = " << numElements1D
      << ", Kz = " << numElements1D
      << ", time = " << std::fixed
      << std::setprecision(6) << row.time
      << ", energy_rms_l2_error = " << std::scientific
      << std::setprecision(6) << row.errors.energyRmsL2
      << ", energy_linf_error = " << row.errors.energyLinf
      << ", density_rms_l2_error = " << row.errors.densityRmsL2
      << ", density_linf_error = " << row.errors.densityLinf
      << ", rho_range = [" << row.flow.minimumDensity << ", "
      << row.flow.maximumDensity << "]"
      << ", pressure_range = [" << row.flow.minimumPressure << ", "
      << row.flow.maximumPressure << "]"
      << ", entropy_linf_error = " << row.flow.entropyLinfError
      << ", mass_change = " << row.conservedChanges[0]
      << ", momentum_change = [" << row.conservedChanges[1] << ", "
      << row.conservedChanges[2] << ", " << row.conservedChanges[3]
      << "]"
      << ", energy_change = " << row.conservedChanges[4]
      << ", wall_time = " << std::fixed << std::setprecision(3)
      << row.wallTimeSeconds << " s\n";
}

std::shared_ptr<dgsem::VolumeIntegral3D> makeVolumeIntegral(
    VolumeForm form) {
  if (form == VolumeForm::kRanocha) {
    return std::make_shared<dgsem::FluxDifferencingVolumeIntegral3D>(
        std::make_shared<dgsem::EulerRanochaFlux3D>());
  }
  return std::make_shared<dgsem::StandardVolumeIntegral3D>();
}

std::string snapshotBaseName(int degree, int numElements1D,
                             long long step) {
  std::ostringstream name;
  name << "williams_isentropic_vortex_3d_N" << degree << "_K"
       << numElements1D << "_step_" << std::setw(8)
       << std::setfill('0') << step;
  return name.str();
}

dgsem::Field3D makeVisualizationField(
    const dgsem::EulerEquation3D& equation,
    const dgsem::Mesh3D& mesh, const dgsem::Field3D& state,
    double timeValue, double vortexStrength) {
  constexpr int kNumOutputVariables = 11;
  constexpr double entropyReference = kPressure0;
  dgsem::Field3D output(kNumOutputVariables,
                        state.numNodesPerElement(), state.numElements());
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      Eigen::VectorXd conservative(kNumVariables);
      for (int variable = 0; variable < kNumVariables; ++variable) {
        conservative(variable) = state.var(variable)(node, element);
      }
      const dgsem::EulerState3D primitive =
          equation.conservativeToPrimitive(conservative);
      const ExactState exact = exactState(
          equation, mesh.x()(node, element), mesh.y()(node, element),
          mesh.z()(node, element), timeValue, vortexStrength);
      const double density = primitive(0);
      const double pressure = primitive(4);
      output.var(0)(node, element) = density;
      output.var(1)(node, element) = primitive(1);
      output.var(2)(node, element) = primitive(2);
      output.var(3)(node, element) = primitive(3);
      output.var(4)(node, element) = pressure;
      output.var(5)(node, element) =
          conservative(dgsem::EulerEquation3D::kEnergyIndex);
      output.var(6)(node, element) =
          exact.conservative(dgsem::EulerEquation3D::kDensityIndex);
      output.var(7)(node, element) =
          exact.conservative(dgsem::EulerEquation3D::kEnergyIndex);
      output.var(8)(node, element) =
          density - exact.conservative(
                        dgsem::EulerEquation3D::kDensityIndex);
      output.var(9)(node, element) =
          conservative(dgsem::EulerEquation3D::kEnergyIndex) -
          exact.conservative(dgsem::EulerEquation3D::kEnergyIndex);
      output.var(10)(node, element) =
          pressure /
              (entropyReference * std::pow(density, equation.gamma())) -
          1.0;
    }
  }
  return output;
}

void writeSnapshot(const Config& config, int numElements1D,
                   long long step, double timeValue,
                   const dgsem::OrthonormalLegendre3D& reference,
                   const dgsem::StaticLocalMesh3D& localMesh,
                   const dgsem::EulerEquation3D& equation,
                   const dgsem::Field3D& state,
                   MPI_Comm communicator) {
  const dgsem::Field3D visualization = makeVisualizationField(
      equation, localMesh.mesh(), state, timeValue,
      config.vortexStrength);
  dgsem::writeMPIFieldSolutionVtu3D(
      config.outputDirectory,
      snapshotBaseName(config.degree, numElements1D, step), reference,
      localMesh.mesh(), localMesh, visualization,
      {"density", "velocity_x", "velocity_y", "velocity_z",
       "pressure", "total_energy", "exact_density", "exact_energy",
       "density_error", "energy_error", "entropy_error"},
      timeValue, communicator);
}

CaseResult runCase(const Config& config, int numElements1D,
                   const dgsem::MPIEnvironment& mpi) {
  const int numGlobalElements =
      dgsem::CartesianHexMeshGenerator3D::numElements(
          numElements1D, numElements1D, numElements1D);
  if (numGlobalElements < mpi.size()) {
    throw std::invalid_argument(
        "Williams vortex requires at least one hexahedron per MPI rank; "
        "increase the smallest --elements value or reduce MPI ranks.");
  }

  const dgsem::OrthonormalLegendre3D reference(config.degree);
  const dgsem::StaticElementPartition3D partition(
      numElements1D, numElements1D, numElements1D, mpi.rank(), mpi.size());
  if (mpi.isRoot()) {
    const auto grid = partition.processGrid();
    std::cout << "MPI topology: " << grid[0] << " x " << grid[1]
              << " x " << grid[2] << " Cartesian blocks\n";
  }
  const dgsem::StaticLocalMesh3D localMesh =
      dgsem::buildStaticLocalCartesianMesh3D(
          kLeft, kRight, kLeft, kRight, kLeft, kRight,
          numElements1D, numElements1D, numElements1D, reference,
          partition, dgsem::CartesianPeriodicFaces3D{true, true, true});
  const dgsem::MPIInterfaceExchangeCache3D exchangeCache(
      localMesh, reference, mpi.communicator());

  auto equation = std::make_shared<dgsem::EulerEquation3D>(kGamma);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  auto volumeIntegral = makeVolumeIntegral(config.volumeForm);
  dgsem::DGSpatialOperator3D spatial(
      reference, localMesh.meshPtr(), equation, surfaceFlux, boundary,
      volumeIntegral);
  auto integrator =
      std::make_shared<dgsem::CarpenterKennedy2N54Integrator3D>();
  dgsem::DGSolver3D solver(spatial, integrator);

  dgsem::Field3D numerical = spatial.sample(
      [&equation, &config](double x, double y, double z) {
        return exactState(*equation, x, y, z, 0.0,
                          config.vortexStrength)
            .conservative;
      });
  const std::array<double, kNumVariables> initialTotals =
      globalConservedTotals(spatial, numerical, mpi.communicator());

  CaseResult result;
  result.numElements1D = numElements1D;
  result.numElements = numGlobalElements;
  const long long nodes1D = reference.numNodes1D();
  result.degreesOfFreedom =
      static_cast<long long>(numGlobalElements) * nodes1D * nodes1D *
      nodes1D * kNumVariables;
  result.meshSize =
      (kRight - kLeft) / static_cast<double>(numElements1D);
  result.effectiveCfl = accuracyCfl(config, numElements1D);
  result.minimumJacobian = dgsem::mpiAllReduceMin(
      localMesh.mesh().jacobians().minCoeff(), mpi.communicator());
  result.maximumJacobian = dgsem::mpiAllReduceMax(
      localMesh.mesh().jacobians().maxCoeff(), mpi.communicator());
  result.metricResidual = dgsem::mpiAllReduceMax(
      dgsem::maxDiscreteMetricIdentityResidual3D(reference,
                                                 localMesh.mesh()),
      mpi.communicator());

  if (mpi.isRoot()) {
    std::cout << "Starting degree " << config.degree
              << ", Kx = " << numElements1D
              << ", Ky = " << numElements1D
              << ", Kz = " << numElements1D << '\n';
  }

  if (config.writeVtk) {
    writeSnapshot(config, numElements1D, 0, 0.0, reference, localMesh,
                  *equation, numerical, mpi.communicator());
    if (mpi.isRoot()) {
      std::cout << "Initial PVTU : "
                << dgsem::mpiPvtuPath3D(
                       config.outputDirectory,
                       snapshotBaseName(config.degree, numElements1D, 0))
                << '\n';
    }
  }

  long long step = 0;
  double timeValue = 0.0;
  const auto start = std::chrono::steady_clock::now();
  while (timeValue < config.endTime) {
    const double estimate = solver.estimateGlobalHyperbolicDt(
        numerical, result.effectiveCfl, mpi.communicator());
    const double timeStep =
        std::min(estimate, config.endTime - timeValue);
    if (!std::isfinite(timeStep) || !(timeStep > 0.0)) {
      throw std::runtime_error(
          "Williams vortex CFL estimate is not usable.");
    }
    solver.advanceOneStepHyperbolicWithMPIInterfaceFaces(
        numerical, timeValue, timeStep, localMesh, exchangeCache);
    timeValue += timeStep;
    ++step;

    if (step % config.analysisInterval == 0 ||
        timeValue >= config.endTime) {
      const double localWallTime = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - start).count();
      result.final = analyze(
          step, timeValue, localWallTime, reference, localMesh, spatial,
          *equation, numerical, initialTotals, config.vortexStrength,
          mpi.communicator());
      if (mpi.isRoot() && timeValue < config.endTime) {
        printAnalysisRow(std::cout, config, mpi.size(), numElements1D,
                         result.final);
      }
    }
  }

  if (config.writeVtk) {
    writeSnapshot(config, numElements1D, step, timeValue, reference,
                  localMesh, *equation, numerical, mpi.communicator());
    if (mpi.isRoot()) {
      std::cout << "Final PVTU   : "
                << dgsem::mpiPvtuPath3D(
                       config.outputDirectory,
                       snapshotBaseName(config.degree, numElements1D,
                                        step))
                << '\n';
    }
  }
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  const Config config = parseConfig(argc, argv);
  if (config.showHelp) {
    if (mpi.isRoot()) {
      printUsage(std::cout, argv[0]);
    }
    return 0;
  }

  if (mpi.isRoot()) {
    std::filesystem::create_directories(config.outputDirectory);
    if (!config.csvPath.parent_path().empty()) {
      std::filesystem::create_directories(config.csvPath.parent_path());
    }
  }
#if DGSEM_USE_MPI
  MPI_Barrier(mpi.communicator());
#endif

  auto equation = std::make_shared<dgsem::EulerEquation3D>(kGamma);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux3D>();
  auto volumeIntegral = makeVolumeIntegral(config.volumeForm);
  auto integrator =
      std::make_shared<dgsem::CarpenterKennedy2N54Integrator3D>();
  if (mpi.isRoot()) {
    std::cout
        << "DGSEM 3D Williams-Jameson isentropic vortex MPI "
           "convergence study\n"
        << "Reference    : AIAA 2013-2830, Propagation of an "
           "Isentropic Vortex\n"
        << "Equation     : " << equation->name() << '\n'
        << "Surface flux : " << surfaceFlux->name() << '\n'
        << "Volume form  : " << volumeIntegral->name()
        << (config.volumeForm == VolumeForm::kStandard
                ? " (collocated nodal DG; paper-like aliasing test)\n"
                : " (entropy-conservative split form comparison)\n")
        << "Boundary     : Periodic\n"
        << "Domain       : [-10, 10] x [-10, 10] x [-10, 10]\n"
        << "Geometry     : Cartesian tensor-product LGL hexahedra\n"
        << "Paper mesh   : N_tilde^3 hexahedra split into 6 N_tilde^3 "
           "tetrahedra\n"
        << "This mesh    : K^3 hexahedra; K = N_tilde (no tetrahedral "
           "split)\n"
        << "Integrator   : " << integrator->name() << " (order 4)\n"
        << "MPI ranks    : " << mpi.size() << '\n'
        << "Degree       : " << config.degree << '\n'
        << "Mesh sizes   : " << joinIntegerList(config.meshSizes) << '\n'
        << "Gamma        : " << kGamma << '\n'
        << "Background   : rho0 = " << kDensity0
        << ", p0 = 1/gamma = " << kPressure0
        << ", velocity = (1, 1, 1)\n"
        << "Vortex       : Pi_max = " << config.vortexStrength
        << ", radius = " << kVortexRadius
        << ", orientation = (0, 0, 1), center = (0, 0, 0)\n"
        << "Time span    : [0, " << std::fixed << std::setprecision(6)
        << config.endTime << "] = "
        << config.endTime / (kRight - kLeft)
        << " periodic traversals\n"
        << "Paper time   : t = 80 (four periodic traversals; optional via "
           "--t-end 80)\n"
        << "Base CFL     : " << std::defaultfloat << config.baseCfl << '\n'
        << "CFL scaling  : CFL_eff = base_CFL * "
           "K^(-max(0,(N-2)/4))\n"
        << "Error norms  : domain-normalized RMS L2 and pointwise Linf "
           "for total energy and density, analysis degree 2N+3\n"
        << "Order output : log(error_coarse/error_fine) / "
           "log(h_coarse/h_fine)\n"
        << "Expected     : N+1 = " << config.degree + 1 << '\n'
        << "Diagnostics  : rho/p ranges, entropy error, conservation, "
           "wall time\n"
        << "Paper values : at t=80, energy L2 = 2.24e-3 for "
           "p=3,N_tilde=32; 6.04e-3 for p=4,N_tilde=16\n"
        << "Comparison   : paper values are not pass/fail targets because "
           "the element topology differs\n"
        << "VTK output   : "
        << (config.writeVtk ? "initial and final VTU pieces + PVTU"
                            : "disabled")
        << '\n'
        << "Automatic pass/fail: disabled\n";
  }

  std::vector<CaseResult> results;
  results.reserve(config.meshSizes.size());
  for (int numElements1D : config.meshSizes) {
    CaseResult result = runCase(config, numElements1D, mpi);
    if (!results.empty()) {
      const CaseResult& previous = results.back();
      const double denominator =
          std::log(previous.meshSize / result.meshSize);
      result.energyRmsL2ObservedOrder =
          std::log(previous.final.errors.energyRmsL2 /
                   result.final.errors.energyRmsL2) /
          denominator;
      result.energyLinfObservedOrder =
          std::log(previous.final.errors.energyLinf /
                   result.final.errors.energyLinf) /
          denominator;
      result.densityRmsL2ObservedOrder =
          std::log(previous.final.errors.densityRmsL2 /
                   result.final.errors.densityRmsL2) /
          denominator;
      result.densityLinfObservedOrder =
          std::log(previous.final.errors.densityLinf /
                   result.final.errors.densityLinf) /
          denominator;
    }
    results.push_back(result);

    if (mpi.isRoot()) {
      const CaseResult& completed = results.back();
      std::cout << "Degree " << config.degree
                << ", MPI ranks = " << mpi.size()
                << ", Kx = " << numElements1D
                << ", Ky = " << numElements1D
                << ", Kz = " << numElements1D
                << ", energy_rms_l2_error = " << std::scientific
                << std::setprecision(6)
                << completed.final.errors.energyRmsL2
                << ", energy_linf_error = "
                << completed.final.errors.energyLinf;
      if (std::isfinite(completed.energyRmsL2ObservedOrder)) {
        std::cout << ", energy_order(L2) = " << std::fixed
                  << std::setprecision(5)
                  << completed.energyRmsL2ObservedOrder
                  << ", energy_order(Linf) = "
                  << completed.energyLinfObservedOrder;
      }
      std::cout << ", expected_order = " << config.degree + 1
                << ", dofs = " << completed.degreesOfFreedom
                << ", mesh_size = " << std::scientific
                << std::setprecision(6) << completed.meshSize
                << ", steps = " << completed.final.step
                << ", wall_time = " << std::fixed
                << std::setprecision(3)
                << completed.final.wallTimeSeconds << " s\n";
      std::cout << "  density RMS L2 = " << std::scientific
                << std::setprecision(8)
                << completed.final.errors.densityRmsL2
                << ", density Linf = "
                << completed.final.errors.densityLinf;
      if (std::isfinite(completed.densityRmsL2ObservedOrder)) {
        std::cout << ", order(L2) = " << std::fixed
                  << std::setprecision(7)
                  << completed.densityRmsL2ObservedOrder
                  << ", order(Linf) = "
                  << completed.densityLinfObservedOrder;
      }
      std::cout << '\n';
    }
  }

  if (mpi.isRoot()) {
    writeConvergenceCsv(config.csvPath, config, mpi.size(), results);
    std::cout << "CSV                      : " << config.csvPath << '\n';
  }
  return 0;
}
