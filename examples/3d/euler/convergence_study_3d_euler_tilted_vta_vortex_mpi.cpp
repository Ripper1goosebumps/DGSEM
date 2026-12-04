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

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kGamma = 1.4;
constexpr double kLogicalLeft = -10.0;
constexpr double kLogicalRight = 10.0;
constexpr double kVortexStrength = 13.5;
constexpr double kVortexRadius = 1.5;
constexpr double kMachParameter = 0.4;
constexpr double kDefaultEndTime = 20.0;
constexpr double kDefaultBaseCfl = 0.15;

const Eigen::Vector3d kTransverse1 =
    Eigen::Vector3d(1.0, -1.0, 0.0).normalized();
const Eigen::Vector3d kTransverse2 =
    Eigen::Vector3d(1.0, 1.0, -2.0).normalized();
const Eigen::Vector3d kVortexAxis =
    Eigen::Vector3d(1.0, 1.0, 1.0).normalized();
const Eigen::Vector3d kBackgroundVelocity =
    kTransverse1 + kTransverse2;

enum class VolumeForm { kStandard, kRanocha };

struct PrimitiveState {
  double density = 0.0;
  Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
  double pressure = 0.0;
};

struct DensityErrors {
  double rmsL2 = 0.0;
  double linf = 0.0;
};

struct FlowDiagnostics {
  double minimumDensity = std::numeric_limits<double>::infinity();
  double maximumDensity = -std::numeric_limits<double>::infinity();
  double minimumPressure = std::numeric_limits<double>::infinity();
  double maximumPressure = -std::numeric_limits<double>::infinity();
  double entropyLinfError = 0.0;
};

struct ConvergenceRow {
  int degree = 0;
  int numElements1D = 0;
  long long numElements = 0;
  long long degreesOfFreedom = 0;
  long long timeSteps = 0;
  double meshSize = 0.0;
  double effectiveCfl = 0.0;
  DensityErrors errors;
  double l2ObservedOrder = std::numeric_limits<double>::quiet_NaN();
  double linfObservedOrder = std::numeric_limits<double>::quiet_NaN();
  std::array<double, 5> conservedChanges{};
  FlowDiagnostics diagnostics;
  double minimumJacobian = 0.0;
  double maximumJacobian = 0.0;
  double metricIdentityResidual = 0.0;
  double wallTimeSeconds = 0.0;
};

double periodicDifference(double coordinate, double center) {
  constexpr double length = kLogicalRight - kLogicalLeft;
  double difference = coordinate - center;
  difference -= length * std::round(difference / length);
  return difference;
}

Eigen::Vector3d tiltedMapping(double logicalX, double logicalY,
                              double logicalZ) {
  constexpr double halfLength =
      0.5 * (kLogicalRight - kLogicalLeft);
  return halfLength *
         (logicalX * kTransverse1 + logicalY * kTransverse2 +
          logicalZ * kVortexAxis);
}

PrimitiveState exactPrimitiveState(const Eigen::Vector3d& position,
                                   double timeValue) {
  const double coordinate1 = kTransverse1.dot(position);
  const double coordinate2 = kTransverse2.dot(position);
  const double delta1 = periodicDifference(coordinate1, timeValue);
  const double delta2 = periodicDifference(coordinate2, timeValue);
  const double radiusSquared = delta1 * delta1 + delta2 * delta2;
  const double f =
      (1.0 - radiusSquared) /
      (2.0 * kVortexRadius * kVortexRadius);
  const double thermodynamicBase =
      1.0 -
      std::pow(kVortexStrength * kMachParameter / kPi, 2) *
          (kGamma - 1.0) * std::exp(2.0 * f) / 8.0;
  if (!(thermodynamicBase > 0.0) ||
      !std::isfinite(thermodynamicBase)) {
    throw std::runtime_error(
        "Tilted VTA vortex produced a non-positive thermodynamic base.");
  }

  PrimitiveState primitive;
  primitive.density =
      std::pow(thermodynamicBase, 1.0 / (kGamma - 1.0));
  const double perturbationScale =
      kVortexStrength / (2.0 * kPi * kVortexRadius) * std::exp(f);
  primitive.velocity =
      kBackgroundVelocity +
      perturbationScale *
          (delta2 * kTransverse1 - delta1 * kTransverse2);
  primitive.pressure =
      std::pow(primitive.density, kGamma) /
      (kGamma * kMachParameter * kMachParameter);
  return primitive;
}

dgsem::EulerState3D exactConservativeState(
    const dgsem::EulerEquation3D& equation,
    const Eigen::Vector3d& position, double timeValue) {
  const PrimitiveState primitive = exactPrimitiveState(position, timeValue);
  return equation.primitiveToConservative(
      primitive.density, primitive.velocity.x(), primitive.velocity.y(),
      primitive.velocity.z(), primitive.pressure);
}

std::vector<int> parsePositiveIntegerList(const std::string& input,
                                          const char* name) {
  std::vector<int> values;
  std::istringstream stream(input);
  std::string token;
  while (std::getline(stream, token, ',')) {
    if (token.empty()) {
      throw std::invalid_argument(std::string(name) +
                                  " list contains an empty entry.");
    }
    std::size_t consumed = 0;
    const int value = std::stoi(token, &consumed);
    if (consumed != token.size() || value < 1) {
      throw std::invalid_argument(std::string(name) +
                                  " entries must be positive integers.");
    }
    values.push_back(value);
  }
  if (values.empty()) {
    throw std::invalid_argument(std::string(name) +
                                " list cannot be empty.");
  }
  std::sort(values.begin(), values.end());
  if (std::adjacent_find(values.begin(), values.end()) != values.end()) {
    throw std::invalid_argument(std::string(name) +
                                " list contains duplicate entries.");
  }
  return values;
}

std::string joinIntegerList(const std::vector<int>& values) {
  std::ostringstream out;
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0) {
      out << ',';
    }
    out << values[index];
  }
  return out.str();
}

VolumeForm parseVolumeForm(const std::string& value) {
  if (value == "standard") {
    return VolumeForm::kStandard;
  }
  if (value == "ranocha") {
    return VolumeForm::kRanocha;
  }
  throw std::invalid_argument(
      "Volume integral must be 'standard' or 'ranocha'.");
}

std::string volumeFormName(VolumeForm form) {
  return form == VolumeForm::kStandard ? "standard" : "ranocha";
}

std::shared_ptr<dgsem::VolumeIntegral3D> makeVolumeIntegral(
    VolumeForm form) {
  if (form == VolumeForm::kStandard) {
    return std::make_shared<dgsem::StandardVolumeIntegral3D>();
  }
  return std::make_shared<dgsem::FluxDifferencingVolumeIntegral3D>(
      std::make_shared<dgsem::EulerRanochaFlux3D>());
}

double accuracyCfl(int degree, int numElements1D, double baseCfl) {
  const double exponent =
      std::max(0.0, (static_cast<double>(degree) - 2.0) / 4.0);
  return baseCfl *
         std::pow(1.0 / static_cast<double>(numElements1D), exponent);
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

DensityErrors computeGlobalDensityErrors(
    const dgsem::OrthonormalLegendre3D& solutionReference,
    const dgsem::StaticLocalMesh3D& localMesh,
    const dgsem::Field3D& numerical, double timeValue,
    MPI_Comm communicator) {
  const AnalysisOperators analysis(solutionReference);
  const dgsem::Mesh3D& mesh = localMesh.mesh();
  double localL2Squared = 0.0;
  double localVolume = 0.0;
  double localLinf = 0.0;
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
            "Tilted VTA error analysis found a non-positive Jacobian.");
      }
      const Eigen::Vector3d position(postX(node), postY(node), postZ(node));
      const double exactDensity =
          exactPrimitiveState(position, timeValue).density;
      const double error = postDensity(node) - exactDensity;
      const double weight = analysis.reference.weights()(node) * jacobian;
      localL2Squared += weight * error * error;
      localVolume += weight;
      localLinf = std::max(localLinf, std::abs(error));
    }
  }

  const double globalL2Squared =
      dgsem::mpiAllReduceSum(localL2Squared, communicator);
  const double globalVolume =
      dgsem::mpiAllReduceSum(localVolume, communicator);
  const double globalLinf =
      dgsem::mpiAllReduceMax(localLinf, communicator);
  if (!(globalVolume > 0.0) || !std::isfinite(globalVolume)) {
    throw std::runtime_error(
        "Tilted VTA error analysis produced an invalid domain volume.");
  }
  return {std::sqrt(globalL2Squared / globalVolume), globalLinf};
}

std::array<double, 5> globalConservedTotals(
    const dgsem::DGSpatialOperator3D& spatial,
    const dgsem::Field3D& state, MPI_Comm communicator) {
  std::array<double, 5> totals{};
  for (int variable = 0; variable < 5; ++variable) {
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
  constexpr double entropyReference =
      1.0 / (kGamma * kMachParameter * kMachParameter);
  FlowDiagnostics local;
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      Eigen::VectorXd conservative(5);
      for (int variable = 0; variable < 5; ++variable) {
        conservative(variable) = state.var(variable)(node, element);
      }
      const double density = equation.density(conservative);
      const double pressure = equation.pressure(conservative);
      if (!(density > 0.0) || !(pressure > 0.0) ||
          !std::isfinite(density) || !std::isfinite(pressure)) {
        throw std::runtime_error(
            "Tilted VTA diagnostics require positive finite rho and p.");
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

ConvergenceRow runCase(int degree, int numElements1D, double endTime,
                       double baseCfl, VolumeForm volumeForm,
                       const dgsem::MPIEnvironment& mpi) {
  const int numGlobalElements =
      dgsem::CartesianHexMeshGenerator3D::numElements(
          numElements1D, numElements1D, numElements1D);
  if (numGlobalElements < mpi.size()) {
    throw std::invalid_argument(
        "Tilted VTA convergence requires at least one element per MPI "
        "rank; increase the smallest mesh or reduce MPI ranks.");
  }

  const dgsem::OrthonormalLegendre3D reference(degree);
  const dgsem::StaticElementPartition3D partition(
      numElements1D, numElements1D, numElements1D, mpi.rank(), mpi.size());
  if (mpi.isRoot()) {
    const auto grid = partition.processGrid();
    std::cout << "MPI topology: " << grid[0] << " x " << grid[1]
              << " x " << grid[2] << " Cartesian blocks\n";
  }
  const dgsem::StaticLocalMesh3D localMesh =
      dgsem::buildStaticLocalCurvilinearHexMesh3D(
          numElements1D, numElements1D, numElements1D, reference,
          partition, tiltedMapping,
          dgsem::CartesianPeriodicFaces3D{true, true, true});
  const dgsem::MPIInterfaceExchangeCache3D exchangeCache(
      localMesh, reference, mpi.communicator());

  auto equation = std::make_shared<dgsem::EulerEquation3D>(kGamma);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  auto volumeIntegral = makeVolumeIntegral(volumeForm);
  dgsem::DGSpatialOperator3D spatial(
      reference, localMesh.meshPtr(), equation, surfaceFlux, boundary,
      volumeIntegral);
  auto integrator =
      std::make_shared<dgsem::CarpenterKennedy2N54Integrator3D>();
  dgsem::DGSolver3D solver(spatial, integrator);

  const dgsem::Field3D initial = spatial.sample(
      [&equation](double x, double y, double z) {
        return exactConservativeState(*equation, Eigen::Vector3d(x, y, z),
                                      0.0);
      });
  dgsem::Field3D numerical = initial;
  const std::array<double, 5> initialTotals =
      globalConservedTotals(spatial, initial, mpi.communicator());
  const double effectiveCfl =
      accuracyCfl(degree, numElements1D, baseCfl);

  double time = 0.0;
  long long timeSteps = 0;
  const auto start = std::chrono::steady_clock::now();
  while (time < endTime) {
    const double estimate = solver.estimateGlobalHyperbolicDt(
        numerical, effectiveCfl, mpi.communicator());
    const double step = std::min(estimate, endTime - time);
    if (!std::isfinite(step) || !(step > 0.0)) {
      throw std::runtime_error(
          "Tilted VTA convergence CFL estimate is not usable.");
    }
    solver.advanceOneStepHyperbolicWithMPIInterfaceFaces(
        numerical, time, step, localMesh, exchangeCache);
    time += step;
    ++timeSteps;
  }
  const double localWallTime = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - start).count();

  const DensityErrors errors = computeGlobalDensityErrors(
      reference, localMesh, numerical, endTime, mpi.communicator());
  const std::array<double, 5> finalTotals =
      globalConservedTotals(spatial, numerical, mpi.communicator());
  std::array<double, 5> conservedChanges{};
  for (int variable = 0; variable < 5; ++variable) {
    conservedChanges[static_cast<std::size_t>(variable)] =
        finalTotals[static_cast<std::size_t>(variable)] -
        initialTotals[static_cast<std::size_t>(variable)];
  }
  const FlowDiagnostics diagnostics = computeGlobalFlowDiagnostics(
      *equation, numerical, mpi.communicator());

  ConvergenceRow row;
  row.degree = degree;
  row.numElements1D = numElements1D;
  row.numElements = numGlobalElements;
  const long long nodes1D = reference.numNodes1D();
  row.degreesOfFreedom =
      static_cast<long long>(numGlobalElements) * nodes1D * nodes1D *
      nodes1D * 5LL;
  row.timeSteps = timeSteps;
  row.meshSize = (kLogicalRight - kLogicalLeft) /
                 static_cast<double>(numElements1D);
  row.effectiveCfl = effectiveCfl;
  row.errors = errors;
  row.conservedChanges = conservedChanges;
  row.diagnostics = diagnostics;
  row.minimumJacobian = dgsem::mpiAllReduceMin(
      localMesh.mesh().jacobians().minCoeff(), mpi.communicator());
  row.maximumJacobian = dgsem::mpiAllReduceMax(
      localMesh.mesh().jacobians().maxCoeff(), mpi.communicator());
  row.metricIdentityResidual = dgsem::mpiAllReduceMax(
      dgsem::maxDiscreteMetricIdentityResidual3D(reference,
                                                 localMesh.mesh()),
      mpi.communicator());
  row.wallTimeSeconds =
      dgsem::mpiAllReduceMax(localWallTime, mpi.communicator());
  return row;
}

void writeCsv(const std::filesystem::path& path,
              const std::vector<ConvergenceRow>& rows, int mpiRanks,
              double endTime, VolumeForm volumeForm) {
  if (!path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path());
  }
  std::filesystem::path temporaryPath = path;
  temporaryPath += ".tmp";
  std::ofstream out(temporaryPath);
  if (!out) {
    throw std::runtime_error("Cannot open tilted VTA vortex CSV: " +
                             temporaryPath.string());
  }
  out << "degree,mpi_ranks,num_elements_x,num_elements_y,num_elements_z,"
         "num_elements,dofs,mesh_size,volume_integral,effective_cfl,"
         "time_steps,end_time,vortex_strength,vortex_radius,mach_parameter,"
         "background_velocity_x,background_velocity_y,"
         "background_velocity_z,vortex_axis_x,vortex_axis_y,vortex_axis_z,"
         "density_rms_l2_error,density_linf_error,"
         "density_l2_observed_order,density_linf_observed_order,"
         "expected_order,mass_change,momentum_x_change,momentum_y_change,"
         "momentum_z_change,total_energy_change,min_density,max_density,"
         "min_pressure,max_pressure,entropy_linf_error,min_jacobian,"
         "max_jacobian,metric_identity_residual,wall_time_seconds\n";
  out << std::setprecision(16);
  for (const ConvergenceRow& row : rows) {
    out << row.degree << ',' << mpiRanks << ',' << row.numElements1D << ','
        << row.numElements1D << ',' << row.numElements1D << ','
        << row.numElements << ',' << row.degreesOfFreedom << ','
        << row.meshSize << ',' << volumeFormName(volumeForm) << ','
        << row.effectiveCfl << ',' << row.timeSteps << ',' << endTime << ','
        << kVortexStrength << ',' << kVortexRadius << ',' << kMachParameter
        << ',' << kBackgroundVelocity.x() << ',' << kBackgroundVelocity.y()
        << ',' << kBackgroundVelocity.z() << ',' << kVortexAxis.x() << ','
        << kVortexAxis.y() << ',' << kVortexAxis.z() << ','
        << row.errors.rmsL2 << ',' << row.errors.linf << ',';
    if (std::isfinite(row.l2ObservedOrder)) {
      out << row.l2ObservedOrder;
    } else {
      out << "nan";
    }
    out << ',';
    if (std::isfinite(row.linfObservedOrder)) {
      out << row.linfObservedOrder;
    } else {
      out << "nan";
    }
    out << ',' << row.degree + 1 << ',' << row.conservedChanges[0] << ','
        << row.conservedChanges[1] << ',' << row.conservedChanges[2] << ','
        << row.conservedChanges[3] << ',' << row.conservedChanges[4] << ','
        << row.diagnostics.minimumDensity << ','
        << row.diagnostics.maximumDensity << ','
        << row.diagnostics.minimumPressure << ','
        << row.diagnostics.maximumPressure << ','
        << row.diagnostics.entropyLinfError << ',' << row.minimumJacobian
        << ',' << row.maximumJacobian << ',' << row.metricIdentityResidual
        << ',' << row.wallTimeSeconds << '\n';
  }
  out.close();
  if (!out) {
    throw std::runtime_error("Cannot finish tilted VTA vortex CSV: " +
                             temporaryPath.string());
  }
  std::filesystem::rename(temporaryPath, path);
}

void writeCompletedCaseLog(std::ostream& out, const ConvergenceRow& row,
                           int mpiRanks) {
  out << "Degree " << row.degree << ", MPI ranks = " << mpiRanks
      << ", Kx = " << row.numElements1D
      << ", Ky = " << row.numElements1D
      << ", Kz = " << row.numElements1D
      << ", density_rms_l2_error = " << std::scientific
      << std::setprecision(6) << row.errors.rmsL2
      << ", density_linf_error = " << row.errors.linf;
  if (std::isfinite(row.l2ObservedOrder)) {
    out << ", l2_order = " << std::defaultfloat << std::setprecision(6)
        << row.l2ObservedOrder
        << ", linf_order = " << row.linfObservedOrder;
  }
  out << ", expected = " << std::defaultfloat << row.degree + 1
      << ", dofs = " << row.degreesOfFreedom
      << ", mesh_size = " << std::scientific << std::setprecision(6)
      << row.meshSize << ", mass_change = " << row.conservedChanges[0]
      << ", momentum_change = [" << row.conservedChanges[1] << ", "
      << row.conservedChanges[2] << ", " << row.conservedChanges[3] << "]"
      << ", energy_change = " << row.conservedChanges[4]
      << ", rho_range = [" << row.diagnostics.minimumDensity << ", "
      << row.diagnostics.maximumDensity << "]"
      << ", pressure_range = [" << row.diagnostics.minimumPressure << ", "
      << row.diagnostics.maximumPressure << "]"
      << ", entropy_linf_error = " << row.diagnostics.entropyLinfError
      << ", metric_residual = " << row.metricIdentityResidual
      << ", jacobian_range = [" << row.minimumJacobian << ", "
      << row.maximumJacobian << "]"
      << ", effective_cfl = " << row.effectiveCfl
      << ", steps = " << row.timeSteps
      << ", wall_time = " << std::fixed << std::setprecision(3)
      << row.wallTimeSeconds << " s\n";
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  const std::filesystem::path csvPath =
      argc > 1
          ? std::filesystem::path(argv[1])
          : std::filesystem::path(
                "docs/results/3d/euler/tilted_vta_vortex_mpi/"
                "tilted_vta_vortex_3d_mpi_convergence.csv");
  const std::vector<int> degrees =
      argc > 2 ? parsePositiveIntegerList(argv[2], "Degree")
               : std::vector<int>{3};
  const std::vector<int> meshSizes =
      argc > 3 ? parsePositiveIntegerList(argv[3], "Mesh size")
               : std::vector<int>{16, 32, 64, 128};
  const double endTime =
      argc > 4 ? std::stod(argv[4]) : kDefaultEndTime;
  const double baseCfl =
      argc > 5 ? std::stod(argv[5]) : kDefaultBaseCfl;
  const VolumeForm volumeForm =
      argc > 6 ? parseVolumeForm(argv[6]) : VolumeForm::kRanocha;
  if (argc > 7) {
    throw std::invalid_argument(
        "Usage: tilted_vta_vortex [csv] [degrees] [meshes] [t_end] "
        "[base_cfl] [standard|ranocha]");
  }
  if (!std::isfinite(endTime) || !(endTime > 0.0) ||
      !std::isfinite(baseCfl) || !(baseCfl > 0.0)) {
    throw std::invalid_argument(
        "End time and base CFL must be finite and positive.");
  }

  if (mpi.isRoot()) {
    const dgsem::EulerEquation3D equation(kGamma);
    const dgsem::RusanovFlux3D surfaceFlux;
    const auto volumeIntegral = makeVolumeIntegral(volumeForm);
    const dgsem::CarpenterKennedy2N54Integrator3D integrator;
    std::cout
        << "DGSEM 3D tilted VTA isentropic-vortex MPI convergence study\n"
        << "Equation     : " << equation.name() << '\n'
        << "Vortex       : oblique isentropic vortex tube\n"
        << "Surface flux : " << surfaceFlux.name() << '\n'
        << "Volume form  : " << volumeIntegral->name() << '\n'
        << "Boundary     : periodic in the rotated logical directions\n"
        << "Geometry     : affine-rotated tensor-product LGL hexahedra\n"
        << "Face geometry: analytic affine normals and Jacobians\n"
        << "Logical box  : [-10, 10]^3\n"
        << "Integrator   : " << integrator.name() << " (order 4)\n"
        << "MPI ranks    : " << mpi.size() << '\n'
        << "Degrees      : " << joinIntegerList(degrees) << '\n'
        << "Mesh sizes   : " << joinIntegerList(meshSizes) << '\n'
        << "Gamma        : " << kGamma << '\n'
        << "VTA params   : strength = " << kVortexStrength
        << ", radius = " << kVortexRadius
        << ", Mach parameter = " << kMachParameter << '\n'
        << "Basis e1     : (" << kTransverse1.x() << ", "
        << kTransverse1.y() << ", " << kTransverse1.z() << ")\n"
        << "Basis e2     : (" << kTransverse2.x() << ", "
        << kTransverse2.y() << ", " << kTransverse2.z() << ")\n"
        << "Vortex axis  : (" << kVortexAxis.x() << ", "
        << kVortexAxis.y() << ", " << kVortexAxis.z() << ")\n"
        << "Velocity     : (" << kBackgroundVelocity.x() << ", "
        << kBackgroundVelocity.y() << ", "
        << kBackgroundVelocity.z() << "), magnitude = "
        << kBackgroundVelocity.norm() << '\n'
        << "Time span    : [0, " << endTime << "]"
        << (std::abs(endTime - kDefaultEndTime) < 1.0e-14
                ? " (one logical-period traversal)\n"
                : " (short/custom run)\n")
        << "Base CFL     : " << baseCfl << '\n'
        << "CFL scaling  : CFL_eff = base_CFL * "
           "K^(-max(0,(N-2)/4))\n"
        << "Error norm   : overintegrated density RMS L2 and pointwise "
           "Linf, analysis degree 2N+3\n"
        << "DOFs         : five conservative variables are included\n"
        << "Order output : observed density L2/Linf orders and expected "
           "N+1; no automatic pass/fail decision\n";
  }

  std::vector<ConvergenceRow> rows;
  rows.reserve(degrees.size() * meshSizes.size());
  for (int degree : degrees) {
    const std::size_t degreeRowBegin = rows.size();
    for (int meshSize : meshSizes) {
      if (mpi.isRoot()) {
        std::cout << "Starting degree " << degree << ", Kx = " << meshSize
                  << ", Ky = " << meshSize << ", Kz = " << meshSize
                  << std::endl;
      }
      ConvergenceRow current = runCase(
          degree, meshSize, endTime, baseCfl, volumeForm, mpi);
      if (rows.size() > degreeRowBegin) {
        const ConvergenceRow& previous = rows.back();
        const double denominator =
            std::log(previous.meshSize / current.meshSize);
        current.l2ObservedOrder =
            std::log(previous.errors.rmsL2 / current.errors.rmsL2) /
            denominator;
        current.linfObservedOrder =
            std::log(previous.errors.linf / current.errors.linf) /
            denominator;
      }
      rows.push_back(current);
      if (mpi.isRoot()) {
        writeCompletedCaseLog(std::cout, rows.back(), mpi.size());
        writeCsv(csvPath, rows, mpi.size(), endTime, volumeForm);
      }
    }
  }

  if (mpi.isRoot()) {
    std::cout << "CSV                      : " << csvPath << '\n';
  }
  return 0;
}
