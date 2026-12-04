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
constexpr double kLeft = -10.0;
constexpr double kRight = 10.0;
constexpr double kCenterX0 = 0.0;
constexpr double kCenterY0 = 0.0;
constexpr double kVortexStrength = 13.5;
constexpr double kVortexRadius = 1.5;
constexpr double kMachParameter = 0.4;
constexpr double kDefaultEndTime = 20.0;
constexpr double kDefaultBaseCfl = 0.15;
const Eigen::Vector3d kBackgroundVelocity(1.0, 1.0, 1.0);

enum class VolumeForm { kStandard, kRanocha };

struct PrimitiveState {
  double density = 0.0;
  double velocityX = 0.0;
  double velocityY = 0.0;
  double velocityZ = 0.0;
  double pressure = 0.0;
};

struct NormalizedDensityErrors {
  double l2 = 0.0;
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
  double densityL2Error = 0.0;
  double densityLinfError = 0.0;
  double densityL2ObservedOrder =
      std::numeric_limits<double>::quiet_NaN();
  double densityLinfObservedOrder =
      std::numeric_limits<double>::quiet_NaN();
  double expectedOrder = 0.0;
  std::array<double, 5> conservedChanges{};
  FlowDiagnostics diagnostics;
  double minimumJacobian = 0.0;
  double maximumJacobian = 0.0;
  double metricIdentityResidual = 0.0;
  double wallTimeSeconds = 0.0;
};

double periodicDifference(double coordinate, double center) {
  constexpr double length = kRight - kLeft;
  double difference = coordinate - center;
  difference -= length * std::round(difference / length);
  return difference;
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

PrimitiveState exactPrimitiveState(double x, double y, double timeValue) {
  const double centerX =
      kCenterX0 + kBackgroundVelocity.x() * timeValue;
  const double centerY =
      kCenterY0 + kBackgroundVelocity.y() * timeValue;
  const double deltaX = periodicDifference(x, centerX);
  const double deltaY = periodicDifference(y, centerY);
  const double radiusSquared = deltaX * deltaX + deltaY * deltaY;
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
        "Isentropic-vortex exact state produced a non-positive "
        "thermodynamic base.");
  }

  const double perturbationScale =
      kVortexStrength / (2.0 * kPi * kVortexRadius) * std::exp(f);
  PrimitiveState primitive;
  primitive.density =
      std::pow(thermodynamicBase, 1.0 / (kGamma - 1.0));
  primitive.velocityX =
      kBackgroundVelocity.x() + perturbationScale * deltaY;
  primitive.velocityY =
      kBackgroundVelocity.y() - perturbationScale * deltaX;
  primitive.velocityZ = kBackgroundVelocity.z();
  primitive.pressure =
      std::pow(primitive.density, kGamma) /
      (kGamma * kMachParameter * kMachParameter);
  return primitive;
}

dgsem::EulerState3D exactConservativeState(
    const dgsem::EulerEquation3D& equation, double x, double y,
    double timeValue) {
  const PrimitiveState primitive = exactPrimitiveState(x, y, timeValue);
  return equation.primitiveToConservative(
      primitive.density, primitive.velocityX, primitive.velocityY,
      primitive.velocityZ, primitive.pressure);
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
    throw std::invalid_argument(std::string(name) + " list cannot be empty.");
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
    if (index > 0) {
      out << ',';
    }
    out << values[index];
  }
  return out.str();
}

double accuracyCfl(int degree, int numElements1D, double baseCfl) {
  // The RK method is fourth order. This reduces temporal error below the
  // expected O(h^(degree + 1)) spatial error when degree >= 3.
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

NormalizedDensityErrors computeGlobalNormalizedDensityErrors(
    const dgsem::OrthonormalLegendre3D& solutionReference,
    const dgsem::StaticLocalMesh3D& localMesh,
    const dgsem::Field3D& numerical, double timeValue,
    MPI_Comm communicator) {
  if (numerical.numVars() != 5 ||
      numerical.numNodesPerElement() != solutionReference.numNodes() ||
      numerical.numElements() != localMesh.numLocalElements()) {
    throw std::invalid_argument(
        "Normalized density error received an incompatible field.");
  }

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
            "Density error analysis found a non-positive Jacobian.");
      }
      const double exactDensity =
          exactPrimitiveState(postX(node), postY(node), timeValue).density;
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
        "Density error analysis produced an invalid domain volume.");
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
            "Isentropic-vortex diagnostics require positive finite rho "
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

std::string visualizationBaseName(int degree, int numElements1D,
                                  VolumeForm volumeForm) {
  return "isentropic_vortex_3d_" + volumeFormName(volumeForm) + "_N" +
         std::to_string(degree) + "_K" +
         std::to_string(numElements1D) + "_final";
}

dgsem::Field3D makeVisualizationField(
    const dgsem::EulerEquation3D& equation,
    const dgsem::Mesh3D& mesh, const dgsem::Field3D& state,
    double timeValue) {
  dgsem::Field3D output(8, state.numNodesPerElement(), state.numElements());
  constexpr double entropyReference =
      1.0 / (kGamma * kMachParameter * kMachParameter);
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      Eigen::VectorXd conservative(5);
      for (int variable = 0; variable < 5; ++variable) {
        conservative(variable) = state.var(variable)(node, element);
      }
      const dgsem::EulerState3D primitive =
          equation.conservativeToPrimitive(conservative);
      const double density = primitive(0);
      const double pressure = primitive(4);
      const double exactDensity =
          exactPrimitiveState(mesh.x()(node, element),
                              mesh.y()(node, element), timeValue)
              .density;
      output.var(0)(node, element) = density;
      output.var(1)(node, element) = primitive(1);
      output.var(2)(node, element) = primitive(2);
      output.var(3)(node, element) = primitive(3);
      output.var(4)(node, element) = pressure;
      output.var(5)(node, element) =
          pressure /
              (entropyReference * std::pow(density, equation.gamma())) -
          1.0;
      output.var(6)(node, element) = exactDensity;
      output.var(7)(node, element) = density - exactDensity;
    }
  }
  return output;
}

ConvergenceRow runCase(int degree, int numElements1D, double endTime,
                       double baseCfl, VolumeForm volumeForm,
                       const std::filesystem::path& vtkOutputDirectory,
                       const dgsem::MPIEnvironment& mpi) {
  const int numGlobalElements =
      dgsem::CartesianHexMeshGenerator3D::numElements(
          numElements1D, numElements1D, numElements1D);
  if (numGlobalElements < mpi.size()) {
    throw std::invalid_argument(
        "Isentropic-vortex convergence requires at least one element per "
        "MPI rank; increase the smallest mesh or reduce MPI ranks.");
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
      dgsem::buildStaticLocalCartesianMesh3D(
          kLeft, kRight, kLeft, kRight, kLeft, kRight,
          numElements1D, numElements1D, numElements1D, reference,
          partition,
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
      [&equation](double x, double y, double) {
        return exactConservativeState(*equation, x, y, 0.0);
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
          "Isentropic-vortex convergence CFL estimate is not usable.");
    }
    solver.advanceOneStepHyperbolicWithMPIInterfaceFaces(
        numerical, time, step, localMesh, exchangeCache);
    time += step;
    ++timeSteps;
  }
  const double localWallTime = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - start).count();

  const NormalizedDensityErrors errors =
      computeGlobalNormalizedDensityErrors(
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
  if (!vtkOutputDirectory.empty()) {
    const dgsem::Field3D visualization = makeVisualizationField(
        *equation, localMesh.mesh(), numerical, endTime);
    dgsem::writeMPIFieldSolutionVtu3D(
        vtkOutputDirectory,
        visualizationBaseName(degree, numElements1D, volumeForm), reference,
        localMesh.mesh(), localMesh, visualization,
        {"density", "velocity_x", "velocity_y", "velocity_z", "pressure",
         "entropy_error", "exact_density", "density_error"},
        endTime, mpi.communicator());
  }
  const double minimumJacobian = dgsem::mpiAllReduceMin(
      localMesh.mesh().jacobians().minCoeff(), mpi.communicator());
  const double maximumJacobian = dgsem::mpiAllReduceMax(
      localMesh.mesh().jacobians().maxCoeff(), mpi.communicator());
  const double metricResidual = dgsem::mpiAllReduceMax(
      dgsem::maxDiscreteMetricIdentityResidual3D(reference,
                                                 localMesh.mesh()),
      mpi.communicator());
  const double wallTime = dgsem::mpiAllReduceMax(
      localWallTime, mpi.communicator());
  const long long nodes1D = reference.numNodes1D();

  ConvergenceRow row;
  row.degree = degree;
  row.numElements1D = numElements1D;
  row.numElements = numGlobalElements;
  row.degreesOfFreedom =
      static_cast<long long>(numGlobalElements) * nodes1D * nodes1D *
      nodes1D * 5LL;
  row.timeSteps = timeSteps;
  row.meshSize = (kRight - kLeft) /
                 static_cast<double>(numElements1D);
  row.effectiveCfl = effectiveCfl;
  row.densityL2Error = errors.l2;
  row.densityLinfError = errors.linf;
  row.expectedOrder = static_cast<double>(degree + 1);
  row.conservedChanges = conservedChanges;
  row.diagnostics = diagnostics;
  row.minimumJacobian = minimumJacobian;
  row.maximumJacobian = maximumJacobian;
  row.metricIdentityResidual = metricResidual;
  row.wallTimeSeconds = wallTime;
  return row;
}

void writeCsv(const std::filesystem::path& path,
              const std::vector<ConvergenceRow>& rows, int mpiRanks,
              double endTime, VolumeForm volumeForm) {
  if (!path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path());
  }
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open isentropic-vortex CSV: " +
                             path.string());
  }
  out << "degree,mpi_ranks,num_elements_x,num_elements_y,num_elements_z,"
         "num_elements,dofs,mesh_size,volume_integral,effective_cfl,"
         "time_steps,end_time,"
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
        << row.densityL2Error << ','
        << row.densityLinfError << ',';
    if (std::isnan(row.densityL2ObservedOrder)) {
      out << "nan";
    } else {
      out << row.densityL2ObservedOrder;
    }
    out << ',';
    if (std::isnan(row.densityLinfObservedOrder)) {
      out << "nan";
    } else {
      out << row.densityLinfObservedOrder;
    }
    out << ',' << row.expectedOrder << ',' << row.conservedChanges[0]
        << ',' << row.conservedChanges[1] << ','
        << row.conservedChanges[2] << ',' << row.conservedChanges[3]
        << ',' << row.conservedChanges[4] << ','
        << row.diagnostics.minimumDensity << ','
        << row.diagnostics.maximumDensity << ','
        << row.diagnostics.minimumPressure << ','
        << row.diagnostics.maximumPressure << ','
        << row.diagnostics.entropyLinfError << ','
        << row.minimumJacobian << ',' << row.maximumJacobian << ','
        << row.metricIdentityResidual << ',' << row.wallTimeSeconds << '\n';
  }
}

void writeCompletedCaseLog(std::ostream& out, const ConvergenceRow& row,
                           int mpiRanks) {
  out << "Degree " << row.degree << ", MPI ranks = " << mpiRanks
      << ", Kx = " << row.numElements1D
      << ", Ky = " << row.numElements1D
      << ", Kz = " << row.numElements1D
      << ", density_l2_error = " << std::scientific
      << std::setprecision(6) << row.densityL2Error
      << ", density_linf_error = " << row.densityLinfError;
  if (!std::isnan(row.densityL2ObservedOrder)) {
    out << ", l2_order = " << std::defaultfloat << std::setprecision(6)
        << row.densityL2ObservedOrder
        << ", linf_order = " << row.densityLinfObservedOrder;
  }
  out << ", expected = " << std::defaultfloat
      << static_cast<int>(row.expectedOrder)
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

bool degreeConvergenceVerified(const std::vector<ConvergenceRow>& rows,
                               int degree) {
  std::vector<const ConvergenceRow*> selected;
  for (const ConvergenceRow& row : rows) {
    if (row.degree == degree) {
      selected.push_back(&row);
    }
  }
  if (selected.size() < 2) {
    return false;
  }
  for (std::size_t index = 1; index < selected.size(); ++index) {
    if (!(selected[index]->densityL2Error <
          selected[index - 1]->densityL2Error)) {
      return false;
    }
  }
  const double finalOrder = selected.back()->densityL2ObservedOrder;
  return std::isfinite(finalOrder) &&
         finalOrder >= static_cast<double>(degree + 1) - 0.75;
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  const std::filesystem::path csvPath =
      argc > 1
          ? std::filesystem::path(argv[1])
          : std::filesystem::path(
                "docs/results/3d/euler/isentropic_vortex_mpi/"
                "isentropic_vortex_3d_mpi_convergence.csv");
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
  const std::filesystem::path vtkOutputDirectory =
      argc > 6 && std::string(argv[6]) != "none"
          ? std::filesystem::path(argv[6])
          : std::filesystem::path();
  const VolumeForm volumeForm =
      argc > 7 ? parseVolumeForm(argv[7]) : VolumeForm::kRanocha;
  if (!std::isfinite(endTime) || !(endTime > 0.0) ||
      !std::isfinite(baseCfl) || !(baseCfl > 0.0)) {
    throw std::invalid_argument("End time and base CFL must be finite > 0.");
  }

  if (mpi.isRoot()) {
    const dgsem::EulerEquation3D equation(kGamma);
    const dgsem::RusanovFlux3D surfaceFlux;
    const auto volumeIntegral = makeVolumeIntegral(volumeForm);
    const dgsem::CarpenterKennedy2N54Integrator3D integrator;
    std::cout
        << "DGSEM 3D Cartesian isentropic vortex MPI convergence study\n"
        << "Equation     : " << equation.name() << '\n'
        << "Vortex       : z-aligned isentropic vortex tube\n"
        << "Surface flux : " << surfaceFlux.name() << '\n'
        << "Volume form  : " << volumeIntegral->name() << '\n'
        << "Boundary     : Periodic\n"
        << "Geometry     : Cartesian tensor-product LGL hexahedra\n"
        << "Domain       : [-10, 10] x [-10, 10] x [-10, 10]\n"
        << "Integrator   : " << integrator.name() << " (order 4)\n"
        << "MPI ranks    : " << mpi.size() << '\n'
        << "Degrees      : " << joinIntegerList(degrees) << '\n'
        << "Mesh sizes   : " << joinIntegerList(meshSizes) << '\n'
        << "Gamma        : " << kGamma << '\n'
        << "Velocity     : (" << kBackgroundVelocity.x() << ", "
        << kBackgroundVelocity.y() << ", " << kBackgroundVelocity.z()
        << ")\n"
        << "Vortex       : strength = " << kVortexStrength
        << ", radius = " << kVortexRadius
        << ", Mach parameter = " << kMachParameter << '\n'
        << "Time span    : [0, " << endTime << "]"
        << (std::abs(endTime - kDefaultEndTime) < 1.0e-14
                ? " (one periodic traversal)\n"
                : " (short/custom run; not one full period)\n")
        << "Base CFL     : " << baseCfl << '\n'
        << "CFL scaling  : CFL_eff = base_CFL * K^(-max(0,(N-2)/4))\n"
        << "Error norm   : overintegrated density "
           "sqrt(integral(error^2)/domain_volume), analysis degree 2N+3\n"
        << "DOFs         : five conservative variables are included\n"
        << "VTK output   : "
        << (vtkOutputDirectory.empty() ? "disabled"
                                       : vtkOutputDirectory.string())
        << " (optional final VTU pieces + PVTU)\n"
        << "Order check  : decreasing density L2 errors and final order "
           ">= N+1-0.75\n";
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
      rows.push_back(runCase(degree, meshSize, endTime, baseCfl, volumeForm,
                             vtkOutputDirectory, mpi));
      if (rows.size() > degreeRowBegin + 1) {
        ConvergenceRow& current = rows.back();
        const ConvergenceRow& previous = rows[rows.size() - 2];
        const double denominator =
            std::log(previous.meshSize / current.meshSize);
        current.densityL2ObservedOrder =
            std::log(previous.densityL2Error / current.densityL2Error) /
            denominator;
        current.densityLinfObservedOrder =
            std::log(previous.densityLinfError /
                     current.densityLinfError) /
            denominator;
      }
      if (mpi.isRoot()) {
        writeCompletedCaseLog(std::cout, rows.back(), mpi.size());
        if (!vtkOutputDirectory.empty()) {
          std::cout << "PVTU                     : "
                    << dgsem::mpiPvtuPath3D(
                           vtkOutputDirectory,
                           visualizationBaseName(degree, meshSize,
                                                 volumeForm))
                    << '\n';
        }
      }
    }
  }

  if (mpi.isRoot()) {
    writeCsv(csvPath, rows, mpi.size(), endTime, volumeForm);
    bool allVerified = true;
    for (int degree : degrees) {
      const bool verified = degreeConvergenceVerified(rows, degree);
      allVerified = allVerified && verified;
      std::cout << "Degree " << degree << " convergence check: "
                << (verified ? "PASS" : "NOT YET ASYMPTOTIC")
                << " (target order " << degree + 1 << ")\n";
    }
    std::cout << "Overall convergence check: "
              << (allVerified ? "PASS" : "REVIEW") << '\n'
              << "CSV                      : " << csvPath << '\n';
  }
  return 0;
}
