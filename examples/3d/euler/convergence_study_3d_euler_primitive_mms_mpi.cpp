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
constexpr int kNumDerivatives = 4;
constexpr int kTimeDerivative = 0;
constexpr int kXDerivative = 1;
constexpr int kYDerivative = 2;
constexpr int kZDerivative = 3;
constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kGamma = 1.4;
constexpr double kLeft = 0.0;
constexpr double kRight = 1.0;
constexpr double kDefaultEndTime = 0.2;
constexpr double kDefaultBaseCfl = 0.15;
const std::array<const char*, kNumVariables> kVariableNames = {
    "density", "velocity_x", "velocity_y", "velocity_z", "pressure"};
const std::array<const char*, kNumVariables> kVariableLabels = {
    "rho", "u", "v", "w", "p"};

enum class GeometryMode {
  kCartesian,
  kCurvilinear,
};

struct PrimitiveState {
  double density = 0.0;
  double velocityX = 0.0;
  double velocityY = 0.0;
  double velocityZ = 0.0;
  double pressure = 0.0;
};

struct PrimitiveJet {
  PrimitiveState value;
  std::array<PrimitiveState, kNumDerivatives> derivative;
};

struct ScalarJet {
  double value = 0.0;
  std::array<double, kNumDerivatives> derivative{};
};

struct ErrorSummary {
  std::array<double, kNumVariables> rmsL2{};
  std::array<double, kNumVariables> linf{};
  double combinedRmsL2 = 0.0;
  double maximumLinf = 0.0;
};

struct FlowDiagnostics {
  double minimumDensity = std::numeric_limits<double>::infinity();
  double maximumDensity = -std::numeric_limits<double>::infinity();
  double minimumPressure = std::numeric_limits<double>::infinity();
  double maximumPressure = -std::numeric_limits<double>::infinity();
};

struct ConvergenceRow {
  int degree = 0;
  int analysisDegree = 0;
  int numElements1D = 0;
  long long numElements = 0;
  long long degreesOfFreedom = 0;
  long long timeSteps = 0;
  double meshSize = 0.0;
  double effectiveCfl = 0.0;
  ErrorSummary errors;
  double observedOrder = std::numeric_limits<double>::quiet_NaN();
  std::array<double, kNumVariables> variableObservedOrders{};
  double expectedOrder = 0.0;
  std::array<double, kNumVariables> conservedChanges{};
  std::array<double, kNumVariables> conservationBalanceErrors{};
  FlowDiagnostics diagnostics;
  double minimumJacobian = 0.0;
  double maximumJacobian = 0.0;
  double metricIdentityResidual = 0.0;
  double wallTimeSeconds = 0.0;
};

ScalarJet sineWave(double mean, double amplitude,
                   const std::array<int, 3>& waveVector,
                   double temporalFrequency, double x, double y, double z,
                   double timeValue, bool cosineWave = false) {
  const double phase =
      2.0 * kPi *
      (static_cast<double>(waveVector[0]) * x +
       static_cast<double>(waveVector[1]) * y +
       static_cast<double>(waveVector[2]) * z -
       temporalFrequency * timeValue);
  const std::array<double, kNumDerivatives> phaseDerivative = {
      -2.0 * kPi * temporalFrequency,
      2.0 * kPi * static_cast<double>(waveVector[0]),
      2.0 * kPi * static_cast<double>(waveVector[1]),
      2.0 * kPi * static_cast<double>(waveVector[2])};

  ScalarJet result;
  if (cosineWave) {
    result.value = mean + amplitude * std::cos(phase);
    for (int direction = 0; direction < kNumDerivatives; ++direction) {
      result.derivative[static_cast<std::size_t>(direction)] =
          -amplitude * std::sin(phase) *
          phaseDerivative[static_cast<std::size_t>(direction)];
    }
  } else {
    result.value = mean + amplitude * std::sin(phase);
    for (int direction = 0; direction < kNumDerivatives; ++direction) {
      result.derivative[static_cast<std::size_t>(direction)] =
          amplitude * std::cos(phase) *
          phaseDerivative[static_cast<std::size_t>(direction)];
    }
  }
  return result;
}

PrimitiveJet manufacturedPrimitiveJet(double x, double y, double z,
                                       double timeValue) {
  // Integer spatial wave vectors make every primitive variable exactly
  // periodic on [0, 1]^3. Distinct directions and temporal frequencies avoid
  // reducing the test to a single advected scalar mode.
  const ScalarJet density = sineWave(
      2.0, 0.20, {1, 1, 1}, 1.0, x, y, z, timeValue);
  const ScalarJet velocityX = sineWave(
      0.5, 0.10, {1, -1, 1}, 0.7, x, y, z, timeValue);
  const ScalarJet velocityY = sineWave(
      -0.3, 0.10, {1, 1, -1}, 0.9, x, y, z, timeValue, true);
  const ScalarJet velocityZ = sineWave(
      0.2, 0.10, {-1, 1, 1}, 1.1, x, y, z, timeValue);
  const ScalarJet pressure = sineWave(
      2.0, 0.20, {2, -1, 1}, 0.8, x, y, z, timeValue, true);

  PrimitiveJet jet;
  jet.value = {density.value, velocityX.value, velocityY.value,
               velocityZ.value, pressure.value};
  for (int direction = 0; direction < kNumDerivatives; ++direction) {
    PrimitiveState& derivative =
        jet.derivative[static_cast<std::size_t>(direction)];
    derivative = {
        density.derivative[static_cast<std::size_t>(direction)],
        velocityX.derivative[static_cast<std::size_t>(direction)],
        velocityY.derivative[static_cast<std::size_t>(direction)],
        velocityZ.derivative[static_cast<std::size_t>(direction)],
        pressure.derivative[static_cast<std::size_t>(direction)]};
  }
  return jet;
}

double totalEnergy(const PrimitiveState& primitive) {
  return primitive.pressure / (kGamma - 1.0) +
         0.5 * primitive.density *
             (primitive.velocityX * primitive.velocityX +
              primitive.velocityY * primitive.velocityY +
              primitive.velocityZ * primitive.velocityZ);
}

double totalEnergyDerivative(const PrimitiveState& primitive,
                             const PrimitiveState& derivative) {
  return derivative.pressure / (kGamma - 1.0) +
         0.5 * derivative.density *
             (primitive.velocityX * primitive.velocityX +
              primitive.velocityY * primitive.velocityY +
              primitive.velocityZ * primitive.velocityZ) +
         primitive.density *
             (primitive.velocityX * derivative.velocityX +
              primitive.velocityY * derivative.velocityY +
              primitive.velocityZ * derivative.velocityZ);
}

dgsem::EulerState3D exactConservativeState(
    const dgsem::EulerEquation3D& equation, double x, double y, double z,
    double timeValue) {
  const PrimitiveState primitive =
      manufacturedPrimitiveJet(x, y, z, timeValue).value;
  return equation.primitiveToConservative(
      primitive.density, primitive.velocityX, primitive.velocityY,
      primitive.velocityZ, primitive.pressure);
}

// The manufactured state is an exact solution of
//
//   U_t + F(U)_x + G(U)_y + H(U)_z = S,
//
// where U = (rho, rho*u, rho*v, rho*w, E)^T. The source is evaluated from
// analytic derivatives of all five primitive variables, not by numerical
// differentiation.
dgsem::EulerState3D manufacturedSource(double x, double y, double z,
                                       double timeValue) {
  const PrimitiveJet jet =
      manufacturedPrimitiveJet(x, y, z, timeValue);
  const PrimitiveState& q = jet.value;
  const PrimitiveState& qt = jet.derivative[kTimeDerivative];
  const PrimitiveState& qx = jet.derivative[kXDerivative];
  const PrimitiveState& qy = jet.derivative[kYDerivative];
  const PrimitiveState& qz = jet.derivative[kZDerivative];

  const double divergenceVelocity =
      qx.velocityX + qy.velocityY + qz.velocityZ;
  const double densitySource =
      qt.density + q.velocityX * qx.density +
      q.velocityY * qy.density + q.velocityZ * qz.density +
      q.density * divergenceVelocity;
  const double momentumXSource =
      q.velocityX * densitySource +
      q.density *
          (qt.velocityX + q.velocityX * qx.velocityX +
           q.velocityY * qy.velocityX + q.velocityZ * qz.velocityX) +
      qx.pressure;
  const double momentumYSource =
      q.velocityY * densitySource +
      q.density *
          (qt.velocityY + q.velocityX * qx.velocityY +
           q.velocityY * qy.velocityY + q.velocityZ * qz.velocityY) +
      qy.pressure;
  const double momentumZSource =
      q.velocityZ * densitySource +
      q.density *
          (qt.velocityZ + q.velocityX * qx.velocityZ +
           q.velocityY * qy.velocityZ + q.velocityZ * qz.velocityZ) +
      qz.pressure;

  const double energy = totalEnergy(q);
  const double energyTime = totalEnergyDerivative(q, qt);
  const double energyX = totalEnergyDerivative(q, qx);
  const double energyY = totalEnergyDerivative(q, qy);
  const double energyZ = totalEnergyDerivative(q, qz);
  const double energySource =
      energyTime + q.velocityX * (energyX + qx.pressure) +
      q.velocityY * (energyY + qy.pressure) +
      q.velocityZ * (energyZ + qz.pressure) +
      (energy + q.pressure) * divergenceVelocity;

  dgsem::EulerState3D source;
  source << densitySource, momentumXSource, momentumYSource,
      momentumZSource, energySource;
  if (!source.allFinite()) {
    throw std::runtime_error("Primitive MMS source is not finite.");
  }
  return source;
}

Eigen::Vector3d periodicWarp(double xi, double eta, double zeta) {
  const double warp =
      std::sin(kPi * xi) * std::sin(kPi * eta) * std::sin(kPi * zeta);
  return {0.5 * (xi + 1.0) + 0.04 * warp,
          0.5 * (eta + 1.0) - 0.03 * warp,
          0.5 * (zeta + 1.0) + 0.025 * warp};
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

GeometryMode parseGeometryMode(const std::string& value) {
  if (value == "cartesian") {
    return GeometryMode::kCartesian;
  }
  if (value == "curvilinear") {
    return GeometryMode::kCurvilinear;
  }
  throw std::invalid_argument(
      "Geometry must be 'cartesian' or 'curvilinear'.");
}

std::string geometryModeName(GeometryMode mode) {
  return mode == GeometryMode::kCartesian ? "cartesian" : "curvilinear";
}

double accuracyCfl(int degree, int numElements1D, double baseCfl) {
  const double exponent =
      std::max(0.0, (static_cast<double>(degree) - 2.0) / 4.0);
  return baseCfl *
         std::pow(1.0 / static_cast<double>(numElements1D), exponent);
}

dgsem::StaticLocalMesh3D buildLocalMesh(
    GeometryMode geometryMode, int numElements1D,
    const dgsem::OrthonormalLegendre3D& reference,
    const dgsem::StaticElementPartition3D& partition) {
  if (geometryMode == GeometryMode::kCartesian) {
    return dgsem::buildStaticLocalCartesianMesh3D(
        kLeft, kRight, kLeft, kRight, kLeft, kRight, numElements1D,
        numElements1D, numElements1D, reference, partition,
        dgsem::CartesianPeriodicFaces3D{true, true, true});
  }
  return dgsem::buildStaticLocalCurvilinearHexMesh3D(
      numElements1D, numElements1D, numElements1D, reference, partition,
      periodicWarp, dgsem::CartesianPeriodicFaces3D{true, true, true});
}

std::array<double, kNumVariables> localFieldTotals(
    const dgsem::DGSpatialOperator3D& spatial,
    const dgsem::Field3D& field) {
  std::array<double, kNumVariables> totals{};
  for (int variable = 0; variable < kNumVariables; ++variable) {
    for (int element = 0; element < spatial.numElements(); ++element) {
      for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
        totals[static_cast<std::size_t>(variable)] +=
            spatial.reference().weights()(node) *
            spatial.mesh().jacobians()(node, element) *
            field.var(variable)(node, element);
      }
    }
  }
  return totals;
}

std::array<double, kNumVariables> globalFieldTotals(
    const dgsem::DGSpatialOperator3D& spatial,
    const dgsem::Field3D& field, MPI_Comm communicator) {
  std::array<double, kNumVariables> totals =
      localFieldTotals(spatial, field);
  for (double& total : totals) {
    total = dgsem::mpiAllReduceSum(total, communicator);
  }
  return totals;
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

std::array<double, kNumVariables> primitiveArray(
    const PrimitiveState& primitive) {
  return {primitive.density, primitive.velocityX, primitive.velocityY,
          primitive.velocityZ, primitive.pressure};
}

ErrorSummary computeGlobalPrimitiveErrors(
    const dgsem::OrthonormalLegendre3D& solutionReference,
    const dgsem::StaticLocalMesh3D& localMesh,
    const dgsem::EulerEquation3D& equation,
    const dgsem::Field3D& numerical, double timeValue,
    MPI_Comm communicator) {
  const AnalysisOperators analysis(solutionReference);
  const dgsem::Mesh3D& mesh = localMesh.mesh();
  std::array<double, kNumVariables> localL2Squared{};
  std::array<double, kNumVariables> localLinf{};
  double localVolume = 0.0;
  Eigen::MatrixXd postConservative(analysis.reference.numNodes(),
                                   kNumVariables);

  for (int element = 0; element < localMesh.numLocalElements(); ++element) {
    const Eigen::VectorXd postX =
        analysis.interpolation * mesh.x().col(element);
    const Eigen::VectorXd postY =
        analysis.interpolation * mesh.y().col(element);
    const Eigen::VectorXd postZ =
        analysis.interpolation * mesh.z().col(element);
    const Eigen::VectorXd xr = analysis.derivativeR * mesh.x().col(element);
    const Eigen::VectorXd xs = analysis.derivativeS * mesh.x().col(element);
    const Eigen::VectorXd xt = analysis.derivativeT * mesh.x().col(element);
    const Eigen::VectorXd yr = analysis.derivativeR * mesh.y().col(element);
    const Eigen::VectorXd ys = analysis.derivativeS * mesh.y().col(element);
    const Eigen::VectorXd yt = analysis.derivativeT * mesh.y().col(element);
    const Eigen::VectorXd zr = analysis.derivativeR * mesh.z().col(element);
    const Eigen::VectorXd zs = analysis.derivativeS * mesh.z().col(element);
    const Eigen::VectorXd zt = analysis.derivativeT * mesh.z().col(element);
    for (int variable = 0; variable < kNumVariables; ++variable) {
      postConservative.col(variable) =
          analysis.interpolation * numerical.var(variable).col(element);
    }

    for (int node = 0; node < analysis.reference.numNodes(); ++node) {
      const double jacobian = determinantAt(
          node, xr, xs, xt, yr, ys, yt, zr, zs, zt);
      if (!(jacobian > 0.0) || !std::isfinite(jacobian)) {
        throw std::runtime_error(
            "Primitive MMS analysis found a non-positive Jacobian.");
      }
      const Eigen::VectorXd conservative =
          postConservative.row(node).transpose();
      const dgsem::EulerState3D numericalPrimitive =
          equation.conservativeToPrimitive(conservative);
      const std::array<double, kNumVariables> exactPrimitive =
          primitiveArray(manufacturedPrimitiveJet(
                             postX(node), postY(node), postZ(node), timeValue)
                             .value);
      const double weight = analysis.reference.weights()(node) * jacobian;
      localVolume += weight;
      for (int variable = 0; variable < kNumVariables; ++variable) {
        const double error =
            numericalPrimitive(variable) -
            exactPrimitive[static_cast<std::size_t>(variable)];
        localL2Squared[static_cast<std::size_t>(variable)] +=
            weight * error * error;
        localLinf[static_cast<std::size_t>(variable)] =
            std::max(localLinf[static_cast<std::size_t>(variable)],
                     std::abs(error));
      }
    }
  }

  const double globalVolume =
      dgsem::mpiAllReduceSum(localVolume, communicator);
  if (!(globalVolume > 0.0) || !std::isfinite(globalVolume)) {
    throw std::runtime_error("Primitive MMS analysis volume is invalid.");
  }
  ErrorSummary errors;
  double combinedSquared = 0.0;
  for (int variable = 0; variable < kNumVariables; ++variable) {
    const std::size_t index = static_cast<std::size_t>(variable);
    const double globalL2Squared =
        dgsem::mpiAllReduceSum(localL2Squared[index], communicator);
    errors.rmsL2[index] = std::sqrt(globalL2Squared / globalVolume);
    errors.linf[index] =
        dgsem::mpiAllReduceMax(localLinf[index], communicator);
    combinedSquared += errors.rmsL2[index] * errors.rmsL2[index];
    errors.maximumLinf = std::max(errors.maximumLinf, errors.linf[index]);
  }
  errors.combinedRmsL2 =
      std::sqrt(combinedSquared / static_cast<double>(kNumVariables));
  return errors;
}

FlowDiagnostics computeGlobalFlowDiagnostics(
    const dgsem::EulerEquation3D& equation,
    const dgsem::Field3D& state, MPI_Comm communicator) {
  FlowDiagnostics local;
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      Eigen::VectorXd conservative(kNumVariables);
      for (int variable = 0; variable < kNumVariables; ++variable) {
        conservative(variable) = state.var(variable)(node, element);
      }
      const double density = equation.density(conservative);
      const double pressure = equation.pressure(conservative);
      local.minimumDensity = std::min(local.minimumDensity, density);
      local.maximumDensity = std::max(local.maximumDensity, density);
      local.minimumPressure = std::min(local.minimumPressure, pressure);
      local.maximumPressure = std::max(local.maximumPressure, pressure);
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
  return global;
}

std::string visualizationBaseName(GeometryMode geometryMode, int degree,
                                  int numElements1D) {
  return "primitive_mms_3d_" + geometryModeName(geometryMode) + "_N" +
         std::to_string(degree) + "_K" +
         std::to_string(numElements1D) + "_final";
}

dgsem::Field3D makeVisualizationField(
    const dgsem::EulerEquation3D& equation,
    const dgsem::Mesh3D& mesh, const dgsem::Field3D& state,
    double timeValue) {
  dgsem::Field3D output(2 * kNumVariables, state.numNodesPerElement(),
                        state.numElements());
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      Eigen::VectorXd conservative(kNumVariables);
      for (int variable = 0; variable < kNumVariables; ++variable) {
        conservative(variable) = state.var(variable)(node, element);
      }
      const dgsem::EulerState3D numericalPrimitive =
          equation.conservativeToPrimitive(conservative);
      const std::array<double, kNumVariables> exactPrimitive =
          primitiveArray(manufacturedPrimitiveJet(
                             mesh.x()(node, element),
                             mesh.y()(node, element),
                             mesh.z()(node, element), timeValue)
                             .value);
      for (int variable = 0; variable < kNumVariables; ++variable) {
        output.var(variable)(node, element) =
            numericalPrimitive(variable);
        output.var(kNumVariables + variable)(node, element) =
            numericalPrimitive(variable) -
            exactPrimitive[static_cast<std::size_t>(variable)];
      }
    }
  }
  return output;
}

std::vector<std::string> visualizationVariableNames() {
  std::vector<std::string> names;
  names.reserve(2 * kNumVariables);
  for (const char* name : kVariableNames) {
    names.emplace_back(name);
  }
  for (const char* name : kVariableNames) {
    names.emplace_back(std::string(name) + "_error");
  }
  return names;
}

ConvergenceRow runCase(
    GeometryMode geometryMode, int degree, int numElements1D,
    double endTime, double baseCfl,
    const std::filesystem::path& vtkOutputDirectory,
    const dgsem::MPIEnvironment& mpi) {
  const int numGlobalElements =
      dgsem::CartesianHexMeshGenerator3D::numElements(
          numElements1D, numElements1D, numElements1D);
  if (numGlobalElements < mpi.size()) {
    throw std::invalid_argument(
        "Primitive MMS convergence requires at least one element per MPI "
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
  const dgsem::StaticLocalMesh3D localMesh = buildLocalMesh(
      geometryMode, numElements1D, reference, partition);
  const dgsem::MPIInterfaceExchangeCache3D exchangeCache(
      localMesh, reference, mpi.communicator());

  auto equation = std::make_shared<dgsem::EulerEquation3D>(kGamma);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  auto volumeFlux = std::make_shared<dgsem::EulerRanochaFlux3D>();
  auto volumeIntegral =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral3D>(volumeFlux);
  const dgsem::SourceTermFunction3D sourceTerm =
      [](const dgsem::HyperbolicEquation3D& equation,
         const Eigen::VectorXd& state, const Eigen::Vector3d& coordinate,
         double timeValue) {
        (void)equation;
        (void)state;
        return manufacturedSource(coordinate.x(), coordinate.y(),
                                  coordinate.z(), timeValue);
      };
  dgsem::DGSpatialOperator3D spatial(
      reference, localMesh.meshPtr(), equation, surfaceFlux, boundary,
      volumeIntegral, sourceTerm);
  const dgsem::RK4Integrator3D integrator;
  const dgsem::NoOpHyperbolicStageHook3D stageHook;

  const dgsem::Field3D initial = spatial.sample(
      [&equation](double x, double y, double z) {
        return exactConservativeState(*equation, x, y, z, 0.0);
      });
  dgsem::Field3D numerical = initial;
  const std::array<double, kNumVariables> initialTotals =
      globalFieldTotals(spatial, initial, mpi.communicator());
  std::array<double, kNumVariables> localIntegratedSource{};
  const double effectiveCfl =
      accuracyCfl(degree, numElements1D, baseCfl);

  double time = 0.0;
  long long timeSteps = 0;
  const auto start = std::chrono::steady_clock::now();
  while (time < endTime) {
    const double estimate = spatial.estimateGlobalHyperbolicDt(
        numerical, effectiveCfl, mpi.communicator());
    const double step = std::min(estimate, endTime - time);
    if (!std::isfinite(step) || !(step > 0.0)) {
      throw std::runtime_error(
          "Primitive MMS convergence CFL estimate is not usable.");
    }
    // This MMS source is analytic in space and time and independent of the
    // numerical state, so Simpson/RK4 quadrature at the RK abscissae gives the
    // same source integral used by the four core RHS evaluations.
    const Eigen::VectorXd sourceStart =
        spatial.localSourceIntegral(numerical, time);
    const Eigen::VectorXd sourceMiddle =
        spatial.localSourceIntegral(numerical, time + 0.5 * step);
    const Eigen::VectorXd sourceEnd =
        spatial.localSourceIntegral(numerical, time + step);
    integrator.stepHyperbolicWithMPIInterfaceFaces(
        spatial, numerical, time, step, localMesh, stageHook, exchangeCache);
    for (int variable = 0; variable < kNumVariables; ++variable) {
      localIntegratedSource[static_cast<std::size_t>(variable)] +=
          (step / 6.0) *
          (sourceStart(variable) + 4.0 * sourceMiddle(variable) +
           sourceEnd(variable));
    }
    time += step;
    ++timeSteps;
  }
  const double localWallTime = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - start).count();

  const ErrorSummary errors = computeGlobalPrimitiveErrors(
      reference, localMesh, *equation, numerical, endTime,
      mpi.communicator());
  const std::array<double, kNumVariables> finalTotals =
      globalFieldTotals(spatial, numerical, mpi.communicator());
  std::array<double, kNumVariables> integratedSource{};
  std::array<double, kNumVariables> conservedChanges{};
  std::array<double, kNumVariables> balanceErrors{};
  for (int variable = 0; variable < kNumVariables; ++variable) {
    const std::size_t index = static_cast<std::size_t>(variable);
    integratedSource[index] = dgsem::mpiAllReduceSum(
        localIntegratedSource[index], mpi.communicator());
    conservedChanges[index] = finalTotals[index] - initialTotals[index];
    balanceErrors[index] = conservedChanges[index] - integratedSource[index];
  }

  const FlowDiagnostics diagnostics = computeGlobalFlowDiagnostics(
      *equation, numerical, mpi.communicator());
  if (!vtkOutputDirectory.empty()) {
    const dgsem::Field3D visualization = makeVisualizationField(
        *equation, localMesh.mesh(), numerical, endTime);
    dgsem::writeMPIFieldSolutionVtu3D(
        vtkOutputDirectory,
        visualizationBaseName(geometryMode, degree, numElements1D),
        reference, localMesh.mesh(), localMesh, visualization,
        visualizationVariableNames(), endTime, mpi.communicator());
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
  row.analysisDegree = 2 * degree + 3;
  row.numElements1D = numElements1D;
  row.numElements = numGlobalElements;
  row.degreesOfFreedom =
      static_cast<long long>(numGlobalElements) * nodes1D * nodes1D *
      nodes1D * static_cast<long long>(kNumVariables);
  row.timeSteps = timeSteps;
  row.meshSize = (kRight - kLeft) /
                 static_cast<double>(numElements1D);
  row.effectiveCfl = effectiveCfl;
  row.errors = errors;
  row.variableObservedOrders.fill(
      std::numeric_limits<double>::quiet_NaN());
  row.expectedOrder = static_cast<double>(degree + 1);
  row.conservedChanges = conservedChanges;
  row.conservationBalanceErrors = balanceErrors;
  row.diagnostics = diagnostics;
  row.minimumJacobian = minimumJacobian;
  row.maximumJacobian = maximumJacobian;
  row.metricIdentityResidual = metricResidual;
  row.wallTimeSeconds = wallTime;
  return row;
}

void updateObservedOrders(const ConvergenceRow& previous,
                          ConvergenceRow& current) {
  const double denominator =
      std::log(previous.meshSize / current.meshSize);
  current.observedOrder =
      std::log(previous.errors.combinedRmsL2 /
               current.errors.combinedRmsL2) /
      denominator;
  for (int variable = 0; variable < kNumVariables; ++variable) {
    const std::size_t index = static_cast<std::size_t>(variable);
    current.variableObservedOrders[index] =
        std::log(previous.errors.rmsL2[index] /
                 current.errors.rmsL2[index]) /
        denominator;
  }
}

void writeMaybeNan(std::ostream& out, double value) {
  if (std::isnan(value)) {
    out << "nan";
  } else {
    out << value;
  }
}

void writeCsv(const std::filesystem::path& path,
              const std::vector<ConvergenceRow>& rows,
              GeometryMode geometryMode, int mpiRanks, double endTime) {
  if (!path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path());
  }
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open primitive MMS CSV: " +
                             path.string());
  }
  out << "geometry,degree,analysis_degree,mpi_ranks,num_elements_x,"
         "num_elements_y,num_elements_z,num_elements,dofs,mesh_size,"
         "effective_cfl,time_steps,end_time,rms_l2_error,max_linf_error,"
         "observed_order,expected_order";
  for (const char* name : kVariableNames) {
    out << ',' << name << "_rms_l2_error";
  }
  for (const char* name : kVariableNames) {
    out << ',' << name << "_linf_error";
  }
  for (const char* name : kVariableNames) {
    out << ',' << name << "_observed_order";
  }
  out << ",mass_change,momentum_x_change,momentum_y_change,"
         "momentum_z_change,total_energy_change,mass_balance_error,"
         "momentum_x_balance_error,momentum_y_balance_error,"
         "momentum_z_balance_error,total_energy_balance_error,"
         "min_density,max_density,min_pressure,max_pressure,min_jacobian,"
         "max_jacobian,metric_identity_residual,wall_time_seconds\n";
  out << std::setprecision(16);

  for (const ConvergenceRow& row : rows) {
    out << geometryModeName(geometryMode) << ',' << row.degree << ','
        << row.analysisDegree << ',' << mpiRanks << ','
        << row.numElements1D << ',' << row.numElements1D << ','
        << row.numElements1D << ',' << row.numElements << ','
        << row.degreesOfFreedom << ',' << row.meshSize << ','
        << row.effectiveCfl << ',' << row.timeSteps << ',' << endTime << ','
        << row.errors.combinedRmsL2 << ',' << row.errors.maximumLinf << ',';
    writeMaybeNan(out, row.observedOrder);
    out << ',' << row.expectedOrder;
    for (double value : row.errors.rmsL2) {
      out << ',' << value;
    }
    for (double value : row.errors.linf) {
      out << ',' << value;
    }
    for (double value : row.variableObservedOrders) {
      out << ',';
      writeMaybeNan(out, value);
    }
    for (double value : row.conservedChanges) {
      out << ',' << value;
    }
    for (double value : row.conservationBalanceErrors) {
      out << ',' << value;
    }
    out << ',' << row.diagnostics.minimumDensity << ','
        << row.diagnostics.maximumDensity << ','
        << row.diagnostics.minimumPressure << ','
        << row.diagnostics.maximumPressure << ','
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
      << ", rms_l2_error = " << std::scientific << std::setprecision(6)
      << row.errors.combinedRmsL2
      << ", max_linf_error = " << row.errors.maximumLinf;
  if (!std::isnan(row.observedOrder)) {
    out << ", order = " << std::defaultfloat << std::setprecision(6)
        << row.observedOrder;
  }
  out << ", expected = " << std::defaultfloat
      << static_cast<int>(row.expectedOrder)
      << ", variable_l2 = [";
  for (int variable = 0; variable < kNumVariables; ++variable) {
    if (variable > 0) {
      out << ", ";
    }
    out << kVariableLabels[static_cast<std::size_t>(variable)] << '='
        << std::scientific << std::setprecision(6)
        << row.errors.rmsL2[static_cast<std::size_t>(variable)];
  }
  out << "]";
  if (!std::isnan(row.observedOrder)) {
    out << ", variable_orders = [";
    for (int variable = 0; variable < kNumVariables; ++variable) {
      if (variable > 0) {
        out << ", ";
      }
      out << kVariableLabels[static_cast<std::size_t>(variable)] << '='
          << std::defaultfloat << std::setprecision(5)
          << row.variableObservedOrders[static_cast<std::size_t>(variable)];
    }
    out << "]";
  }
  out << ", dofs = " << row.degreesOfFreedom
      << ", mesh_size = " << std::scientific << std::setprecision(6)
      << row.meshSize << ", mass_change = " << row.conservedChanges[0]
      << ", momentum_change = [" << row.conservedChanges[1] << ", "
      << row.conservedChanges[2] << ", " << row.conservedChanges[3] << "]"
      << ", energy_change = " << row.conservedChanges[4]
      << ", source_balance_error = [";
  for (int variable = 0; variable < kNumVariables; ++variable) {
    if (variable > 0) {
      out << ", ";
    }
    out << row.conservationBalanceErrors[static_cast<std::size_t>(variable)];
  }
  out << "]"
      << ", rho_range = [" << row.diagnostics.minimumDensity << ", "
      << row.diagnostics.maximumDensity << "]"
      << ", pressure_range = [" << row.diagnostics.minimumPressure << ", "
      << row.diagnostics.maximumPressure << "]"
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
                "docs/results/3d/euler/primitive_mms_mpi/"
                "primitive_mms_3d_mpi_convergence.csv");
  const std::vector<int> degrees =
      argc > 2 ? parsePositiveIntegerList(argv[2], "Degree")
               : std::vector<int>{3};
  const std::vector<int> meshSizes =
      argc > 3 ? parsePositiveIntegerList(argv[3], "Mesh size")
               : std::vector<int>{10, 20, 40};
  const double endTime =
      argc > 4 ? std::stod(argv[4]) : kDefaultEndTime;
  const double baseCfl =
      argc > 5 ? std::stod(argv[5]) : kDefaultBaseCfl;
  const GeometryMode geometryMode =
      argc > 6 ? parseGeometryMode(argv[6]) : GeometryMode::kCartesian;
  const std::filesystem::path vtkOutputDirectory =
      argc > 7 && std::string(argv[7]) != "none"
          ? std::filesystem::path(argv[7])
          : std::filesystem::path();
  if (!std::isfinite(endTime) || !(endTime > 0.0) ||
      !std::isfinite(baseCfl) || !(baseCfl > 0.0)) {
    throw std::invalid_argument("End time and base CFL must be finite > 0.");
  }

  if (mpi.isRoot()) {
    const dgsem::EulerEquation3D equation(kGamma);
    const dgsem::RusanovFlux3D surfaceFlux;
    const dgsem::EulerRanochaFlux3D volumeFlux;
    std::cout
        << "DGSEM 3D Euler full-primitive manufactured-solution MPI "
           "convergence study\n"
        << "Equation     : " << equation.name()
        << " with analytic conservative source\n"
        << "Source term  : core pointwise S(U,x,t) interface\n"
        << "Variables    : density, velocity_x, velocity_y, velocity_z, "
           "pressure all vary\n"
        << "Surface flux : " << surfaceFlux.name() << '\n'
        << "Volume flux  : " << volumeFlux.name()
        << " (flux differencing)\n"
        << "Boundary     : Periodic\n"
        << "Domain       : [0, 1] x [0, 1] x [0, 1]\n"
        << "Geometry     : " << geometryModeName(geometryMode) << '\n'
        << "Integrator   : classical RK4 with core stage-time source "
           "evaluation\n"
        << "MPI ranks    : " << mpi.size() << '\n'
        << "Degrees      : " << joinIntegerList(degrees) << '\n'
        << "Mesh sizes   : " << joinIntegerList(meshSizes) << '\n'
        << "Gamma        : " << kGamma << '\n'
        << "Time span    : [0, " << endTime << "]\n"
        << "Base CFL     : " << baseCfl << '\n'
        << "CFL scaling  : CFL_eff = base_CFL * K^(-max(0,(N-2)/4))\n"
        << "Error norm   : combined primitive RMS L2 plus individual "
           "rho/u/v/w/p RMS L2 and Linf, analysis degree 2N+3\n"
        << "DOFs         : five conservative variables are included\n"
        << "Conservation : change minus RK4-integrated source is reported\n"
        << "VTK output   : "
        << (vtkOutputDirectory.empty() ? "disabled"
                                       : vtkOutputDirectory.string())
        << " (optional final VTU pieces + PVTU)\n"
        << "Order output : observed order and expected N+1; no automatic "
           "pass/fail decision\n";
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
      rows.push_back(runCase(geometryMode, degree, meshSize, endTime,
                             baseCfl, vtkOutputDirectory, mpi));
      if (rows.size() > degreeRowBegin + 1) {
        updateObservedOrders(rows[rows.size() - 2], rows.back());
      }
      if (mpi.isRoot()) {
        writeCompletedCaseLog(std::cout, rows.back(), mpi.size());
        if (!vtkOutputDirectory.empty()) {
          std::cout << "PVTU                     : "
                    << dgsem::mpiPvtuPath3D(
                           vtkOutputDirectory,
                           visualizationBaseName(geometryMode, degree,
                                                 meshSize))
                    << '\n';
        }
      }
    }
  }

  if (mpi.isRoot()) {
    writeCsv(csvPath, rows, geometryMode, mpi.size(), endTime);
    std::cout << "CSV                      : " << csvPath << '\n';
  }
  return 0;
}
