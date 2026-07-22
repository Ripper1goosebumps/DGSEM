#include "dgsem2d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kGamma = 1.4;
constexpr double kXLeft = 0.0;
constexpr double kXRight = 1.0;
constexpr double kYBottom = 0.0;
constexpr double kYTop = 1.0;
constexpr double kEndTime = 1.0;
constexpr double kCfl = 0.15;
constexpr int kDegree = 3;
constexpr int kAnalysisDegree = 2 * kDegree + 3;
constexpr int kNumVariables = 4;

const std::array<int, 5> kMeshSizes = {16, 32, 64, 128, 256};
const std::array<int, 4> kFineMeshSizes = {32, 64, 128, 256};
const std::array<const char*, kNumVariables> kVariableNames = {
    "density", "velocity_x", "velocity_y", "pressure"};
const std::array<const char*, kNumVariables> kVariableLabels = {
    "rho", "u", "v", "p"};

enum class VolumeForm {
  kStandard,
  kRanochaFluxDifferencing,
};

struct Options {
  bool fineOnly = false;
  bool runStandard = true;
  bool runFluxDifferencing = true;
};

struct PrimitiveState {
  double density = 0.0;
  double velocityX = 0.0;
  double velocityY = 0.0;
  double pressure = 0.0;
};

struct PrimitiveJet {
  PrimitiveState value;
  PrimitiveState timeDerivative;
  PrimitiveState xDerivative;
  PrimitiveState yDerivative;
};

struct ErrorSummary {
  std::array<double, kNumVariables> rmsL2{};
  std::array<double, kNumVariables> linf{};
};

struct CaseResult {
  ErrorSummary errors;
  int numTimeSteps = 0;
};

struct ConvergenceRow {
  std::string volumeForm;
  int degree = 0;
  int analysisDegree = 0;
  int numElementsX = 0;
  int numElementsY = 0;
  int numRanks = 0;
  int numTimeSteps = 0;
  double meshSize = 0.0;
  ErrorSummary errors;
  std::array<double, kNumVariables> rmsL2Order{};
  std::array<double, kNumVariables> linfOrder{};
  double expectedOrder = 0.0;
};

Options parseOptions(int argc, char** argv) {
  Options options;
  for (int argument = 1; argument < argc; ++argument) {
    const std::string value = argv[argument];
    if (value == "--fine-only") {
      options.fineOnly = true;
    } else if (value == "--standard-only") {
      options.runStandard = true;
      options.runFluxDifferencing = false;
    } else if (value == "--fd-only") {
      options.runStandard = false;
      options.runFluxDifferencing = true;
    } else {
      throw std::invalid_argument(
          "Unknown option '" + value +
          "'. Supported options: --fine-only, --standard-only, --fd-only.");
    }
  }
  return options;
}

std::vector<int> selectedMeshSizes(const Options& options) {
  if (options.fineOnly) {
    return {kFineMeshSizes.begin(), kFineMeshSizes.end()};
  }
  return {kMeshSizes.begin(), kMeshSizes.end()};
}

std::vector<VolumeForm> selectedVolumeForms(const Options& options) {
  std::vector<VolumeForm> forms;
  if (options.runStandard) {
    forms.push_back(VolumeForm::kStandard);
  }
  if (options.runFluxDifferencing) {
    forms.push_back(VolumeForm::kRanochaFluxDifferencing);
  }
  return forms;
}

std::string volumeFormName(VolumeForm form) {
  switch (form) {
    case VolumeForm::kStandard:
      return "StandardVolumeIntegral2D";
    case VolumeForm::kRanochaFluxDifferencing:
      return "FluxDifferencingVolumeIntegral2D(EulerRanochaFlux2D)";
  }
  throw std::logic_error("Unknown volume form.");
}

PrimitiveJet manufacturedPrimitiveJet(double x, double y,
                                       double timeValue) {
  const double omega = 2.0 * kPi;
  const double thetaDensity = omega * (x + y - timeValue);
  const double thetaVelocityX = omega * (2.0 * x - y + timeValue);
  const double thetaVelocityY = omega * (x - 2.0 * y + 2.0 * timeValue);
  const double thetaPressure = omega * (2.0 * x + y - timeValue);

  const double sinDensity = std::sin(thetaDensity);
  const double cosDensity = std::cos(thetaDensity);
  const double sinVelocityX = std::sin(thetaVelocityX);
  const double cosVelocityX = std::cos(thetaVelocityX);
  const double sinVelocityY = std::sin(thetaVelocityY);
  const double cosVelocityY = std::cos(thetaVelocityY);
  const double sinPressure = std::sin(thetaPressure);
  const double cosPressure = std::cos(thetaPressure);

  PrimitiveJet jet;
  jet.value = {1.0 + 0.20 * sinDensity,
               1.0 + 0.20 * cosVelocityX,
               0.5 + 0.15 * sinVelocityY,
               2.0 + 0.20 * cosPressure};

  jet.xDerivative = {0.20 * omega * cosDensity,
                     -0.40 * omega * sinVelocityX,
                     0.15 * omega * cosVelocityY,
                     -0.40 * omega * sinPressure};
  jet.yDerivative = {0.20 * omega * cosDensity,
                     0.20 * omega * sinVelocityX,
                     -0.30 * omega * cosVelocityY,
                     -0.20 * omega * sinPressure};
  jet.timeDerivative = {-0.20 * omega * cosDensity,
                        -0.20 * omega * sinVelocityX,
                        0.30 * omega * cosVelocityY,
                        0.20 * omega * sinPressure};
  return jet;
}

Eigen::Vector4d exactConservativeState(const dgsem::EulerEquation2D& equation,
                                       double x, double y,
                                       double timeValue) {
  const PrimitiveState primitive =
      manufacturedPrimitiveJet(x, y, timeValue).value;
  return equation.primitiveToConservative(
      primitive.density, primitive.velocityX, primitive.velocityY,
      primitive.pressure);
}

double totalEnergy(const PrimitiveState& primitive) {
  return primitive.pressure / (kGamma - 1.0) +
         0.5 * primitive.density *
             (primitive.velocityX * primitive.velocityX +
              primitive.velocityY * primitive.velocityY);
}

double totalEnergyDerivative(const PrimitiveState& primitive,
                             const PrimitiveState& derivative) {
  return derivative.pressure / (kGamma - 1.0) +
         0.5 * derivative.density *
             (primitive.velocityX * primitive.velocityX +
              primitive.velocityY * primitive.velocityY) +
         primitive.density *
             (primitive.velocityX * derivative.velocityX +
              primitive.velocityY * derivative.velocityY);
}

// The manufactured state is an exact solution of
//
//   U_t + F(U)_x + G(U)_y = S,
//   U = (rho, rho*u, rho*v, E)^T,
//   E = p/(gamma - 1) + rho*(u^2 + v^2)/2,
//
// with the following source, written in primitive-variable derivatives:
//
//   S_rho  = rho_t + u*rho_x + v*rho_y + rho*(u_x + v_y),
//   S_rhou = u*S_rho + rho*(u_t + u*u_x + v*u_y) + p_x,
//   S_rhov = v*S_rho + rho*(v_t + u*v_x + v*v_y) + p_y,
//   S_E    = E_t + u*(E_x + p_x) + v*(E_y + p_y)
//                  + (E + p)*(u_x + v_y).
//
// For alpha in {t, x, y}, the energy derivative used below is
//
//   E_alpha = p_alpha/(gamma - 1)
//           + rho_alpha*(u^2 + v^2)/2
//           + rho*(u*u_alpha + v*v_alpha).
Eigen::Vector4d manufacturedSource(double x, double y, double timeValue) {
  const PrimitiveJet jet = manufacturedPrimitiveJet(x, y, timeValue);
  const PrimitiveState& q = jet.value;
  const PrimitiveState& qt = jet.timeDerivative;
  const PrimitiveState& qx = jet.xDerivative;
  const PrimitiveState& qy = jet.yDerivative;

  const double divergenceVelocity = qx.velocityX + qy.velocityY;
  const double densitySource =
      qt.density + q.velocityX * qx.density +
      q.velocityY * qy.density + q.density * divergenceVelocity;

  const double momentumXSource =
      q.velocityX * densitySource +
      q.density *
          (qt.velocityX + q.velocityX * qx.velocityX +
           q.velocityY * qy.velocityX) +
      qx.pressure;
  const double momentumYSource =
      q.velocityY * densitySource +
      q.density *
          (qt.velocityY + q.velocityX * qx.velocityY +
           q.velocityY * qy.velocityY) +
      qy.pressure;

  const double energy = totalEnergy(q);
  const double energyTime = totalEnergyDerivative(q, qt);
  const double energyX = totalEnergyDerivative(q, qx);
  const double energyY = totalEnergyDerivative(q, qy);
  const double energySource =
      energyTime + q.velocityX * (energyX + qx.pressure) +
      q.velocityY * (energyY + qy.pressure) +
      (energy + q.pressure) * divergenceVelocity;

  Eigen::Vector4d source;
  source << densitySource, momentumXSource, momentumYSource, energySource;
  return source;
}

dgsem::Field2D sourceField(const dgsem::DGSpatialOperator2D& spatial,
                           double timeValue) {
  dgsem::Field2D source(spatial.numVariables(), spatial.numNodesPerElement(),
                        spatial.numElements());
  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d nodalSource =
          manufacturedSource(spatial.physicalNodesX()(node, element),
                             spatial.physicalNodesY()(node, element),
                             timeValue);
      for (int variable = 0; variable < kNumVariables; ++variable) {
        source.var(variable)(node, element) = nodalSource(variable);
      }
    }
  }
  return source;
}

dgsem::Field2D computeRhsWithSource(
    const dgsem::DGSpatialOperator2D& spatial,
    const dgsem::StaticLocalMesh2D& localMesh,
    const dgsem::MPIInterfaceExchangeCache2D& exchangeCache,
    const dgsem::Field2D& state, double timeValue) {
  dgsem::Field2D rhs = spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
      state, timeValue, localMesh, exchangeCache);
  rhs += sourceField(spatial, timeValue);
  return rhs;
}

void rk4StepWithSource(
    const dgsem::DGSpatialOperator2D& spatial,
    const dgsem::StaticLocalMesh2D& localMesh,
    const dgsem::MPIInterfaceExchangeCache2D& exchangeCache,
    dgsem::Field2D& state, double timeValue, double dt) {
  const dgsem::Field2D k1 = computeRhsWithSource(
      spatial, localMesh, exchangeCache, state, timeValue);
  const dgsem::Field2D k2 = computeRhsWithSource(
      spatial, localMesh, exchangeCache, state + 0.5 * dt * k1,
      timeValue + 0.5 * dt);
  const dgsem::Field2D k3 = computeRhsWithSource(
      spatial, localMesh, exchangeCache, state + 0.5 * dt * k2,
      timeValue + 0.5 * dt);
  const dgsem::Field2D k4 = computeRhsWithSource(
      spatial, localMesh, exchangeCache, state + dt * k3,
      timeValue + dt);
  state += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}

std::pair<dgsem::Field2D, int> solveWithSource(
    const dgsem::DGSpatialOperator2D& spatial,
    const dgsem::StaticLocalMesh2D& localMesh,
    const dgsem::Field2D& initialState, MPI_Comm communicator) {
  dgsem::Field2D state = initialState;
  const dgsem::MPIInterfaceExchangeCache2D exchangeCache(
      localMesh, spatial.reference(), communicator);
  double timeValue = 0.0;
  int numTimeSteps = 0;

  while (timeValue < kEndTime) {
    const double dtEstimate =
        spatial.estimateGlobalHyperbolicDt(state, kCfl, communicator);
    const double dt = std::min(dtEstimate, kEndTime - timeValue);
    if (!(dt > 0.0) || !std::isfinite(dt)) {
      throw std::runtime_error(
          "Primitive MMS MPI convergence produced an invalid time step.");
    }
    rk4StepWithSource(spatial, localMesh, exchangeCache, state, timeValue, dt);
    timeValue += dt;
    ++numTimeSteps;
  }
  return {std::move(state), numTimeSteps};
}

Eigen::MatrixXd interpolationMatrix(
    const dgsem::OrthonormalLegendre2D& solutionReference,
    const dgsem::OrthonormalLegendre2D& analysisReference) {
  const Eigen::MatrixXd nodalToModal =
      solutionReference.vandermonde().colPivHouseholderQr().solve(
          Eigen::MatrixXd::Identity(solutionReference.numNodes(),
                                    solutionReference.numNodes()));
  Eigen::MatrixXd interpolation(analysisReference.numNodes(),
                                solutionReference.numNodes());
  for (int node = 0; node < analysisReference.numNodes(); ++node) {
    interpolation.row(node) =
        solutionReference
            .evalBasis(analysisReference.rNodes()(node),
                       analysisReference.sNodes()(node))
            .transpose() *
        nodalToModal;
  }
  return interpolation;
}

std::array<double, kNumVariables> primitiveArray(
    const PrimitiveState& primitive) {
  return {primitive.density, primitive.velocityX, primitive.velocityY,
          primitive.pressure};
}

std::array<double, kNumVariables> conservativeToPrimitiveArray(
    const Eigen::Vector4d& conservative) {
  const double density =
      conservative(dgsem::EulerEquation2D::kDensityIndex);
  if (!(density > 0.0)) {
    throw std::runtime_error(
        "Primitive MMS error analysis encountered non-positive density.");
  }
  const double momentumX =
      conservative(dgsem::EulerEquation2D::kMomentumXIndex);
  const double momentumY =
      conservative(dgsem::EulerEquation2D::kMomentumYIndex);
  const double energy =
      conservative(dgsem::EulerEquation2D::kEnergyIndex);
  const double velocityX = momentumX / density;
  const double velocityY = momentumY / density;
  const double pressure =
      (kGamma - 1.0) *
      (energy - 0.5 * (momentumX * momentumX + momentumY * momentumY) /
                    density);
  if (!(pressure > 0.0)) {
    throw std::runtime_error(
        "Primitive MMS error analysis encountered non-positive pressure.");
  }
  return {density, velocityX, velocityY, pressure};
}

ErrorSummary computeGlobalPrimitiveErrors(
    const dgsem::OrthonormalLegendre2D& solutionReference,
    const dgsem::StaticLocalMesh2D& localMesh,
    const dgsem::Field2D& numerical, int numElementsX, int numElementsY,
    MPI_Comm communicator) {
  const dgsem::OrthonormalLegendre2D analysisReference(kAnalysisDegree);
  const Eigen::MatrixXd interpolation =
      interpolationMatrix(solutionReference, analysisReference);
  const double dx =
      (kXRight - kXLeft) / static_cast<double>(numElementsX);
  const double dy =
      (kYTop - kYBottom) / static_cast<double>(numElementsY);
  const double elementJacobian = 0.25 * dx * dy;
  const double domainArea =
      (kXRight - kXLeft) * (kYTop - kYBottom);

  std::array<double, kNumVariables> localL2Squared{};
  std::array<double, kNumVariables> localLinf{};
  Eigen::MatrixXd analysisConservative(analysisReference.numNodes(),
                                       kNumVariables);

  for (int localElement = 0;
       localElement < localMesh.numLocalElements(); ++localElement) {
    const int globalElement = localMesh.globalElement(localElement);
    const int elementX = globalElement % numElementsX;
    const int elementY = globalElement / numElementsX;
    if (elementY >= numElementsY) {
      throw std::out_of_range(
          "Primitive MMS local element lies outside the Cartesian mesh.");
    }

    for (int variable = 0; variable < kNumVariables; ++variable) {
      analysisConservative.col(variable) =
          interpolation * numerical.var(variable).col(localElement);
    }

    for (int node = 0; node < analysisReference.numNodes(); ++node) {
      const double r = analysisReference.rNodes()(node);
      const double s = analysisReference.sNodes()(node);
      const double x =
          kXLeft +
          (static_cast<double>(elementX) + 0.5 * (r + 1.0)) * dx;
      const double y =
          kYBottom +
          (static_cast<double>(elementY) + 0.5 * (s + 1.0)) * dy;

      const Eigen::Vector4d conservative =
          analysisConservative.row(node).transpose();
      const auto numericalPrimitive =
          conservativeToPrimitiveArray(conservative);
      const auto exactPrimitive = primitiveArray(
          manufacturedPrimitiveJet(x, y, kEndTime).value);
      const double quadratureWeight =
          analysisReference.weights()(node) * elementJacobian;

      for (int variable = 0; variable < kNumVariables; ++variable) {
        const double error =
            numericalPrimitive[variable] - exactPrimitive[variable];
        localL2Squared[variable] += quadratureWeight * error * error;
        localLinf[variable] =
            std::max(localLinf[variable], std::abs(error));
      }
    }
  }

  ErrorSummary summary;
  for (int variable = 0; variable < kNumVariables; ++variable) {
    const double globalL2Squared =
        dgsem::mpiAllReduceSum(localL2Squared[variable], communicator);
    summary.rmsL2[variable] = std::sqrt(globalL2Squared / domainArea);
    summary.linf[variable] =
        dgsem::mpiAllReduceMax(localLinf[variable], communicator);
  }
  return summary;
}

std::shared_ptr<dgsem::VolumeIntegral2D> makeVolumeIntegral(
    VolumeForm form) {
  if (form == VolumeForm::kStandard) {
    return std::make_shared<dgsem::StandardVolumeIntegral2D>();
  }
  return std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
      std::make_shared<dgsem::EulerRanochaFlux2D>());
}

CaseResult runCase(VolumeForm form, int numElementsPerDirection,
                   const dgsem::MPIEnvironment& mpi) {
  const dgsem::OrthonormalLegendre2D reference(kDegree);
  auto globalMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      kXLeft, kXRight, kYBottom, kYTop, numElementsPerDirection,
      numElementsPerDirection, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  if (mpi.size() > globalMesh->numElements()) {
    throw std::invalid_argument(
        "Primitive MMS MPI convergence requires no more ranks than global "
        "elements. Use --fine-only with 1024 ranks.");
  }

  const dgsem::StaticElementPartition2D partition(
      globalMesh->numElements(), mpi.rank(), mpi.size());
  const dgsem::StaticLocalMesh2D localMesh =
      dgsem::buildStaticLocalCartesianMesh2D(*globalMesh, partition,
                                             reference);
  if (!localMesh.hasMesh()) {
    throw std::runtime_error(
        "Primitive MMS MPI convergence produced an empty local mesh.");
  }

  auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
  auto surfaceFlux = std::make_shared<dgsem::HLLCFlux2D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  auto volumeIntegral = makeVolumeIntegral(form);
  dgsem::DGSpatialOperator2D spatial(reference, localMesh.meshPtr(), equation,
                                     surfaceFlux, boundary, volumeIntegral);

  const dgsem::Field2D initialState =
      spatial.sample([&](double x, double y) {
        return exactConservativeState(*equation, x, y, 0.0);
      });
  auto [numerical, numTimeSteps] =
      solveWithSource(spatial, localMesh, initialState, mpi.communicator());

  const double partitionedElements = dgsem::mpiAllReduceSum(
      static_cast<double>(localMesh.numLocalElements()), mpi.communicator());
  if (static_cast<int>(partitionedElements) != globalMesh->numElements()) {
    throw std::runtime_error(
        "Primitive MMS MPI partition does not cover the global mesh.");
  }

  return {computeGlobalPrimitiveErrors(
              reference, localMesh, numerical, numElementsPerDirection,
              numElementsPerDirection, mpi.communicator()),
          numTimeSteps};
}

double observedOrder(double previousError, double currentError,
                     double refinementRatio) {
  if (!(previousError > 0.0) || !(currentError > 0.0) ||
      !(refinementRatio > 0.0)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return std::log(previousError / currentError) /
         std::log(refinementRatio);
}

void writeMaybeNan(std::ostream& output, double value) {
  if (std::isnan(value)) {
    output << "nan";
  } else {
    output << value;
  }
}

void writeCsv(const std::filesystem::path& path,
              const std::vector<ConvergenceRow>& rows) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error(
        "Cannot open primitive MMS MPI convergence CSV: " + path.string());
  }

  output << "volume_form,degree,analysis_degree,num_elements_x,"
            "num_elements_y,num_ranks,num_time_steps,mesh_size";
  for (const char* name : kVariableNames) {
    output << ',' << name << "_rms_l2_error";
  }
  for (const char* name : kVariableNames) {
    output << ',' << name << "_linf_error";
  }
  for (const char* name : kVariableNames) {
    output << ',' << name << "_rms_l2_observed_order";
  }
  for (const char* name : kVariableNames) {
    output << ',' << name << "_linf_observed_order";
  }
  output << ",expected_order\n";

  output << std::setprecision(16);
  for (const ConvergenceRow& row : rows) {
    output << row.volumeForm << ',' << row.degree << ','
           << row.analysisDegree << ',' << row.numElementsX << ','
           << row.numElementsY << ',' << row.numRanks << ','
           << row.numTimeSteps << ',' << row.meshSize;
    for (double error : row.errors.rmsL2) {
      output << ',' << error;
    }
    for (double error : row.errors.linf) {
      output << ',' << error;
    }
    for (double order : row.rmsL2Order) {
      output << ',';
      writeMaybeNan(output, order);
    }
    for (double order : row.linfOrder) {
      output << ',';
      writeMaybeNan(output, order);
    }
    output << ',' << row.expectedOrder << '\n';
  }
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  const Options options = parseOptions(argc, argv);
  const std::vector<int> meshSizes = selectedMeshSizes(options);
  const std::vector<VolumeForm> volumeForms = selectedVolumeForms(options);
  std::vector<ConvergenceRow> rows;

  if (mpi.isRoot()) {
    std::cout
        << "DGSEM 2D Euler fully coupled primitive MMS MPI convergence study\n"
        << "Manufactured primitive solution on [0,1]^2:\n"
        << "  rho = 1 + 0.20 sin(2*pi*(x + y - t))\n"
        << "  u   = 1 + 0.20 cos(2*pi*(2*x - y + t))\n"
        << "  v   = 0.5 + 0.15 sin(2*pi*(x - 2*y + 2*t))\n"
        << "  p   = 2 + 0.20 cos(2*pi*(2*x + y - t))\n"
        << "Manufactured conservative source U_t + F_x + G_y = S:\n"
        << "  S_rho  = rho_t + u*rho_x + v*rho_y + rho*(u_x + v_y)\n"
        << "  S_rhou = u*S_rho + rho*(u_t + u*u_x + v*u_y) + p_x\n"
        << "  S_rhov = v*S_rho + rho*(v_t + u*v_x + v*v_y) + p_y\n"
        << "  S_E    = E_t + u*(E_x + p_x) + v*(E_y + p_y)\n"
        << "           + (E + p)*(u_x + v_y)\n"
        << "  E_a    = p_a/(gamma - 1) + rho_a*(u^2 + v^2)/2\n"
        << "           + rho*(u*u_a + v*v_a), a in {t,x,y}\n"
        << "Surface flux : HLLC\n"
        << "Volume forms : StandardVolumeIntegral2D and "
           "FluxDifferencingVolumeIntegral2D(EulerRanochaFlux2D)\n"
        << "Error norm   : primitive-variable domain-normalized RMS L2 and "
           "pointwise Linf\n"
        << "Error quad   : GLL(" << (kAnalysisDegree + 1)
        << "), interpolate conservative state then convert to primitives\n"
        << "Boundary     : periodic in x and y\n"
        << "Integrator   : RK4; source evaluated at every RK stage\n"
        << "MPI ranks    : " << mpi.size() << '\n'
        << "N = " << kDegree << ", gamma = " << kGamma
        << ", tEnd = " << kEndTime << ", CFL = " << kCfl << '\n';
    if (options.fineOnly) {
      std::cout << "Mesh mode    : --fine-only (K = 32, 64, 128, 256)\n";
    } else {
      std::cout << "Meshes       : K = 16, 32, 64, 128, 256\n";
    }
  }

  for (VolumeForm form : volumeForms) {
    ErrorSummary previousErrors;
    int previousMeshSize = 0;
    if (mpi.isRoot()) {
      std::cout << "\n=== Volume form: " << volumeFormName(form)
                << " ===\n";
    }

    for (int meshSize : meshSizes) {
      const CaseResult result = runCase(form, meshSize, mpi);
      std::array<double, kNumVariables> rmsL2Orders;
      std::array<double, kNumVariables> linfOrders;
      rmsL2Orders.fill(std::numeric_limits<double>::quiet_NaN());
      linfOrders.fill(std::numeric_limits<double>::quiet_NaN());

      if (previousMeshSize > 0) {
        const double refinementRatio =
            static_cast<double>(meshSize) /
            static_cast<double>(previousMeshSize);
        for (int variable = 0; variable < kNumVariables; ++variable) {
          rmsL2Orders[variable] = observedOrder(
              previousErrors.rmsL2[variable],
              result.errors.rmsL2[variable], refinementRatio);
          linfOrders[variable] = observedOrder(
              previousErrors.linf[variable], result.errors.linf[variable],
              refinementRatio);
        }
      }

      rows.push_back({volumeFormName(form),
                      kDegree,
                      kAnalysisDegree,
                      meshSize,
                      meshSize,
                      mpi.size(),
                      result.numTimeSteps,
                      (kXRight - kXLeft) /
                          static_cast<double>(meshSize),
                      result.errors,
                      rmsL2Orders,
                      linfOrders,
                      static_cast<double>(kDegree + 1)});

      if (mpi.isRoot()) {
        std::cout << "Kx = " << meshSize << ", Ky = " << meshSize
                  << ", steps = " << result.numTimeSteps
                  << ", expected = " << (kDegree + 1) << '\n';
        for (int variable = 0; variable < kNumVariables; ++variable) {
          std::cout << "  " << std::setw(3) << kVariableLabels[variable]
                    << " RMS L2 = " << result.errors.rmsL2[variable]
                    << ", Linf = " << result.errors.linf[variable];
          if (!std::isnan(rmsL2Orders[variable])) {
            std::cout << ", order(L2) = " << rmsL2Orders[variable]
                      << ", order(Linf) = " << linfOrders[variable];
          }
          std::cout << '\n';
        }
        std::cout << std::flush;
      }

      previousErrors = result.errors;
      previousMeshSize = meshSize;
    }
  }

  if (mpi.isRoot()) {
    const std::filesystem::path outputDirectory =
        "docs/results/2d/euler/primitive_mms_convergence_mpi";
    std::filesystem::create_directories(outputDirectory);
    const std::filesystem::path csvPath =
        outputDirectory /
        (options.fineOnly
             ? "euler_primitive_mms_2d_convergence_mpi_fine.csv"
             : "euler_primitive_mms_2d_convergence_mpi.csv");
    writeCsv(csvPath, rows);

    std::ofstream readme(outputDirectory / "README.md");
    readme
        << "# 2D Euler fully coupled primitive MMS convergence (MPI)\n\n"
        << "The periodic manufactured solution on `[0,1]^2` is\n\n"
        << "```text\n"
        << "rho = 1 + 0.20 sin(2*pi*(x + y - t))\n"
        << "u   = 1 + 0.20 cos(2*pi*(2*x - y + t))\n"
        << "v   = 0.5 + 0.15 sin(2*pi*(x - 2*y + 2*t))\n"
        << "p   = 2 + 0.20 cos(2*pi*(2*x + y - t))\n"
        << "```\n\n"
        << "The conservative source `U_t + F_x + G_y = S` is\n\n"
        << "```text\n"
        << "S_rho  = rho_t + u*rho_x + v*rho_y + rho*(u_x + v_y)\n"
        << "S_rhou = u*S_rho + rho*(u_t + u*u_x + v*u_y) + p_x\n"
        << "S_rhov = v*S_rho + rho*(v_t + u*v_x + v*v_y) + p_y\n"
        << "S_E    = E_t + u*(E_x + p_x) + v*(E_y + p_y)\n"
        << "         + (E + p)*(u_x + v_y)\n"
        << "E_a    = p_a/(gamma - 1) + rho_a*(u^2 + v^2)/2\n"
        << "         + rho*(u*u_a + v*v_a), a in {t,x,y}\n"
        << "```\n\n"
        << "All four primitive variables vary independently. The analytic "
           "source is evaluated at every RK4 stage. Errors are computed after "
           "interpolating conservative variables to GLL("
        << (kAnalysisDegree + 1)
        << ") analysis nodes and converting the interpolated state to "
           "primitive variables. The reported L2 norm is normalized by the "
           "domain area.\n";

    std::cout << "\nWrote convergence CSV to: " << csvPath << std::endl;
  }
  return 0;
}
