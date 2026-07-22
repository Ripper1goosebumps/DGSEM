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

// Reproduction settings from
// Doehring et al., "Volume Term Adaptivity for Discontinuous Galerkin
// Schemes", arXiv:2603.24189v1, and its reproducibility repository:
// 4_Verification/4_1_Convergence/4_1_1_IsentropicVortex.
constexpr double kPi = 3.14159265358979323846;
constexpr double kGamma = 1.4;
constexpr double kXLeft = -10.0;
constexpr double kXRight = 10.0;
constexpr double kYBottom = -10.0;
constexpr double kYTop = 10.0;
constexpr double kCenterX0 = 0.0;
constexpr double kCenterY0 = 0.0;
constexpr double kVortexStrength = 13.5;
constexpr double kVortexRadius = 1.5;
constexpr double kMachParameter = 0.4;
constexpr double kVelocityXBackground = 1.0;
constexpr double kVelocityYBackground = 1.0;
constexpr double kEndTime = 20.0;
constexpr double kCfl = 2.0;
constexpr int kDegree = 3;
constexpr int kTrixiAnalysisDegree = 2 * kDegree;
constexpr int kHighOrderAnalysisDegree = 2 * kDegree + 3;
const std::array<int, 7> kMeshSizes = {16, 32, 64, 128, 256, 512, 1024};
const std::array<int, 4> kFineMeshSizes = {128, 256, 512, 1024};
const std::array<int, 5> kPaperMeshSizes = {16, 32, 64, 128, 256};

// Rounded data embedded in the paper's plotting scripts. These values are
// printed next to the new results only as a convenient reference.
const std::array<double, 5> kPaperWeakL2 = {
    1.63e-3, 1.86e-4, 1.55e-5, 9.90e-7, 5.81e-8};
const std::array<double, 5> kPaperWeakLinf = {
    1.78e-2, 2.43e-3, 3.84e-4, 2.49e-5, 2.06e-6};
const std::array<double, 5> kPaperFluxDifferencingL2 = {
    4.44e-4, 3.90e-5, 3.80e-6, 2.63e-7, 1.69e-8};
const std::array<double, 5> kPaperFluxDifferencingLinf = {
    6.18e-3, 7.58e-4, 1.18e-4, 8.10e-6, 8.19e-7};

enum class VolumeForm {
  kStandardWeak,
  kRanochaFluxDifferencing,
};

// This is intentionally local to the reproduction driver. The repository's
// general HLLCFlux2D uses left/right acoustic (Davis-type) signal-speed
// bounds, whereas Trixi v0.15.8 flux_hllc uses the left state and Roe average
// for S_L and the right state and Roe average for S_R. Keeping the compatible
// variant here reproduces the paper without changing any other test case.
class TrixiV0158HLLCFlux2D final : public dgsem::HyperbolicNumericalFlux2D {
 public:
  std::string name() const override { return "TrixiV0158HLLC"; }

  Eigen::VectorXd evaluate(
      const dgsem::HyperbolicEquation2D& equation,
      const Eigen::VectorXd& minusState, const Eigen::VectorXd& plusState,
      const Eigen::Vector2d& normal) const override {
    const auto* euler = dynamic_cast<const dgsem::EulerEquation2D*>(&equation);
    if (euler == nullptr) {
      throw std::logic_error(
          "TrixiV0158HLLCFlux2D requires EulerEquation2D.");
    }
    if (minusState.size() != euler->numVars() ||
        plusState.size() != euler->numVars()) {
      throw std::invalid_argument(
          "TrixiV0158HLLCFlux2D state size mismatch.");
    }

    const double normalLength = normal.norm();
    if (normalLength == 0.0) {
      return Eigen::Vector4d::Zero();
    }
    const Eigen::Vector2d unitNormal = normal / normalLength;

    const double densityMinus = euler->density(minusState);
    const double densityPlus = euler->density(plusState);
    const Eigen::Vector2d velocityMinus = euler->velocity(minusState);
    const Eigen::Vector2d velocityPlus = euler->velocity(plusState);
    const double pressureMinus = euler->pressure(minusState);
    const double pressurePlus = euler->pressure(plusState);
    const double soundSpeedMinus = euler->soundSpeed(minusState);
    const double soundSpeedPlus = euler->soundSpeed(plusState);
    const double normalVelocityMinus = velocityMinus.dot(unitNormal);
    const double normalVelocityPlus = velocityPlus.dot(unitNormal);

    const double sqrtDensityMinus = std::sqrt(densityMinus);
    const double sqrtDensityPlus = std::sqrt(densityPlus);
    const double sqrtDensitySum = sqrtDensityMinus + sqrtDensityPlus;
    const Eigen::Vector2d roeVelocity =
        (sqrtDensityMinus * velocityMinus +
         sqrtDensityPlus * velocityPlus) /
        sqrtDensitySum;
    const double roeEnthalpy =
        (sqrtDensityMinus * euler->totalEnthalpy(minusState) +
         sqrtDensityPlus * euler->totalEnthalpy(plusState)) /
        sqrtDensitySum;
    const double roeSoundSpeed =
        std::sqrt((euler->gamma() - 1.0) *
                  (roeEnthalpy - 0.5 * roeVelocity.squaredNorm()));
    const double roeNormalVelocity = roeVelocity.dot(unitNormal);

    const double speedLeft =
        std::min(normalVelocityMinus - soundSpeedMinus,
                 roeNormalVelocity - roeSoundSpeed);
    const double speedRight =
        std::max(normalVelocityPlus + soundSpeedPlus,
                 roeNormalVelocity + roeSoundSpeed);
    const Eigen::VectorXd fluxMinus =
        equation.normalFlux(minusState, unitNormal);
    const Eigen::VectorXd fluxPlus =
        equation.normalFlux(plusState, unitNormal);

    if (speedLeft >= 0.0) {
      return normalLength * fluxMinus;
    }
    if (speedRight <= 0.0) {
      return normalLength * fluxPlus;
    }

    const double speedMinusVelocityMinus =
        speedLeft - normalVelocityMinus;
    const double speedRightVelocityPlus =
        speedRight - normalVelocityPlus;
    const double denominator =
        densityMinus * speedMinusVelocityMinus -
        densityPlus * speedRightVelocityPlus;
    if (denominator == 0.0) {
      throw std::runtime_error(
          "TrixiV0158HLLCFlux2D encountered a zero contact denominator.");
    }
    const double contactSpeed =
        (pressurePlus - pressureMinus +
         densityMinus * normalVelocityMinus * speedMinusVelocityMinus -
         densityPlus * normalVelocityPlus * speedRightVelocityPlus) /
        denominator;

    const bool useMinusState = contactSpeed >= 0.0;
    const Eigen::VectorXd& sideState =
        useMinusState ? minusState : plusState;
    const Eigen::VectorXd& sideFlux =
        useMinusState ? fluxMinus : fluxPlus;
    const double density = useMinusState ? densityMinus : densityPlus;
    const Eigen::Vector2d velocity =
        useMinusState ? velocityMinus : velocityPlus;
    const double pressure = useMinusState ? pressureMinus : pressurePlus;
    const double normalVelocity =
        useMinusState ? normalVelocityMinus : normalVelocityPlus;
    const double waveSpeed = useMinusState ? speedLeft : speedRight;
    const double speedMinusVelocity = waveSpeed - normalVelocity;
    const double densityStar =
        density * speedMinusVelocity / (waveSpeed - contactSpeed);
    const Eigen::Vector2d velocityStar =
        velocity + (contactSpeed - normalVelocity) * unitNormal;
    const double specificTotalEnergy =
        euler->totalEnergy(sideState) / density;
    const double specificTotalEnergyStar =
        specificTotalEnergy +
        (contactSpeed - normalVelocity) *
            (contactSpeed + pressure / (density * speedMinusVelocity));

    Eigen::Vector4d starState;
    starState(dgsem::EulerEquation2D::kDensityIndex) = densityStar;
    starState(dgsem::EulerEquation2D::kMomentumXIndex) =
        densityStar * velocityStar(0);
    starState(dgsem::EulerEquation2D::kMomentumYIndex) =
        densityStar * velocityStar(1);
    starState(dgsem::EulerEquation2D::kEnergyIndex) =
        densityStar * specificTotalEnergyStar;
    return normalLength *
           (sideFlux + waveSpeed * (starState - sideState));
  }
};

struct PrimitiveState {
  double density = 0.0;
  double velocityX = 0.0;
  double velocityY = 0.0;
  double pressure = 0.0;
};

struct NormalizedDensityErrors {
  double densityL2 = 0.0;
  double densityLinf = 0.0;
};

struct CaseResult {
  NormalizedDensityErrors trixiCompatible;
  NormalizedDensityErrors highOrder;
  int numTimeSteps = 0;
};

struct ConvergenceRow {
  std::string scheme;
  int degree = 0;
  int numElementsX = 0;
  int numElementsY = 0;
  int numRanks = 0;
  int numTimeSteps = 0;
  double meshSize = 0.0;
  double trixiL2Error = 0.0;
  double trixiLinfError = 0.0;
  double trixiL2Order = std::numeric_limits<double>::quiet_NaN();
  double trixiLinfOrder = std::numeric_limits<double>::quiet_NaN();
  double highOrderL2Error = 0.0;
  double highOrderLinfError = 0.0;
  double highOrderL2Order = std::numeric_limits<double>::quiet_NaN();
  double highOrderLinfOrder = std::numeric_limits<double>::quiet_NaN();
  double paperRoundedL2Error = std::numeric_limits<double>::quiet_NaN();
  double paperRoundedLinfError = std::numeric_limits<double>::quiet_NaN();
  double trixiToPaperL2Ratio = std::numeric_limits<double>::quiet_NaN();
  double trixiToPaperLinfRatio = std::numeric_limits<double>::quiet_NaN();
  double expectedOrder = 0.0;
};

std::string schemeName(VolumeForm form) {
  switch (form) {
    case VolumeForm::kStandardWeak:
      return "WeakForm(StandardVolumeIntegral2D)";
    case VolumeForm::kRanochaFluxDifferencing:
      return "FluxDifferencing(EulerRanochaFlux2D)";
  }
  throw std::logic_error("Unknown volume form.");
}

std::pair<double, double> paperReferenceErrors(VolumeForm form,
                                                int meshSize) {
  const auto meshPosition =
      std::find(kPaperMeshSizes.begin(), kPaperMeshSizes.end(), meshSize);
  if (meshPosition == kPaperMeshSizes.end()) {
    const double unavailable = std::numeric_limits<double>::quiet_NaN();
    return {unavailable, unavailable};
  }
  const std::size_t meshIndex =
      static_cast<std::size_t>(
          std::distance(kPaperMeshSizes.begin(), meshPosition));
  if (form == VolumeForm::kStandardWeak) {
    return {kPaperWeakL2[meshIndex], kPaperWeakLinf[meshIndex]};
  }
  return {kPaperFluxDifferencingL2[meshIndex],
          kPaperFluxDifferencingLinf[meshIndex]};
}

PrimitiveState exactPrimitiveState(double x, double y, double timeValue) {
  // The Julia elixir explicitly resets the exact solution to t = 0 at the
  // end of one complete traversal of the periodic domain.
  if (timeValue == kEndTime) {
    timeValue = 0.0;
  }

  const double centerX =
      kCenterX0 + kVelocityXBackground * timeValue;
  const double centerY =
      kCenterY0 + kVelocityYBackground * timeValue;
  const double deltaX = x - centerX;
  const double deltaY = y - centerY;
  const double radiusSquared = deltaX * deltaX + deltaY * deltaY;
  const double f =
      (1.0 - radiusSquared) / (2.0 * kVortexRadius * kVortexRadius);

  const double thermodynamicBase =
      1.0 -
      std::pow(kVortexStrength * kMachParameter / kPi, 2) *
          (kGamma - 1.0) * std::exp(2.0 * f) / 8.0;
  if (!(thermodynamicBase > 0.0)) {
    throw std::runtime_error(
        "Paper isentropic vortex produced non-positive thermodynamic base.");
  }

  PrimitiveState primitive;
  primitive.density =
      std::pow(thermodynamicBase, 1.0 / (kGamma - 1.0));

  const double perturbationScale =
      kVortexStrength / (2.0 * kPi * kVortexRadius) * std::exp(f);
  // The source elixir rotates (deltaX, deltaY) to (deltaY, -deltaX).
  primitive.velocityX =
      kVelocityXBackground + perturbationScale * deltaY;
  primitive.velocityY =
      kVelocityYBackground - perturbationScale * deltaX;
  primitive.pressure =
      std::pow(primitive.density, kGamma) /
      (kGamma * kMachParameter * kMachParameter);
  return primitive;
}

Eigen::Vector4d exactConservativeState(const dgsem::EulerEquation2D& equation,
                                       double x, double y,
                                       double timeValue) {
  const PrimitiveState primitive = exactPrimitiveState(x, y, timeValue);
  return equation.primitiveToConservative(
      primitive.density, primitive.velocityX, primitive.velocityY,
      primitive.pressure);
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

NormalizedDensityErrors computeGlobalNormalizedDensityErrors(
    const dgsem::OrthonormalLegendre2D& solutionReference,
    const dgsem::StaticLocalMesh2D& localMesh,
    const dgsem::Field2D& numerical, int numElementsX, int numElementsY,
    double timeValue, int analysisDegree, MPI_Comm communicator) {
  if (numElementsX <= 0 || numElementsY <= 0 || analysisDegree < 0) {
    throw std::invalid_argument(
        "Normalized error calculation received invalid dimensions.");
  }
  if (numerical.numVars() <= dgsem::EulerEquation2D::kDensityIndex ||
      numerical.numNodesPerElement() != solutionReference.numNodes() ||
      numerical.numElements() != localMesh.numLocalElements()) {
    throw std::invalid_argument(
        "Normalized error calculation received an incompatible field.");
  }

  const dgsem::OrthonormalLegendre2D analysisReference(analysisDegree);
  const Eigen::MatrixXd interpolation =
      interpolationMatrix(solutionReference, analysisReference);
  const double dx =
      (kXRight - kXLeft) / static_cast<double>(numElementsX);
  const double dy =
      (kYTop - kYBottom) / static_cast<double>(numElementsY);
  const double elementJacobian = 0.25 * dx * dy;
  const double domainArea =
      (kXRight - kXLeft) * (kYTop - kYBottom);

  double localL2Squared = 0.0;
  double localLinf = 0.0;
  for (int localElement = 0;
       localElement < localMesh.numLocalElements(); ++localElement) {
    const int globalElement = localMesh.globalElement(localElement);
    const int elementX = globalElement % numElementsX;
    const int elementY = globalElement / numElementsX;
    if (elementY >= numElementsY) {
      throw std::out_of_range(
          "Local element index lies outside the Cartesian mesh.");
    }

    const Eigen::VectorXd nodalDensity =
        numerical.var(dgsem::EulerEquation2D::kDensityIndex)
            .col(localElement);
    const Eigen::VectorXd analysisDensity = interpolation * nodalDensity;
    for (int node = 0; node < analysisReference.numNodes(); ++node) {
      const double r = analysisReference.rNodes()(node);
      const double s = analysisReference.sNodes()(node);
      const double x =
          kXLeft +
          (static_cast<double>(elementX) + 0.5 * (r + 1.0)) * dx;
      const double y =
          kYBottom +
          (static_cast<double>(elementY) + 0.5 * (s + 1.0)) * dy;
      const double exactDensity =
          exactPrimitiveState(x, y, timeValue).density;
      const double error = analysisDensity(node) - exactDensity;
      const double quadratureWeight =
          analysisReference.weights()(node) * elementJacobian;
      localL2Squared += quadratureWeight * error * error;
      localLinf = std::max(localLinf, std::abs(error));
    }
  }

  const double globalL2Squared =
      dgsem::mpiAllReduceSum(localL2Squared, communicator);
  const double globalLinf =
      dgsem::mpiAllReduceMax(localLinf, communicator);
  return {std::sqrt(globalL2Squared / domainArea), globalLinf};
}

double estimateTrixiCompatibleGlobalDt(
    const dgsem::Field2D& state, int numElementsPerDirection,
    MPI_Comm communicator) {
  if (numElementsPerDirection <= 0) {
    throw std::invalid_argument(
        "Trixi-compatible CFL estimate requires a positive mesh size.");
  }

  const double elementLength =
      (kXRight - kXLeft) / static_cast<double>(numElementsPerDirection);
  const double inverseJacobian = 2.0 / elementLength;
  double localMaxScaledSpeed = 0.0;

  for (int element = 0; element < state.numElements(); ++element) {
    double maxLambdaX = 0.0;
    double maxLambdaY = 0.0;
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const double density =
          state.var(dgsem::EulerEquation2D::kDensityIndex)(node, element);
      const double momentumX =
          state.var(dgsem::EulerEquation2D::kMomentumXIndex)(node, element);
      const double momentumY =
          state.var(dgsem::EulerEquation2D::kMomentumYIndex)(node, element);
      const double totalEnergy =
          state.var(dgsem::EulerEquation2D::kEnergyIndex)(node, element);
      if (!(density > 0.0)) {
        throw std::runtime_error(
            "Trixi-compatible CFL estimate encountered non-positive density.");
      }
      const double velocityX = momentumX / density;
      const double velocityY = momentumY / density;
      const double kineticEnergy =
          0.5 * (momentumX * momentumX + momentumY * momentumY) / density;
      const double pressure =
          (kGamma - 1.0) * (totalEnergy - kineticEnergy);
      if (!(pressure > 0.0)) {
        throw std::runtime_error(
            "Trixi-compatible CFL estimate encountered non-positive pressure.");
      }
      const double soundSpeed = std::sqrt(kGamma * pressure / density);
      maxLambdaX =
          std::max(maxLambdaX, std::abs(velocityX) + soundSpeed);
      maxLambdaY =
          std::max(maxLambdaY, std::abs(velocityY) + soundSpeed);
    }
    localMaxScaledSpeed =
        std::max(localMaxScaledSpeed,
                 inverseJacobian * (maxLambdaX + maxLambdaY));
  }

  const double globalMaxScaledSpeed =
      dgsem::mpiAllReduceMax(localMaxScaledSpeed, communicator);
  if (!(globalMaxScaledSpeed > 0.0)) {
    return std::numeric_limits<double>::infinity();
  }

  // Trixi v0.15.8 TreeMesh{2} StepsizeCallback:
  // dt = CFL * 2 / (number of 1D solution nodes * max_scaled_speed).
  const double numNodes1D = static_cast<double>(kDegree + 1);
  return kCfl * 2.0 / (numNodes1D * globalMaxScaledSpeed);
}

std::pair<dgsem::Field2D, int> solveWithPaperTimeDiscretization(
    const dgsem::DGSpatialOperator2D& spatial,
    const dgsem::Field2D& initialState, int numElementsPerDirection,
    const dgsem::StaticLocalMesh2D& localMesh, MPI_Comm communicator) {
  dgsem::Field2D state = initialState;
  const dgsem::MPIInterfaceExchangeCache2D exchangeCache(
      localMesh, spatial.reference(), communicator);
  const dgsem::NoOpHyperbolicStageHook2D stageHook;
  const dgsem::CarpenterKennedy2N54Integrator2D integrator;
  double timeValue = 0.0;
  int numTimeSteps = 0;

  while (timeValue < kEndTime) {
    const double dtEstimate = estimateTrixiCompatibleGlobalDt(
        state, numElementsPerDirection, communicator);
    const double dt = std::min(dtEstimate, kEndTime - timeValue);
    if (!(dt > 0.0) || !std::isfinite(dt)) {
      throw std::runtime_error(
          "Paper-compatible time integration produced an invalid dt.");
    }
    integrator.stepHyperbolicWithMPIInterfaceFaces(
        spatial, state, timeValue, dt, localMesh, stageHook, exchangeCache);
    timeValue += dt;
    ++numTimeSteps;
  }

  return {std::move(state), numTimeSteps};
}

std::shared_ptr<dgsem::VolumeIntegral2D> makeVolumeIntegral(
    VolumeForm form) {
  if (form == VolumeForm::kStandardWeak) {
    return std::make_shared<dgsem::StandardVolumeIntegral2D>();
  }
  auto volumeFlux = std::make_shared<dgsem::EulerRanochaFlux2D>();
  return std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
      volumeFlux);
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
        "Paper vortex MPI convergence requires no more ranks than global "
        "elements in the current mesh.");
  }

  const dgsem::StaticElementPartition2D partition(
      globalMesh->numElements(), mpi.rank(), mpi.size());
  const dgsem::StaticLocalMesh2D localMesh =
      dgsem::buildStaticLocalCartesianMesh2D(*globalMesh, partition,
                                             reference);
  if (!localMesh.hasMesh()) {
    throw std::runtime_error(
        "Paper vortex MPI convergence produced an empty local mesh.");
  }

  auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
  auto surfaceFlux = std::make_shared<TrixiV0158HLLCFlux2D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  auto volumeIntegral = makeVolumeIntegral(form);
  dgsem::DGSpatialOperator2D spatial(reference, localMesh.meshPtr(), equation,
                                     surfaceFlux, boundary, volumeIntegral);

  const dgsem::Field2D initialState =
      spatial.sample([&](double x, double y) {
        return exactConservativeState(*equation, x, y, 0.0);
      });
  auto [numerical, numTimeSteps] = solveWithPaperTimeDiscretization(
      spatial, initialState, numElementsPerDirection, localMesh,
      mpi.communicator());

  const double partitionedElements = dgsem::mpiAllReduceSum(
      static_cast<double>(localMesh.numLocalElements()), mpi.communicator());
  if (static_cast<int>(partitionedElements) != globalMesh->numElements()) {
    throw std::runtime_error(
        "Paper vortex MPI partition does not cover the global mesh.");
  }

  CaseResult result;
  result.trixiCompatible = computeGlobalNormalizedDensityErrors(
      reference, localMesh, numerical, numElementsPerDirection,
      numElementsPerDirection, kEndTime, kTrixiAnalysisDegree,
      mpi.communicator());
  result.highOrder = computeGlobalNormalizedDensityErrors(
      reference, localMesh, numerical, numElementsPerDirection,
      numElementsPerDirection, kEndTime, kHighOrderAnalysisDegree,
      mpi.communicator());
  result.numTimeSteps = numTimeSteps;
  return result;
}

double observedOrder(double previousError, double currentError,
                     int previousMeshSize, int currentMeshSize) {
  if (!(previousError > 0.0) || !(currentError > 0.0) ||
      previousMeshSize <= 0 || currentMeshSize <= previousMeshSize) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return std::log(previousError / currentError) /
         std::log(static_cast<double>(currentMeshSize) /
                  static_cast<double>(previousMeshSize));
}

void writeOptional(std::ostream& out, double value) {
  if (std::isnan(value)) {
    out << "nan";
  } else {
    out << value;
  }
}

void writeCsv(const std::filesystem::path& path,
              const std::vector<ConvergenceRow>& rows) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error(
        "Cannot open paper-vortex convergence CSV output file: " +
        path.string());
  }

  out << "scheme,degree,num_elements_x,num_elements_y,num_ranks,"
         "num_time_steps,mesh_size,trixi_analysis_degree,"
         "density_trixi_rms_l2_error,density_trixi_linf_error,"
         "density_trixi_l2_order,density_trixi_linf_order,"
         "high_order_analysis_degree,density_high_order_rms_l2_error,"
         "density_high_order_linf_error,density_high_order_l2_order,"
         "density_high_order_linf_order,paper_repo_rounded_l2_error,"
         "paper_repo_rounded_linf_error,trixi_to_paper_l2_ratio,"
         "trixi_to_paper_linf_ratio,expected_order\n";
  out << std::fixed << std::setprecision(16);
  for (const auto& row : rows) {
    out << row.scheme << ',' << row.degree << ',' << row.numElementsX << ','
        << row.numElementsY << ',' << row.numRanks << ','
        << row.numTimeSteps << ',' << row.meshSize << ','
        << kTrixiAnalysisDegree << ',' << row.trixiL2Error << ','
        << row.trixiLinfError << ',';
    writeOptional(out, row.trixiL2Order);
    out << ',';
    writeOptional(out, row.trixiLinfOrder);
    out << ',' << kHighOrderAnalysisDegree << ',' << row.highOrderL2Error
        << ',' << row.highOrderLinfError << ',';
    writeOptional(out, row.highOrderL2Order);
    out << ',';
    writeOptional(out, row.highOrderLinfOrder);
    out << ',';
    writeOptional(out, row.paperRoundedL2Error);
    out << ',';
    writeOptional(out, row.paperRoundedLinfError);
    out << ',';
    writeOptional(out, row.trixiToPaperL2Ratio);
    out << ',';
    writeOptional(out, row.trixiToPaperLinfRatio);
    out << ',' << row.expectedOrder << '\n';
  }
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  bool fineOnly = false;
  bool fdFineOnly = false;
  for (int argument = 1; argument < argc; ++argument) {
    const std::string option = argv[argument];
    if (option == "--fine-only") {
      fineOnly = true;
    } else if (option == "--fd-fine-only") {
      fdFineOnly = true;
    } else if (option == "--help") {
      if (mpi.isRoot()) {
        std::cout
            << "Usage: " << argv[0]
            << " [--fine-only | --fd-fine-only]\n"
            << "  no option       Run WF and FD on "
               "K=16,32,64,128,256,512,1024.\n"
            << "  --fine-only     Run WF and FD on K=128,256,512,1024.\n"
            << "  --fd-fine-only  Run only FD on K=128,256,512,1024.\n";
      }
      return 0;
    } else {
      throw std::invalid_argument("Unknown command-line option: " + option);
    }
  }
  if (fineOnly && fdFineOnly) {
    throw std::invalid_argument(
        "--fine-only and --fd-fine-only are mutually exclusive.");
  }

  const std::vector<VolumeForm> volumeForms =
      fdFineOnly
          ? std::vector<VolumeForm>{VolumeForm::kRanochaFluxDifferencing}
          : std::vector<VolumeForm>{VolumeForm::kStandardWeak,
                                    VolumeForm::kRanochaFluxDifferencing};
  const bool useFineMeshes = fineOnly || fdFineOnly;
  const std::vector<int> meshSizes =
      useFineMeshes
          ? std::vector<int>(kFineMeshSizes.begin(), kFineMeshSizes.end())
          : std::vector<int>(kMeshSizes.begin(), kMeshSizes.end());
  std::vector<ConvergenceRow> rows;

  if (mpi.isRoot()) {
    std::cout
        << "DGSEM 2D Euler isentropic vortex MPI reproduction of "
           "arXiv:2603.24189v1\n"
        << "Surface flux : Trixi v0.15.8 HLLC (Roe signal bounds)\n"
        << "Volume forms : StandardVolumeIntegral2D and "
           "FluxDifferencingVolumeIntegral2D(EulerRanochaFlux2D)\n"
        << "Solution     : GLL(4), polynomial degree p = 3\n"
        << "Paper error  : GLL(7), analysis degree = 2p = 6\n"
        << "Extra error  : GLL(10), analysis degree = 2p + 3 = 9\n"
        << "Error norm   : domain-normalized RMS L2 and pointwise Linf\n"
        << "Boundary     : periodic in x and y\n"
        << "Integrator   : CarpenterKennedy2N54 (five-stage RK4)\n"
        << "CFL rule     : Trixi v0.15.8 TreeMesh DGSEM, CFL = " << kCfl
        << "\n"
        << "MPI ranks    : " << mpi.size() << "\n"
        << "gamma = " << kGamma << ", S = " << kVortexStrength
        << ", R = " << kVortexRadius << ", M = " << kMachParameter
        << ", v_inf = (" << kVelocityXBackground << ", "
        << kVelocityYBackground << "), domain = [-10,10]^2, tEnd = "
        << kEndTime << "\n"
        << "Run mode     : "
        << (fdFineOnly ? "FD stable-log-mean verification\n"
                       : (fineOnly ? "fine-grid WF+FD extension\n"
                                   : "full WF+FD paper comparison\n"))
        << "Meshes       : "
        << (useFineMeshes
                ? "128, 256, 512, 1024 elements per direction\n"
                : "16, 32, 64, 128, 256, 512, 1024 elements per direction\n");
    if (!useFineMeshes) {
      std::cout << "Note         : at most 256 MPI ranks can be used when the "
                   "16x16 mesh is included.\n";
    } else {
      std::cout << "Note         : at most 16384 MPI ranks can be used when the "
                   "128x128 mesh is included.\n";
    }
    std::cout << "Paper data   : rounded reference values are available only "
                 "through K=256.\n";
    std::cout << std::endl;
  }

  for (VolumeForm form : volumeForms) {
    NormalizedDensityErrors previousTrixi;
    NormalizedDensityErrors previousHighOrder;
    int previousMeshSize = 0;

    if (mpi.isRoot()) {
      std::cout << "\n=== Volume form: " << schemeName(form) << " ===\n";
    }

    for (const int meshSize : meshSizes) {
      const CaseResult result = runCase(form, meshSize, mpi);
      const auto [paperL2, paperLinf] =
          paperReferenceErrors(form, meshSize);

      ConvergenceRow row;
      row.scheme = schemeName(form);
      row.degree = kDegree;
      row.numElementsX = meshSize;
      row.numElementsY = meshSize;
      row.numRanks = mpi.size();
      row.numTimeSteps = result.numTimeSteps;
      row.meshSize =
          (kXRight - kXLeft) / static_cast<double>(meshSize);
      row.trixiL2Error = result.trixiCompatible.densityL2;
      row.trixiLinfError = result.trixiCompatible.densityLinf;
      row.highOrderL2Error = result.highOrder.densityL2;
      row.highOrderLinfError = result.highOrder.densityLinf;
      row.paperRoundedL2Error = paperL2;
      row.paperRoundedLinfError = paperLinf;
      if (!std::isnan(paperL2) && !std::isnan(paperLinf)) {
        row.trixiToPaperL2Ratio = row.trixiL2Error / paperL2;
        row.trixiToPaperLinfRatio = row.trixiLinfError / paperLinf;
      }
      row.expectedOrder = static_cast<double>(kDegree + 1);

      if (previousMeshSize > 0) {
        row.trixiL2Order = observedOrder(
            previousTrixi.densityL2, result.trixiCompatible.densityL2,
            previousMeshSize, meshSize);
        row.trixiLinfOrder = observedOrder(
            previousTrixi.densityLinf, result.trixiCompatible.densityLinf,
            previousMeshSize, meshSize);
        row.highOrderL2Order = observedOrder(
            previousHighOrder.densityL2, result.highOrder.densityL2,
            previousMeshSize, meshSize);
        row.highOrderLinfOrder = observedOrder(
            previousHighOrder.densityLinf, result.highOrder.densityLinf,
            previousMeshSize, meshSize);
      }
      rows.push_back(row);

      if (mpi.isRoot()) {
        std::cout << std::setprecision(8)
                  << "Kx = " << meshSize << ", Ky = " << meshSize
                  << ", steps = " << result.numTimeSteps << '\n'
                  << "  Trixi GLL(7): density RMS L2 = "
                  << row.trixiL2Error << ", density Linf = "
                  << row.trixiLinfError;
        if (!std::isnan(row.trixiL2Order)) {
          std::cout << ", order(L2) = " << row.trixiL2Order
                    << ", order(Linf) = " << row.trixiLinfOrder;
        }
        std::cout << '\n'
                  << "  High GLL(10): density RMS L2 = "
                  << row.highOrderL2Error << ", density Linf = "
                  << row.highOrderLinfError;
        if (!std::isnan(row.highOrderL2Order)) {
          std::cout << ", order(L2) = " << row.highOrderL2Order
                    << ", order(Linf) = " << row.highOrderLinfOrder;
        }
        std::cout << '\n';
        if (!std::isnan(paperL2) && !std::isnan(paperLinf)) {
          std::cout << "  Paper rounded: density RMS L2 = " << paperL2
                    << ", density Linf = " << paperLinf
                    << ", ratio(ours/paper,L2) = "
                    << row.trixiToPaperL2Ratio
                    << ", ratio(ours/paper,Linf) = "
                    << row.trixiToPaperLinfRatio << std::endl;
        } else {
          std::cout << "  Paper rounded: unavailable for K = " << meshSize
                    << " (paper/repository data end at K = 256)."
                    << std::endl;
        }
      }

      previousTrixi = result.trixiCompatible;
      previousHighOrder = result.highOrder;
      previousMeshSize = meshSize;
    }
  }

  if (mpi.isRoot()) {
    const std::filesystem::path outputDir =
        "docs/results/2d/euler/isentropic_vortex_paper_2026_vta_mpi";
    std::filesystem::create_directories(outputDir);
    const std::filesystem::path csvPath =
        outputDir /
        (fdFineOnly
             ? "euler_isentropic_vortex_paper_2026_vta_fd_fine_"
               "verification_mpi.csv"
             : (fineOnly
                    ? "euler_isentropic_vortex_paper_2026_vta_fine_"
                      "convergence_mpi.csv"
                    : "euler_isentropic_vortex_paper_2026_vta_"
                      "convergence_mpi.csv"));
    writeCsv(csvPath, rows);
    std::cout << "\nWrote paper-vortex convergence CSV to: " << csvPath
              << std::endl;
  }

  return 0;
}
