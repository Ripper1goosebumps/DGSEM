#include "dgsem3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

dgsem::EulerState3D nodalState(const dgsem::Field3D& state, int node,
                               int element) {
  dgsem::EulerState3D result = dgsem::EulerState3D::Zero();
  for (int variable = 0; variable < result.size(); ++variable) {
    result(variable) = state.var(variable)(node, element);
  }
  return result;
}

dgsem::EulerState3D localIntegral(
    const dgsem::DGSpatialOperator3D& spatial,
    const dgsem::Field3D& state) {
  dgsem::EulerState3D result = dgsem::EulerState3D::Zero();
  for (int element = 0; element < state.numElements(); ++element) {
    const Eigen::ArrayXd measure =
        spatial.reference().weights().array() *
        spatial.mesh().jacobians().col(element).array();
    for (int variable = 0; variable < result.size(); ++variable) {
      result(variable) +=
          (measure * state.var(variable).col(element).array()).sum();
    }
  }
  return result;
}

double maxDifference(const dgsem::Field3D& first,
                     const dgsem::Field3D& second) {
  double result = 0.0;
  for (int variable = 0; variable < first.numVars(); ++variable) {
    result = std::max(
        result,
        (first.var(variable) - second.var(variable))
            .cwiseAbs()
            .maxCoeff());
  }
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);

  constexpr int degree = 2;
  constexpr int numElementsX = 2;
  constexpr int numElementsY = 2;
  constexpr int numElementsZ = 2;
  constexpr double densityFloor = 0.1;
  constexpr double pressureFloor = 0.2;

  const dgsem::OrthonormalLegendre3D reference(degree);
  const dgsem::StaticElementPartition3D partition(
      numElementsX, numElementsY, numElementsZ, mpi.rank(), mpi.size());
  require(partition.localNumElements() > 0,
          "MPI positivity regression requires a nonempty local mesh.");
  const dgsem::StaticLocalMesh3D localMesh =
      dgsem::buildStaticLocalCartesianMesh3D(
          -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, numElementsX,
          numElementsY, numElementsZ, reference, partition,
          dgsem::CartesianPeriodicFaces3D{true, true, true});

  auto equation = std::make_shared<dgsem::EulerEquation3D>(1.4);
  auto flux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  const dgsem::DGSpatialOperator3D spatial(
      reference, localMesh.meshPtr(), equation, flux, boundary);
  const dgsem::EulerState3D background =
      equation->primitiveToConservative(1.0, 0.15, -0.1, 0.05, 1.0);
  dgsem::Field3D state(
      5, spatial.numNodesPerElement(), spatial.numElements());
  for (int variable = 0; variable < background.size(); ++variable) {
    state.var(variable).setConstant(background(variable));
  }

  const dgsem::EulerState3D badState =
      mpi.rank() % 2 == 0
          ? dgsem::EulerState3D(-0.4, 0.0, 0.0, 0.0, 2.5)
          : dgsem::EulerState3D(1.0, 4.0, -2.0, 1.0, 1.0);
  for (int variable = 0; variable < badState.size(); ++variable) {
    state.var(variable)(0, 0) = badState(variable);
  }

  const dgsem::EulerState3D before = localIntegral(spatial, state);
  dgsem::EulerPositivityPreservingHook3D limiter(densityFloor,
                                                 pressureFloor);
  limiter.applyWithMPI(spatial, state, mpi.communicator());
  const dgsem::EulerState3D after = localIntegral(spatial, state);

  for (int variable = 0; variable < before.size(); ++variable) {
    const double globalChange = dgsem::mpiAllReduceSum(
        after(variable) - before(variable), mpi.communicator());
    require(std::abs(globalChange) < 2.0e-13,
            "MPI-local limiting changed a global conservative integral.");
  }

  double localMinimumDensity = std::numeric_limits<double>::infinity();
  double localMinimumPressure = std::numeric_limits<double>::infinity();
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const dgsem::EulerState3D value = nodalState(state, node, element);
      localMinimumDensity =
          std::min(localMinimumDensity, equation->density(value));
      localMinimumPressure =
          std::min(localMinimumPressure, equation->pressure(value));
    }
  }
  require(dgsem::mpiAllReduceMin(localMinimumDensity, mpi.communicator()) >=
              densityFloor - 2.0e-14,
          "MPI positivity limiter did not enforce density globally.");
  require(dgsem::mpiAllReduceMin(localMinimumPressure, mpi.communicator()) >=
              pressureFloor - 2.0e-14,
          "MPI positivity limiter did not enforce pressure globally.");
  const auto globalStatistics =
      limiter.globalLastStatistics(mpi.communicator());
  require(globalStatistics.stageApplications == 1 &&
              globalStatistics.limitedElements == mpi.size() &&
              globalStatistics.failedElements == 0 &&
              globalStatistics.minimumDensityAfter >=
                  densityFloor - 2.0e-14 &&
              globalStatistics.minimumPressureAfter >=
                  pressureFloor - 2.0e-14,
          "MPI positivity limiter global statistics are inconsistent.");

  dgsem::Field3D constant(
      5, spatial.numNodesPerElement(), spatial.numElements());
  for (int variable = 0; variable < background.size(); ++variable) {
    constant.var(variable).setConstant(background(variable));
  }
  const dgsem::Field3D original = constant;
  auto integrator = std::make_shared<dgsem::SSPRK3Integrator3D>();
  auto stageLimiter =
      std::make_shared<dgsem::EulerPositivityPreservingHook3D>(
          densityFloor, pressureFloor);
  dgsem::DGSolver3D solver(spatial, integrator, stageLimiter);
  solver.advanceOneStepHyperbolicWithMPIInterfaceFaces(
      constant, 0.0, 1.0e-4, localMesh, mpi.communicator());
  const double globalStageError = dgsem::mpiAllReduceMax(
      maxDifference(constant, original), mpi.communicator());
  require(globalStageError < 2.0e-12,
          "MPI RK stage limiting should preserve an admissible free stream.");

  const dgsem::SourceTermFunction3D rankLocalEnergySink =
      [rank = mpi.rank()](const dgsem::HyperbolicEquation3D&,
                          const Eigen::VectorXd&,
                          const Eigen::Vector3d&, double) {
        Eigen::VectorXd source = Eigen::VectorXd::Zero(5);
        source(dgsem::EulerEquation3D::kEnergyIndex) =
            rank == 0 ? -100.0 : -1.0;
        return source;
      };
  dgsem::DGSpatialOperator3D retrySpatial(
      reference, localMesh.meshPtr(), equation, flux, boundary,
      std::make_shared<dgsem::StandardVolumeIntegral3D>(),
      rankLocalEnergySink);
  dgsem::Field3D retryState = retrySpatial.sample(
      [&equation](double, double, double) {
        return equation->primitiveToConservative(
            1.0, 0.0, 0.0, 0.0, 1.0);
      });
  auto retryLimiter =
      std::make_shared<dgsem::EulerPositivityPreservingHook3D>(0.1, 0.1);
  dgsem::DGSolver3D retrySolver(
      retrySpatial, std::make_shared<dgsem::RK1Integrator3D>(),
      retryLimiter);
  const dgsem::MPIInterfaceExchangeCache3D exchangeCache(
      localMesh, reference, mpi.communicator());
  const dgsem::HyperbolicStepResult3D retryResult =
      retrySolver.advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(
          retryState, 0.0, 0.03, localMesh, exchangeCache,
          dgsem::HyperbolicStepRetryOptions3D{4, 0.5, 1.0e-12});
  require(retryResult.rejectedAttempts == 1 &&
              std::abs(retryResult.acceptedTimeStep - 0.015) < 1.0e-15,
          "MPI positivity retry was not collective across ranks.");
  const auto retryStatistics =
      retryLimiter->globalCumulativeStatistics(mpi.communicator());
  require(retryStatistics.failedElements > 0 &&
              retryStatistics.failedElements < numElementsX *
                  numElementsY * numElementsZ,
          "MPI positivity retry did not count the remote failed element.");

  return 0;
}
