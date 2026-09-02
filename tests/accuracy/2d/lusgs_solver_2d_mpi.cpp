#include "tests/common/test_utils_2d.hpp"

#include <algorithm>
#include <cmath>
#include <memory>

namespace {

double maximumAbsoluteValue(const dgsem::Field2D& field) {
  double result = 0.0;
  for (int variable = 0; variable < field.numVars(); ++variable) {
    result = std::max(
        result, field.var(variable).cwiseAbs().maxCoeff());
  }
  return result;
}

double globalSquareNorm(const dgsem::Field2D& field,
                        MPI_Comm communicator) {
  double local = 0.0;
  for (int variable = 0; variable < field.numVars(); ++variable) {
    local += field.var(variable).squaredNorm();
  }
  return dgsem::mpiAllReduceSum(local, communicator);
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre2D reference(2);
  const dgsem::CartesianPeriodicFaces2D periodic{true, true};
  const dgsem::CartesianQuadMesh2D globalMesh(
      0.0, 1.0, 0.0, 1.0, 4, 2, reference, periodic);
  const dgsem::StaticElementPartition2D partition(
      globalMesh.numElements(), mpi.rank(), mpi.size());
  const dgsem::StaticLocalMesh2D localMesh =
      dgsem::buildStaticLocalCartesianMesh2D(globalMesh, partition,
                                             reference);
  require(localMesh.hasMesh(),
          "MPI LU-SGS test expects every rank to own elements.");

  auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(
      Eigen::Vector2d(0.7, -0.25));
  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  dgsem::DGSpatialOperator2D spatial(
      reference, localMesh.meshPtr(), equation, flux, boundary);
  const dgsem::MPIInterfaceExchangeCache2D exchangeCache(
      localMesh, reference, mpi.communicator());
  dgsem::LUSGSOptions2D options;
  options.cfl = 0.2;
  dgsem::LUSGSSteadySolver2D solver(spatial, options);

  dgsem::Field2D state = spatial.sampleScalar(
      [](double, double) { return 1.375; });
  const dgsem::Field2D original = state;
  solver.iterateWithMPIInterfaceFaces(state, 0.0, localMesh,
                                      exchangeCache);
  const double globalDifference = dgsem::mpiAllReduceMax(
      maximumAbsoluteValue(state - original), mpi.communicator());
  require(globalDifference < 1.0e-11,
          "MPI LU-SGS should preserve a constant periodic state.");

  const dgsem::OrthonormalLegendre2D adaptiveReference(2);
  const dgsem::CartesianQuadMesh2D adaptiveRootMesh(
      0.0, 2.0, 0.0, 1.0, 2, 1, adaptiveReference, periodic);
  auto euler =
      std::make_shared<dgsem::EulerEquation2D>(1.4);
  auto adaptiveFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto adaptiveHyperbolicBoundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  dgsem::AdaptiveDGSpatialOperator2D adaptiveSpatial(
      adaptiveReference, euler, adaptiveFlux,
      adaptiveHyperbolicBoundary);
  auto diffusion = std::make_shared<
      dgsem::CompressibleNavierStokesDiffusion2D>(
      *euler, 0.02, 0.72);
  auto parabolicBoundary =
      std::make_shared<dgsem::ParabolicBoundaryRegistry2D>();
  auto parabolic = std::make_shared<
      dgsem::AdaptiveBR1ParabolicOperator2D>(
      adaptiveReference, diffusion, parabolicBoundary);
  dgsem::AMRConfig2D adaptiveConfig;
  adaptiveConfig.minLevel = 0;
  adaptiveConfig.maxLevel = 1;
  adaptiveConfig.interval = 1;
  adaptiveConfig.adaptInitialCondition = false;
  adaptiveConfig.dynamicLoadBalancing = true;
  dgsem::DistributedAdaptiveDGSolver2D adaptiveSolver(
      adaptiveRootMesh, std::move(adaptiveSpatial), adaptiveConfig,
      dgsem::DistributedAdaptiveTimeScheme2D::kSSPRK54,
      mpi.communicator(),
      std::make_shared<
          dgsem::DistributedAdaptiveEulerPositivityPreservingHook2D>(
          1.0e-12, 1.0e-12),
      parabolic);

  dgsem::QuadForest2D forest(2);
  forest.refineUnbalanced(dgsem::CellId2D::root(0));
  dgsem::AdaptiveField2D globalConstant(
      4, adaptiveReference.numNodes(), forest);
  const Eigen::Vector4d constantConservative =
      euler->primitiveToConservative(1.0, 0.2, -0.05, 1.0);
  for (int variable = 0; variable < 4; ++variable) {
    globalConstant.var(variable).setConstant(
        constantConservative(variable));
  }
  dgsem::DistributedAdaptiveAMRState2D adaptiveState =
      adaptiveSolver.createInitialState(
          std::move(forest), globalConstant);
  require(adaptiveState.numGlobalMortars() > 0,
          "Adaptive MPI LU-SGS fixture did not create a mortar.");

  dgsem::LUSGSOptions2D adaptiveOptions;
  adaptiveOptions.cfl = 0.05;
  adaptiveOptions.stateIsAdmissible =
      [euler](const Eigen::VectorXd& value) {
        try {
          return euler->density(value) > 1.0e-12 &&
                 euler->pressure(value) > 1.0e-12;
        } catch (const std::exception&) {
          return false;
        }
      };
  dgsem::DistributedAdaptiveNavierStokesLUSGSSteadySolver2D
      adaptiveLusgs(adaptiveSolver, adaptiveOptions);
  const dgsem::Field2D adaptiveOriginal =
      adaptiveState.localSolution();
  const dgsem::LUSGSIterationResult2D adaptiveResult =
      adaptiveLusgs.iterate(adaptiveState, 0.0, 1);
  const double adaptiveGlobalDifference = dgsem::mpiAllReduceMax(
      maximumAbsoluteValue(
          adaptiveState.localSolution() - adaptiveOriginal),
      mpi.communicator());
  require(adaptiveGlobalDifference < 2.0e-11,
          "Adaptive MPI Navier-Stokes LU-SGS should preserve a "
          "constant state across a mortar.");
  require(adaptiveResult.minimumLocalPseudoTimeStep > 0.0 &&
              adaptiveResult.maximumLocalPseudoTimeStep >=
                  adaptiveResult.minimumLocalPseudoTimeStep,
          "Adaptive MPI Navier-Stokes LU-SGS reported invalid "
          "pseudo-time steps.");

  std::vector<std::pair<dgsem::CellId2D, std::size_t>>
      coarseningDelayHistory;
  const auto refineSecondRoot =
      [](const dgsem::DistributedAdaptiveAMRState2D& current,
         double, std::size_t) {
        std::vector<dgsem::AMRDecision> decisions(
            static_cast<std::size_t>(
                current.directory().numLocalLeaves()),
            dgsem::AMRDecision::kKeep);
        for (const dgsem::DistributedLeafRecord2D& leaf :
             current.directory().localRecords()) {
          if (leaf.cell == dgsem::CellId2D::root(1)) {
            decisions[static_cast<std::size_t>(
                leaf.ownerLocalIndex)] =
                dgsem::AMRDecision::kRefine;
          }
        }
        return decisions;
      };
  const std::uint64_t revisionBeforeAdaptation =
      adaptiveState.meshRevision();
  const dgsem::DistributedAdaptiveAMRCycleResult2D adaptation =
      adaptiveSolver.adaptSteadyStateOnce(
          adaptiveState, 0.0, 2, refineSecondRoot, true, true,
          coarseningDelayHistory);
  require(adaptation.meshChanged &&
              adaptiveState.meshRevision() ==
                  revisionBeforeAdaptation + 1,
          "Steady-state AMR did not publish the requested refinement.");
  const dgsem::Field2D postAdaptationConstant =
      adaptiveState.localSolution();
  adaptiveLusgs.iterate(adaptiveState, 0.0, 3);
  const double postAdaptationDifference = dgsem::mpiAllReduceMax(
      maximumAbsoluteValue(
          adaptiveState.localSolution() - postAdaptationConstant),
      mpi.communicator());
  require(postAdaptationDifference < 2.0e-11,
          "Adaptive MPI Navier-Stokes LU-SGS did not rebuild cleanly "
          "after a steady-state AMR transaction.");

  const dgsem::ElementGeometryCache2D& localGeometry =
      adaptiveState.localMesh().ownedGeometry();
  for (int element = 0;
       element < adaptiveState.localSolution().numElements();
       ++element) {
    for (int node = 0;
         node < adaptiveState.localSolution().numNodesPerElement();
         ++node) {
      const double x = localGeometry.x(node, element);
      const double y = localGeometry.y(node, element);
      const Eigen::Vector4d perturbed =
          euler->primitiveToConservative(
              1.0 + 0.01 * std::sin(1.2 * x) *
                        std::cos(0.7 * y),
              0.2, -0.05,
              1.0 + 0.01 * std::cos(0.8 * x - 0.3 * y));
      for (int variable = 0; variable < 4; ++variable) {
        adaptiveState.localSolution().var(variable)(node, element) =
            perturbed(variable);
      }
    }
  }
  adaptiveLusgs.setCfl(0.005);
  const double adaptiveResidualBefore = globalSquareNorm(
      adaptiveSolver.computeNavierStokesRHS(adaptiveState),
      mpi.communicator());
  adaptiveLusgs.iterate(adaptiveState, 0.0, 4);
  const double adaptiveResidualAfter = globalSquareNorm(
      adaptiveSolver.computeNavierStokesRHS(adaptiveState),
      mpi.communicator());
  require(std::isfinite(adaptiveResidualAfter) &&
              adaptiveResidualAfter < adaptiveResidualBefore,
          "A small-CFL adaptive MPI Navier-Stokes LU-SGS iteration "
          "should reduce a smooth residual.");
  return 0;
}
