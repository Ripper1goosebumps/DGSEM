#include "dgsem/boundaries/2d/euler_boundary_2d.hpp"
#include "dgsem/boundaries/2d/parabolic_boundary_2d.hpp"
#include "dgsem/core/2d/amr/distributed_amr_analysis_2d.hpp"
#include "dgsem/core/2d/amr/distributed_amr_restart_2d.hpp"
#include "dgsem/core/2d/quad/cartesian_quad_mesh_2d.hpp"
#include "dgsem/core/2d/quad/curvilinear_quad_mesh_2d.hpp"
#include "dgsem/core/2d/quad/hohq_mesh_reader_2d.hpp"
#include "dgsem/equations/2d/equation_2d.hpp"
#include "dgsem/equations/2d/euler_2d.hpp"
#include "dgsem/equations/2d/navier_stokes_2d.hpp"
#include "dgsem/limiters/2d/hyperbolic_limiters_2d.hpp"
#include "dgsem/io/2d/mpi_output_2d.hpp"
#include "dgsem/operators/2d/distributed_adaptive_solver_2d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::size_t countFileLines(const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("Could not open MPI output regression file.");
  }
  std::size_t lines = 0;
  std::string line;
  while (std::getline(input, line)) {
    ++lines;
  }
  return lines;
}

class CopyBoundary2D final
    : public dgsem::HyperbolicBoundaryCondition2D {
 public:
  std::string name() const override { return "CopyBoundary2D"; }

  void validateForEquation(
      const dgsem::HyperbolicEquation2D& equation) const override {
    if (equation.numVars() < 1) {
      throw std::invalid_argument(
          "CopyBoundary2D requires at least one variable.");
    }
  }

  Eigen::VectorXd exteriorState(
      const dgsem::HyperbolicEquation2D& equation,
      const dgsem::HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override {
    (void)equation;
    (void)faceGeometry;
    (void)time;
    return interiorState;
  }
};

void registerCopyBoundaries(
    const dgsem::Mesh2D& mesh,
    dgsem::HyperbolicBoundaryRegistry2D& registry) {
  const auto copy = std::make_shared<CopyBoundary2D>();
  std::set<std::string> names;
  for (const std::string& name : mesh.faceBoundaryNames()) {
    if (!name.empty()) {
      names.insert(name);
    }
  }
  for (const std::string& name : names) {
    registry.registerBoundary(name, copy);
  }
}

struct SolverFixture2D {
  dgsem::OrthonormalLegendre2D reference{2};
  dgsem::CartesianQuadMesh2D rootMesh{0.0, 1.0, 0.0, 1.0, 1, 1,
                                      reference};
  dgsem::QuadForest2D forest{1};
  dgsem::CellId2D requested = dgsem::CellId2D::root(0);

  SolverFixture2D() {
    using dgsem::QuadChild2D;
    forest.refineUniformly(1);
    const dgsem::CellId2D lowerLeftLevelOne =
        dgsem::CellId2D::root(0).child(QuadChild2D::kLowerLeft);
    forest.refineUnbalanced(lowerLeftLevelOne);
    const dgsem::CellId2D lowerLeftLevelTwo =
        lowerLeftLevelOne.child(QuadChild2D::kLowerLeft);
    forest.refineUnbalanced(lowerLeftLevelTwo);
    requested =
        lowerLeftLevelTwo.child(QuadChild2D::kLowerRight);
  }
};

double localMaximumConstantError(const dgsem::Field2D& field,
                                 double expected) {
  if (field.empty()) {
    return 0.0;
  }
  double maximum = 0.0;
  for (int variable = 0; variable < field.numVars(); ++variable) {
    maximum = std::max(
        maximum,
        (field.var(variable).array() - expected).abs().maxCoeff());
  }
  return maximum;
}

void testNeighborOnlyBoundaryLevelBalance(
    const dgsem::MPIEnvironment& mpi) {
  SolverFixture2D fixture;
  const dgsem::QuadForestConnectivityBuilder2D connectivityBuilder(
      fixture.rootMesh.topology());
  const dgsem::QuadForestConnectivity2D connectivity =
      connectivityBuilder.build(fixture.forest);
  const dgsem::AdaptiveLeafLayout2D layout(fixture.forest);

  dgsem::QuadForest2D serialForest = fixture.forest;
  const dgsem::BalancedRefinementResult2D serial =
      connectivityBuilder.refineBalanced(serialForest, fixture.requested, 4);
  require(!serial.balanceRefinedParents.empty(),
          "Boundary-level regression fixture must require 2:1 propagation.");

  std::vector<int> owners(
      static_cast<std::size_t>(layout.numElements()), 0);
  for (const dgsem::CellId2D& cell : serial.balanceRefinedParents) {
    owners[static_cast<std::size_t>(layout.elementIndex(cell))] = 1;
  }
  owners[static_cast<std::size_t>(layout.elementIndex(fixture.requested))] =
      0;
  const dgsem::DistributedLeafCatalog2D catalog(
      layout, mpi.size(), owners);
  const dgsem::DistributedLeafDirectory2D directory(
      catalog, connectivity, mpi.rank(), mpi.size());
  const dgsem::DistributedAMRBoundaryExchange2D boundaryExchange(
      directory, mpi.communicator());
  std::vector<dgsem::CellId2D> localRequests;
  if (directory.owns(fixture.requested)) {
    localRequests.push_back(fixture.requested);
  }
  const dgsem::DistributedBoundaryBalanceResult2D boundary =
      boundaryExchange.completeRefinementRequests(
          connectivity, localRequests, 4);

  const dgsem::DistributedTwoToOneBalancer2D balancer(
      fixture.rootMesh.topology(), mpi.communicator());
  const dgsem::DistributedBalancedRefinementResult2D distributed =
      balancer.refineOwnedLocallyBalanced(
          catalog, directory,
          boundary.requestedRefinedParents,
          boundary.balanceRefinedParents, boundary.balanceIterations,
          boundary.exchangeRounds, 4);
  require(distributed.leafCells == serialForest.leafCells() &&
              distributed.numGlobalRequestedRefinedParents ==
                  serial.requestedRefinedParents.size() &&
              distributed.numGlobalBalanceRefinedParents ==
                  serial.balanceRefinedParents.size() &&
              boundary.exchangeRounds >= 2,
          "Neighbor-only MPI boundary levels did not reproduce serial 2:1 "
          "balance.");
}

void testWeightedMortonLoadBalancing(
    const dgsem::MPIEnvironment& mpi) {
  const dgsem::OrthonormalLegendre2D reference(2);
  const dgsem::CartesianQuadMesh2D rootMesh(
      0.0, 6.0, 0.0, 1.0, 6, 1, reference);
  dgsem::QuadForest2D forest(6);
  const dgsem::AdaptiveLeafLayout2D layout(forest);
  const dgsem::QuadForestConnectivity2D connectivity =
      dgsem::QuadForestConnectivityBuilder2D(rootMesh.topology())
          .build(forest);
  const std::vector<int> oldOwners{0, 0, 0, 1, 1, 1};
  const dgsem::DistributedLeafDirectory2D directory(
      layout, connectivity, mpi.rank(), mpi.size(), oldOwners);
  dgsem::Field2D localField(
      1, reference.numNodes(), directory.numLocalLeaves());
  const std::vector<double> globalWeights{9.0, 1.0, 1.0,
                                          1.0, 1.0, 1.0};
  std::vector<double> localWeights;
  localWeights.reserve(directory.localRecords().size());
  for (const dgsem::DistributedLeafRecord2D& leaf :
       directory.localRecords()) {
    localField.var(0).col(leaf.ownerLocalIndex).setConstant(
        static_cast<double>(leaf.cell.rootId()) + 0.5);
    localWeights.push_back(
        globalWeights[static_cast<std::size_t>(leaf.globalLeafIndex)]);
  }

  const dgsem::DistributedMortonLoadBalancer2D balancer(
      mpi.communicator());
  const dgsem::DistributedMortonLoadBalanceResult2D balanced =
      balancer.rebalanceAndMigrate(
          layout, directory, localField, localWeights);
  require(balanced.ownerRanks ==
              dgsem::makeWeightedMortonLeafOwners2D(globalWeights,
                                                     mpi.size()) &&
              balanced.statistics.maximumToAverageWeightAfter <
                  balanced.statistics.maximumToAverageWeightBefore &&
              balanced.statistics.migratedLeaves > 0 &&
              balanced.statistics.migratedWeight > 0.0,
          "Weighted Morton repartition did not reduce compute imbalance.");
  double localError = 0.0;
  for (std::size_t local = 0; local < balanced.localCells.size(); ++local) {
    const double expected =
        static_cast<double>(balanced.localCells[local].rootId()) + 0.5;
    localError = std::max(
        localError,
        (balanced.localField.var(0).col(static_cast<int>(local)).array() -
         expected)
            .abs()
            .maxCoeff());
  }
  require(dgsem::mpiAllReduceMax(localError, mpi.communicator()) <
              1.0e-14,
          "Weighted Morton migration changed owner-local solution data.");
}

void testDistributedAdaptiveSolveLoop(const dgsem::MPIEnvironment& mpi) {
  constexpr double kConstantState = 1.25;
  SolverFixture2D fixture;
  const dgsem::QuadForestConnectivityBuilder2D connectivityBuilder(
      fixture.rootMesh.topology());
  require(connectivityBuilder.isTwoToOneBalanced(fixture.forest),
          "Distributed solver fixture must start 2:1 balanced.");

  auto equation =
      std::make_shared<dgsem::LinearAdvectionEquation2D>(
          Eigen::Vector2d(0.7, -0.2));
  auto numericalFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  registerCopyBoundaries(fixture.rootMesh, *boundary);
  dgsem::AdaptiveDGSpatialOperator2D spatial(
      fixture.reference, equation, numericalFlux, boundary);

  dgsem::AMRConfig2D config;
  config.minLevel = 0;
  config.maxLevel = 4;
  config.interval = 2;
  config.adaptInitialCondition = true;
  config.adaptInitialConditionOnlyRefine = true;
  config.dynamicLoadBalancing = true;
  config.loadBalanceRemoteFaceWeight = 0.25;
  config.loadBalanceMortarWeight = 0.5;
  dgsem::DistributedAdaptiveDGSolver2D solver(
      fixture.rootMesh, std::move(spatial), config,
      dgsem::DistributedAdaptiveTimeScheme2D::kSSPRK54,
      mpi.communicator());

  dgsem::AdaptiveField2D globalInitial(
      1, fixture.reference.numNodes(), fixture.forest);
  globalInitial.var(0).setConstant(kConstantState);
  std::vector<int> rankZeroOwners(
      static_cast<std::size_t>(globalInitial.numElements()), 0);
  dgsem::DistributedAdaptiveAMRState2D state =
      solver.createInitialState(fixture.forest, globalInitial,
                                rankZeroOwners);
  const dgsem::AdaptiveConservationAnalysis2D initialAnalysis =
      dgsem::analyzeDistributedAdaptiveState2D(
          solver.spatialOperator(), state.localSolution(),
          state.localMesh().ownedGeometry(),
          state.directory(), mpi.communicator());

  std::size_t observerCalls = 0;
  const auto controller =
      [&](const dgsem::DistributedAdaptiveAMRState2D& current, double,
          std::size_t) {
        std::vector<dgsem::AMRDecision> decisions(
            current.directory().localRecords().size(),
            dgsem::AMRDecision::kKeep);
        if (current.meshRevision() == 0 &&
            current.directory().owns(fixture.requested)) {
          decisions[static_cast<std::size_t>(
              current.directory().localIndex(fixture.requested))] =
              dgsem::AMRDecision::kRefine;
        }
        return decisions;
      };
  const auto observer =
      [&](const dgsem::DistributedAdaptiveAMRState2D& current,
          const dgsem::DistributedAdaptiveSolveObservation2D& observation) {
        ++observerCalls;
        require(current.traceExchange().numLocalLeaves() ==
                    current.directory().numLocalLeaves(),
                "Distributed solver published a stale trace cache.");
        if (observation.initialState) {
          require(current.meshRevision() == 1 && observation.meshChanged,
                  "Initial observation must see the published AMR state.");
        }
      };

  const double dtBeforeSolve = solver.estimateHyperbolicDt(state, 0.2);
  require(std::isfinite(dtBeforeSolve) && dtBeforeSolve > 0.0,
          "Distributed solver global CFL must be finite and positive.");
  const dgsem::DistributedAdaptiveSolveStatistics2D statistics =
      solver.solveHyperbolicWithCfl(state, 0.0, 0.03, 0.2, controller,
                                    observer);

  require(statistics.initialAdaptationConverged &&
              statistics.initialAdaptationCycles == 2 &&
              statistics.meshChangingAdaptationCycles == 1 &&
              statistics.communicationCacheRebuilds == 1,
          "Distributed solver initial AMR scheduling mismatch.");
  require(statistics.totalRequestedRefinedParents == 1 &&
              statistics.totalBalanceRefinedParents > 0,
          "Distributed solver did not connect controller and global 2:1 "
          "balance.");
  require(statistics.ownershipChangingAdaptationCycles == 1 &&
              statistics.totalMigratedLeaves > 0 &&
              statistics.totalMigratedWeight > 0.0 &&
              statistics.maximumLoadWeightImbalanceBefore > 0.0 &&
              statistics.maximumLoadWeightImbalanceAfter > 0.0,
          "Distributed solver did not migrate the refined solution.");
  require(statistics.acceptedSteps > 1 &&
              statistics.runtimeAdaptationCycles > 0 &&
              statistics.controllerEvaluations ==
                  statistics.initialAdaptationCycles +
                      statistics.runtimeAdaptationCycles &&
              statistics.minimumAcceptedStepSize > 0.0 &&
              statistics.maximumAcceptedStepSize >=
                  statistics.minimumAcceptedStepSize &&
              statistics.finalTime == 0.03,
          "Distributed solver multi-step CFL schedule mismatch.");
  require(observerCalls == statistics.acceptedSteps + 1,
          "Distributed solver observer count mismatch.");
  const dgsem::QuadForest2D finalForest =
      state.reconstructReplicatedForest();
  require(state.meshRevision() == 1 &&
              state.maximumGlobalLeafLevel() == 4 &&
              connectivityBuilder.isTwoToOneBalanced(finalForest),
          "Distributed solver final forest is inconsistent.");

  const int globalOwnedLeaves = static_cast<int>(dgsem::mpiAllReduceSum(
      static_cast<double>(state.directory().numLocalLeaves()),
      mpi.communicator()));
  require(globalOwnedLeaves == state.directory().numGlobalLeaves() &&
              state.directory().numLocalLeaves() > 0,
          "Distributed solver final ownership is incomplete or imbalanced.");
  const double constantError = dgsem::mpiAllReduceMax(
      localMaximumConstantError(state.localSolution(), kConstantState),
      mpi.communicator());
  require(constantError < 3.0e-12,
          "Distributed SSPRK54/AMR loop did not preserve a constant state.");

  const dgsem::AdaptiveConservationAnalysis2D finalAnalysis =
      dgsem::analyzeDistributedAdaptiveState2D(
          solver.spatialOperator(), state.localSolution(),
          state.localMesh().ownedGeometry(),
          state.directory(), mpi.communicator());
  require(std::abs(finalAnalysis.conservativeIntegrals(0) -
                   initialAnalysis.conservativeIntegrals(0)) < 3.0e-12,
          "Distributed AMR solve loop changed the global integral.");
}

void testDistributedNavierStokesAdaptiveSolveLoop(
    const dgsem::MPIEnvironment& mpi) {
  constexpr double kPi = 3.14159265358979323846;
  const dgsem::OrthonormalLegendre2D reference(2);
  const dgsem::CartesianQuadMesh2D rootMesh(
      0.0, 2.0, 0.0, 1.0, 2, 1, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation = std::make_shared<dgsem::EulerEquation2D>(1.4);
  auto numericalFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto hyperbolicBoundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, numericalFlux, hyperbolicBoundary);
  auto diffusion =
      std::make_shared<dgsem::CompressibleNavierStokesDiffusion2D>(
          *equation, 0.02, 0.72);
  auto parabolicBoundary =
      std::make_shared<dgsem::ParabolicBoundaryRegistry2D>();
  auto parabolic =
      std::make_shared<dgsem::AdaptiveBR1ParabolicOperator2D>(
          reference, diffusion, parabolicBoundary);

  dgsem::AMRConfig2D config;
  config.minLevel = 0;
  config.maxLevel = 1;
  config.interval = 1;
  config.adaptInitialCondition = false;
  config.dynamicLoadBalancing = true;
  dgsem::DistributedAdaptiveDGSolver2D solver(
      rootMesh, std::move(spatial), config,
      dgsem::DistributedAdaptiveTimeScheme2D::kSSPRK3,
      mpi.communicator(),
      std::make_shared<
          dgsem::NoOpDistributedAdaptiveHyperbolicStageHook2D>(),
      parabolic);
  require(solver.hasParabolicOperator() &&
              &solver.parabolicOperator() == parabolic.get(),
          "Distributed Navier-Stokes solver lost its BR1 operator.");

  dgsem::QuadForest2D forest(2);
  dgsem::AdaptiveField2D globalInitial(
      4, reference.numNodes(), forest);
  for (int element = 0; element < globalInitial.numElements();
       ++element) {
    for (int node = 0; node < globalInitial.numNodesPerElement();
         ++node) {
      const double x = rootMesh.x()(node, element);
      const double y = rootMesh.y()(node, element);
      const Eigen::Vector4d conservative =
          equation->primitiveToConservative(
              1.0 +
                  0.03 * std::sin(kPi * x) *
                      std::cos(2.0 * kPi * y),
              0.2 + 0.02 * std::cos(kPi * x),
              0.01 * std::sin(2.0 * kPi * y),
              1.0 + 0.02 * std::cos(kPi * x));
      for (int variable = 0; variable < globalInitial.numVars();
           ++variable) {
        globalInitial.var(variable)(node, element) =
            conservative(variable);
      }
    }
  }
  dgsem::DistributedAdaptiveAMRState2D state =
      solver.createInitialState(std::move(forest), globalInitial);
  const dgsem::AdaptiveConservationAnalysis2D initialAnalysis =
      dgsem::analyzeDistributedAdaptiveState2D(
          solver.spatialOperator(), state.localSolution(),
          state.localMesh().ownedGeometry(), state.directory(),
          mpi.communicator());

  const dgsem::Field2D hyperbolicRhs =
      solver.computeHyperbolicRHS(state);
  const dgsem::Field2D navierStokesRhs =
      solver.computeNavierStokesRHS(state);
  double localViscousContribution = 0.0;
  if (!hyperbolicRhs.empty()) {
    for (int variable = 0; variable < hyperbolicRhs.numVars();
         ++variable) {
      localViscousContribution = std::max(
          localViscousContribution,
          (navierStokesRhs.var(variable) -
           hyperbolicRhs.var(variable))
              .cwiseAbs()
              .maxCoeff());
    }
  }
  require(
      dgsem::mpiAllReduceMax(
          localViscousContribution, mpi.communicator()) > 1.0e-8,
      "Distributed Navier-Stokes RHS did not include viscosity.");

  constexpr double cfl = 0.06;
  constexpr double cflParabolic = 0.025;
  const double hyperbolicDt = solver.estimateHyperbolicDt(state, cfl);
  const double parabolicDt =
      solver.estimateParabolicDt(state, cflParabolic);
  const double combinedDt =
      solver.estimateNavierStokesDt(state, cfl, cflParabolic);
  require(std::isfinite(hyperbolicDt) && hyperbolicDt > 0.0 &&
              std::isfinite(parabolicDt) && parabolicDt > 0.0 &&
              combinedDt == std::min(hyperbolicDt, parabolicDt),
          "Distributed Navier-Stokes CFL did not select the tighter "
          "global limit.");

  const auto controller =
      [](const dgsem::DistributedAdaptiveAMRState2D& current, double,
         std::size_t acceptedSteps) {
        std::vector<dgsem::AMRDecision> decisions(
            current.directory().localRecords().size(),
            dgsem::AMRDecision::kKeep);
        const dgsem::CellId2D requested =
            dgsem::CellId2D::root(0);
        if (acceptedSteps == 1 &&
            current.directory().owns(requested)) {
          decisions[static_cast<std::size_t>(
              current.directory().localIndex(requested))] =
              dgsem::AMRDecision::kRefine;
        }
        return decisions;
      };
  const double endTime = 1.8 * combinedDt;
  const dgsem::DistributedAdaptiveSolveStatistics2D statistics =
      solver.solveNavierStokesWithCfl(
          state, 0.0, endTime, cfl, cflParabolic, controller);
  require(statistics.acceptedSteps > 2 &&
              statistics.runtimeAdaptationCycles > 0 &&
              statistics.meshChangingAdaptationCycles == 1 &&
              statistics.communicationCacheRebuilds == 1 &&
              statistics.finalTime == endTime &&
              state.meshRevision() == 1 &&
              state.numGlobalLeaves() == 5 &&
              state.numGlobalMortars() > 0,
          "Distributed Navier-Stokes AMR solve loop did not advance "
          "through refinement and cache rebuild.");
  require(state.traceExchange().numLocalLeaves() ==
              state.directory().numLocalLeaves(),
          "Distributed Navier-Stokes AMR solve published a stale trace "
          "cache.");

  double localFinite = 1.0;
  if (!state.localSolution().empty()) {
    for (int variable = 0;
         variable < state.localSolution().numVars(); ++variable) {
      localFinite =
          localFinite &&
                  state.localSolution().var(variable).allFinite()
              ? 1.0
              : 0.0;
    }
  }
  require(dgsem::mpiAllReduceMin(
              localFinite, mpi.communicator()) == 1.0,
          "Distributed Navier-Stokes AMR solution became non-finite.");

  const dgsem::AdaptiveConservationAnalysis2D finalAnalysis =
      dgsem::analyzeDistributedAdaptiveState2D(
          solver.spatialOperator(), state.localSolution(),
          state.localMesh().ownedGeometry(), state.directory(),
          mpi.communicator());
  require(
      (finalAnalysis.conservativeIntegrals -
       initialAnalysis.conservativeIntegrals)
              .cwiseAbs()
              .maxCoeff() < 2.0e-10,
      "Distributed Navier-Stokes AMR solve changed a periodic global "
      "conservative integral.");
}

void testDistributedAdaptiveRDPKNavierStokes(
    const dgsem::MPIEnvironment& mpi) {
  const dgsem::OrthonormalLegendre2D reference(2);
  const dgsem::CartesianQuadMesh2D rootMesh(
      0.0, 2.0, 0.0, 1.0, 2, 1, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation = std::make_shared<dgsem::EulerEquation2D>(1.4);
  auto numericalFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto hyperbolicBoundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, numericalFlux, hyperbolicBoundary);
  auto diffusion =
      std::make_shared<dgsem::CompressibleNavierStokesDiffusion2D>(
          *equation, 0.02, 0.72);
  auto parabolicBoundary =
      std::make_shared<dgsem::ParabolicBoundaryRegistry2D>();
  auto parabolic =
      std::make_shared<dgsem::AdaptiveBR1ParabolicOperator2D>(
          reference, diffusion, parabolicBoundary);

  dgsem::AMRConfig2D config;
  config.minLevel = 0;
  config.maxLevel = 1;
  config.interval = 1;
  config.adaptInitialCondition = false;
  config.dynamicLoadBalancing = false;
  dgsem::RDPK3SpFSAL49Options2D adaptiveOptions;
  adaptiveOptions.absoluteTolerance = 1.0e-12;
  adaptiveOptions.relativeTolerance = 1.0e-12;
  adaptiveOptions.minTimeStep = 1.0e-14;
  adaptiveOptions.maxFactor = 5.0;
  dgsem::DistributedAdaptiveDGSolver2D solver(
      rootMesh, std::move(spatial), config,
      dgsem::DistributedAdaptiveTimeScheme2D::
          kRDPK3SpFSAL49Adaptive,
      mpi.communicator(),
      std::make_shared<
          dgsem::DistributedAdaptiveEulerPositivityPreservingHook2D>(
          1.0e-12, 1.0e-12),
      parabolic, adaptiveOptions);
  require(
      solver.timeScheme() ==
              dgsem::DistributedAdaptiveTimeScheme2D::
                  kRDPK3SpFSAL49Adaptive &&
          solver.adaptiveTimeOptions().absoluteTolerance ==
              adaptiveOptions.absoluteTolerance,
      "Distributed adaptive solver lost its RDPK3SpFSAL49 options.");

  dgsem::QuadForest2D forest(2);
  dgsem::AdaptiveField2D globalInitial(
      4, reference.numNodes(), forest);
  const Eigen::Vector4d constant =
      equation->primitiveToConservative(1.0, 0.2, -0.03, 1.0);
  for (int variable = 0; variable < globalInitial.numVars();
       ++variable) {
    globalInitial.var(variable).setConstant(constant(variable));
  }
  dgsem::DistributedAdaptiveAMRState2D state =
      solver.createInitialState(std::move(forest), globalInitial);

  constexpr double cfl = 0.02;
  constexpr double cflParabolic = 0.01;
  const double initialCflLimit =
      solver.estimateNavierStokesDt(
          state, cfl, cflParabolic);
  require(std::isfinite(initialCflLimit) &&
              initialCflLimit > 0.0,
          "Distributed RDPK3SpFSAL49 fixture has an invalid CFL limit.");

  const auto controller =
      [](const dgsem::DistributedAdaptiveAMRState2D& current,
         double, std::size_t acceptedSteps) {
        std::vector<dgsem::AMRDecision> decisions(
            current.directory().localRecords().size(),
            dgsem::AMRDecision::kKeep);
        const dgsem::CellId2D requested =
            dgsem::CellId2D::root(0);
        if (acceptedSteps == 1 &&
            current.directory().owns(requested)) {
          decisions[static_cast<std::size_t>(
              current.directory().localIndex(requested))] =
              dgsem::AMRDecision::kRefine;
        }
        return decisions;
      };
  const double endTime = 1.5 * initialCflLimit;
  const dgsem::DistributedAdaptiveSolveStatistics2D statistics =
      solver.solveNavierStokesWithCfl(
          state, 0.0, endTime, cfl, cflParabolic, controller);

  require(
      statistics.acceptedSteps > 1 &&
          statistics.finalTime == endTime &&
          statistics.meshChangingAdaptationCycles == 1 &&
          statistics.adaptiveFsalResets == 1 &&
          state.meshRevision() == 1 &&
          state.numGlobalLeaves() == 5 &&
          state.numGlobalMortars() > 0,
      "Distributed RDPK3SpFSAL49 did not continue across an AMR "
      "transaction.");
  const std::size_t expectedRhsEvaluations =
      9 * (statistics.acceptedSteps +
           statistics.rejectedSteps) +
      1 + statistics.adaptiveFsalResets;
  require(
      statistics.rhsEvaluations == expectedRhsEvaluations &&
          std::isfinite(statistics.lastErrorEstimate) &&
          statistics.lastErrorEstimate <= 1.0 &&
          statistics.nextSuggestedStepSize > 0.0,
      "Distributed RDPK3SpFSAL49 FSAL/error-control statistics are "
      "inconsistent.");
  require(
      statistics.maximumAcceptedStepSize <=
          initialCflLimit *
              (1.0 +
               100.0 * std::numeric_limits<double>::epsilon()),
      "Distributed adaptive RDPK3SpFSAL49 exceeded the global "
      "hyperbolic/parabolic CFL safety limit.");

  double localConstantError = 0.0;
  for (int variable = 0;
       variable < state.localSolution().numVars(); ++variable) {
    localConstantError = std::max(
        localConstantError,
        (state.localSolution().var(variable).array() -
         constant(variable))
            .abs()
            .maxCoeff());
  }
  const double constantError = dgsem::mpiAllReduceMax(
      localConstantError, mpi.communicator());
  require(
      constantError < 5.0e-12,
      "Distributed RDPK3SpFSAL49/AMR did not preserve a constant "
      "Navier-Stokes state.");

  dgsem::QuadForest2D transientForest(2);
  dgsem::AdaptiveField2D transientInitial(
      4, reference.numNodes(), transientForest);
  constexpr double kPi = 3.14159265358979323846;
  for (int element = 0;
       element < transientInitial.numElements(); ++element) {
    for (int node = 0;
         node < transientInitial.numNodesPerElement(); ++node) {
      const double x = rootMesh.x()(node, element);
      const double y = rootMesh.y()(node, element);
      const Eigen::Vector4d conservative =
          equation->primitiveToConservative(
              1.0 +
                  0.2 * std::sin(kPi * x) *
                      std::cos(2.0 * kPi * y),
              0.5 + 0.1 * std::cos(kPi * x),
              0.1 * std::sin(2.0 * kPi * y),
              1.0 + 0.2 * std::cos(kPi * x));
      for (int variable = 0;
           variable < transientInitial.numVars(); ++variable) {
        transientInitial.var(variable)(node, element) =
            conservative(variable);
      }
    }
  }
  dgsem::DistributedAdaptiveAMRState2D transientState =
      solver.createInitialState(
          std::move(transientForest), transientInitial);
  constexpr double rejectionCfl = 0.5;
  constexpr double rejectionParabolicCfl = 0.2;
  const double rejectionCflLimit =
      solver.estimateNavierStokesDt(
          transientState, rejectionCfl,
          rejectionParabolicCfl);
  const dgsem::DistributedAdaptiveSolveStatistics2D
      rejectionStatistics =
          solver.solveNavierStokesWithCfl(
              transientState, 0.0, rejectionCflLimit,
              rejectionCfl, rejectionParabolicCfl);
  const double minimumRejected = dgsem::mpiAllReduceMin(
      static_cast<double>(rejectionStatistics.rejectedSteps),
      mpi.communicator());
  const double maximumRejected = dgsem::mpiAllReduceMax(
      static_cast<double>(rejectionStatistics.rejectedSteps),
      mpi.communicator());
  require(
      rejectionStatistics.rejectedSteps > 0,
      "Distributed RDPK3SpFSAL49 rejection fixture accepted its first "
      "over-accurate candidate.");
  require(
      minimumRejected == maximumRejected,
      "Distributed RDPK3SpFSAL49 rejection count disagreed across "
      "ranks.");
  require(
      rejectionStatistics.finalTime == rejectionCflLimit,
      "Distributed RDPK3SpFSAL49 rejection retry did not reach the end "
      "time.");
  require(
      rejectionStatistics.maximumAcceptedStepSize <=
          rejectionCflLimit *
              (1.0 +
               100.0 * std::numeric_limits<double>::epsilon()),
      "Distributed RDPK3SpFSAL49 accepted a step above the global CFL "
      "cap.");
  require(
      rejectionStatistics.rhsEvaluations ==
          9 * (rejectionStatistics.acceptedSteps +
               rejectionStatistics.rejectedSteps) +
              1,
      "Distributed RDPK3SpFSAL49 rejected-step FSAL/RHS accounting is "
      "inconsistent.");
}

void testDistributedCurvilinearNavierStokesAdaptiveSolveLoop(
    const dgsem::MPIEnvironment& mpi) {
  const dgsem::OrthonormalLegendre2D reference(2);
  const std::filesystem::path meshPath =
      std::filesystem::path(DGSEM_SOURCE_DIR) /
      "examples/2d/mesh/data/hohq_cylinder_quad.mesh";
  dgsem::CurvilinearQuadMeshData2D meshData =
      dgsem::readHohqMeshDistributed2D(meshPath, mpi.communicator());
  require(meshData.topology.numElements > 1 &&
              !meshData.curvedFaces.empty(),
          "Curvilinear Navier-Stokes AMR fixture is not a multi-element "
          "curved quadrilateral mesh.");
  const int curvedRoot = meshData.curvedFaces.front().element;
  require(curvedRoot >= 0 &&
              curvedRoot < meshData.topology.numElements,
          "Curvilinear Navier-Stokes AMR fixture has an invalid curved "
          "root element.");
  dgsem::CurvilinearQuadMesh2D rootMesh(
      std::move(meshData), reference);

  std::vector<int> curvedRootNeighbors;
  for (int localFace = 0;
       localFace < rootMesh.numFacesPerElement(); ++localFace) {
    const int face =
        rootMesh.elementToFace()(localFace, curvedRoot);
    for (int side = 0; side < 2; ++side) {
      const int neighbor = rootMesh.faceToElement()(side, face);
      if (neighbor >= 0 && neighbor != curvedRoot) {
        curvedRootNeighbors.push_back(neighbor);
      }
    }
  }
  std::sort(curvedRootNeighbors.begin(), curvedRootNeighbors.end());
  curvedRootNeighbors.erase(
      std::unique(curvedRootNeighbors.begin(),
                  curvedRootNeighbors.end()),
      curvedRootNeighbors.end());
  require(!curvedRootNeighbors.empty(),
          "Curved AMR root must have an interior coarse neighbor.");

  auto equation = std::make_shared<dgsem::EulerEquation2D>(1.4);
  auto numericalFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto hyperbolicBoundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  auto parabolicBoundary =
      std::make_shared<dgsem::ParabolicBoundaryRegistry2D>();
  const auto slipWall =
      std::make_shared<dgsem::SlipWallEulerBoundary2D>();
  const auto noSlipAdiabaticWall = std::make_shared<
      dgsem::NoSlipAdiabaticWallNavierStokesBoundary2D>();
  std::set<std::string> boundaryNames;
  for (const std::string& name : rootMesh.faceBoundaryNames()) {
    if (!name.empty()) {
      boundaryNames.insert(name);
    }
  }
  require(!boundaryNames.empty(),
          "Curvilinear Navier-Stokes AMR fixture lost its physical "
          "boundary names.");
  for (const std::string& name : boundaryNames) {
    hyperbolicBoundary->registerBoundary(name, slipWall);
    parabolicBoundary->registerBoundary(
        name, noSlipAdiabaticWall);
  }

  dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, numericalFlux, hyperbolicBoundary);
  auto diffusion = std::make_shared<
      dgsem::CompressibleNavierStokesDiffusion2D>(
      *equation, 0.01, 0.72);
  auto parabolic =
      std::make_shared<dgsem::AdaptiveBR1ParabolicOperator2D>(
          reference, diffusion, parabolicBoundary);

  dgsem::AMRConfig2D config;
  config.minLevel = 0;
  config.maxLevel = 1;
  config.interval = 1;
  config.adaptInitialCondition = false;
  // Keep the deliberately constructed cross-rank curved mortar in place.
  // Load balancing and migration are covered independently in this same
  // executable.
  config.dynamicLoadBalancing = false;
  dgsem::DistributedAdaptiveDGSolver2D solver(
      rootMesh, std::move(spatial), config,
      dgsem::DistributedAdaptiveTimeScheme2D::kSSPRK3,
      mpi.communicator(),
      std::make_shared<
          dgsem::DistributedAdaptiveEulerPositivityPreservingHook2D>(
          1.0e-12, 1.0e-12),
      parabolic);

  dgsem::QuadForest2D forest(
      static_cast<std::size_t>(rootMesh.numElements()));
  dgsem::AdaptiveField2D globalInitial(
      equation->numVars(), reference.numNodes(), forest);
  for (int element = 0; element < globalInitial.numElements();
       ++element) {
    for (int node = 0;
         node < globalInitial.numNodesPerElement(); ++node) {
      const double x = rootMesh.x()(node, element);
      const double y = rootMesh.y()(node, element);
      const Eigen::Vector4d conservative =
          equation->primitiveToConservative(
              1.0 + 0.035 * std::sin(0.8 * x) *
                        std::cos(0.6 * y),
              0.0, 0.0,
              1.0 + 0.025 * std::cos(0.5 * x - 0.3 * y));
      for (int variable = 0;
           variable < globalInitial.numVars(); ++variable) {
        globalInitial.var(variable)(node, element) =
            conservative(variable);
      }
    }
  }

  std::vector<int> owners(
      static_cast<std::size_t>(rootMesh.numElements()), 0);
  for (int root = 0; root < rootMesh.numElements(); ++root) {
    owners[static_cast<std::size_t>(root)] =
        root < rootMesh.numElements() / 2 ? 0 : 1;
  }
  owners[static_cast<std::size_t>(curvedRoot)] = 0;
  for (const int neighbor : curvedRootNeighbors) {
    owners[static_cast<std::size_t>(neighbor)] = 1;
  }
  dgsem::DistributedAdaptiveAMRState2D state =
      solver.createInitialState(forest, globalInitial, owners);
  const dgsem::AdaptiveConservationAnalysis2D initialAnalysis =
      dgsem::analyzeDistributedAdaptiveState2D(
          solver.spatialOperator(), state.localSolution(),
          state.localMesh().ownedGeometry(), state.directory(),
          mpi.communicator());

  const dgsem::Field2D hyperbolicRhs =
      solver.computeHyperbolicRHS(state);
  const dgsem::Field2D navierStokesRhs =
      solver.computeNavierStokesRHS(state);
  double localViscousContribution = 0.0;
  if (!hyperbolicRhs.empty()) {
    for (int variable = 0;
         variable < hyperbolicRhs.numVars(); ++variable) {
      localViscousContribution = std::max(
          localViscousContribution,
          (navierStokesRhs.var(variable) -
           hyperbolicRhs.var(variable))
              .cwiseAbs()
              .maxCoeff());
    }
  }
  require(dgsem::mpiAllReduceMax(
              localViscousContribution, mpi.communicator()) >
              1.0e-8,
          "Curvilinear Navier-Stokes AMR fixture did not activate the "
          "BR1 viscous operator.");

  constexpr double cfl = 0.025;
  constexpr double cflParabolic = 0.01;
  const double combinedDt =
      solver.estimateNavierStokesDt(state, cfl, cflParabolic);
  require(std::isfinite(combinedDt) && combinedDt > 0.0,
          "Curvilinear Navier-Stokes AMR fixture has an invalid global "
          "time step.");

  const dgsem::CellId2D requested =
      dgsem::CellId2D::root(curvedRoot);
  const auto controller =
      [requested](
          const dgsem::DistributedAdaptiveAMRState2D& current,
          double, std::size_t acceptedSteps) {
        std::vector<dgsem::AMRDecision> decisions(
            current.directory().localRecords().size(),
            dgsem::AMRDecision::kKeep);
        if (acceptedSteps == 1 &&
            current.directory().owns(requested)) {
          decisions[static_cast<std::size_t>(
              current.directory().localIndex(requested))] =
              dgsem::AMRDecision::kRefine;
        }
        return decisions;
      };
  const double endTime = 1.8 * combinedDt;
  const dgsem::DistributedAdaptiveSolveStatistics2D statistics =
      solver.solveNavierStokesWithCfl(
          state, 0.0, endTime, cfl, cflParabolic, controller);
  require(statistics.acceptedSteps > 2 &&
              statistics.meshChangingAdaptationCycles == 1 &&
              statistics.communicationCacheRebuilds == 1 &&
              statistics.finalTime == endTime &&
              state.meshRevision() == 1 &&
              state.numGlobalLeaves() ==
                  rootMesh.numElements() + 3 &&
              state.numGlobalMortars() > 0,
          "Curvilinear MPI Navier-Stokes AMR solve did not refine and "
          "advance through its 2:1 mesh.");

  const dgsem::QuadForest2D finalForest =
      state.reconstructReplicatedForest();
  require(finalForest.hasChildren(requested),
          "Curvilinear MPI Navier-Stokes AMR solve did not retain the "
          "requested curved refinement.");

  int localRemoteMortars = 0;
  for (const dgsem::DistributedLeafNeighbor2D& neighbor :
       state.directory().remoteNeighbors()) {
    localRemoteMortars +=
        neighbor.relation !=
                dgsem::DistributedLeafFaceRelation2D::kConforming
            ? 1
            : 0;
  }
  require(dgsem::mpiAllReduceSum(
              static_cast<double>(localRemoteMortars),
              mpi.communicator()) > 0.0,
          "Curvilinear MPI Navier-Stokes AMR fixture did not place a "
          "2:1 mortar across ranks.");

  double localMinimumJacobian =
      std::numeric_limits<double>::infinity();
  if (state.localMesh().ownedGeometry().jacobian.cols() > 0) {
    localMinimumJacobian =
        state.localMesh().ownedGeometry().jacobian.minCoeff();
  }
  require(dgsem::mpiAllReduceMin(
              localMinimumJacobian, mpi.communicator()) > 0.0,
          "Curvilinear MPI Navier-Stokes AMR geometry has a non-positive "
          "Jacobian.");

  double localMinimumDensity =
      std::numeric_limits<double>::infinity();
  double localMinimumPressure =
      std::numeric_limits<double>::infinity();
  for (int element = 0;
       element < state.localSolution().numElements(); ++element) {
    for (int node = 0;
         node < state.localSolution().numNodesPerElement(); ++node) {
      Eigen::Vector4d conservative;
      for (int variable = 0; variable < 4; ++variable) {
        conservative(variable) =
            state.localSolution().var(variable)(node, element);
      }
      localMinimumDensity =
          std::min(localMinimumDensity,
                   equation->density(conservative));
      localMinimumPressure =
          std::min(localMinimumPressure,
                   equation->pressure(conservative));
    }
  }
  require(dgsem::mpiAllReduceMin(
              localMinimumDensity, mpi.communicator()) > 0.0 &&
              dgsem::mpiAllReduceMin(
                  localMinimumPressure, mpi.communicator()) > 0.0,
          "Curvilinear MPI Navier-Stokes AMR solution lost physical "
          "admissibility.");

  const dgsem::AdaptiveConservationAnalysis2D finalAnalysis =
      dgsem::analyzeDistributedAdaptiveState2D(
          solver.spatialOperator(), state.localSolution(),
          state.localMesh().ownedGeometry(), state.directory(),
          mpi.communicator());
  const Eigen::VectorXd conservationDrift =
      finalAnalysis.conservativeIntegrals -
      initialAnalysis.conservativeIntegrals;
  require(std::abs(conservationDrift(
              dgsem::EulerEquation2D::kDensityIndex)) < 2.0e-9 &&
              std::abs(conservationDrift(
                  dgsem::EulerEquation2D::kEnergyIndex)) < 2.0e-8,
          "Curvilinear wall-bounded MPI Navier-Stokes AMR solve changed "
          "global mass or total energy.");

  // On the published curved/nonconforming mesh, a quiescent free stream must
  // still have a vanishing complete Navier-Stokes residual. This detects
  // curved metric or BR1 mortar orientation regressions that a positivity
  // check alone cannot see.
  dgsem::Field2D evolved = state.localSolution();
  const Eigen::Vector4d freeStream =
      equation->primitiveToConservative(1.0, 0.0, 0.0, 1.0);
  for (int variable = 0;
       variable < state.localSolution().numVars(); ++variable) {
    state.localSolution().var(variable).setConstant(
        freeStream(variable));
  }
  const dgsem::Field2D freeStreamRhs =
      solver.computeNavierStokesRHS(state, statistics.finalTime);
  double localFreeStreamResidual = 0.0;
  for (int variable = 0;
       variable < freeStreamRhs.numVars(); ++variable) {
    localFreeStreamResidual = std::max(
        localFreeStreamResidual,
        freeStreamRhs.var(variable).cwiseAbs().maxCoeff());
  }
  require(dgsem::mpiAllReduceMax(
              localFreeStreamResidual, mpi.communicator()) < 5.0e-9,
          "Curvilinear/nonconforming MPI Navier-Stokes AMR mesh does not "
          "preserve a quiescent free stream.");
  state.localSolution() = std::move(evolved);
}

void testCollectiveTerminationCondition(
    const dgsem::MPIEnvironment& mpi) {
  constexpr double kConstantState = 0.875;
  const dgsem::OrthonormalLegendre2D reference(2);
  const dgsem::CartesianQuadMesh2D rootMesh(
      0.0, 2.0, 0.0, 1.0, 2, 1, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation =
      std::make_shared<dgsem::LinearAdvectionEquation2D>(
          Eigen::Vector2d(0.5, -0.1));
  auto numericalFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, numericalFlux, boundary);

  dgsem::AMRConfig2D config;
  config.minLevel = 0;
  config.maxLevel = 1;
  config.interval = 4;
  config.adaptInitialCondition = false;
  config.dynamicLoadBalancing = false;
  dgsem::DistributedAdaptiveDGSolver2D solver(
      rootMesh, std::move(spatial), config,
      dgsem::DistributedAdaptiveTimeScheme2D::kSSPRK3,
      mpi.communicator());

  dgsem::QuadForest2D forest(2);
  dgsem::AdaptiveField2D globalInitial(
      1, reference.numNodes(), forest);
  globalInitial.var(0).setConstant(kConstantState);
  dgsem::DistributedAdaptiveAMRState2D state =
      solver.createInitialState(forest, globalInitial, {0, 1});

  std::size_t localTerminationCalls = 0;
  const auto termination =
      [&](const dgsem::DistributedAdaptiveAMRState2D&,
          const dgsem::DistributedAdaptiveSolveObservation2D&
              observation) {
        ++localTerminationCalls;
        require(observation.terminationConditionEvaluated &&
                    !observation.terminationRequested &&
                    observation.acceptedSteps % 2 == 0,
                "Termination predicate received an invalid observation.");
        return localTerminationCalls >= 2;
      };

  std::size_t observerCalls = 0;
  dgsem::DistributedAdaptiveSolveObservation2D finalObservation;
  const auto observer =
      [&](const dgsem::DistributedAdaptiveAMRState2D&,
          const dgsem::DistributedAdaptiveSolveObservation2D&
              observation) {
        ++observerCalls;
        if (observation.finalState) {
          finalObservation = observation;
        }
      };

  constexpr double cfl = 0.1;
  const double fullStep = solver.estimateHyperbolicDt(state, cfl);
  const double requestedEndTime = 20.0 * fullStep;
  const dgsem::DistributedAdaptiveSolveStatistics2D statistics =
      solver.solveHyperbolicWithCfl(
          state, 0.0, requestedEndTime, cfl, {}, observer, {},
          termination, 2);

  require(statistics.stoppedByTerminationCondition &&
              statistics.terminationConditionEvaluations == 2 &&
              statistics.acceptedSteps == 4 &&
              statistics.acceptedStepsAtEnd == 4 &&
              statistics.finalTime < requestedEndTime,
          "Distributed solve did not stop at the collective predicate.");
  require(localTerminationCalls == 2 &&
              observerCalls == statistics.acceptedSteps + 1 &&
              finalObservation.finalState &&
              finalObservation.terminationConditionEvaluated &&
              finalObservation.terminationRequested &&
              !finalObservation.amrEvaluated &&
              !finalObservation.meshChanged,
          "Early-stop observation did not publish final-state semantics.");
  const double constantError = dgsem::mpiAllReduceMax(
      localMaximumConstantError(state.localSolution(), kConstantState),
      mpi.communicator());
  require(constantError < 3.0e-12,
          "Collective early termination changed a constant solution.");
}

void testCrossRankCoarseningInsideSolveLoop(
    const dgsem::MPIEnvironment& mpi) {
  constexpr double kConstantState = 0.75;
  const dgsem::OrthonormalLegendre2D reference(2);
  const dgsem::CartesianQuadMesh2D rootMesh(
      0.0, 1.0, 0.0, 1.0, 1, 1, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation =
      std::make_shared<dgsem::LinearAdvectionEquation2D>(
          Eigen::Vector2d(0.6, -0.25));
  auto numericalFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, numericalFlux, boundary);

  dgsem::AMRConfig2D config;
  config.minLevel = 0;
  config.maxLevel = 1;
  config.interval = 1;
  config.coarseningDelay = 3;
  config.adaptInitialCondition = false;
  config.dynamicLoadBalancing = true;
  dgsem::DistributedAdaptiveDGSolver2D solver(
      rootMesh, std::move(spatial), config,
      dgsem::DistributedAdaptiveTimeScheme2D::
          kRDPK3SpFSAL49Adaptive,
      mpi.communicator());

  dgsem::QuadForest2D forest(1);
  forest.refineUniformly(1);
  dgsem::AdaptiveField2D globalInitial(1, reference.numNodes(), forest);
  globalInitial.var(0).setConstant(kConstantState);
  const std::vector<int> splitSiblingOwners{0, 1, 0, 1};
  dgsem::DistributedAdaptiveAMRState2D state =
      solver.createInitialState(forest, globalInitial,
                                splitSiblingOwners);
  require(state.localMesh().forest().numOwnedLeaves() ==
                  state.directory().numLocalLeaves() &&
              state.localMesh().forest().numFaceGhostLeaves() ==
                  state.directory().numGhostLeaves() &&
              state.localMesh().numCoveredOwnedFaces() ==
                  4 * static_cast<std::size_t>(
                          state.directory().numLocalLeaves()) &&
              state.localMesh().ownedGeometry().x.cols() ==
                  state.directory().numLocalLeaves() &&
              state.localMesh().faceGhostGeometry().x.cols() ==
                  state.directory().numGhostLeaves(),
          "Distributed state must publish compact owned/ghost geometry "
          "and complete owned-face connectivity.");
  require(state.localMesh().ownedGeometry().x.allFinite() &&
              state.localMesh().faceGhostGeometry().x.allFinite(),
          "Owner-local/ghost geometry contains non-finite coordinates.");
  const dgsem::AdaptiveConservationAnalysis2D initialAnalysis =
      dgsem::analyzeDistributedAdaptiveState2D(
          solver.spatialOperator(), state.localSolution(),
          state.localMesh().ownedGeometry(),
          state.directory(), mpi.communicator());

  const dgsem::DistributedLeafCatalog2D initialCatalog =
      dgsem::gatherDistributedLeafCatalog2D(
          state.directory(), mpi.communicator());
  std::vector<dgsem::CellId2D> partialFamilyRequests;
  const dgsem::CellId2D omittedChild =
      dgsem::CellId2D::root(0).child(
          dgsem::QuadChild2D::kUpperRight);
  for (const dgsem::DistributedLeafRecord2D& leaf :
       state.directory().localRecords()) {
    if (leaf.cell != omittedChild) {
      partialFamilyRequests.push_back(leaf.cell);
    }
  }
  const dgsem::DistributedTwoToOneBalancer2D coordinator(
      rootMesh.topology(), mpi.communicator());
  const dgsem::DistributedCoarseningCoordinationResult2D incomplete =
      coordinator.coordinateCoarseningRequests(
          initialCatalog, state.directory(), partialFamilyRequests);
  require(incomplete.numGlobalRequestedLeaves == 3 &&
              incomplete.completeFamilyParents.empty(),
          "Distributed coarsening coordinator accepted an incomplete "
          "sibling family.");

  const auto controller =
      [](const dgsem::DistributedAdaptiveAMRState2D& current, double,
         std::size_t) {
        std::vector<dgsem::AMRDecision> decisions(
            current.directory().localRecords().size(),
            dgsem::AMRDecision::kKeep);
        for (const dgsem::DistributedLeafRecord2D& leaf :
             current.directory().localRecords()) {
          if (!leaf.cell.isRoot()) {
            decisions[static_cast<std::size_t>(leaf.ownerLocalIndex)] =
                dgsem::AMRDecision::kCoarsen;
          }
        }
        return decisions;
      };
  std::vector<dgsem::DistributedAdaptiveSolveObservation2D>
      adaptationObservations;
  const auto observer =
      [&](const dgsem::DistributedAdaptiveAMRState2D&,
          const dgsem::DistributedAdaptiveSolveObservation2D& observation) {
        if (observation.amrEvaluated && !observation.initialState) {
          adaptationObservations.push_back(observation);
        }
      };
  const dgsem::DistributedAdaptiveSolveStatistics2D statistics =
      solver.solveHyperbolicWithCfl(state, 0.0, 0.03, 0.02,
                                    controller, observer);

  require(statistics.acceptedSteps > 3 &&
              statistics.runtimeAdaptationCycles > 0 &&
              statistics.totalControllerRequestedCoarsenedLeaves == 12 &&
              statistics.totalDelayedCoarsenedLeaves == 8 &&
              statistics.totalRequestedCoarsenedLeaves == 4 &&
              statistics.totalCandidateCoarsenedParents == 1 &&
              statistics.totalCoarsenedParents == 1 &&
              statistics.totalSkippedCoarsenedParents == 0,
          "Distributed solver did not execute the complete sibling-family "
          "coarsening request.");
  require(adaptationObservations.size() >= 3 &&
              adaptationObservations[0]
                      .requiredConsecutiveCoarseningRequests == 3 &&
              adaptationObservations[0]
                      .controllerRequestedCoarsenedLeaves == 4 &&
              adaptationObservations[0].delayedCoarsenedLeaves == 4 &&
              adaptationObservations[0].coarsenedParents == 0 &&
              adaptationObservations[1].delayedCoarsenedLeaves == 4 &&
              adaptationObservations[1].coarsenedParents == 0 &&
              adaptationObservations[2].delayedCoarsenedLeaves == 0 &&
              adaptationObservations[2].coarsenedParents == 1,
          "Distributed K=3 coarsening history did not survive owner-local "
          "decision collection.");
  require(statistics.meshChangingAdaptationCycles == 1 &&
              statistics.ownershipChangingAdaptationCycles == 1 &&
              statistics.communicationCacheRebuilds == 1 &&
              statistics.totalMigratedLeaves >= 2,
          "Distributed coarsening did not gather siblings and rebuild the "
          "communication snapshot.");
  const dgsem::DistributedLeafCatalog2D finalCatalog =
      dgsem::gatherDistributedLeafCatalog2D(state.directory(),
                                            mpi.communicator());
  require(state.meshRevision() == 1 && state.numGlobalLeaves() == 1 &&
              finalCatalog.contains(dgsem::CellId2D::root(0)) &&
              state.traceExchange().numLocalLeaves() ==
                  state.directory().numLocalLeaves(),
          "Distributed coarsening did not publish one consistent root "
          "snapshot.");
  if (mpi.rank() == 0) {
    require(state.directory().numLocalLeaves() == 1,
            "The coarsened parent must remain on its selected owner.");
  } else {
    require(state.directory().numLocalLeaves() == 0 &&
                state.localSolution().empty(),
            "The nonowner rank must become a valid empty AMR rank.");
  }

  const double constantError = dgsem::mpiAllReduceMax(
      localMaximumConstantError(state.localSolution(), kConstantState),
      mpi.communicator());
  require(constantError < 3.0e-12,
          "Cross-rank conservative restriction changed a constant state.");
  const dgsem::AdaptiveConservationAnalysis2D finalAnalysis =
      dgsem::analyzeDistributedAdaptiveState2D(
          solver.spatialOperator(), state.localSolution(),
          state.localMesh().ownedGeometry(),
          state.directory(), mpi.communicator());
  require(std::abs(finalAnalysis.conservativeIntegrals(0) -
                   initialAnalysis.conservativeIntegrals(0)) < 3.0e-12,
          "Cross-rank coarsening changed the global conservative integral.");
}

void testDistributedEulerPositivity(const dgsem::MPIEnvironment& mpi) {
  const dgsem::OrthonormalLegendre2D reference(2);
  const dgsem::CartesianQuadMesh2D rootMesh(
      0.0, 1.0, 0.0, 1.0, 1, 1, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation = std::make_shared<dgsem::EulerEquation2D>(1.4);
  auto numericalFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, numericalFlux, boundary);
  auto positivity = std::make_shared<
      dgsem::DistributedAdaptiveEulerPositivityPreservingHook2D>(
      1.0e-10, 1.0e-10);
  dgsem::AMRConfig2D config;
  config.minLevel = 0;
  config.maxLevel = 1;
  config.interval = 0;
  config.adaptInitialCondition = false;
  dgsem::DistributedAdaptiveDGSolver2D solver(
      rootMesh, std::move(spatial), config,
      dgsem::DistributedAdaptiveTimeScheme2D::kSSPRK3,
      mpi.communicator(), positivity);

  dgsem::QuadForest2D forest(1);
  forest.refineUniformly(1);
  dgsem::AdaptiveField2D globalInitial(
      4, reference.numNodes(), forest);
  const Eigen::Vector4d background =
      equation->primitiveToConservative(1.0, 0.1, -0.05, 1.0);
  for (int variable = 0; variable < 4; ++variable) {
    globalInitial.var(variable).setConstant(background(variable));
  }
  dgsem::DistributedAdaptiveAMRState2D state =
      solver.createInitialState(forest, globalInitial);
  for (const dgsem::DistributedLeafRecord2D& leaf :
       state.directory().localRecords()) {
    state.localSolution().var(dgsem::EulerEquation2D::kDensityIndex)(
        0, leaf.ownerLocalIndex) = -1.0e-3;
    state.localSolution().var(dgsem::EulerEquation2D::kMomentumXIndex)(
        0, leaf.ownerLocalIndex) = 0.0;
    state.localSolution().var(dgsem::EulerEquation2D::kMomentumYIndex)(
        0, leaf.ownerLocalIndex) = 0.0;
    state.localSolution().var(dgsem::EulerEquation2D::kEnergyIndex)(
        0, leaf.ownerLocalIndex) = -1.0e-3;
  }
  const dgsem::AdaptiveConservationAnalysis2D before =
      dgsem::analyzeDistributedAdaptiveState2D(
          solver.spatialOperator(), state.localSolution(),
          state.localMesh().ownedGeometry(),
          state.directory(), mpi.communicator());
  solver.stageHook().apply(solver.spatialOperator(), state.localSolution(),
                           state.localMesh().ownedGeometry(),
                           state.directory());
  const dgsem::AdaptiveConservationAnalysis2D after =
      dgsem::analyzeDistributedAdaptiveState2D(
          solver.spatialOperator(), state.localSolution(),
          state.localMesh().ownedGeometry(),
          state.directory(), mpi.communicator());

  double localMinimumDensity = std::numeric_limits<double>::infinity();
  double localMinimumPressure = std::numeric_limits<double>::infinity();
  for (int element = 0; element < state.localSolution().numElements();
       ++element) {
    for (int node = 0; node < state.localSolution().numNodesPerElement();
         ++node) {
      Eigen::Vector4d conservative;
      for (int variable = 0; variable < 4; ++variable) {
        conservative(variable) =
            state.localSolution().var(variable)(node, element);
      }
      localMinimumDensity =
          std::min(localMinimumDensity, equation->density(conservative));
      localMinimumPressure =
          std::min(localMinimumPressure, equation->pressure(conservative));
    }
  }
  require(dgsem::mpiAllReduceMin(localMinimumDensity,
                                 mpi.communicator()) >= 1.0e-10 &&
              dgsem::mpiAllReduceMin(localMinimumPressure,
                                     mpi.communicator()) >= 1.0e-10,
          "Distributed adaptive Euler positivity floors were not enforced.");
  require((after.conservativeIntegrals - before.conservativeIntegrals)
                  .cwiseAbs()
                  .maxCoeff() < 2.0e-12,
          "Distributed positivity limiter changed a global integral.");

  const std::filesystem::path outputDirectory =
      std::filesystem::temp_directory_path() /
      "dgsem_distributed_adaptive_output_2d";
  if (mpi.isRoot()) {
    std::error_code ignored;
    std::filesystem::remove_all(outputDirectory, ignored);
  }
#if DGSEM_USE_MPI
  MPI_Barrier(mpi.communicator());
#endif
  dgsem::writeMPIAdaptiveEulerStateSolutionCsv2D(
      outputDirectory, "adaptive_euler", *equation, state, 0.25,
      mpi.communicator());
  const std::filesystem::path rankFile = dgsem::mpiRankCsvPath(
      outputDirectory, "adaptive_euler", "solution", mpi.rank());
  require(std::filesystem::exists(rankFile) &&
              countFileLines(rankFile) ==
                  1 + static_cast<std::size_t>(
                          state.directory().numLocalLeaves()) *
                          static_cast<std::size_t>(
                              state.localSolution().numNodesPerElement()),
          "Distributed adaptive output rank shard is incomplete.");
  if (mpi.isRoot()) {
    const std::filesystem::path manifest =
        outputDirectory / "adaptive_euler_solution_manifest.csv";
    require(std::filesystem::exists(manifest) &&
                countFileLines(manifest) ==
                    1 + static_cast<std::size_t>(mpi.size()),
            "Distributed adaptive output manifest is incomplete.");
  }
#if DGSEM_USE_MPI
  MPI_Barrier(mpi.communicator());
#endif
  if (mpi.isRoot()) {
    std::error_code ignored;
    std::filesystem::remove_all(outputDirectory, ignored);
  }
}

void testDistributedRestartPreservesCoarseningHistory(
    const dgsem::MPIEnvironment& mpi) {
  const dgsem::OrthonormalLegendre2D reference(2);
  const dgsem::CartesianQuadMesh2D rootMesh(
      0.0, 1.0, 0.0, 1.0, 1, 1, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(
      Eigen::Vector2d(0.4, -0.15));
  auto numericalFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, numericalFlux, boundary);
  dgsem::AMRConfig2D config;
  config.minLevel = 0;
  config.maxLevel = 1;
  config.interval = 1;
  config.coarseningDelay = 3;
  config.adaptInitialCondition = false;
  config.dynamicLoadBalancing = true;
  dgsem::DistributedAdaptiveDGSolver2D solver(
      rootMesh, std::move(spatial), config,
      dgsem::DistributedAdaptiveTimeScheme2D::kSSPRK3,
      mpi.communicator());

  dgsem::QuadForest2D forest(1);
  forest.refineUniformly(1);
  dgsem::AdaptiveField2D globalInitial(
      1, reference.numNodes(), forest);
  globalInitial.var(0).setConstant(0.625);
  dgsem::DistributedAdaptiveAMRState2D state =
      solver.createInitialState(forest, globalInitial,
                                std::vector<int>{0, 1, 0, 1});
  const auto controller =
      [](const dgsem::DistributedAdaptiveAMRState2D& current, double,
         std::size_t) {
        std::vector<dgsem::AMRDecision> decisions(
            current.directory().localRecords().size(),
            dgsem::AMRDecision::kKeep);
        for (const dgsem::DistributedLeafRecord2D& leaf :
             current.directory().localRecords()) {
          if (!leaf.cell.isRoot()) {
            decisions[static_cast<std::size_t>(leaf.ownerLocalIndex)] =
                dgsem::AMRDecision::kCoarsen;
          }
        }
        return decisions;
      };

  constexpr double cfl = 0.02;
  const double fullStep = solver.estimateHyperbolicDt(state, cfl);
  const double checkpointTime = 2.5 * fullStep;
  const dgsem::DistributedAdaptiveSolveStatistics2D first =
      solver.solveHyperbolicWithCfl(state, 0.0, checkpointTime, cfl,
                                    controller);
  require(first.runtimeAdaptationCycles == 2 &&
              first.coarseningDelayHistory.size() == 4 &&
              first.totalCoarsenedParents == 0,
          "Pre-checkpoint coarsening delay history is incorrect.");

  const std::filesystem::path checkpoint =
      std::filesystem::temp_directory_path() /
      "dgsem_distributed_amr_restart_2d.bin";
  if (mpi.isRoot()) {
    std::error_code ignored;
    std::filesystem::remove(checkpoint, ignored);
  }
#if DGSEM_USE_MPI
  MPI_Barrier(mpi.communicator());
#endif
  dgsem::DistributedAMRRestartMetadata2D metadata;
  metadata.time = checkpointTime;
  metadata.stepSize = 0.5 * fullStep;
  metadata.acceptedSteps = first.acceptedStepsAtEnd;
  metadata.coarseningDelayHistory = first.coarseningDelayHistory;
  dgsem::writeDistributedAMRRestart2D(checkpoint, state, metadata,
                                      mpi.communicator());
  dgsem::LoadedDistributedAMRRestart2D loaded =
      dgsem::loadDistributedAMRRestart2D(checkpoint, solver);
  require(loaded.metadata.acceptedSteps == first.acceptedStepsAtEnd &&
              loaded.state.meshRevision() == state.meshRevision() &&
              loaded.state.directory().numLocalLeaves() ==
                  state.directory().numLocalLeaves(),
          "Distributed restart did not restore progress/ownership.");

#if DGSEM_USE_MPI
  {
    auto selfEquation =
        std::make_shared<dgsem::LinearAdvectionEquation2D>(
            Eigen::Vector2d(0.4, -0.15));
    auto selfFlux = std::make_shared<dgsem::RusanovFlux2D>();
    auto selfBoundary =
        std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    dgsem::AdaptiveDGSpatialOperator2D selfSpatial(
        reference, selfEquation, selfFlux, selfBoundary);
    dgsem::DistributedAdaptiveDGSolver2D selfSolver(
        rootMesh, std::move(selfSpatial), config,
        dgsem::DistributedAdaptiveTimeScheme2D::kSSPRK3,
        MPI_COMM_SELF);
    dgsem::LoadedDistributedAMRRestart2D selfLoaded =
        dgsem::loadDistributedAMRRestart2D(checkpoint, selfSolver);
    require(selfLoaded.state.directory().size() == 1 &&
                selfLoaded.state.directory().numLocalLeaves() == 4 &&
                selfLoaded.metadata.coarseningDelayHistory.size() == 4,
            "MPI-IO restart did not repartition a 2-rank checkpoint onto "
            "a one-rank communicator.");
    require(localMaximumConstantError(selfLoaded.state.localSolution(),
                                      0.625) < 3.0e-12,
            "MPI-IO communicator-size restart changed the solution.");
  }
#endif

  const dgsem::DistributedAdaptiveSolveStatistics2D resumed =
      solver.solveHyperbolicWithCfl(
          loaded.state, checkpointTime,
          checkpointTime + 1.5 * fullStep, cfl, controller, {},
          loaded.solveStart());
  require(resumed.acceptedStepsAtStart == first.acceptedStepsAtEnd &&
              resumed.totalCoarsenedParents == 1 &&
              loaded.state.numGlobalLeaves() == 1 &&
              resumed.coarseningDelayHistory.empty(),
          "Restarted solve did not continue the K=3 coarsening streak.");
  const double constantError = dgsem::mpiAllReduceMax(
      localMaximumConstantError(loaded.state.localSolution(), 0.625),
      mpi.communicator());
  require(constantError < 3.0e-12,
          "Distributed restart/coarsening changed a constant solution.");

  // A checkpoint may be requested immediately after the mesh-changing third
  // coarsening request. Disappeared child IDs must already be absent from the
  // persisted delay history; waiting for another AMR cycle would make this
  // otherwise valid checkpoint fail metadata validation.
  metadata.time = resumed.finalTime;
  metadata.stepSize = resumed.lastAcceptedStepSize;
  metadata.acceptedSteps = resumed.acceptedStepsAtEnd;
  metadata.coarseningDelayHistory =
      resumed.coarseningDelayHistory;
  dgsem::writeDistributedAMRRestart2D(
      checkpoint, loaded.state, metadata, mpi.communicator());
  dgsem::LoadedDistributedAMRRestart2D coarsenedLoaded =
      dgsem::loadDistributedAMRRestart2D(checkpoint, solver);
  require(coarsenedLoaded.state.numGlobalLeaves() == 1 &&
              coarsenedLoaded.metadata.coarseningDelayHistory.empty(),
          "Immediate post-coarsening restart retained stale child history.");
#if DGSEM_USE_MPI
  MPI_Barrier(mpi.communicator());
#endif
  if (mpi.isRoot()) {
    std::error_code ignored;
    std::filesystem::remove(checkpoint, ignored);
  }
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  require(mpi.size() == 2,
          "Distributed adaptive solver regression requires two MPI ranks.");
  testNeighborOnlyBoundaryLevelBalance(mpi);
  testWeightedMortonLoadBalancing(mpi);
  testDistributedAdaptiveSolveLoop(mpi);
  testDistributedNavierStokesAdaptiveSolveLoop(mpi);
  testDistributedAdaptiveRDPKNavierStokes(mpi);
  testDistributedCurvilinearNavierStokesAdaptiveSolveLoop(mpi);
  testCollectiveTerminationCondition(mpi);
  testCrossRankCoarseningInsideSolveLoop(mpi);
  testDistributedEulerPositivity(mpi);
  testDistributedRestartPreservesCoarseningHistory(mpi);
  return 0;
}
