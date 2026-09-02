#include "dgsem/boundaries/2d/euler_boundary_2d.hpp"
#include "dgsem/boundaries/2d/parabolic_boundary_2d.hpp"
#include "dgsem/core/2d/amr/adaptive_leaf_data_2d.hpp"
#include "dgsem/core/2d/amr/dgsem_amr_transfer_2d.hpp"
#include "dgsem/core/2d/amr/distributed_amr_analysis_2d.hpp"
#include "dgsem/core/2d/amr/quad_forest_connectivity_2d.hpp"
#include "dgsem/core/2d/quad/cartesian_quad_mesh_2d.hpp"
#include "dgsem/equations/2d/euler_2d.hpp"
#include "dgsem/equations/2d/navier_stokes_2d.hpp"
#include "dgsem/fluxes/2d/hyperbolic_numerical_flux_2d.hpp"
#include "dgsem/indicators/2d/amr_indicator_2d.hpp"
#include "dgsem/operators/2d/adaptive_br1_parabolic_operator_2d.hpp"
#include "dgsem/operators/2d/distributed_adaptive_solver_2d.hpp"
#include "dgsem/operators/2d/volume_integral_2d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace {

// Physical parameters follow Trixi's official
// p4est_2d_dgsem/elixir_navierstokes_couette_flow.jl setup.
constexpr double kGamma = 1.4;
constexpr double kPrandtl = 0.71;
constexpr double kReynolds = 100.0;
constexpr double kMach = 1.2;
constexpr double kWallSpeed = 1.0;
constexpr double kReferenceDensity = 1.0;
constexpr double kHeight = 1.0;
constexpr double kLength = 5.0;
constexpr double kDynamicViscosity =
    kReferenceDensity * kWallSpeed * kHeight / kReynolds;
constexpr double kPressure =
    kReferenceDensity *
    (kWallSpeed / kMach) * (kWallSpeed / kMach) / kGamma;
constexpr double kWallTemperature = kPressure / kReferenceDensity;

// These safety caps are inherited from this repository's Couette MPI
// program. RDPK3SpFSAL49 still performs its own global embedded-error control.
constexpr double kCfl = 0.18;
constexpr double kCflParabolic = 0.10;
constexpr double kTimeTolerance = 1.0e-7;
constexpr double kRegressionEndTime = 0.02;
constexpr int kNumRootElementsX = 6;

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

struct CouetteError2D {
  double primitiveL2 = 0.0;
  double primitiveLinf = 0.0;
};

struct FixedCouetteResult2D {
  int degree = 0;
  int globalLeaves = 0;
  int globalMortars = 0;
  int globalRemoteMortars = 0;
  std::size_t acceptedSteps = 0;
  std::size_t rejectedSteps = 0;
  CouetteError2D error;
};

double exactTemperature(
    const dgsem::CompressibleNavierStokesDiffusion2D& diffusion,
    double y) {
  const double eta = y / kHeight;
  // For periodic x, equal isothermal wall temperatures, and constant
  // pressure, this quadratic temperature balances viscous heating:
  //   kappa T_yy + mu (du/dy)^2 = 0.
  return kWallTemperature +
         kDynamicViscosity * kWallSpeed * kWallSpeed /
             (2.0 * diffusion.thermalConductivity()) *
             eta * (1.0 - eta);
}

Eigen::Vector4d exactPrimitive(
    const dgsem::CompressibleNavierStokesDiffusion2D& diffusion,
    double y) {
  const double temperature = exactTemperature(diffusion, y);
  const double density = kPressure / temperature;
  return Eigen::Vector4d(density, kWallSpeed * y / kHeight, 0.0,
                         kPressure);
}

Eigen::Vector4d exactConservative(
    const dgsem::EulerEquation2D& equation,
    const dgsem::CompressibleNavierStokesDiffusion2D& diffusion,
    double y) {
  const Eigen::Vector4d primitive = exactPrimitive(diffusion, y);
  return equation.primitiveToConservative(
      primitive(0), primitive(1), primitive(2), primitive(3));
}

dgsem::QuadForest2D makeFixedNonconformingForest() {
  dgsem::QuadForest2D forest(kNumRootElementsX);
  forest.refineUnbalanced(
      {dgsem::CellId2D::root(1), dgsem::CellId2D::root(2),
       dgsem::CellId2D::root(3)},
      2);
  forest.refineUnbalanced(
      dgsem::CellId2D::root(2).child(
          dgsem::QuadChild2D::kLowerLeft),
      2);
  return forest;
}

std::vector<int> alternatingOwners(
    const dgsem::AdaptiveLeafLayout2D& layout, int numRanks) {
  std::vector<int> owners(
      static_cast<std::size_t>(layout.numElements()), 0);
  for (int element = 0; element < layout.numElements(); ++element) {
    owners[static_cast<std::size_t>(element)] = element % numRanks;
  }
  return owners;
}

dgsem::AdaptiveField2D sampleExactCouette(
    const dgsem::Mesh2D& rootMesh, const dgsem::QuadForest2D& forest,
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::EulerEquation2D& equation,
    const dgsem::CompressibleNavierStokesDiffusion2D& diffusion) {
  const dgsem::DGSEMAMRTransfer2D transfer(reference);
  const dgsem::AdaptiveLeafGeometry2D geometry =
      dgsem::buildAdaptiveLeafGeometry2D(rootMesh, forest, reference,
                                        transfer);
  dgsem::AdaptiveField2D state(
      equation.numVars(), reference.numNodes(), forest);
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative =
          exactConservative(equation, diffusion,
                            geometry.elements().y(node, element));
      for (int variable = 0; variable < state.numVars(); ++variable) {
        state.var(variable)(node, element) = conservative(variable);
      }
    }
  }
  return state;
}

CouetteError2D computeCouetteError(
    const dgsem::DistributedAdaptiveAMRState2D& state,
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::EulerEquation2D& equation,
    const dgsem::CompressibleNavierStokesDiffusion2D& diffusion,
    MPI_Comm communicator) {
  const dgsem::Field2D& numerical = state.localSolution();
  const dgsem::ElementGeometryCache2D& geometry =
      state.localMesh().ownedGeometry();
  double localErrorSquared = 0.0;
  double localMeasure = 0.0;
  double localLinf = 0.0;
  for (int element = 0; element < numerical.numElements(); ++element) {
    for (int node = 0; node < numerical.numNodesPerElement(); ++node) {
      Eigen::Vector4d conservative;
      for (int variable = 0; variable < numerical.numVars(); ++variable) {
        conservative(variable) = numerical.var(variable)(node, element);
      }
      const Eigen::Vector4d primitive =
          equation.conservativeToPrimitive(conservative);
      const Eigen::Vector4d exact =
          exactPrimitive(diffusion, geometry.y(node, element));
      const Eigen::Vector4d error = primitive - exact;
      const double weight =
          reference.weights()(node) * geometry.jacobian(node, element);
      localErrorSquared += weight * error.squaredNorm();
      localMeasure += weight;
      localLinf = std::max(localLinf, error.cwiseAbs().maxCoeff());
    }
  }

  CouetteError2D result;
  const double globalErrorSquared =
      dgsem::mpiAllReduceSum(localErrorSquared, communicator);
  const double globalMeasure =
      dgsem::mpiAllReduceSum(localMeasure, communicator);
  result.primitiveL2 =
      std::sqrt(globalErrorSquared / globalMeasure);
  result.primitiveLinf =
      dgsem::mpiAllReduceMax(localLinf, communicator);
  return result;
}

int countGlobalRemoteMortars(
    const dgsem::DistributedAdaptiveAMRState2D& state,
    MPI_Comm communicator) {
  int localRemoteMortars = 0;
  for (const dgsem::DistributedLeafNeighbor2D& neighbor :
       state.directory().remoteNeighbors()) {
    if (neighbor.relation !=
        dgsem::DistributedLeafFaceRelation2D::kConforming) {
      ++localRemoteMortars;
    }
  }
  return static_cast<int>(dgsem::mpiAllReduceSum(
      static_cast<double>(localRemoteMortars), communicator));
}

int globalMinimumLeafLevel(
    const dgsem::DistributedAdaptiveAMRState2D& state,
    MPI_Comm communicator) {
  double localMinimum = std::numeric_limits<double>::infinity();
  for (const dgsem::DistributedLeafRecord2D& leaf :
       state.directory().localRecords()) {
    localMinimum =
        std::min(localMinimum, static_cast<double>(leaf.cell.level()));
  }
  return static_cast<int>(
      dgsem::mpiAllReduceMin(localMinimum, communicator));
}

std::shared_ptr<dgsem::HyperbolicBoundaryRegistry2D>
makeHyperbolicBoundaries() {
  auto boundaries =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  const auto wall = std::make_shared<dgsem::SlipWallEulerBoundary2D>();
  boundaries->registerBoundary("bottom", wall)
      .registerBoundary("top", wall);
  return boundaries;
}

std::shared_ptr<dgsem::ParabolicBoundaryRegistry2D>
makeParabolicBoundaries() {
  auto boundaries =
      std::make_shared<dgsem::ParabolicBoundaryRegistry2D>();
  boundaries
      ->registerBoundary(
          "bottom",
          std::make_shared<
              dgsem::NoSlipIsothermalWallNavierStokesBoundary2D>(
              Eigen::Vector2d::Zero(), kWallTemperature))
      .registerBoundary(
          "top",
          std::make_shared<
              dgsem::NoSlipIsothermalWallNavierStokesBoundary2D>(
              Eigen::Vector2d(kWallSpeed, 0.0), kWallTemperature));
  return boundaries;
}

dgsem::RDPK3SpFSAL49Options2D makeRDPKOptions() {
  dgsem::RDPK3SpFSAL49Options2D options;
  options.absoluteTolerance = kTimeTolerance;
  options.relativeTolerance = kTimeTolerance;
  options.minTimeStep = 1.0e-13;
  return options;
}

FixedCouetteResult2D runFixedCouette(
    int degree, const dgsem::MPIEnvironment& mpi) {
  const dgsem::OrthonormalLegendre2D reference(degree);
  const dgsem::CartesianQuadMesh2D rootMesh(
      0.0, kLength, 0.0, kHeight, kNumRootElementsX, 1, reference,
      dgsem::CartesianPeriodicFaces2D{true, false});
  auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
  auto diffusion =
      std::make_shared<dgsem::CompressibleNavierStokesDiffusion2D>(
          *equation, kDynamicViscosity, kPrandtl);
  dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, std::make_shared<dgsem::HLLFlux2D>(),
      makeHyperbolicBoundaries());
  auto parabolic =
      std::make_shared<dgsem::AdaptiveBR1ParabolicOperator2D>(
          reference, diffusion, makeParabolicBoundaries());

  dgsem::AMRConfig2D config;
  config.minLevel = 0;
  config.maxLevel = 2;
  config.interval = 1;
  config.adaptInitialCondition = false;
  config.dynamicLoadBalancing = false;
  dgsem::DistributedAdaptiveDGSolver2D solver(
      rootMesh, std::move(spatial), config,
      dgsem::DistributedAdaptiveTimeScheme2D::
          kRDPK3SpFSAL49Adaptive,
      mpi.communicator(),
      std::make_shared<
          dgsem::NoOpDistributedAdaptiveHyperbolicStageHook2D>(),
      parabolic, makeRDPKOptions());

  dgsem::QuadForest2D forest = makeFixedNonconformingForest();
  const dgsem::QuadForestConnectivityBuilder2D connectivityBuilder(
      rootMesh.topology());
  require(connectivityBuilder.isTwoToOneBalanced(forest),
          "Fixed Couette L0/L1/L2 forest is not 2:1 balanced.");
  const dgsem::AdaptiveLeafLayout2D layout(forest);
  const dgsem::AdaptiveField2D initial =
      sampleExactCouette(rootMesh, forest, reference, *equation, *diffusion);
  dgsem::DistributedAdaptiveAMRState2D state =
      solver.createInitialState(
          std::move(forest), initial,
          alternatingOwners(layout, mpi.size()));

  require(state.maximumGlobalLeafLevel() == 2 &&
              state.numGlobalMortars() > 0,
          "Fixed Couette regression did not create L0/L1/L2 mortars.");
  const int remoteMortars =
      countGlobalRemoteMortars(state, mpi.communicator());
  require(remoteMortars > 0,
          "Fixed Couette regression did not place a mortar across ranks.");

  const dgsem::DistributedAdaptiveSolveStatistics2D statistics =
      solver.solveNavierStokesWithCfl(
          state, 0.0, kRegressionEndTime, kCfl, kCflParabolic);
  require(statistics.finalTime == kRegressionEndTime &&
              statistics.acceptedSteps > 0 &&
              statistics.meshChangingAdaptationCycles == 0,
          "Fixed Couette RDPK3SpFSAL49 solve did not reach the target time "
          "on an immutable AMR mesh.");

  FixedCouetteResult2D result;
  result.degree = degree;
  result.globalLeaves = state.numGlobalLeaves();
  result.globalMortars = state.numGlobalMortars();
  result.globalRemoteMortars = remoteMortars;
  result.acceptedSteps = statistics.acceptedSteps;
  result.rejectedSteps = statistics.rejectedSteps;
  result.error = computeCouetteError(
      state, reference, *equation, *diffusion, mpi.communicator());
  require(std::isfinite(result.error.primitiveL2) &&
              std::isfinite(result.error.primitiveLinf),
          "Fixed Couette error is not finite.");
  return result;
}

void testCouettePolynomialConvergence(
    const dgsem::MPIEnvironment& mpi) {
  std::array<FixedCouetteResult2D, 3> results{
      runFixedCouette(2, mpi), runFixedCouette(3, mpi),
      runFixedCouette(4, mpi)};

  require(results[1].error.primitiveL2 <
              results[0].error.primitiveL2 &&
              results[2].error.primitiveL2 <
                  results[1].error.primitiveL2,
          "Couette primitive L2 error did not decrease from P2 to P3 to "
          "P4 on the fixed L0/L1/L2 forest.");
  require(results[2].error.primitiveL2 <
              0.35 * results[0].error.primitiveL2,
          "Couette P4 error reduction is too small for the fixed "
          "nonconforming forest.");

  if (mpi.isRoot()) {
    std::cout << std::setprecision(12)
              << "Couette fixed L0/L1/L2 RDPK3SpFSAL49 convergence\n";
    for (const FixedCouetteResult2D& result : results) {
      std::cout << "  P" << result.degree
                << ": L2=" << result.error.primitiveL2
                << ", Linf=" << result.error.primitiveLinf
                << ", leaves=" << result.globalLeaves
                << ", mortars=" << result.globalMortars
                << ", remote_mortars=" << result.globalRemoteMortars
                << ", accepted=" << result.acceptedSteps
                << ", rejected=" << result.rejectedSteps << '\n';
    }
  }
}

void testCouetteRefineCoarsenTransfer(
    const dgsem::MPIEnvironment& mpi) {
  constexpr int degree = 3;
  const dgsem::OrthonormalLegendre2D reference(degree);
  const dgsem::CartesianQuadMesh2D rootMesh(
      0.0, kLength, 0.0, kHeight, kNumRootElementsX, 1, reference,
      dgsem::CartesianPeriodicFaces2D{true, false});
  auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
  auto diffusion =
      std::make_shared<dgsem::CompressibleNavierStokesDiffusion2D>(
          *equation, kDynamicViscosity, kPrandtl);
  dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, std::make_shared<dgsem::HLLFlux2D>(),
      makeHyperbolicBoundaries());
  auto parabolic =
      std::make_shared<dgsem::AdaptiveBR1ParabolicOperator2D>(
          reference, diffusion, makeParabolicBoundaries());

  dgsem::AMRConfig2D config;
  config.minLevel = 0;
  config.maxLevel = 2;
  config.interval = 1;
  config.coarseningDelay = 1;
  config.adaptInitialCondition = false;
  config.dynamicLoadBalancing = true;
  dgsem::DistributedAdaptiveDGSolver2D solver(
      rootMesh, std::move(spatial), config,
      dgsem::DistributedAdaptiveTimeScheme2D::
          kRDPK3SpFSAL49Adaptive,
      mpi.communicator(),
      std::make_shared<
          dgsem::NoOpDistributedAdaptiveHyperbolicStageHook2D>(),
      parabolic, makeRDPKOptions());

  dgsem::QuadForest2D forest = makeFixedNonconformingForest();
  const dgsem::AdaptiveLeafLayout2D layout(forest);
  const dgsem::AdaptiveField2D initial =
      sampleExactCouette(rootMesh, forest, reference, *equation, *diffusion);
  dgsem::DistributedAdaptiveAMRState2D state =
      solver.createInitialState(
          std::move(forest), initial,
          alternatingOwners(layout, mpi.size()));

  // Trixi's official Navier-Stokes AMR examples use Lohner indicators of
  // either streamwise velocity (2D shear layer) or velocity magnitude
  // (Taylor-Green vortex). Exercise both owner-local distributed extraction
  // paths on the analytic Couette velocity profile.
  dgsem::ThreeLevelAMRControllerConfig2D velocityLevelConfig;
  velocityLevelConfig.baseLevel = 0;
  velocityLevelConfig.mediumLevel = 1;
  velocityLevelConfig.maximumLevel = 2;
  velocityLevelConfig.mediumThreshold = 0.1;
  velocityLevelConfig.maximumThreshold = 0.2;
  const dgsem::DistributedLoehnerEulerAMRController2D velocityXController(
      reference, *equation,
      dgsem::EulerAMRIndicatorVariable2D::kVelocityX,
      velocityLevelConfig);
  const dgsem::DistributedLoehnerEulerAMRController2D
      velocityMagnitudeController(
          reference, *equation,
          dgsem::EulerAMRIndicatorVariable2D::kVelocityMagnitude,
          velocityLevelConfig);
  const Eigen::MatrixXd velocityXValues =
      velocityXController.scalarNodalValues(state);
  const Eigen::MatrixXd velocityMagnitudeValues =
      velocityMagnitudeController.scalarNodalValues(state);
  double localVelocityIndicatorError = 0.0;
  for (int element = 0;
       element < state.localSolution().numElements(); ++element) {
    for (int node = 0;
         node < state.localSolution().numNodesPerElement(); ++node) {
      const double exactVelocity =
          kWallSpeed *
          state.localMesh().ownedGeometry().y(node, element) / kHeight;
      localVelocityIndicatorError = std::max(
          localVelocityIndicatorError,
          std::abs(velocityXValues(node, element) - exactVelocity));
      localVelocityIndicatorError = std::max(
          localVelocityIndicatorError,
          std::abs(velocityMagnitudeValues(node, element) -
                   std::abs(exactVelocity)));
    }
  }
  require(dgsem::mpiAllReduceMax(
              localVelocityIndicatorError, mpi.communicator()) <
              2.0e-14,
          "Distributed Trixi velocity indicators extracted the wrong "
          "Couette primitive scalar.");
  require(
      velocityXController.decisions(state).size() ==
              state.directory().localRecords().size() &&
          velocityMagnitudeController.decisions(state).size() ==
              state.directory().localRecords().size(),
      "Distributed Trixi velocity indicator/controller lost owner-local "
      "alignment.");

  const dgsem::CellId2D transferParent =
      dgsem::CellId2D::root(2).child(
          dgsem::QuadChild2D::kUpperRight);
  Eigen::VectorXd beforeRefineIntegral;
  Eigen::VectorXd afterRefineIntegral;
  Eigen::VectorXd beforeCoarsenIntegral;
  Eigen::VectorXd afterCoarsenIntegral;
  CouetteError2D beforeRefineError;
  CouetteError2D afterRefineError;
  CouetteError2D beforeCoarsenError;
  CouetteError2D afterCoarsenError;

  const auto analyze =
      [&](const dgsem::DistributedAdaptiveAMRState2D& current) {
        return dgsem::analyzeDistributedAdaptiveState2D(
            solver.spatialOperator(), current.localSolution(),
            current.localMesh().ownedGeometry(), current.directory(),
            mpi.communicator());
      };
  const auto error =
      [&](const dgsem::DistributedAdaptiveAMRState2D& current) {
        return computeCouetteError(
            current, reference, *equation, *diffusion,
            mpi.communicator());
      };

  const auto controller =
      [&](const dgsem::DistributedAdaptiveAMRState2D& current,
          double, std::size_t acceptedSteps) {
        std::vector<dgsem::AMRDecision> decisions(
            current.directory().localRecords().size(),
            dgsem::AMRDecision::kKeep);
        if (acceptedSteps == 1) {
          beforeRefineIntegral =
              analyze(current).conservativeIntegrals;
          beforeRefineError = error(current);
          if (current.directory().owns(transferParent)) {
            decisions[static_cast<std::size_t>(
                current.directory().localIndex(transferParent))] =
                dgsem::AMRDecision::kRefine;
          }
        } else if (acceptedSteps == 2) {
          beforeCoarsenIntegral =
              analyze(current).conservativeIntegrals;
          beforeCoarsenError = error(current);
          for (const dgsem::DistributedLeafRecord2D& leaf :
               current.directory().localRecords()) {
            const std::optional<dgsem::CellId2D> parent =
                leaf.cell.parent();
            if (parent && *parent == transferParent) {
              decisions[static_cast<std::size_t>(
                  leaf.ownerLocalIndex)] =
                  dgsem::AMRDecision::kCoarsen;
            }
          }
        }
        return decisions;
      };
  const auto observer =
      [&](const dgsem::DistributedAdaptiveAMRState2D& current,
          const dgsem::DistributedAdaptiveSolveObservation2D&
              observation) {
        if (observation.acceptedSteps == 1 &&
            observation.meshChanged) {
          afterRefineIntegral =
              analyze(current).conservativeIntegrals;
          afterRefineError = error(current);
        } else if (observation.acceptedSteps == 2 &&
                   observation.meshChanged) {
          afterCoarsenIntegral =
              analyze(current).conservativeIntegrals;
          afterCoarsenError = error(current);
        }
      };
  const auto terminate =
      [](const dgsem::DistributedAdaptiveAMRState2D&,
         const dgsem::DistributedAdaptiveSolveObservation2D&
             observation) {
        return observation.acceptedSteps >= 3;
      };

  const double initialDt =
      solver.estimateNavierStokesDt(state, kCfl, kCflParabolic);
  const dgsem::DistributedAdaptiveSolveStatistics2D statistics =
      solver.solveNavierStokesWithCfl(
          state, 0.0, 20.0 * initialDt, kCfl, kCflParabolic,
          controller, observer, {}, terminate, 1);

  require(statistics.stoppedByTerminationCondition &&
              statistics.acceptedSteps == 3 &&
              statistics.meshChangingAdaptationCycles == 2 &&
              statistics.totalRequestedRefinedParents == 1 &&
              statistics.totalCoarsenedParents == 1 &&
              statistics.adaptiveFsalResets == 2 &&
              state.meshRevision() == 2,
          "Couette RDPK3SpFSAL49 refine/coarsen schedule did not execute "
          "the two topology transactions.");
  const dgsem::QuadForest2D finalForest =
      state.reconstructReplicatedForest();
  require(finalForest.isLeaf(transferParent),
          "Couette refine/coarsen cycle did not restore the original leaf.");
  require(beforeRefineIntegral.size() == 4 &&
              afterRefineIntegral.size() == 4 &&
              beforeCoarsenIntegral.size() == 4 &&
              afterCoarsenIntegral.size() == 4,
          "Couette transfer observer missed a topology transaction.");

  const double refineConservationError =
      (afterRefineIntegral - beforeRefineIntegral)
          .cwiseAbs()
          .maxCoeff();
  const double coarsenConservationError =
      (afterCoarsenIntegral - beforeCoarsenIntegral)
          .cwiseAbs()
          .maxCoeff();
  require(refineConservationError < 2.0e-11 &&
              coarsenConservationError < 2.0e-11,
          "Couette refine/coarsen transfer changed a global conservative "
          "integral.");

  if (mpi.isRoot()) {
    std::cout << std::setprecision(12)
              << "Couette refine/coarsen transfer\n"
              << "  refine conservation Linf: "
              << refineConservationError << '\n'
              << "  coarsen conservation Linf: "
              << coarsenConservationError << '\n'
              << "  refine L2 before/after: "
              << beforeRefineError.primitiveL2 << " / "
              << afterRefineError.primitiveL2 << '\n'
              << "  coarsen L2 before/after: "
              << beforeCoarsenError.primitiveL2 << " / "
              << afterCoarsenError.primitiveL2 << '\n';
  }
  // Prolongation preserves the represented parent polynomial, not the
  // non-polynomial analytic density profile at newly introduced child
  // nodes. A bounded error increase on refinement is therefore expected.
  // Restricting the complete family must recover the parent representation
  // to the same accuracy scale.
  require(afterRefineError.primitiveL2 < 2.0e-5 &&
              afterRefineError.primitiveL2 <
                  20.0 * beforeRefineError.primitiveL2 &&
              afterCoarsenError.primitiveL2 < 2.0e-6 &&
              afterCoarsenError.primitiveL2 <
                  afterRefineError.primitiveL2,
          "Couette refine/coarsen transfer exceeded its analytic error "
          "envelope or failed to recover the parent representation.");
}

void testTrixiLidDrivenCavityDynamicAMR(
    const dgsem::MPIEnvironment& mpi) {
  // Preserve the physical/discretization/controller choices from Trixi's
  // p4est_2d_dgsem/elixir_navierstokes_lid_driven_cavity_amr.jl. Only the
  // root mesh is reduced for regression cost.
  constexpr int degree = 3;
  constexpr double dynamicViscosity = 0.001;
  constexpr double prandtl = 0.72;
  constexpr double cavityMach = 0.1;
  constexpr double lidSpeed = 1.0;
  constexpr double cavityPressure =
      1.0 / (cavityMach * cavityMach * kGamma);
  const dgsem::OrthonormalLegendre2D reference(degree);
  const dgsem::CartesianQuadMesh2D rootMesh(
      -1.0, 1.0, -1.0, 1.0, 2, 2, reference);
  auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
  auto diffusion =
      std::make_shared<dgsem::CompressibleNavierStokesDiffusion2D>(
          *equation, dynamicViscosity, prandtl);

  auto hyperbolicBoundaries =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  const auto slipWall =
      std::make_shared<dgsem::SlipWallEulerBoundary2D>();
  hyperbolicBoundaries->registerBoundary("left", slipWall)
      .registerBoundary("right", slipWall)
      .registerBoundary("bottom", slipWall)
      .registerBoundary("top", slipWall);

  auto parabolicBoundaries =
      std::make_shared<dgsem::ParabolicBoundaryRegistry2D>();
  const auto stationaryWall = std::make_shared<
      dgsem::NoSlipAdiabaticWallNavierStokesBoundary2D>(
      Eigen::Vector2d::Zero());
  const auto movingLid = std::make_shared<
      dgsem::NoSlipAdiabaticWallNavierStokesBoundary2D>(
      Eigen::Vector2d(lidSpeed, 0.0));
  parabolicBoundaries->registerBoundary("left", stationaryWall)
      .registerBoundary("right", stationaryWall)
      .registerBoundary("bottom", stationaryWall)
      .registerBoundary("top", movingLid);

  dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, std::make_shared<dgsem::RusanovFlux2D>(),
      hyperbolicBoundaries);
  auto parabolic =
      std::make_shared<dgsem::AdaptiveBR1ParabolicOperator2D>(
          reference, diffusion, parabolicBoundaries);

  dgsem::AMRConfig2D config;
  config.minLevel = 0;
  config.maxLevel = 2;
  config.interval = 50;
  config.coarseningDelay = 1;
  config.adaptInitialCondition = true;
  config.adaptInitialConditionOnlyRefine = true;
  config.dynamicLoadBalancing = true;
  dgsem::RDPK3SpFSAL49Options2D adaptiveOptions;
  adaptiveOptions.absoluteTolerance = 1.0e-8;
  adaptiveOptions.relativeTolerance = 1.0e-8;
  adaptiveOptions.minTimeStep = 1.0e-13;
  dgsem::DistributedAdaptiveDGSolver2D solver(
      rootMesh, std::move(spatial), config,
      dgsem::DistributedAdaptiveTimeScheme2D::
          kRDPK3SpFSAL49Adaptive,
      mpi.communicator(),
      std::make_shared<
          dgsem::NoOpDistributedAdaptiveHyperbolicStageHook2D>(),
      parabolic, adaptiveOptions);

  dgsem::QuadForest2D forest(
      static_cast<std::size_t>(rootMesh.numElements()));
  forest.refineUniformly(2);
  dgsem::AdaptiveField2D initial(
      equation->numVars(), reference.numNodes(), forest);
  const Eigen::Vector4d restState =
      equation->primitiveToConservative(
          1.0, 0.0, 0.0, cavityPressure);
  for (int variable = 0; variable < initial.numVars(); ++variable) {
    initial.var(variable).setConstant(restState(variable));
  }
  const dgsem::AdaptiveLeafLayout2D layout(forest);
  const int initialGlobalLeaves = layout.numElements();
  dgsem::DistributedAdaptiveAMRState2D state =
      solver.createInitialState(
          std::move(forest), initial,
          alternatingOwners(layout, mpi.size()));
  const dgsem::AdaptiveConservationAnalysis2D initialAnalysis =
      dgsem::analyzeDistributedAdaptiveState2D(
          solver.spatialOperator(), state.localSolution(),
          state.localMesh().ownedGeometry(), state.directory(),
          mpi.communicator());

  dgsem::ThreeLevelAMRControllerConfig2D levelConfig;
  levelConfig.baseLevel = 0;
  levelConfig.mediumLevel = 1;
  levelConfig.maximumLevel = 2;
  levelConfig.mediumThreshold = 0.005;
  levelConfig.maximumThreshold = 0.01;
  const dgsem::DistributedLoehnerEulerAMRController2D
      densityController(
          reference, *equation,
          dgsem::EulerAMRIndicatorVariable2D::kDensity,
          levelConfig);

  double maximumObservedIndicator = 0.0;
  bool observedMeshChange = false;
  const auto controller =
      [&](const dgsem::DistributedAdaptiveAMRState2D& current,
          double time, std::size_t acceptedSteps) {
        const Eigen::VectorXd localIndicator =
            densityController.indicatorValues(current);
        const double localMaximum =
            localIndicator.size() > 0
                ? localIndicator.maxCoeff()
                : 0.0;
        maximumObservedIndicator = std::max(
            maximumObservedIndicator,
            dgsem::mpiAllReduceMax(
                localMaximum, mpi.communicator()));
        return densityController(current, time, acceptedSteps);
      };
  const auto observer =
      [&](const dgsem::DistributedAdaptiveAMRState2D&,
          const dgsem::DistributedAdaptiveSolveObservation2D&
              observation) {
        observedMeshChange =
            observedMeshChange || observation.meshChanged;
      };
  const auto termination =
      [&](const dgsem::DistributedAdaptiveAMRState2D&,
          const dgsem::DistributedAdaptiveSolveObservation2D&
              observation) {
        return (observedMeshChange &&
                observation.acceptedSteps > 50) ||
               observation.acceptedSteps >= 400;
      };

  const double initialDt =
      solver.estimateNavierStokesDt(
          state, 0.03, 0.08);
  const dgsem::DistributedAdaptiveSolveStatistics2D statistics =
      solver.solveNavierStokesWithCfl(
          state, 0.0, 1000.0 * initialDt, 0.03, 0.08,
          controller, observer, {}, termination, 1);

  double localMaximumVelocityX = 0.0;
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
      localMaximumVelocityX = std::max(
          localMaximumVelocityX,
          equation->velocityX(conservative));
      localMinimumDensity = std::min(
          localMinimumDensity, equation->density(conservative));
      localMinimumPressure = std::min(
          localMinimumPressure, equation->pressure(conservative));
    }
  }
  const double maximumVelocityX =
      dgsem::mpiAllReduceMax(
          localMaximumVelocityX, mpi.communicator());
  const double minimumDensity =
      dgsem::mpiAllReduceMin(
          localMinimumDensity, mpi.communicator());
  const double minimumPressure =
      dgsem::mpiAllReduceMin(
          localMinimumPressure, mpi.communicator());
  const dgsem::AdaptiveConservationAnalysis2D finalAnalysis =
      dgsem::analyzeDistributedAdaptiveState2D(
          solver.spatialOperator(), state.localSolution(),
          state.localMesh().ownedGeometry(), state.directory(),
          mpi.communicator());
  const double massDrift = std::abs(
      finalAnalysis.conservativeIntegrals(
          dgsem::EulerEquation2D::kDensityIndex) -
      initialAnalysis.conservativeIntegrals(
          dgsem::EulerEquation2D::kDensityIndex));

  if (mpi.isRoot()) {
    std::cout << std::setprecision(12)
              << "Trixi lid-driven cavity dynamic MPI AMR\n"
              << "  accepted/rejected: "
              << statistics.acceptedSteps << " / "
              << statistics.rejectedSteps << '\n'
              << "  indicator max: "
              << maximumObservedIndicator << '\n'
              << "  mesh revisions: "
              << state.meshRevision() << '\n'
              << "  leaves/mortars: "
              << state.numGlobalLeaves() << " / "
              << state.numGlobalMortars() << '\n'
              << "  max velocity_x: "
              << maximumVelocityX << '\n'
              << "  min density/pressure: "
              << minimumDensity << " / "
              << minimumPressure << '\n'
              << "  mass drift: " << massDrift << '\n';
  }

  require(statistics.stoppedByTerminationCondition &&
              statistics.acceptedSteps <= 400,
          "Trixi cavity regression did not terminate collectively.");
  require(observedMeshChange &&
              statistics.meshChangingAdaptationCycles > 0 &&
              state.meshRevision() > 0 &&
              statistics.totalCoarsenedParents > 0 &&
              state.numGlobalLeaves() < initialGlobalLeaves &&
              state.maximumGlobalLeafLevel() > 0,
          "Trixi density Lohner controller did not trigger dynamic cavity "
          "AMR.");
  require(maximumObservedIndicator > 0.0 &&
              maximumVelocityX > 1.0e-6,
          "Trixi cavity regression did not develop a moving-lid response.");
  require(minimumDensity > 0.0 && minimumPressure > 0.0 &&
              massDrift < 2.0e-10,
          "Trixi cavity MPI NS-AMR lost admissibility or closed-domain "
          "mass conservation.");
}

void testTrixiDoubleShearLayerCarpenterKennedyAMR(
    const dgsem::MPIEnvironment& mpi) {
  // This is the official Trixi tree_2d_dgsem Navier-Stokes shear-layer
  // configuration with only its mesh hierarchy scaled down for a two-rank
  // regression: levels 3/5/7 become 0/1/2. Physics, P3, HLLC/Ranocha,
  // BR1, velocity_x Lohner thresholds, AMR interval, CK2N54, and CFL remain
  // unchanged.
  constexpr int degree = 3;
  // Nine root rows leave untouched regions between the two shear bands
  // after 2:1 closure while the official slope/thresholds still drive a
  // subset of the band to L2.
  constexpr int numRootElements1D = 9;
  constexpr double prandtl = 0.72;
  constexpr double dynamicViscosity = 1.0e-4 / 3.0;
  constexpr double shearMach = 0.1;
  constexpr double streamwiseSpeed = 1.0;
  constexpr double perturbationAmplitude = 0.05;
  constexpr double shearLayerSlope = 80.0;
  constexpr double pressure =
      (streamwiseSpeed / shearMach) *
      (streamwiseSpeed / shearMach) / kGamma;
  constexpr double cfl = 1.3;

  const dgsem::OrthonormalLegendre2D reference(degree);
  const dgsem::CartesianQuadMesh2D rootMesh(
      0.0, 1.0, 0.0, 1.0, numRootElements1D,
      numRootElements1D, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
  auto diffusion =
      std::make_shared<dgsem::CompressibleNavierStokesDiffusion2D>(
          *equation, dynamicViscosity, prandtl);
  auto hyperbolicBoundaries =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  auto parabolicBoundaries =
      std::make_shared<dgsem::ParabolicBoundaryRegistry2D>();
  auto volumeIntegral =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
          std::make_shared<dgsem::EulerRanochaFlux2D>());
  dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, std::make_shared<dgsem::HLLCFlux2D>(),
      hyperbolicBoundaries, volumeIntegral);
  auto parabolic =
      std::make_shared<dgsem::AdaptiveBR1ParabolicOperator2D>(
          reference, diffusion, parabolicBoundaries);

  dgsem::AMRConfig2D config;
  config.minLevel = 0;
  config.maxLevel = 2;
  config.interval = 50;
  config.adaptInitialCondition = true;
  config.adaptInitialConditionOnlyRefine = true;
  config.dynamicLoadBalancing = true;
  dgsem::DistributedAdaptiveDGSolver2D solver(
      rootMesh, std::move(spatial), config,
      dgsem::DistributedAdaptiveTimeScheme2D::
          kCarpenterKennedy2N54,
      mpi.communicator(),
      std::make_shared<
          dgsem::NoOpDistributedAdaptiveHyperbolicStageHook2D>(),
      parabolic);

  dgsem::QuadForest2D forest(
      static_cast<std::size_t>(rootMesh.numElements()));
  // Trixi starts from refinement level 4 while its controller base is level
  // 3. Preserve that "one level above base near the feature" relation
  // without uniformly refining this compact regression: sample the analytic
  // initial condition on L1 in the two shear-band root rows and on L0
  // elsewhere. Initial AMR must then select only part of those L1 bands for
  // L2.
  std::vector<dgsem::CellId2D> shearBandRoots;
  for (const int row : {2, 6}) {
    for (int column = 0; column < numRootElements1D; ++column) {
      shearBandRoots.push_back(dgsem::CellId2D::root(
          static_cast<std::uint32_t>(
              row * numRootElements1D + column)));
    }
  }
  forest.refineUnbalanced(shearBandRoots, 2);
  const dgsem::DGSEMAMRTransfer2D transfer(reference);
  const dgsem::AdaptiveLeafGeometry2D geometry =
      dgsem::buildAdaptiveLeafGeometry2D(
          rootMesh, forest, reference, transfer);
  dgsem::AdaptiveField2D initial(
      equation->numVars(), reference.numNodes(), forest);
  const double pi = std::acos(-1.0);
  for (int element = 0; element < initial.numElements(); ++element) {
    for (int node = 0; node < initial.numNodesPerElement(); ++node) {
      const double x = geometry.elements().x(node, element);
      const double y = geometry.elements().y(node, element);
      const double velocityX =
          y <= 0.5
              ? std::tanh(shearLayerSlope * (y - 0.25))
              : std::tanh(shearLayerSlope * (0.75 - y));
      const double velocityY =
          perturbationAmplitude *
          std::sin(2.0 * pi * (x + 0.25));
      const Eigen::Vector4d conservative =
          equation->primitiveToConservative(
              1.0, velocityX, velocityY, pressure);
      for (int variable = 0; variable < initial.numVars(); ++variable) {
        initial.var(variable)(node, element) =
            conservative(variable);
      }
    }
  }
  const dgsem::AdaptiveLeafLayout2D layout(forest);
  dgsem::DistributedAdaptiveAMRState2D state =
      solver.createInitialState(
          std::move(forest), initial,
          alternatingOwners(layout, mpi.size()));
  const dgsem::AdaptiveConservationAnalysis2D initialAnalysis =
      dgsem::analyzeDistributedAdaptiveState2D(
          solver.spatialOperator(), state.localSolution(),
          state.localMesh().ownedGeometry(), state.directory(),
          mpi.communicator());

  dgsem::ThreeLevelAMRControllerConfig2D levelConfig;
  levelConfig.baseLevel = 0;
  levelConfig.mediumLevel = 1;
  levelConfig.maximumLevel = 2;
  levelConfig.mediumThreshold = 0.2;
  levelConfig.maximumThreshold = 0.5;
  const dgsem::DistributedLoehnerEulerAMRController2D controllerObject(
      reference, *equation,
      dgsem::EulerAMRIndicatorVariable2D::kVelocityX,
      levelConfig);

  double maximumObservedIndicator = 0.0;
  int minimumLevelAfterInitialAdaptation = -1;
  int maximumLevelAfterInitialAdaptation = -1;
  int leavesAfterInitialAdaptation = 0;
  int mortarsAfterInitialAdaptation = 0;
  int remoteMortarsAfterInitialAdaptation = 0;
  const auto controller =
      [&](const dgsem::DistributedAdaptiveAMRState2D& current,
          double time, std::size_t acceptedSteps) {
        const Eigen::VectorXd localIndicator =
            controllerObject.indicatorValues(current);
        const double localMaximum =
            localIndicator.size() > 0
                ? localIndicator.maxCoeff()
                : 0.0;
        maximumObservedIndicator = std::max(
            maximumObservedIndicator,
            dgsem::mpiAllReduceMax(
                localMaximum, mpi.communicator()));
        return controllerObject(current, time, acceptedSteps);
      };
  const auto observer =
      [&](const dgsem::DistributedAdaptiveAMRState2D& current,
          const dgsem::DistributedAdaptiveSolveObservation2D&
              observation) {
        if (observation.initialState) {
          minimumLevelAfterInitialAdaptation =
              globalMinimumLeafLevel(current, mpi.communicator());
          maximumLevelAfterInitialAdaptation =
              current.maximumGlobalLeafLevel();
          leavesAfterInitialAdaptation =
              current.numGlobalLeaves();
          mortarsAfterInitialAdaptation =
              static_cast<int>(current.numGlobalMortars());
          remoteMortarsAfterInitialAdaptation =
              countGlobalRemoteMortars(
                  current, mpi.communicator());
        }
      };
  const auto termination =
      [](const dgsem::DistributedAdaptiveAMRState2D&,
         const dgsem::DistributedAdaptiveSolveObservation2D&
             observation) {
        return observation.acceptedSteps >= 51;
      };

  const double rootGridDt =
      solver.estimateNavierStokesDt(state, cfl, cfl);
  const dgsem::DistributedAdaptiveSolveStatistics2D statistics =
      solver.solveNavierStokesWithCfl(
          state, 0.0, 200.0 * rootGridDt, cfl, cfl,
          controller, observer, {}, termination, 1);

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
      localMinimumDensity = std::min(
          localMinimumDensity, equation->density(conservative));
      localMinimumPressure = std::min(
          localMinimumPressure, equation->pressure(conservative));
    }
  }
  const double minimumDensity =
      dgsem::mpiAllReduceMin(
          localMinimumDensity, mpi.communicator());
  const double minimumPressure =
      dgsem::mpiAllReduceMin(
          localMinimumPressure, mpi.communicator());
  const dgsem::AdaptiveConservationAnalysis2D finalAnalysis =
      dgsem::analyzeDistributedAdaptiveState2D(
          solver.spatialOperator(), state.localSolution(),
          state.localMesh().ownedGeometry(), state.directory(),
          mpi.communicator());
  const double massDrift = std::abs(
      finalAnalysis.conservativeIntegrals(
          dgsem::EulerEquation2D::kDensityIndex) -
      initialAnalysis.conservativeIntegrals(
          dgsem::EulerEquation2D::kDensityIndex));

  if (mpi.isRoot()) {
    std::cout << std::setprecision(12)
              << "Trixi double shear-layer CK2N54 MPI NS-AMR\n"
              << "  initial AMR cycles/revisions: "
              << statistics.initialAdaptationCycles << " / "
              << statistics.meshRevisionAfter << '\n'
              << "  initial levels/leaves/mortars/remote: "
              << minimumLevelAfterInitialAdaptation << ".."
              << maximumLevelAfterInitialAdaptation << " / "
              << leavesAfterInitialAdaptation << " / "
              << mortarsAfterInitialAdaptation << " / "
              << remoteMortarsAfterInitialAdaptation << '\n'
              << "  accepted/RHS: "
              << statistics.acceptedSteps << " / "
              << statistics.rhsEvaluations << '\n'
              << "  runtime AMR cycles/mesh changes: "
              << statistics.runtimeAdaptationCycles << " / "
              << statistics.meshChangingAdaptationCycles << '\n'
              << "  indicator max: "
              << maximumObservedIndicator << '\n'
              << "  min density/pressure: "
              << minimumDensity << " / "
              << minimumPressure << '\n'
              << "  mass drift: " << massDrift << '\n';
  }

  require(statistics.initialAdaptationConverged &&
              statistics.initialAdaptationCycles >= 2 &&
              minimumLevelAfterInitialAdaptation == 0 &&
              maximumLevelAfterInitialAdaptation == 2 &&
              mortarsAfterInitialAdaptation > 0,
          "Trixi velocity-x controller did not form a distributed "
          "selective L0/L1/L2 shear-layer mesh.");
  require(statistics.stoppedByTerminationCondition &&
              statistics.acceptedSteps == 51 &&
              statistics.rhsEvaluations ==
                  5 * statistics.acceptedSteps &&
              statistics.rejectedSteps == 0 &&
              statistics.adaptiveFsalResets == 0 &&
              statistics.runtimeAdaptationCycles == 1,
          "Distributed CarpenterKennedy2N54 did not execute five fixed-CFL "
          "RHS stages per accepted NS-AMR step.");
  require(maximumObservedIndicator > 0.5 &&
              statistics.meshChangingAdaptationCycles >= 2,
          "Trixi shear-layer indicator did not trigger initial and runtime "
          "AMR topology changes.");
  require(minimumDensity > 0.0 && minimumPressure > 0.0 &&
              massDrift < 2.0e-10,
          "Trixi shear-layer CK2N54 MPI NS-AMR lost admissibility or "
          "periodic mass conservation.");
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  require(
      mpi.size() == 2,
      "Distributed Navier-Stokes AMR accuracy regression requires two ranks.");
  testCouettePolynomialConvergence(mpi);
  testCouetteRefineCoarsenTransfer(mpi);
  testTrixiLidDrivenCavityDynamicAMR(mpi);
  testTrixiDoubleShearLayerCarpenterKennedyAMR(mpi);
  return 0;
}
