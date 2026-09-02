#include "dgsem/solvers/2d/explicit_lts_solver_2d.hpp"

#include "dgsem/core/2d/amr/adaptive_mpi_trace_exchange_2d.hpp"
#include "dgsem/core/2d/amr/distributed_adaptive_mesh_storage_2d.hpp"
#include "dgsem/core/2d/amr/distributed_leaf_directory_2d.hpp"
#include "dgsem/equations/2d/euler_2d.hpp"
#include "dgsem/equations/2d/navier_stokes_2d.hpp"
#include "dgsem/operators/2d/adaptive_br1_parabolic_operator_2d.hpp"
#include "dgsem/operators/2d/adaptive_spatial_operator_2d.hpp"
#include "dgsem/operators/2d/distributed_adaptive_solver_2d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace dgsem {
namespace {

void validateOptions(const ExplicitLTSOptions2D& options) {
  if (!std::isfinite(options.cfl) || options.cfl <= 0.0 ||
      options.maximumBacktracks < 0) {
    throw std::invalid_argument("Invalid explicit LTS solver options.");
  }
}

void validateStateShape(const DistributedAdaptiveDGSolver2D& solver,
                        const DistributedAdaptiveAMRState2D& state) {
  const Field2D& localState = state.localSolution();
  if (localState.numVars() != solver.spatialOperator().numVariables() ||
      localState.numNodesPerElement() !=
          solver.spatialOperator().numNodesPerElement() ||
      localState.numElements() != state.directory().numLocalLeaves()) {
    throw std::invalid_argument(
        "Explicit LTS state shape does not match the distributed spatial "
        "operator.");
  }
  state.localMesh().validate(state.directory());
  if (!solver.hasParabolicOperator()) {
    throw std::invalid_argument(
        "Navier-Stokes explicit LTS requires a BR1 parabolic operator.");
  }
}

Eigen::VectorXd stateAtNode(const Field2D& state, int node, int element) {
  Eigen::VectorXd value(state.numVars());
  for (int variable = 0; variable < state.numVars(); ++variable) {
    value(variable) = state.var(variable)(node, element);
  }
  return value;
}

double stateSignalSpeed(const EulerEquation2D& equation,
                        const Eigen::VectorXd& state) {
  const double result =
      equation.velocity(state).norm() + equation.soundSpeed(state);
  if (!(result > 0.0) || !std::isfinite(result)) {
    throw std::runtime_error(
        "Explicit LTS encountered an invalid characteristic speed.");
  }
  return result;
}

double stateDiffusivity(
    const CompressibleViscousDiffusionModel2D& diffusion,
    const Eigen::VectorXd& state) {
  const double result = diffusion.maxDiffusivity(state);
  if (result < 0.0 || !std::isfinite(result)) {
    throw std::runtime_error(
        "Explicit LTS encountered an invalid diffusivity.");
  }
  return result;
}

void includeOwnedNeighborMaximum(
    const DistributedLeafDirectory2D& directory,
    const std::vector<double>& localSignal,
    const std::vector<double>& localDiffusivity,
    const std::vector<CellId2D>& cells,
    std::vector<double>& neighborSignal,
    std::vector<double>& neighborDiffusivity) {
  double maximumSignal = 0.0;
  double maximumDiffusivity = 0.0;
  bool hasOwnedCell = false;
  for (const CellId2D& cell : cells) {
    if (!directory.owns(cell)) {
      continue;
    }
    const int element = directory.localIndex(cell);
    maximumSignal = std::max(maximumSignal, localSignal[element]);
    maximumDiffusivity =
        std::max(maximumDiffusivity, localDiffusivity[element]);
    hasOwnedCell = true;
  }
  if (!hasOwnedCell) {
    return;
  }
  for (const CellId2D& cell : cells) {
    if (!directory.owns(cell)) {
      continue;
    }
    const int element = directory.localIndex(cell);
    neighborSignal[element] =
        std::max(neighborSignal[element], maximumSignal);
    neighborDiffusivity[element] =
        std::max(neighborDiffusivity[element], maximumDiffusivity);
  }
}

void addElementScaled(Field2D& destination, const Field2D& source,
                      const std::vector<double>& timeSteps,
                      double coefficient = 1.0) {
  destination.assertCompatible(source, "Explicit LTS update");
  if (destination.numElements() != static_cast<int>(timeSteps.size())) {
    throw std::invalid_argument(
        "Explicit LTS time-step/field size mismatch.");
  }
  for (int variable = 0; variable < destination.numVars(); ++variable) {
    for (int element = 0; element < destination.numElements(); ++element) {
      destination.var(variable).col(element) +=
          coefficient * timeSteps[static_cast<std::size_t>(element)] *
          source.var(variable).col(element);
    }
  }
}

Field2D affineCombination(double lhsWeight, const Field2D& lhs,
                          double rhsWeight, const Field2D& rhs) {
  lhs.assertCompatible(rhs, "Explicit LTS affine combination");
  Field2D result = Field2D::zerosLike(lhs);
  for (int variable = 0; variable < lhs.numVars(); ++variable) {
    result.var(variable) = lhsWeight * lhs.var(variable) +
                           rhsWeight * rhs.var(variable);
  }
  return result;
}

double globalMaximumAbsoluteValue(const Field2D& field,
                                  MPI_Comm communicator) {
  double localMaximum = 0.0;
  for (int variable = 0; variable < field.numVars(); ++variable) {
    if (field.var(variable).size() > 0) {
      localMaximum = std::max(
          localMaximum, field.var(variable).cwiseAbs().maxCoeff());
    }
  }
  return mpiAllReduceMax(localMaximum, communicator);
}

bool globallyAdmissible(
    const Field2D& state,
    const ExplicitLTSStateAdmissibility2D& stateIsAdmissible,
    MPI_Comm communicator) {
  bool localAccepted = true;
  for (int variable = 0;
       variable < state.numVars() && localAccepted; ++variable) {
    localAccepted = state.var(variable).array().isFinite().all();
  }
  if (stateIsAdmissible) {
    for (int element = 0;
         element < state.numElements() && localAccepted; ++element) {
      for (int node = 0;
           node < state.numNodesPerElement() && localAccepted; ++node) {
        try {
          localAccepted =
              stateIsAdmissible(stateAtNode(state, node, element));
        } catch (...) {
          localAccepted = false;
        }
      }
    }
  }
  return mpiAllReduceMin(localAccepted ? 1.0 : 0.0, communicator) > 0.5;
}

bool applyStageHookAndCheck(
    const DistributedAdaptiveDGSolver2D& solver,
    const DistributedAdaptiveAMRState2D& state,
    Field2D& candidate,
    const ExplicitLTSStateAdmissibility2D& stateIsAdmissible) {
  bool localHookSucceeded = true;
  try {
    solver.stageHook().apply(
        solver.spatialOperator(), candidate,
        state.localMesh().ownedGeometry(), state.directory());
  } catch (...) {
    localHookSucceeded = false;
  }
  const bool hookSucceeded =
      mpiAllReduceMin(localHookSucceeded ? 1.0 : 0.0,
                      solver.communicator()) > 0.5;
  if (!hookSucceeded) {
    return false;
  }
  return globallyAdmissible(
      candidate, stateIsAdmissible, solver.communicator());
}

struct AttemptDiagnostics2D {
  double localMinimumTimeStep = std::numeric_limits<double>::infinity();
  double localMaximumTimeStep = 0.0;
};

void includeTimeSteps(const std::vector<double>& timeSteps,
                      AttemptDiagnostics2D& diagnostics) {
  for (double timeStep : timeSteps) {
    diagnostics.localMinimumTimeStep =
        std::min(diagnostics.localMinimumTimeStep, timeStep);
    diagnostics.localMaximumTimeStep =
        std::max(diagnostics.localMaximumTimeStep, timeStep);
  }
}

}  // namespace

std::vector<double> estimateNavierStokesLTSLocalTimeSteps2D(
    const DistributedAdaptiveDGSolver2D& solver,
    const DistributedAdaptiveAMRState2D& state, double cfl) {
  validateStateShape(solver, state);
  if (!(cfl > 0.0) || !std::isfinite(cfl)) {
    throw std::invalid_argument(
        "Explicit LTS requires a positive finite CFL.");
  }
  const Field2D& localState = state.localSolution();
  const DistributedLeafDirectory2D& directory = state.directory();
  const AdaptiveDGSpatialOperator2D& spatial = solver.spatialOperator();
  const OrthonormalLegendre2D& reference = spatial.reference();
  const ElementGeometryCache2D& geometry =
      state.localMesh().ownedGeometry();
  const CompressibleViscousDiffusionModel2D& diffusion =
      solver.parabolicOperator().diffusion();
  const auto* singleGasDiffusion =
      dynamic_cast<const CompressibleNavierStokesDiffusion2D*>(&diffusion);
  if (singleGasDiffusion == nullptr) {
    throw std::invalid_argument(
        "Explicit Navier-Stokes LTS currently supports only the legacy "
        "single-gas diffusion model.");
  }
  const EulerEquation2D& equation = singleGasDiffusion->eulerEquation();

  const int numElements = localState.numElements();
  std::vector<double> localSignal(
      static_cast<std::size_t>(numElements), 0.0);
  std::vector<double> localDiffusivity(
      static_cast<std::size_t>(numElements), 0.0);
  for (int element = 0; element < numElements; ++element) {
    for (int node = 0; node < localState.numNodesPerElement(); ++node) {
      const Eigen::VectorXd value = stateAtNode(localState, node, element);
      localSignal[static_cast<std::size_t>(element)] = std::max(
          localSignal[static_cast<std::size_t>(element)],
          stateSignalSpeed(equation, value));
      localDiffusivity[static_cast<std::size_t>(element)] = std::max(
          localDiffusivity[static_cast<std::size_t>(element)],
          stateDiffusivity(diffusion, value));
    }
  }
  std::vector<double> neighborSignal = localSignal;
  std::vector<double> neighborDiffusivity = localDiffusivity;

  const QuadForestConnectivity2D& connectivity =
      state.localMesh().connectivity();
  for (const AdaptiveInterface2D& interface : connectivity.interfaces) {
    includeOwnedNeighborMaximum(
        directory, localSignal, localDiffusivity,
        {interface.primary.cell, interface.secondary.cell},
        neighborSignal, neighborDiffusivity);
  }
  for (const AdaptiveMortar2D& mortar : connectivity.mortars) {
    includeOwnedNeighborMaximum(
        directory, localSignal, localDiffusivity,
        {mortar.coarse.cell, mortar.fineFaces[0].cell,
         mortar.fineFaces[1].cell},
        neighborSignal, neighborDiffusivity);
  }

  const std::vector<Eigen::MatrixXd> remoteStates =
      state.traceExchange().exchangeFaceStates(localState);
  if (remoteStates.size() != directory.remoteNeighbors().size()) {
    throw std::logic_error("Explicit LTS remote trace count mismatch.");
  }
  for (std::size_t relation = 0; relation < remoteStates.size();
       ++relation) {
    const DistributedLeafNeighbor2D& neighbor =
        directory.remoteNeighbors()[relation];
    const int element = directory.localIndex(neighbor.localFace.cell);
    const Eigen::MatrixXd& remoteState = remoteStates[relation];
    if (remoteState.cols() != localState.numVars()) {
      throw std::logic_error(
          "Explicit LTS remote trace variable count mismatch.");
    }
    for (int row = 0; row < remoteState.rows(); ++row) {
      const Eigen::VectorXd value = remoteState.row(row).transpose();
      neighborSignal[static_cast<std::size_t>(element)] = std::max(
          neighborSignal[static_cast<std::size_t>(element)],
          stateSignalSpeed(equation, value));
      neighborDiffusivity[static_cast<std::size_t>(element)] = std::max(
          neighborDiffusivity[static_cast<std::size_t>(element)],
          stateDiffusivity(diffusion, value));
    }
  }

  const double convectiveDegreeScale =
      static_cast<double>(2 * reference.degree() + 1);
  const double nodesPerDirection =
      static_cast<double>(reference.degree() + 1);
  const double viscousDegreeScale = std::pow(nodesPerDirection, 4);
  std::vector<double> timeSteps(
      static_cast<std::size_t>(numElements), 0.0);
  for (int element = 0; element < numElements; ++element) {
    double convectiveRate = 0.0;
    double viscousRate = 0.0;
    for (int node = 0; node < localState.numNodesPerElement(); ++node) {
      const Eigen::Vector2d rDirection(
          geometry.rx(node, element), geometry.ry(node, element));
      const Eigen::Vector2d sDirection(
          geometry.sx(node, element), geometry.sy(node, element));
      convectiveRate = std::max(
          convectiveRate,
          0.5 * neighborSignal[static_cast<std::size_t>(element)] *
              (rDirection.norm() + sDirection.norm()));
      viscousRate = std::max(
          viscousRate,
          0.25 * neighborDiffusivity[static_cast<std::size_t>(element)] *
              (rDirection.squaredNorm() + sDirection.squaredNorm()));
    }
    const double totalRate =
        convectiveDegreeScale * convectiveRate +
        viscousDegreeScale * viscousRate;
    if (!(totalRate > 0.0) || !std::isfinite(totalRate)) {
      throw std::runtime_error(
          "Explicit LTS produced an invalid element-local DG spectral "
          "radius.");
    }
    timeSteps[static_cast<std::size_t>(element)] = cfl / totalRate;
  }
  return timeSteps;
}

DistributedAdaptiveNavierStokesExplicitLTSSteadySolver2D::
    DistributedAdaptiveNavierStokesExplicitLTSSteadySolver2D(
        const DistributedAdaptiveDGSolver2D& solver,
        ExplicitLTSOptions2D options)
    : solver_(&solver), options_(std::move(options)) {
  validateOptions(options_);
  if (!solver_->hasParabolicOperator()) {
    throw std::invalid_argument(
        "Navier-Stokes explicit LTS requires a BR1 parabolic operator.");
  }
}

std::string
DistributedAdaptiveNavierStokesExplicitLTSSteadySolver2D::name() const {
  return options_.scheme == ExplicitLTSScheme2D::kForwardEuler
             ? "DistributedAdaptiveNavierStokesForwardEulerLTS2D"
             : "DistributedAdaptiveNavierStokesSSPRK3LTS2D";
}

void DistributedAdaptiveNavierStokesExplicitLTSSteadySolver2D::setCfl(
    double cfl) {
  ExplicitLTSOptions2D candidate = options_;
  candidate.cfl = cfl;
  validateOptions(candidate);
  options_.cfl = cfl;
}

ExplicitLTSIterationResult2D
DistributedAdaptiveNavierStokesExplicitLTSSteadySolver2D::iterate(
    DistributedAdaptiveAMRState2D& state, double pseudoTime,
    std::size_t attemptedIteration) const {
  validateStateShape(solver(), state);
  if (!std::isfinite(pseudoTime)) {
    throw std::invalid_argument(
        "Explicit LTS requires a finite pseudo-time.");
  }
  const Field2D baseState = state.localSolution();
  const MPI_Comm communicator = solver().communicator();
  if (!globallyAdmissible(
          baseState, options_.stateIsAdmissible, communicator)) {
    throw std::invalid_argument(
        "Explicit LTS requires an admissible initial state.");
  }
  double trialCfl = options_.cfl;
  int rhsEvaluations = 0;

  for (int backtrack = 0; backtrack <= options_.maximumBacktracks;
       ++backtrack) {
    state.localSolution() = baseState;
    AttemptDiagnostics2D attempt;

    const auto evaluate = [&](const Field2D& stage, const char* context) {
      state.localSolution() = stage;
      std::vector<double> timeSteps =
          estimateNavierStokesLTSLocalTimeSteps2D(
              solver(), state, trialCfl);
      includeTimeSteps(timeSteps, attempt);
      Field2D rhs = solver().computeNavierStokesRHS(
          state, pseudoTime,
          AdaptiveRHSContext2D{context, attemptedIteration});
      ++rhsEvaluations;
      return std::pair<Field2D, std::vector<double>>(
          std::move(rhs), std::move(timeSteps));
    };

    bool accepted = false;
    if (options_.scheme == ExplicitLTSScheme2D::kForwardEuler) {
      auto [rhs, timeSteps] =
          evaluate(baseState, "Forward Euler LTS RHS");
      Field2D updated = baseState;
      addElementScaled(updated, rhs, timeSteps);
      accepted = applyStageHookAndCheck(
          solver(), state, updated, options_.stateIsAdmissible);
      if (accepted) {
        state.localSolution() = std::move(updated);
      }
    } else {
      auto [rhsOne, timeStepsOne] =
          evaluate(baseState, "SSPRK3 LTS stage 1 RHS");
      Field2D stageOne = baseState;
      addElementScaled(stageOne, rhsOne, timeStepsOne);
      accepted = applyStageHookAndCheck(
          solver(), state, stageOne, options_.stateIsAdmissible);

      Field2D stageTwo;
      if (accepted) {
        auto [rhsTwo, timeStepsTwo] =
            evaluate(stageOne, "SSPRK3 LTS stage 2 RHS");
        Field2D stageOneEuler = stageOne;
        addElementScaled(stageOneEuler, rhsTwo, timeStepsTwo);
        stageTwo = affineCombination(
            0.75, baseState, 0.25, stageOneEuler);
        accepted = applyStageHookAndCheck(
            solver(), state, stageTwo, options_.stateIsAdmissible);
      }

      if (accepted) {
        auto [rhsThree, timeStepsThree] =
            evaluate(stageTwo, "SSPRK3 LTS stage 3 RHS");
        Field2D stageTwoEuler = stageTwo;
        addElementScaled(stageTwoEuler, rhsThree, timeStepsThree);
        Field2D updated = affineCombination(
            1.0 / 3.0, baseState, 2.0 / 3.0, stageTwoEuler);
        accepted = applyStageHookAndCheck(
            solver(), state, updated, options_.stateIsAdmissible);
        if (accepted) {
          state.localSolution() = std::move(updated);
        }
      }
    }

    if (accepted) {
      ExplicitLTSIterationResult2D result;
      result.cfl = trialCfl;
      result.minimumLocalPseudoTimeStep = mpiAllReduceMin(
          attempt.localMinimumTimeStep, communicator);
      result.maximumLocalPseudoTimeStep = mpiAllReduceMax(
          attempt.localMaximumTimeStep, communicator);
      result.maximumAbsoluteCorrection = globalMaximumAbsoluteValue(
          state.localSolution() - baseState, communicator);
      result.rhsEvaluations = rhsEvaluations;
      result.backtracks = backtrack;
      return result;
    }

    state.localSolution() = baseState;
    trialCfl *= 0.5;
    if (!(trialCfl > 0.0) || !std::isfinite(trialCfl)) {
      break;
    }
  }

  state.localSolution() = baseState;
  throw std::runtime_error(
      "Explicit LTS could not find an admissible pseudo-time step after "
      "CFL backtracking.");
}

}  // namespace dgsem
