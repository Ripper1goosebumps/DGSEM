#include "tests/common/test_utils_2d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

double maximumAbsoluteValue(const dgsem::Field2D& field) {
  double result = 0.0;
  for (int variable = 0; variable < field.numVars(); ++variable) {
    if (field.var(variable).size() > 0) {
      result = std::max(
          result, field.var(variable).cwiseAbs().maxCoeff());
    }
  }
  return result;
}

bool locallyAdmissible(const dgsem::EulerEquation2D& equation,
                       const dgsem::Field2D& state) {
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      Eigen::VectorXd value(state.numVars());
      for (int variable = 0; variable < state.numVars(); ++variable) {
        value(variable) = state.var(variable)(node, element);
      }
      try {
        if (!(equation.density(value) > 1.0e-12) ||
            !(equation.pressure(value) > 1.0e-12)) {
          return false;
        }
      } catch (const std::exception&) {
        return false;
      }
    }
  }
  return true;
}

class CountingStageHook2D final
    : public dgsem::DistributedAdaptiveHyperbolicStageHook2D {
 public:
  std::string name() const override { return "CountingStageHook2D"; }

  void apply(
      const dgsem::AdaptiveDGSpatialOperator2D&,
      dgsem::Field2D&,
      const dgsem::ElementGeometryCache2D&,
      const dgsem::DistributedLeafDirectory2D&) const override {
    ++applications_;
  }

  int applications() const noexcept { return applications_; }
  void reset() const noexcept { applications_ = 0; }

 private:
  mutable int applications_ = 0;
};

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre2D reference(2);
  const dgsem::CartesianPeriodicFaces2D periodic{true, true};
  const dgsem::CartesianQuadMesh2D rootMesh(
      0.0, 2.0, 0.0, 1.0, 2, 1, reference, periodic);
  auto equation = std::make_shared<dgsem::EulerEquation2D>(1.4);
  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto hyperbolicBoundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, flux, hyperbolicBoundary);
  auto diffusion = std::make_shared<
      dgsem::CompressibleNavierStokesDiffusion2D>(
      *equation, 0.02, 0.72);
  auto parabolicBoundary =
      std::make_shared<dgsem::ParabolicBoundaryRegistry2D>();
  auto parabolic =
      std::make_shared<dgsem::AdaptiveBR1ParabolicOperator2D>(
          reference, diffusion, parabolicBoundary);
  dgsem::AMRConfig2D amrConfig;
  amrConfig.minLevel = 0;
  amrConfig.maxLevel = 1;
  amrConfig.interval = 1;
  amrConfig.adaptInitialCondition = false;
  amrConfig.dynamicLoadBalancing = true;
  auto stageHook = std::make_shared<CountingStageHook2D>();
  dgsem::DistributedAdaptiveDGSolver2D distributedSolver(
      rootMesh, std::move(spatial), amrConfig,
      dgsem::DistributedAdaptiveTimeScheme2D::kSSPRK54,
      mpi.communicator(), stageHook, parabolic);

  dgsem::QuadForest2D forest(2);
  forest.refineUnbalanced(dgsem::CellId2D::root(0));
  dgsem::AdaptiveField2D globalConstant(
      4, reference.numNodes(), forest);
  const Eigen::Vector4d constant =
      equation->primitiveToConservative(1.0, 0.2, -0.05, 1.0);
  for (int variable = 0; variable < 4; ++variable) {
    globalConstant.var(variable).setConstant(constant(variable));
  }
  dgsem::DistributedAdaptiveAMRState2D state =
      distributedSolver.createInitialState(
          std::move(forest), globalConstant);

  const std::vector<double> localTimeSteps =
      dgsem::estimateNavierStokesLTSLocalTimeSteps2D(
          distributedSolver, state, 0.05);
  double localMinimum = std::numeric_limits<double>::infinity();
  double localMaximum = 0.0;
  for (double timeStep : localTimeSteps) {
    localMinimum = std::min(localMinimum, timeStep);
    localMaximum = std::max(localMaximum, timeStep);
  }
  const double globalMinimum =
      dgsem::mpiAllReduceMin(localMinimum, mpi.communicator());
  const double globalMaximum =
      dgsem::mpiAllReduceMax(localMaximum, mpi.communicator());
  require(globalMinimum > 0.0 && globalMaximum > globalMinimum,
          "Explicit LTS should retain different time steps on coarse and "
          "refined elements.");

  dgsem::ExplicitLTSOptions2D options;
  options.cfl = 0.005;
  options.stateIsAdmissible =
      [equation](const Eigen::VectorXd& value) {
        try {
          return equation->density(value) > 1.0e-12 &&
                 equation->pressure(value) > 1.0e-12;
        } catch (const std::exception&) {
          return false;
        }
      };

  const dgsem::Field2D original = state.localSolution();
  options.scheme = dgsem::ExplicitLTSScheme2D::kForwardEuler;
  dgsem::DistributedAdaptiveNavierStokesExplicitLTSSteadySolver2D
      forwardEuler(distributedSolver, options);
  stageHook->reset();
  const dgsem::ExplicitLTSIterationResult2D forwardConstant =
      forwardEuler.iterate(state, 0.0, 1);
  const double forwardConstantDifference = dgsem::mpiAllReduceMax(
      maximumAbsoluteValue(state.localSolution() - original),
      mpi.communicator());
  require(forwardConstantDifference < 2.0e-12,
          "Forward Euler LTS should preserve a constant periodic state.");
  require(forwardConstant.rhsEvaluations == 1 &&
              forwardConstant.backtracks == 0 &&
              stageHook->applications() == 1,
          "Forward Euler LTS should use one RHS and one stage hook.");

  state.localSolution() = original;
  options.scheme = dgsem::ExplicitLTSScheme2D::kSSPRK3;
  dgsem::DistributedAdaptiveNavierStokesExplicitLTSSteadySolver2D
      ssprk3(distributedSolver, options);
  stageHook->reset();
  const dgsem::ExplicitLTSIterationResult2D ssprkConstant =
      ssprk3.iterate(state, 0.0, 2);
  const double ssprkConstantDifference = dgsem::mpiAllReduceMax(
      maximumAbsoluteValue(state.localSolution() - original),
      mpi.communicator());
  require(ssprkConstantDifference < 2.0e-12,
          "SSPRK3 LTS should preserve a constant periodic state.");
  require(ssprkConstant.rhsEvaluations == 3 &&
              ssprkConstant.backtracks == 0 &&
              stageHook->applications() == 3,
          "SSPRK3 LTS should use three RHS evaluations and stage hooks.");

  const dgsem::ElementGeometryCache2D& geometry =
      state.localMesh().ownedGeometry();
  for (int element = 0; element < state.localSolution().numElements();
       ++element) {
    for (int node = 0;
         node < state.localSolution().numNodesPerElement(); ++node) {
      const double x = geometry.x(node, element);
      const double y = geometry.y(node, element);
      const Eigen::Vector4d value =
          equation->primitiveToConservative(
              1.0 + 0.005 * std::sin(1.2 * x) * std::cos(0.7 * y),
              0.2, -0.05,
              1.0 + 0.005 * std::cos(0.8 * x - 0.3 * y));
      for (int variable = 0; variable < 4; ++variable) {
        state.localSolution().var(variable)(node, element) =
            value(variable);
      }
    }
  }
  const dgsem::Field2D perturbed = state.localSolution();

  forwardEuler.setCfl(0.001);
  const dgsem::ExplicitLTSIterationResult2D forwardPerturbed =
      forwardEuler.iterate(state, 0.0, 3);
  const double forwardChange = dgsem::mpiAllReduceMax(
      maximumAbsoluteValue(state.localSolution() - perturbed),
      mpi.communicator());
  require(forwardPerturbed.rhsEvaluations == 1 && forwardChange > 0.0 &&
              locallyAdmissible(*equation, state.localSolution()),
          "A small-CFL Forward Euler LTS step should update to an "
          "admissible state.");

  state.localSolution() = perturbed;
  ssprk3.setCfl(0.001);
  const dgsem::ExplicitLTSIterationResult2D ssprkPerturbed =
      ssprk3.iterate(state, 0.0, 4);
  const double ssprkChange = dgsem::mpiAllReduceMax(
      maximumAbsoluteValue(state.localSolution() - perturbed),
      mpi.communicator());
  require(ssprkPerturbed.rhsEvaluations == 3 && ssprkChange > 0.0 &&
              locallyAdmissible(*equation, state.localSolution()),
          "A small-CFL SSPRK3 LTS step should update to an admissible "
          "state.");
  return 0;
}
