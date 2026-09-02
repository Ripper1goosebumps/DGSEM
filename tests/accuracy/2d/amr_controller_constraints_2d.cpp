#include "dgsem/core/2d/amr/amr_controller_constraints_2d.hpp"

#include "dgsem/core/2d/quad/cartesian_quad_mesh_2d.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <typename Exception, typename Function>
void requireThrows(Function&& function, const char* message) {
  bool caught = false;
  try {
    function();
  } catch (const Exception&) {
    caught = true;
  }
  require(caught, message);
}

struct ConstraintFixture {
  ConstraintFixture()
      : reference(2),
        rootMesh(0.0, 3.0, 0.0, 1.0, 3, 1, reference),
        transaction(rootMesh, reference, config()) {}

  static dgsem::AMRConfig2D config() {
    dgsem::AMRConfig2D result;
    result.minLevel = 0;
    result.maxLevel = 2;
    return result;
  }

  dgsem::AdaptiveAMRState2D makeState(int uniformLevel = 0) const {
    dgsem::QuadForest2D forest(3);
    if (uniformLevel > 0) {
      forest.refineUniformly(uniformLevel);
    }
    dgsem::AdaptiveField2D solution(
        1, reference.numNodes(), forest);
    solution.var(0).setConstant(1.0);
    return transaction.createInitialState(
        forest, std::move(solution));
  }

  dgsem::OrthonormalLegendre2D reference;
  dgsem::CartesianQuadMesh2D rootMesh;
  dgsem::AMRTransaction2D transaction;
};

dgsem::AMRDecisionControllerFunction2D constantController(
    dgsem::AMRDecision decision) {
  return [decision](const dgsem::AdaptiveAMRState2D& state, double,
                    std::size_t) {
    return std::vector<dgsem::AMRDecision>(
        static_cast<std::size_t>(state.solution().numElements()),
        decision);
  };
}

std::size_t countDecision(const std::vector<dgsem::AMRDecision>& decisions,
                          dgsem::AMRDecision target) {
  return static_cast<std::size_t>(
      std::count(decisions.begin(), decisions.end(), target));
}

void testAxisAlignedRegionBoundsAndTimeWindow() {
  ConstraintFixture fixture;
  dgsem::AdaptiveAMRState2D state = fixture.makeState();
  const dgsem::AxisAlignedAMRRegionConstraint2D region(
      -0.1, 0.9, -0.1, 1.1,
      dgsem::AMRLevelConstraint2D{1, std::nullopt, false},
      dgsem::AMRConstraintTimeWindow2D{0.25, 0.75});
  const dgsem::ConstrainedAMRController2D controller(
      constantController(dgsem::AMRDecision::kKeep), {region});

  const std::vector<dgsem::AMRDecision> active =
      controller(state, 0.5, 4);
  require(active ==
              std::vector<dgsem::AMRDecision>{
                  dgsem::AMRDecision::kRefine,
                  dgsem::AMRDecision::kKeep,
                  dgsem::AMRDecision::kKeep},
          "Active physical region must enforce its minimum level.");
  require(countDecision(controller(state, 0.75, 5),
                        dgsem::AMRDecision::kKeep) == 3,
          "Region constraint must deactivate at the end of its time window.");

  const dgsem::AMRStepResult2D result =
      fixture.transaction.adapt(state, active);
  require(result.meshChanged() && state.forest().numLeaves() == 6,
          "Regional minimum-level decisions must drive a real AMR "
          "transaction.");
}

void testRegionalMaximumAndRootNoCoarsen() {
  ConstraintFixture fixture;
  dgsem::AdaptiveAMRState2D state = fixture.makeState(1);
  const dgsem::AxisAlignedAMRRegionConstraint2D regionalMaximum(
      -0.1, 0.9, -0.1, 1.1,
      dgsem::AMRLevelConstraint2D{std::nullopt, 0, false});
  const dgsem::RootCellAMRConstraint2D rootNoCoarsen(
      {1}, dgsem::AMRLevelConstraint2D{
               std::nullopt, std::nullopt, true});
  const dgsem::ConstrainedAMRController2D maximumController(
      constantController(dgsem::AMRDecision::kRefine),
      {regionalMaximum});
  const std::vector<dgsem::AMRDecision> maximumDecisions =
      maximumController(state, 0.0, 0);

  std::size_t rootZeroCoarsen = 0;
  std::size_t rootOneRefine = 0;
  std::size_t rootTwoRefine = 0;
  for (int element = 0; element < state.solution().numElements(); ++element) {
    const auto root = state.solution().layout().cell(element).rootId();
    const dgsem::AMRDecision decision =
        maximumDecisions[static_cast<std::size_t>(element)];
    rootZeroCoarsen += root == 0 &&
                       decision == dgsem::AMRDecision::kCoarsen;
    rootOneRefine += root == 1 &&
                     decision == dgsem::AMRDecision::kRefine;
    rootTwoRefine += root == 2 &&
                     decision == dgsem::AMRDecision::kRefine;
  }
  require(rootZeroCoarsen == 4 && rootOneRefine == 4 &&
              rootTwoRefine == 4,
          "A regional maximum must override only selected elements.");

  const dgsem::ConstrainedAMRController2D noCoarsenController(
      constantController(dgsem::AMRDecision::kCoarsen),
      {rootNoCoarsen});
  const std::vector<dgsem::AMRDecision> noCoarsenDecisions =
      noCoarsenController(state, 0.0, 0);
  std::size_t rootOneKeep = 0;
  std::size_t otherCoarsen = 0;
  for (int element = 0; element < state.solution().numElements(); ++element) {
    const auto root = state.solution().layout().cell(element).rootId();
    const dgsem::AMRDecision decision =
        noCoarsenDecisions[static_cast<std::size_t>(element)];
    rootOneKeep += root == 1 && decision == dgsem::AMRDecision::kKeep;
    otherCoarsen += root != 1 &&
                    decision == dgsem::AMRDecision::kCoarsen;
  }
  require(rootOneKeep == 4 && otherCoarsen == 8,
          "Root no-coarsen rule must suppress only selected coarsening "
          "requests.");
}

void testBoundaryNeighborLayers() {
  ConstraintFixture fixture;
  dgsem::AdaptiveAMRState2D state = fixture.makeState();
  const dgsem::BoundaryLayerMinimumLevelConstraint2D leftBoundary(
      1, {"left"}, 1);
  const dgsem::ConstrainedAMRController2D controller(
      constantController(dgsem::AMRDecision::kKeep), {leftBoundary});
  const std::vector<dgsem::AMRDecision> decisions =
      controller(state, 0.0, 0);
  require(decisions ==
              std::vector<dgsem::AMRDecision>{
                  dgsem::AMRDecision::kRefine,
                  dgsem::AMRDecision::kRefine,
                  dgsem::AMRDecision::kKeep},
          "One boundary-neighbor layer must include exactly the adjacent "
          "root element.");
}

void testScheduledControllerSwitchesParametersByTime() {
  ConstraintFixture fixture;
  dgsem::AdaptiveAMRState2D state = fixture.makeState();
  const dgsem::ScheduledAMRController2D scheduled({
      {0.0, constantController(dgsem::AMRDecision::kKeep)},
      {0.5, constantController(dgsem::AMRDecision::kRefine)},
      {1.0, constantController(dgsem::AMRDecision::kCoarsen)},
  });
  require(scheduled.phaseIndex(0.49) == 0 &&
              scheduled.phaseIndex(0.5) == 1 &&
              scheduled.phaseIndex(1.5) == 2,
          "Scheduled controller phase boundaries mismatch.");
  require(countDecision(scheduled(state, 0.75, 8),
                        dgsem::AMRDecision::kRefine) == 3,
          "Scheduled controller must select the active parameter set.");
  requireThrows<std::out_of_range>(
      [&] { (void)scheduled(state, -0.1, 0); },
      "Scheduled controller must reject times before its first phase.");
}

void testConstraintValidationAndConflictDetection() {
  requireThrows<std::invalid_argument>(
      [] {
        dgsem::AMRLevelConstraint2D constraint;
        constraint.minimumLevel = 2;
        constraint.maximumLevel = 1;
        constraint.validate();
      },
      "Contradictory AMR level bounds must be rejected.");

  ConstraintFixture fixture;
  dgsem::AdaptiveAMRState2D state = fixture.makeState(1);
  const dgsem::RootCellAMRConstraint2D conflicting(
      {0}, dgsem::AMRLevelConstraint2D{
               std::nullopt, 0, true});
  const dgsem::ConstrainedAMRController2D controller(
      constantController(dgsem::AMRDecision::kKeep), {conflicting});
  requireThrows<std::invalid_argument>(
      [&] { (void)controller(state, 0.0, 0); },
      "A forced regional coarsen/no-coarsen conflict must be diagnosed.");
}

}  // namespace

int main() {
  testAxisAlignedRegionBoundsAndTimeWindow();
  testRegionalMaximumAndRootNoCoarsen();
  testBoundaryNeighborLayers();
  testScheduledControllerSwitchesParametersByTime();
  testConstraintValidationAndConflictDetection();
  return 0;
}
