#include "dgsem/indicators/2d/amr_indicator_2d.hpp"

#include "dgsem/core/2d/quad/cartesian_quad_mesh_2d.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void requireNear(double actual, double expected, double tolerance,
                 const char* message) {
  if (std::abs(actual - expected) > tolerance) {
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

struct IndicatorFixture {
  explicit IndicatorFixture(int degree = 3)
      : reference(degree),
        rootMesh(0.0, 1.0, 0.0, 1.0, 1, 1, reference),
        equation(1.4),
        transaction(rootMesh, reference, config()) {}

  static dgsem::AMRConfig2D config() {
    dgsem::AMRConfig2D result;
    result.minLevel = 0;
    result.maxLevel = 1;
    return result;
  }

  template <typename Initializer>
  dgsem::AdaptiveAMRState2D makeState(Initializer&& initializer) const {
    dgsem::QuadForest2D forest(1);
    dgsem::AdaptiveField2D solution(4, reference.numNodes(), forest);
    dgsem::AdaptiveAMRState2D state = transaction.createInitialState(
        forest, std::move(solution));
    for (int element = 0; element < state.solution().numElements();
         ++element) {
      for (int node = 0;
           node < state.solution().numNodesPerElement(); ++node) {
        const double x = state.geometry().elements().x(node, element);
        const double y = state.geometry().elements().y(node, element);
        const Eigen::Vector4d value = initializer(x, y);
        for (int variable = 0; variable < 4; ++variable) {
          state.solution().var(variable)(node, element) = value(variable);
        }
      }
    }
    return state;
  }

  dgsem::OrthonormalLegendre2D reference;
  dgsem::CartesianQuadMesh2D rootMesh;
  dgsem::EulerEquation2D equation;
  dgsem::AMRTransaction2D transaction;
};

void testEulerLoehnerVariablesAndDensityCompatibility() {
  IndicatorFixture fixture;
  dgsem::AdaptiveAMRState2D densityState = fixture.makeState(
      [&](double x, double) {
        return fixture.equation.primitiveToConservative(
            1.0 + 0.2 * x * x, 0.0, 0.0, 1.0);
      });

  const dgsem::LoehnerEulerAMRIndicator2D density(
      fixture.reference, fixture.equation,
      dgsem::EulerAMRIndicatorVariable2D::kDensity);
  const dgsem::LoehnerEulerAMRIndicator2D pressure(
      fixture.reference, fixture.equation,
      dgsem::EulerAMRIndicatorVariable2D::kPressure);
  const dgsem::LoehnerEulerAMRIndicator2D densityPressure(
      fixture.reference, fixture.equation,
      dgsem::EulerAMRIndicatorVariable2D::kDensityPressure);
  const dgsem::LoehnerEulerAMRIndicator2D entropy(
      fixture.reference, fixture.equation,
      dgsem::EulerAMRIndicatorVariable2D::kEntropy);

  const double densityValue = density.indicatorValues(densityState)(0);
  require(densityValue > 0.0,
          "Loehner density must detect a quadratic density field.");
  requireNear(pressure.indicatorValues(densityState)(0), 0.0, 2.0e-15,
              "Loehner pressure must ignore density-only variation.");
  requireNear(densityPressure.indicatorValues(densityState)(0),
              densityValue, 2.0e-15,
              "rho*p must reduce to density when pressure is one.");
  require(entropy.indicatorValues(densityState)(0) > 0.0,
          "Loehner entropy must detect non-isentropic density variation.");

  const dgsem::LoehnerDensityIndicator2D legacyDensity;
  requireNear(legacyDensity.computeAdaptive(
                  fixture.reference, densityState.solution())(0),
              densityValue, 0.0,
              "Generic and compatibility density indicators must agree.");

  dgsem::AdaptiveAMRState2D pressureState = fixture.makeState(
      [&](double, double y) {
        return fixture.equation.primitiveToConservative(
            1.0, 0.0, 0.0, 1.0 + 0.3 * y * y);
      });
  requireNear(density.indicatorValues(pressureState)(0), 0.0, 0.0,
              "Loehner density must ignore pressure-only variation.");
  require(pressure.indicatorValues(pressureState)(0) > 0.0,
          "Loehner pressure must detect pressure variation.");
}

void testVorticityUsesPhysicalDGGradient() {
  IndicatorFixture fixture(4);
  dgsem::AdaptiveAMRState2D state = fixture.makeState(
      [&](double x, double) {
        return fixture.equation.primitiveToConservative(
            1.0, 0.0, x * x * x, 1.0);
      });
  const dgsem::LoehnerEulerAMRIndicator2D vorticity(
      fixture.reference, fixture.equation,
      dgsem::EulerAMRIndicatorVariable2D::kVorticity);
  const Eigen::MatrixXd nodalVorticity =
      vorticity.scalarNodalValues(state);
  double maximumError = 0.0;
  for (int node = 0; node < fixture.reference.numNodes(); ++node) {
    const double x = state.geometry().elements().x(node, 0);
    maximumError = std::max(
        maximumError,
        std::abs(nodalVorticity(node, 0) - 3.0 * x * x));
  }
  require(maximumError < 2.0e-13,
          "Vorticity indicator must use physical DG metric derivatives.");
  require(vorticity.indicatorValues(state)(0) > 0.0,
          "Loehner vorticity must detect curved vorticity profiles.");
}

void testTrixiNavierStokesVelocityVariables() {
  IndicatorFixture fixture(4);
  dgsem::AdaptiveAMRState2D state = fixture.makeState(
      [&](double x, double y) {
        return fixture.equation.primitiveToConservative(
            1.0, 0.25 + 0.4 * x * x,
            -0.1 + 0.2 * y * y, 1.0);
      });
  const dgsem::LoehnerEulerAMRIndicator2D velocityX(
      fixture.reference, fixture.equation,
      dgsem::EulerAMRIndicatorVariable2D::kVelocityX);
  const dgsem::LoehnerEulerAMRIndicator2D velocityMagnitude(
      fixture.reference, fixture.equation,
      dgsem::EulerAMRIndicatorVariable2D::kVelocityMagnitude);
  const Eigen::MatrixXd velocityXValues =
      velocityX.scalarNodalValues(state);
  const Eigen::MatrixXd velocityMagnitudeValues =
      velocityMagnitude.scalarNodalValues(state);
  double maximumError = 0.0;
  for (int node = 0; node < fixture.reference.numNodes(); ++node) {
    const double x = state.geometry().elements().x(node, 0);
    const double y = state.geometry().elements().y(node, 0);
    const double u = 0.25 + 0.4 * x * x;
    const double v = -0.1 + 0.2 * y * y;
    maximumError = std::max(
        maximumError,
        std::abs(velocityXValues(node, 0) - u));
    maximumError = std::max(
        maximumError,
        std::abs(velocityMagnitudeValues(node, 0) -
                 std::hypot(u, v)));
  }
  require(maximumError < 2.0e-15,
          "Trixi Navier-Stokes velocity indicators extracted the wrong "
          "primitive scalar.");
  require(velocityX.indicatorValues(state)(0) > 0.0 &&
              velocityMagnitude.indicatorValues(state)(0) > 0.0,
          "Trixi Navier-Stokes velocity indicators must detect curved "
          "velocity profiles.");
  require(
      dgsem::eulerAMRIndicatorVariableName(
          dgsem::EulerAMRIndicatorVariable2D::kVelocityX) ==
              "velocity_x" &&
          dgsem::eulerAMRIndicatorVariableName(
              dgsem::EulerAMRIndicatorVariable2D::kVelocityMagnitude) ==
              "velocity_magnitude",
      "Navier-Stokes velocity indicator names are unstable.");
}

void testHGAdapterAndIndicatorCombinations() {
  IndicatorFixture fixture;
  dgsem::AdaptiveAMRState2D state = fixture.makeState(
      [&](double x, double y) {
        return fixture.equation.primitiveToConservative(
            1.0 + 0.1 * x * x * y, 0.0, 0.0, 1.0);
      });
  const dgsem::HennemannGassnerAMRIndicator2D hg(
      fixture.reference, fixture.equation,
      dgsem::HennemannGassnerShockIndicator2D(
          0.5, 0.001, true,
          dgsem::HennemannGassnerVariable2D::kDensityPressure));
  const Eigen::VectorXd hgValues = hg.indicatorValues(state);
  require(hgValues.size() == 1 && hgValues(0) >= 0.0 &&
              hgValues(0) <= 0.5,
          "HG AMR adapter must preserve the native HG value range.");

  const auto first = [](const dgsem::AdaptiveAMRState2D& current,
                        double time, std::size_t steps) {
    require(time == 0.25 && steps == 7,
            "Composite indicator must forward callback context.");
    return Eigen::VectorXd::Constant(
        current.solution().numElements(), 0.2);
  };
  const auto second = [](const dgsem::AdaptiveAMRState2D& current,
                         double, std::size_t) {
    return Eigen::VectorXd::Constant(
        current.solution().numElements(), 0.6);
  };
  const std::vector<dgsem::AdaptiveAMRIndicatorTerm2D> terms{
      {"first", first, 1.0}, {"second", second, 3.0}};
  const dgsem::CompositeAMRIndicator2D maximum(
      terms, dgsem::AdaptiveAMRIndicatorCombination2D::kMaximum);
  const dgsem::CompositeAMRIndicator2D weighted(
      terms,
      dgsem::AdaptiveAMRIndicatorCombination2D::kWeightedAverage);
  requireNear(maximum(state, 0.25, 7)(0), 0.6, 0.0,
              "Maximum AMR indicator combination mismatch.");
  requireNear(weighted(state, 0.25, 7)(0), 0.5, 1.0e-15,
              "Weighted AMR indicator combination mismatch.");

  dgsem::ThreeLevelAMRControllerConfig2D levelConfig;
  levelConfig.baseLevel = 0;
  levelConfig.mediumLevel = 0;
  levelConfig.maximumLevel = 1;
  levelConfig.maximumThreshold = 0.55;
  const dgsem::IndicatorAMRController2D controller(maximum, levelConfig);
  require(controller(state, 0.25, 7) ==
              std::vector<dgsem::AMRDecision>{
                  dgsem::AMRDecision::kRefine},
          "Composite indicator must drive the generic AMR controller.");

  requireThrows<std::invalid_argument>(
      [&] {
        (void)dgsem::CompositeAMRIndicator2D(
            {{"invalid",
              [](const dgsem::AdaptiveAMRState2D& current, double,
                 std::size_t) {
                return Eigen::VectorXd::Constant(
                    current.solution().numElements(), -1.0);
              },
              1.0}},
            dgsem::AdaptiveAMRIndicatorCombination2D::kWeightedAverage)
            (state, 0.0, 0);
      },
      "Composite indicator must reject negative component values.");
}

}  // namespace

int main() {
  testEulerLoehnerVariablesAndDensityCompatibility();
  testVorticityUsesPhysicalDGGradient();
  testTrixiNavierStokesVelocityVariables();
  testHGAdapterAndIndicatorCombinations();
  return 0;
}
