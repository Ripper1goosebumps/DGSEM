#include "tests/common/test_utils_2d.hpp"

#include "dgsem/shock_indicator_2d.hpp"
#include "dgsem2d.hpp"

#include <cmath>
#include <memory>

namespace {

Eigen::Vector4d nodalState(const dgsem::Field2D& field, int node, int element) {
  Eigen::Vector4d state = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    state(variable) = field.var(variable)(node, element);
  }
  return state;
}

}  // namespace

int main() {
  using dgsem::test::require;

  constexpr double gamma = 1.4;
  const dgsem::OrthonormalLegendre2D reference(3);
  auto mesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      0.0, 1.0, 0.0, 1.0, 2, 2, reference);
  const dgsem::EulerEquation2D equation(gamma);

  dgsem::Field2D constantState(4, reference.numNodes(), mesh->numElements());
  const Eigen::Vector4d baseState =
      equation.primitiveToConservative(1.0, 0.0, 0.0, 1.0);
  for (int element = 0; element < mesh->numElements(); ++element) {
    for (int node = 0; node < reference.numNodes(); ++node) {
      for (int variable = 0; variable < 4; ++variable) {
        constantState.var(variable)(node, element) = baseState(variable);
      }
    }
  }

  dgsem::HennemannGassnerShockIndicator2D indicatorNoSmooth(
      0.5, 0.001, false,
      dgsem::HennemannGassnerVariable2D::kDensityPressure);
  const Eigen::VectorXd constantAlpha =
      indicatorNoSmooth.computeAlpha(reference, *mesh, equation, constantState);

  require(constantAlpha.maxCoeff() < 1.0e-12,
          "HG indicator should remain inactive for a constant Euler state.");

  dgsem::Field2D oscillatoryState = constantState;
  const int highestMode = reference.numNodes() - 1;
  for (int node = 0; node < reference.numNodes(); ++node) {
    const double density =
        1.0 + 0.2 * reference.vandermonde()(node, highestMode);
    const Eigen::Vector4d conservative =
        equation.primitiveToConservative(density, 0.0, 0.0, 1.0);
    for (int variable = 0; variable < 4; ++variable) {
      oscillatoryState.var(variable)(node, 0) = conservative(variable);
    }
    require(equation.density(nodalState(oscillatoryState, node, 0)) > 0.0,
            "HG indicator test state should stay positive.");
  }

  const Eigen::VectorXd alpha =
      indicatorNoSmooth.computeAlpha(reference, *mesh, equation, oscillatoryState);
  require(alpha(0) > 0.0,
          "HG indicator should detect high-modal energy in the perturbed element.");
  require(alpha.tail(alpha.size() - 1).maxCoeff() < 1.0e-12,
          "HG indicator without smoothing should not mark constant neighbors.");

  dgsem::HennemannGassnerShockIndicator2D indicatorSmooth(
      0.5, 0.001, true,
      dgsem::HennemannGassnerVariable2D::kDensityPressure);
  const Eigen::VectorXd smoothedAlpha =
      indicatorSmooth.computeAlpha(reference, *mesh, equation, oscillatoryState);
  const auto stats = indicatorSmooth.summarize(smoothedAlpha);
  require(stats.activeElements >= 3,
          "HG indicator smoothing should activate face-neighbor elements.");

  auto highOrderVolumeIntegral =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
          std::make_shared<dgsem::EulerRanochaFlux2D>());
  auto lowOrderFlux = std::make_shared<dgsem::RusanovFlux2D>();
  dgsem::VolumeIntegralShockCapturingHG2D hgVolumeIntegral(
      indicatorSmooth, highOrderVolumeIntegral, lowOrderFlux);
  const dgsem::Field2D rhs =
      hgVolumeIntegral.computeVolumeRHS(reference, *mesh, equation, oscillatoryState);

  for (int variable = 0; variable < rhs.numVars(); ++variable) {
    require(rhs.var(variable).allFinite(),
            "VolumeIntegralShockCapturingHG2D should return finite RHS values.");
  }

  return 0;
}
