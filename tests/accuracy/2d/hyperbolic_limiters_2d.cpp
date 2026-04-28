#include "tests/common/test_utils_2d.hpp"

#include "dgsem/hyperbolic_limiters_2d.hpp"

#include <memory>

namespace {

double maxAbs(const dgsem::Field2D& field, int var = 0) {
  return field.var(var).cwiseAbs().maxCoeff();
}

Eigen::Vector4d nodalState(const dgsem::Field2D& state, int node, int element) {
  Eigen::Vector4d conservativeState = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    conservativeState(variable) = state.var(variable)(node, element);
  }
  return conservativeState;
}

}  // namespace

int main() {
  using dgsem::test::require;

  {
    const dgsem::OrthonormalLegendre2D reference(3);
    auto mesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
        0.0, 1.0, 0.0, 1.0, 2, 2, reference);
    auto equation =
        std::make_shared<dgsem::LinearAdvectionEquation2D>(Eigen::Vector2d(1.0, 0.0));
    auto flux = std::make_shared<dgsem::RusanovFlux2D>();
    auto boundary = std::make_shared<dgsem::PeriodicHyperbolicBoundary2D>();
    dgsem::DGSpatialOperator2D spatial(reference, mesh, equation, flux, boundary);

    dgsem::Field2D state(1, spatial.numNodesPerElement(), spatial.numElements());
    state.setZero();
    state.var(0).col(0) = reference.rNodes() + 0.5 * reference.sNodes();

    dgsem::TVBMinmodLimiter2D limiter(0.0);
    limiter.apply(spatial, state);

    require(maxAbs(state) < 1.0e-12,
            "TVBMinmodLimiter2D should remove unsupported slopes when neighbor jumps vanish.");
  }

  {
    constexpr double gamma = 1.4;
    const dgsem::OrthonormalLegendre2D reference(1);
    auto mesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
        0.0, 1.0, 0.0, 1.0, 1, 1, reference);
    auto equation = std::make_shared<dgsem::EulerEquation2D>(gamma);
    auto flux = std::make_shared<dgsem::RusanovFlux2D>();
    auto boundary = std::make_shared<dgsem::PeriodicHyperbolicBoundary2D>();
    dgsem::DGSpatialOperator2D spatial(reference, mesh, equation, flux, boundary);

    dgsem::Field2D state(4, spatial.numNodesPerElement(), spatial.numElements());
    const Eigen::Vector4d baseState =
        equation->primitiveToConservative(1.0, 0.0, 0.0, 1.0);
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      for (int variable = 0; variable < 4; ++variable) {
        state.var(variable)(node, 0) = baseState(variable);
      }
    }

    const Eigen::Vector4d badState(0.05, 0.5, 0.0, 0.05);
    for (int variable = 0; variable < 4; ++variable) {
      state.var(variable)(0, 0) = badState(variable);
    }

    dgsem::EulerPositivityPreservingHook2D positivityHook(1.0e-12, 1.0e-12);
    positivityHook.apply(spatial, state);

    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservativeState = nodalState(state, node, 0);
      require(equation->density(conservativeState) >= positivityHook.densityFloor(),
              "EulerPositivityPreservingHook2D should enforce positive density.");
      require(equation->pressure(conservativeState) >= positivityHook.pressureFloor(),
              "EulerPositivityPreservingHook2D should enforce positive pressure.");
    }
  }

  return 0;
}
