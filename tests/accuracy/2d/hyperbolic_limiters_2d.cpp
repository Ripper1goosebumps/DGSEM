#include "tests/common/test_utils_2d.hpp"

#include "dgsem/hyperbolic_limiters_2d.hpp"

#include <memory>
#include <vector>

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

std::shared_ptr<dgsem::UnstructuredQuadMesh2D> makeDistortedQuadMesh(
    const dgsem::OrthonormalLegendre2D& reference) {
  const std::vector<dgsem::MeshPoint2D> points = {
      {0.0, 0.0}, {1.0, 0.15}, {2.0, -0.05},
      {0.15, 0.9}, {1.1, 1.2}, {2.1, 0.95}};
  const std::vector<dgsem::QuadElementNodes2D> elements = {
      {0, 1, 4, 3},
      {1, 2, 5, 4},
  };
  const std::vector<dgsem::QuadBoundaryEdge2D> boundaryEdges = {
      {0, 1, "farfield"},
      {1, 2, "farfield"},
      {2, 5, "farfield"},
      {5, 4, "farfield"},
      {4, 3, "farfield"},
      {3, 0, "farfield"},
  };

  return std::make_shared<dgsem::UnstructuredQuadMesh2D>(
      points, elements, boundaryEdges, reference);
}

double cellAverage(const dgsem::DGSpatialOperator2D& spatial, const dgsem::Field2D& state,
                   int element, int variable) {
  const Eigen::ArrayXd weightedMeasure =
      spatial.reference().weights().array() *
      spatial.mesh().jacobians().col(element).array();
  return (weightedMeasure * state.var(variable).col(element).array()).sum() /
         weightedMeasure.sum();
}

}  // namespace

int main() {
  using dgsem::test::require;

  {
    const dgsem::OrthonormalLegendre2D reference(3);
    auto mesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
        0.0, 1.0, 0.0, 1.0, 2, 2, reference,
        dgsem::CartesianPeriodicFaces2D{true, true});
    auto equation =
        std::make_shared<dgsem::LinearAdvectionEquation2D>(Eigen::Vector2d(1.0, 0.0));
    auto flux = std::make_shared<dgsem::RusanovFlux2D>();
    auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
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
    const dgsem::OrthonormalLegendre2D reference(3);
    auto mesh = makeDistortedQuadMesh(reference);
    auto equation =
        std::make_shared<dgsem::LinearAdvectionEquation2D>(Eigen::Vector2d(1.0, 0.25));
    auto flux = std::make_shared<dgsem::RusanovFlux2D>();
    auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    dgsem::DGSpatialOperator2D spatial(reference, mesh, equation, flux, boundary);

    require(mesh->sx().cwiseAbs().maxCoeff() > 1.0e-8 ||
                mesh->ry().cwiseAbs().maxCoeff() > 1.0e-8,
            "Distorted limiter regression mesh should exercise non-Cartesian metrics.");

    dgsem::Field2D state(1, spatial.numNodesPerElement(), spatial.numElements());
    state.setZero();
    state.var(0).col(0) =
        spatial.physicalNodesX().col(0) + 0.5 * spatial.physicalNodesY().col(0);
    state.var(0).col(0).array() -= cellAverage(spatial, state, 0, 0);

    dgsem::TVBMinmodLimiter2D limiter(0.0);
    limiter.apply(spatial, state);

    require(maxAbs(state) < 1.0e-12,
            "TVBMinmodLimiter2D should limit unsupported slopes on distorted quads.");
  }

  {
    constexpr double gamma = 1.4;
    const dgsem::OrthonormalLegendre2D reference(1);
    auto mesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
        0.0, 1.0, 0.0, 1.0, 1, 1, reference,
        dgsem::CartesianPeriodicFaces2D{true, true});
    auto equation = std::make_shared<dgsem::EulerEquation2D>(gamma);
    auto flux = std::make_shared<dgsem::RusanovFlux2D>();
    auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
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
