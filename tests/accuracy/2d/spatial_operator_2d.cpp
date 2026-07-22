#include "tests/common/test_utils_2d.hpp"

#include <cmath>
#include <filesystem>
#include <memory>
#include <set>
#include <utility>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

Eigen::ArrayXXd exactRhs(const Eigen::MatrixXd& x, const Eigen::MatrixXd& y,
                         const Eigen::Vector2d& velocity) {
  const Eigen::ArrayXXd xx = x.array();
  const Eigen::ArrayXXd yy = y.array();
  const Eigen::ArrayXXd sinX = (2.0 * kPi * xx).sin();
  const Eigen::ArrayXXd cosX = (2.0 * kPi * xx).cos();
  const Eigen::ArrayXXd sinY = (2.0 * kPi * yy).sin();
  const Eigen::ArrayXXd cosY = (2.0 * kPi * yy).cos();
  return -2.0 * kPi * velocity(0) * cosX * cosY +
         2.0 * kPi * velocity(1) * sinX * sinY;
}

double weightedL2Error(const dgsem::CartesianQuadMesh2D& mesh,
                       const dgsem::OrthonormalLegendre2D& reference,
                       const Eigen::ArrayXXd& error) {
  double sum = 0.0;
  for (int e = 0; e < mesh.numElements(); ++e) {
    for (int i = 0; i < mesh.numNodesPerElement(); ++i) {
      sum += reference.weights()(i) * mesh.jacobians()(i, e) *
             error(i, e) * error(i, e);
    }
  }
  return std::sqrt(sum);
}

class CopyBoundary2D final : public dgsem::HyperbolicBoundaryCondition2D {
 public:
  std::string name() const override { return "CopyBoundary2D"; }

  void validateForEquation(const dgsem::HyperbolicEquation2D& equation) const override {
    if (equation.numVars() < 1) {
      throw std::invalid_argument("CopyBoundary2D requires at least one variable.");
    }
  }

  Eigen::VectorXd exteriorState(const dgsem::HyperbolicEquation2D& equation,
                                const dgsem::HyperbolicFaceGeometry2D& faceGeometry,
                                const Eigen::VectorXd& interiorState,
                                double time) const override {
    (void)equation;
    (void)faceGeometry;
    (void)time;
    return interiorState;
  }
};

std::shared_ptr<dgsem::UnstructuredQuadMesh2D> makeUnstructuredQuadMesh(
    const dgsem::OrthonormalLegendre2D& reference) {
  const std::vector<dgsem::MeshPoint2D> points = {
      {0.00, 0.00}, {1.15, 0.08}, {2.25, 0.00},
      {0.12, 0.88}, {1.05, 1.05}, {2.08, 0.82},
      {0.00, 1.78}, {1.02, 1.92}, {2.22, 1.70},
  };
  const std::vector<dgsem::QuadElementNodes2D> elements = {
      {0, 1, 4, 3},
      {1, 2, 5, 4},
      {3, 4, 7, 6},
      {4, 5, 8, 7},
  };
  const std::vector<dgsem::QuadBoundaryEdge2D> boundaryEdges = {
      {0, 1, "copy"},
      {1, 2, "copy"},
      {2, 5, "copy"},
      {5, 8, "copy"},
      {8, 7, "copy"},
      {7, 6, "copy"},
      {6, 3, "copy"},
      {3, 0, "copy"},
  };
  return std::make_shared<dgsem::UnstructuredQuadMesh2D>(points, elements, boundaryEdges,
                                                         reference);
}

std::shared_ptr<dgsem::UnstructuredQuadMesh2D> makePeriodicUnstructuredQuadMesh(
    const dgsem::OrthonormalLegendre2D& reference) {
  const std::vector<dgsem::MeshPoint2D> points = {
      {0.00, 0.00}, {1.00, 0.00}, {2.00, 0.00},
      {0.00, 1.00}, {1.00, 1.00}, {2.00, 1.00},
      {0.00, 2.00}, {1.00, 2.00}, {2.00, 2.00},
  };
  const std::vector<dgsem::QuadElementNodes2D> elements = {
      {0, 1, 4, 3},
      {1, 2, 5, 4},
      {3, 4, 7, 6},
      {4, 5, 8, 7},
  };
  const std::vector<dgsem::QuadBoundaryEdge2D> boundaryEdges = {
      {0, 1, "periodic_y_minus"},
      {1, 2, "periodic_y_minus"},
      {2, 5, "periodic_x_plus"},
      {5, 8, "periodic_x_plus"},
      {8, 7, "periodic_y_plus"},
      {7, 6, "periodic_y_plus"},
      {6, 3, "periodic_x_minus"},
      {3, 0, "periodic_x_minus"},
  };

  dgsem::MeshTopology2D topology =
      dgsem::UnstructuredQuadTopologyBuilder2D::build(points, elements, boundaryEdges,
                                                      reference.numFaceNodes());
  dgsem::UnstructuredQuadTopologyBuilder2D::addPeriodicFacePairsByTranslation(
      topology, "periodic_x_minus", "periodic_x_plus", Eigen::Vector2d(2.0, 0.0));
  dgsem::UnstructuredQuadTopologyBuilder2D::addPeriodicFacePairsByTranslation(
      topology, "periodic_y_minus", "periodic_y_plus", Eigen::Vector2d(0.0, 2.0));

  return std::make_shared<dgsem::UnstructuredQuadMesh2D>(std::move(topology),
                                                         reference);
}

std::shared_ptr<dgsem::CurvilinearQuadMesh2D> makeImportedHohqCylinderMesh(
    const dgsem::OrthonormalLegendre2D& reference) {
  const std::filesystem::path meshPath =
      std::filesystem::path(DGSEM_SOURCE_DIR) / "examples/2d/mesh/data" /
      "hohq_cylinder_quad.mesh";
  dgsem::CurvilinearQuadMeshData2D data = dgsem::readHohqMesh2D(meshPath);
  return std::make_shared<dgsem::CurvilinearQuadMesh2D>(std::move(data), reference);
}

void registerCopyBoundariesForMesh(
    const dgsem::Mesh2D& mesh, dgsem::HyperbolicBoundaryRegistry2D& registry) {
  auto copyBoundary = std::make_shared<CopyBoundary2D>();
  std::set<std::string> boundaryNames;
  for (const std::string& name : mesh.faceBoundaryNames()) {
    if (!name.empty()) {
      boundaryNames.insert(name);
    }
  }
  for (const std::string& name : boundaryNames) {
    registry.registerBoundary(name, copyBoundary);
  }
}

double maxAbs(const dgsem::Field2D& field, int variable = 0) {
  return field.var(variable).cwiseAbs().maxCoeff();
}

double maxAbsAllVariables(const dgsem::Field2D& field) {
  double maximum = 0.0;
  for (int variable = 0; variable < field.numVars(); ++variable) {
    maximum = std::max(maximum, field.var(variable).cwiseAbs().maxCoeff());
  }
  return maximum;
}

}  // namespace

int main() {
  using dgsem::test::require;

  const Eigen::Vector2d velocity(0.8, -0.35);

  {
    const dgsem::OrthonormalLegendre2D reference(3);
    const dgsem::CartesianQuadMesh2D mesh(
        -0.2, 1.1, -0.4, 0.9, 3, 2, reference);
    const dgsem::LinearAdvectionEquation2D equation(velocity);
    dgsem::Field2D state(1, mesh.numNodesPerElement(), mesh.numElements());
    state.var(0) =
        (mesh.x().array().sin() + 0.3 * mesh.y().array().cos()).matrix();

    const dgsem::StandardVolumeIntegral2D standard;
    const dgsem::FluxDifferencingVolumeIntegral2D fluxDifferencing(
        std::make_shared<dgsem::CentralVolumeFlux2D>());
    const dgsem::Field2D standardRhs =
        standard.computeVolumeRHS(reference, mesh, equation, state);
    const dgsem::Field2D fluxDifferencingRhs =
        fluxDifferencing.computeVolumeRHS(reference, mesh, equation, state);
    require(maxAbs(fluxDifferencingRhs - standardRhs) < 1.0e-12,
            "Central flux differencing should match the standard volume "
            "derivative on affine elements.");
  }

  {
    const dgsem::OrthonormalLegendre2D reference(3);
    auto mesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
        0.0, 1.0, 0.0, 1.0, 6, 5, reference,
        dgsem::CartesianPeriodicFaces2D{true, true});
    auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(velocity);
    auto flux = std::make_shared<dgsem::RusanovFlux2D>();
    auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    dgsem::DGSpatialOperator2D spatial(reference, mesh, equation, flux, boundary);
    const dgsem::Field2D constantState = spatial.sampleScalar(
        [](double, double) { return 1.25; });
    const dgsem::Field2D rhs = spatial.computeHyperbolicRHS(constantState);
    const double maxAbs = rhs.var(0).cwiseAbs().maxCoeff();
    require(maxAbs < 1.0e-12,
            "DGSpatialOperator2D should preserve constant states.");
  }

  const int degree = 3;
  const std::vector<int> elementCounts = {4, 8, 16};
  std::vector<double> errors;
  errors.reserve(elementCounts.size());

  for (int count : elementCounts) {
    const dgsem::OrthonormalLegendre2D reference(degree);
    auto mesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
        0.0, 1.0, 0.0, 1.0, count, count, reference,
        dgsem::CartesianPeriodicFaces2D{true, true});
    auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(velocity);
    auto flux = std::make_shared<dgsem::RusanovFlux2D>();
    auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    dgsem::DGSpatialOperator2D spatial(reference, mesh, equation, flux, boundary);

    const dgsem::Field2D state = spatial.sampleScalar([](double x, double y) {
      return std::sin(2.0 * kPi * x) * std::cos(2.0 * kPi * y);
    });
    const dgsem::Field2D rhs = spatial.computeHyperbolicRHS(state);
    const Eigen::ArrayXXd error = rhs.var(0).array() -
                                  exactRhs(mesh->x(), mesh->y(), velocity);
    errors.push_back(weightedL2Error(*mesh, reference, error));
  }

  require(errors[1] < errors[0] && errors[2] < errors[1],
          "DGSpatialOperator2D smooth-state error should decrease under refinement.");

  const double order01 = std::log(errors[0] / errors[1]) / std::log(2.0);
  const double order12 = std::log(errors[1] / errors[2]) / std::log(2.0);

  require(order01 > 2.8,
          "DGSpatialOperator2D should achieve close to degree-order accuracy on the first refinement.");
  require(order12 > 2.9,
          "DGSpatialOperator2D should approach degree-order accuracy on finer meshes.");

  {
    const dgsem::OrthonormalLegendre2D reference(3);
    auto mesh = makeUnstructuredQuadMesh(reference);
    auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(
        Eigen::Vector2d(0.45, -0.20));
    auto flux = std::make_shared<dgsem::RusanovFlux2D>();
    auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    boundary->registerBoundary("copy", std::make_shared<CopyBoundary2D>());
    dgsem::DGSpatialOperator2D spatial(reference, mesh, equation, flux, boundary);

    const dgsem::Field2D constantState =
        spatial.sampleScalar([](double, double) { return 1.75; });
    const dgsem::Field2D rhs = spatial.computeHyperbolicRHS(constantState);
    require(maxAbs(rhs) < 1.0e-12,
            "UnstructuredQuadMesh2D should preserve constant states in RHS assembly.");

    dgsem::DGSolver2D solver(spatial, std::make_shared<dgsem::SSPRK3Integrator2D>());
    const double dt = solver.estimateHyperbolicDt(constantState, 0.1);
    require(std::isfinite(dt) && dt > 0.0,
            "UnstructuredQuadMesh2D should support geometric CFL estimation.");

    const dgsem::Field2D evolved =
        solver.solveHyperbolicWithCfl(constantState, 0.0, 0.02, 0.1);
    require(maxAbs(evolved - constantState) < 1.0e-12,
            "UnstructuredQuadMesh2D should run through DGSolver2D with CFL stepping.");
  }

  {
    const dgsem::OrthonormalLegendre2D reference(3);
    auto mesh = makePeriodicUnstructuredQuadMesh(reference);
    auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(
        Eigen::Vector2d(0.45, -0.20));
    auto flux = std::make_shared<dgsem::RusanovFlux2D>();
    auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    dgsem::DGSpatialOperator2D spatial(reference, mesh, equation, flux, boundary);

    require(spatial.meshCache().boundaryFaces.empty(),
            "Explicit periodic face pairs should remove paired faces from boundary cache.");
    require(static_cast<int>(spatial.meshCache().interfaces.size()) == 8,
            "Explicit periodic face pairs should be assembled as additional interfaces.");

    const dgsem::Field2D constantState =
        spatial.sampleScalar([](double, double) { return 1.5; });
    const dgsem::Field2D rhs = spatial.computeHyperbolicRHS(constantState);
    const double periodicRhsMax = maxAbs(rhs);
    require(periodicRhsMax < 1.0e-12,
            "Explicit periodic face pairs should preserve constant states on unstructured quads.");
  }

  {
    const dgsem::OrthonormalLegendre2D reference(4);
    auto mesh = makeImportedHohqCylinderMesh(reference);
    const double metricIdentityResidual =
        dgsem::maxDiscreteMetricIdentityResidual2D(reference, *mesh);
    require(metricIdentityResidual < 1.0e-12,
            "Imported HOHQMesh curvilinear metrics should satisfy the "
            "discrete metric identities.");
    auto equation = std::make_shared<dgsem::EulerEquation2D>(1.4);
    auto flux = std::make_shared<dgsem::HLLCFlux2D>();
    auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    registerCopyBoundariesForMesh(*mesh, *boundary);
    auto volumeIntegral =
        std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
            std::make_shared<dgsem::EulerRanochaFlux2D>());
    dgsem::DGSpatialOperator2D spatial(reference, mesh, equation, flux, boundary,
                                       volumeIntegral);

    const Eigen::Vector4d freeStream =
        equation->primitiveToConservative(1.2, 0.35, -0.08, 1.0);
    const dgsem::Field2D constantState =
        spatial.sample([&](double, double) { return freeStream; });
    const dgsem::Field2D rhs = spatial.computeHyperbolicRHS(constantState);
    require(maxAbsAllVariables(rhs) < 1.0e-10,
            "Imported HOHQMesh curvilinear quad should preserve Euler free stream.");

    dgsem::DGSolver2D solver(spatial, std::make_shared<dgsem::SSPRK3Integrator2D>());
    const double dt = solver.estimateHyperbolicDt(constantState, 0.05);
    require(std::isfinite(dt) && dt > 0.0,
            "Imported HOHQMesh curvilinear quad should support Euler CFL estimation.");
  }

  return 0;
}
