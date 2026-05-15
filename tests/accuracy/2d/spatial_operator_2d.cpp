#include "tests/common/test_utils_2d.hpp"

#include <cmath>
#include <memory>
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
      {0, 1, dgsem::Mesh2D::kBottomBoundary},
      {1, 2, dgsem::Mesh2D::kBottomBoundary},
      {2, 5, dgsem::Mesh2D::kRightBoundary},
      {5, 8, dgsem::Mesh2D::kRightBoundary},
      {8, 7, dgsem::Mesh2D::kTopBoundary},
      {7, 6, dgsem::Mesh2D::kTopBoundary},
      {6, 3, dgsem::Mesh2D::kLeftBoundary},
      {3, 0, dgsem::Mesh2D::kLeftBoundary},
  };
  return std::make_shared<dgsem::UnstructuredQuadMesh2D>(points, elements, boundaryEdges,
                                                         reference);
}

double maxAbs(const dgsem::Field2D& field, int variable = 0) {
  return field.var(variable).cwiseAbs().maxCoeff();
}

}  // namespace

int main() {
  using dgsem::test::require;

  const Eigen::Vector2d velocity(0.8, -0.35);

  {
    const dgsem::OrthonormalLegendre2D reference(3);
    auto mesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
        0.0, 1.0, 0.0, 1.0, 6, 5, reference);
    auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(velocity);
    auto flux = std::make_shared<dgsem::RusanovFlux2D>();
    auto boundary = std::make_shared<dgsem::PeriodicHyperbolicBoundary2D>();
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
        0.0, 1.0, 0.0, 1.0, count, count, reference);
    auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(velocity);
    auto flux = std::make_shared<dgsem::RusanovFlux2D>();
    auto boundary = std::make_shared<dgsem::PeriodicHyperbolicBoundary2D>();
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
    auto boundary = std::make_shared<CopyBoundary2D>();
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

  return 0;
}
