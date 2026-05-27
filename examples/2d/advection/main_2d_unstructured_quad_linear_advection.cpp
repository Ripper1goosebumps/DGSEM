#include "dgsem2d.hpp"

#include <Eigen/Dense>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

int gridNodeId(int i, int j, int numElementsX) {
  return j * (numElementsX + 1) + i;
}

double initialCondition(double x, double y) {
  return std::sin(2.0 * kPi * x) * std::cos(2.0 * kPi * y);
}

double exactSolution(double x, double y, double time,
                     const Eigen::Vector2d& velocity) {
  return initialCondition(x - velocity(0) * time, y - velocity(1) * time);
}

std::shared_ptr<dgsem::UnstructuredQuadMesh2D> makeDistortedQuadMesh(
    int numElementsX, int numElementsY,
    const dgsem::OrthonormalLegendre2D& reference) {
  const double dx = 1.0 / static_cast<double>(numElementsX);
  const double dy = 1.0 / static_cast<double>(numElementsY);
  const double perturbX = 0.14 * dx;
  const double perturbY = 0.14 * dy;

  std::vector<dgsem::MeshPoint2D> points;
  points.reserve((numElementsX + 1) * (numElementsY + 1));

  for (int j = 0; j <= numElementsY; ++j) {
    for (int i = 0; i <= numElementsX; ++i) {
      double x = static_cast<double>(i) * dx;
      double y = static_cast<double>(j) * dy;

      const bool isBoundary =
          i == 0 || i == numElementsX || j == 0 || j == numElementsY;
      if (!isBoundary) {
        const double xi = static_cast<double>(i) / static_cast<double>(numElementsX);
        const double eta = static_cast<double>(j) / static_cast<double>(numElementsY);
        x += perturbX * std::sin(2.0 * kPi * xi) * std::sin(kPi * eta);
        y += perturbY * std::sin(kPi * xi) * std::sin(2.0 * kPi * eta);
      }

      points.push_back({x, y});
    }
  }

  std::vector<dgsem::QuadElementNodes2D> elements;
  elements.reserve(numElementsX * numElementsY);
  for (int j = 0; j < numElementsY; ++j) {
    for (int i = 0; i < numElementsX; ++i) {
      elements.push_back({
          gridNodeId(i, j, numElementsX),
          gridNodeId(i + 1, j, numElementsX),
          gridNodeId(i + 1, j + 1, numElementsX),
          gridNodeId(i, j + 1, numElementsX),
      });
    }
  }

  std::vector<dgsem::QuadBoundaryEdge2D> boundaryEdges;
  boundaryEdges.reserve(2 * (numElementsX + numElementsY));
  for (int i = 0; i < numElementsX; ++i) {
    boundaryEdges.push_back({gridNodeId(i, 0, numElementsX),
                             gridNodeId(i + 1, 0, numElementsX),
                             "exact"});
    boundaryEdges.push_back({gridNodeId(i, numElementsY, numElementsX),
                             gridNodeId(i + 1, numElementsY, numElementsX),
                             "exact"});
  }
  for (int j = 0; j < numElementsY; ++j) {
    boundaryEdges.push_back({gridNodeId(0, j, numElementsX),
                             gridNodeId(0, j + 1, numElementsX),
                             "exact"});
    boundaryEdges.push_back({gridNodeId(numElementsX, j, numElementsX),
                             gridNodeId(numElementsX, j + 1, numElementsX),
                             "exact"});
  }

  return std::make_shared<dgsem::UnstructuredQuadMesh2D>(
      points, elements, boundaryEdges, reference);
}

class ExactAdvectionBoundary2D final : public dgsem::HyperbolicBoundaryCondition2D {
 public:
  explicit ExactAdvectionBoundary2D(Eigen::Vector2d velocity)
      : velocity_(std::move(velocity)) {}

  std::string name() const override { return "ExactAdvectionBoundary2D"; }

  void validateForEquation(const dgsem::HyperbolicEquation2D& equation) const override {
    if (equation.numVars() != 1) {
      throw std::invalid_argument(
          "ExactAdvectionBoundary2D requires a scalar hyperbolic equation.");
    }
  }

  Eigen::VectorXd exteriorState(const dgsem::HyperbolicEquation2D& equation,
                                const dgsem::HyperbolicFaceGeometry2D& faceGeometry,
                                const Eigen::VectorXd& interiorState,
                                double time) const override {
    (void)equation;
    (void)interiorState;
    Eigen::VectorXd state(1);
    state(0) = exactSolution(faceGeometry.coordinate(0), faceGeometry.coordinate(1),
                             time, velocity_);
    return state;
  }

 private:
  Eigen::Vector2d velocity_;
};

double weightedL2Error(const dgsem::Mesh2D& mesh,
                       const dgsem::OrthonormalLegendre2D& reference,
                       const dgsem::Field2D& numerical,
                       const dgsem::Field2D& exact) {
  numerical.assertCompatible(exact, "weightedL2Error");

  double sum = 0.0;
  for (int element = 0; element < mesh.numElements(); ++element) {
    for (int node = 0; node < mesh.numNodesPerElement(); ++node) {
      const double diff = numerical.var(0)(node, element) -
                          exact.var(0)(node, element);
      sum += reference.weights()(node) * mesh.jacobians()(node, element) *
             diff * diff;
    }
  }
  return std::sqrt(sum);
}

double maxAbsError(const dgsem::Field2D& numerical, const dgsem::Field2D& exact) {
  numerical.assertCompatible(exact, "maxAbsError");
  return (numerical.var(0) - exact.var(0)).cwiseAbs().maxCoeff();
}

void writeSolutionCsv(const std::filesystem::path& path,
                      const dgsem::DGSpatialOperator2D& spatial,
                      const dgsem::Field2D& numerical,
                      const dgsem::Field2D& exact, double time) {
  numerical.assertCompatible(exact, "writeSolutionCsv");

  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open solution CSV: " + path.string());
  }

  out << "time,element,node,x,y,u_numerical,u_exact,error\n";
  out << std::setprecision(16);
  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const double x = spatial.physicalNodesX()(node, element);
      const double y = spatial.physicalNodesY()(node, element);
      const double uNumerical = numerical.var(0)(node, element);
      const double uExact = exact.var(0)(node, element);
      out << time << ',' << element << ',' << node << ',' << x << ',' << y << ','
          << uNumerical << ',' << uExact << ',' << (uNumerical - uExact) << '\n';
    }
  }
}

void writeMeshEdgesCsv(const std::filesystem::path& path, const dgsem::Mesh2D& mesh) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open mesh-edge CSV: " + path.string());
  }

  out << "face,x0,y0,x1,y1,boundary_name\n";
  out << std::setprecision(16);
  for (int face = 0; face < mesh.numFaces(); ++face) {
    const int node0 = mesh.faceToNode()(0, face);
    const int node1 = mesh.faceToNode()(1, face);
    out << face << ',' << mesh.nodeX()(node0) << ',' << mesh.nodeY()(node0) << ','
        << mesh.nodeX()(node1) << ',' << mesh.nodeY()(node1) << ','
        << mesh.faceBoundaryNames()[face] << '\n';
  }
}

void writeMetadataCsv(const std::filesystem::path& path, int degree,
                      int numElementsX, int numElementsY, double timeEnd,
                      double cfl, const Eigen::Vector2d& velocity,
                      double conditionNumber, double weightedL2,
                      double linfError) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open metadata CSV: " + path.string());
  }

  out << std::setprecision(16);
  out << "degree,num_elements_x,num_elements_y,time_end,cfl,velocity_x,velocity_y,"
         "cond_v,weighted_l2_error,linf_error\n";
  out << degree << ',' << numElementsX << ',' << numElementsY << ',' << timeEnd
      << ',' << cfl << ',' << velocity(0) << ',' << velocity(1) << ','
      << conditionNumber << ',' << weightedL2 << ',' << linfError << '\n';
}

}  // namespace

int main() {
  constexpr int degree = 3;
  constexpr int numElementsX = 12;
  constexpr int numElementsY = 8;
  constexpr double timeEnd = 0.08;
  constexpr double cfl = 0.05;
  const Eigen::Vector2d velocity(0.70, 0.35);

  const dgsem::OrthonormalLegendre2D reference(degree);
  auto mesh = makeDistortedQuadMesh(numElementsX, numElementsY, reference);
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(velocity);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  boundary->registerBoundary("exact", std::make_shared<ExactAdvectionBoundary2D>(velocity));

  dgsem::DGSpatialOperator2D spatial(reference, mesh, equation, surfaceFlux, boundary);
  auto integrator = std::make_shared<dgsem::RK4Integrator2D>();
  dgsem::DGSolver2D solver(spatial, integrator);

  const dgsem::Field2D initialState = spatial.sampleScalar(initialCondition);
  const dgsem::Field2D numerical =
      solver.solveHyperbolicWithCfl(initialState, 0.0, timeEnd, cfl);
  const dgsem::Field2D exact = spatial.sampleScalar([&](double x, double y) {
    return exactSolution(x, y, timeEnd, velocity);
  });

  const double l2Error = weightedL2Error(*mesh, reference, numerical, exact);
  const double linfError = maxAbsError(numerical, exact);
  const double conditionNumber = reference.vandermondeConditionNumber();

  const std::filesystem::path outputDir =
      "docs/results/2d/advection/unstructured_quad_linear_advection";
  std::filesystem::create_directories(outputDir);
  const auto solutionCsv = outputDir / "solution.csv";
  const auto meshEdgesCsv = outputDir / "mesh_edges.csv";
  const auto metadataCsv = outputDir / "metadata.csv";

  writeSolutionCsv(solutionCsv, spatial, numerical, exact, timeEnd);
  writeMeshEdgesCsv(meshEdgesCsv, *mesh);
  writeMetadataCsv(metadataCsv, degree, numElementsX, numElementsY, timeEnd, cfl,
                   velocity, conditionNumber, l2Error, linfError);

  std::cout << "DGSEM 2D unstructured quad linear advection example\n";
  std::cout << "Equation       : " << equation->name() << '\n';
  std::cout << "Surface flux   : " << surfaceFlux->name() << '\n';
  std::cout << "Boundary       : " << boundary->name() << '\n';
  std::cout << "Integrator     : " << integrator->name() << '\n';
  std::cout << "N = " << degree << ", Kx = " << numElementsX
            << ", Ky = " << numElementsY << ", K = " << mesh->numElements()
            << '\n';
  std::cout << "Velocity       : (" << velocity(0) << ", " << velocity(1) << ")\n";
  std::cout << "tEnd = " << timeEnd << ", CFL = " << cfl << '\n';
  std::cout << "cond(V)        : " << conditionNumber << '\n';
  std::cout << "Weighted L2    : " << l2Error << '\n';
  std::cout << "Linf error     : " << linfError << '\n';
  std::cout << "Solution CSV   : " << solutionCsv << '\n';
  std::cout << "Mesh edges CSV : " << meshEdgesCsv << '\n';
  std::cout << "Metadata CSV   : " << metadataCsv << '\n';

  return 0;
}
