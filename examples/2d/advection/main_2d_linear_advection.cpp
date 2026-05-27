#include "dgsem2d.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace {

constexpr double kPi = 3.14159265358979323846;

double wrapPeriodic(double x, double left, double right) {
  const double length = right - left;
  double shifted = std::fmod(x - left, length);
  if (shifted < 0.0) {
    shifted += length;
  }
  return shifted + left;
}

double initialCondition(double x, double y) {
  return std::sin(2.0 * kPi * x) * std::cos(2.0 * kPi * y);
}

double exactSolution(double x, double y, double timeValue,
                     const Eigen::Vector2d& velocity, double xLeft, double xRight,
                     double yBottom, double yTop) {
  const double x0 = wrapPeriodic(x - velocity(0) * timeValue, xLeft, xRight);
  const double y0 = wrapPeriodic(y - velocity(1) * timeValue, yBottom, yTop);
  return initialCondition(x0, y0);
}

double weightedL2Error(const dgsem::CartesianQuadMesh2D& mesh,
                       const dgsem::OrthonormalLegendre2D& reference,
                       const dgsem::Field2D& numerical,
                       const dgsem::Field2D& exact, int var = 0) {
  numerical.assertCompatible(exact, "weightedL2Error");

  double sum = 0.0;
  for (int e = 0; e < mesh.numElements(); ++e) {
    for (int i = 0; i < mesh.numNodesPerElement(); ++i) {
      const double diff = numerical.var(var)(i, e) - exact.var(var)(i, e);
      sum += reference.weights()(i) * mesh.jacobians()(i, e) * diff * diff;
    }
  }
  return std::sqrt(sum);
}

void writeSnapshotCsv(const std::filesystem::path& path,
                      const dgsem::DGSpatialOperator2D& spatial,
                      const dgsem::Field2D& numerical,
                      const dgsem::Field2D& exact,
                      double timeValue) {
  numerical.assertCompatible(exact, "writeSnapshotCsv");

  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open CSV output file: " + path.string());
  }

  out << "time,element,node,x,y,u_numerical,u_exact,error\n";
  out << std::setprecision(16);
  for (int e = 0; e < spatial.numElements(); ++e) {
    for (int i = 0; i < spatial.numNodesPerElement(); ++i) {
      const double x = spatial.physicalNodesX()(i, e);
      const double y = spatial.physicalNodesY()(i, e);
      const double uNum = numerical.var(0)(i, e);
      const double uExact = exact.var(0)(i, e);
      out << timeValue << ',' << e << ',' << i << ',' << x << ',' << y << ',' << uNum
          << ',' << uExact << ',' << (uNum - uExact) << '\n';
    }
  }
}

void writeMetadataCsv(const std::filesystem::path& path, int degree, int numElementsX,
                      int numElementsY, double xLeft, double xRight, double yBottom,
                      double yTop, double cfl, double timeValue,
                      const Eigen::Vector2d& velocity, double conditionNumber,
                      double weightedL2ErrorValue) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open metadata CSV output file: " + path.string());
  }

  out << std::setprecision(16);
  out << "degree,num_elements_x,num_elements_y,x_left,x_right,y_bottom,y_top,cfl,time_end,"
         "velocity_x,velocity_y,cond_v,weighted_l2_error\n";
  out << degree << ',' << numElementsX << ',' << numElementsY << ',' << xLeft << ','
      << xRight << ',' << yBottom << ',' << yTop << ',' << cfl << ',' << timeValue
      << ',' << velocity(0) << ',' << velocity(1) << ',' << conditionNumber << ','
      << weightedL2ErrorValue << '\n';
}

}  // namespace

int main() {
  constexpr int N = 4;
  constexpr int Nx = 16;
  constexpr int Ny = 16;
  constexpr double xLeft = 0.0;
  constexpr double xRight = 1.0;
  constexpr double yBottom = 0.0;
  constexpr double yTop = 1.0;
  const Eigen::Vector2d velocity(0.8, -0.35);
  constexpr double tEnd = 0.25;
  constexpr double cfl = 0.10;

  const dgsem::OrthonormalLegendre2D reference(N);
  auto mesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      xLeft, xRight, yBottom, yTop, Nx, Ny, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(velocity);
  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();

  dgsem::DGSpatialOperator2D spatial(reference, mesh, equation, flux, boundary);
  auto integrator = std::make_shared<dgsem::RK4Integrator2D>();
  dgsem::DGSolver2D solver(spatial, integrator);

  const dgsem::Field2D initialState = spatial.sampleScalar(initialCondition);
  const dgsem::Field2D numerical =
      solver.solveHyperbolicWithCfl(initialState, 0.0, tEnd, cfl);
  const dgsem::Field2D exact = spatial.sampleScalar([&](double x, double y) {
    return exactSolution(x, y, tEnd, velocity, xLeft, xRight, yBottom, yTop);
  });

  const double error = weightedL2Error(*mesh, reference, numerical, exact);
  const double conditionNumber = reference.vandermondeConditionNumber();
  const std::filesystem::path outputDir = "docs/results/2d/advection/linear_advection";
  std::filesystem::create_directories(outputDir);
  const std::filesystem::path solutionCsvPath =
      outputDir / "dgsem2d_linear_advection_solution.csv";
  const std::filesystem::path metadataCsvPath =
      outputDir / "dgsem2d_linear_advection_metadata.csv";
  writeSnapshotCsv(solutionCsvPath, spatial, numerical, exact, tEnd);
  writeMetadataCsv(metadataCsvPath, N, Nx, Ny, xLeft, xRight, yBottom, yTop, cfl,
                   tEnd, velocity, conditionNumber, error);

  std::cout << "DGSEM 2D linear advection example\n";
  std::cout << "Equation       : " << equation->name() << "\n";
  std::cout << "Numerical flux : " << flux->name() << "\n";
  std::cout << "Boundary       : " << boundary->name() << "\n";
  std::cout << "Time integrator: " << integrator->name() << "\n";
  std::cout << "N = " << N << ", Nx = " << Nx << ", Ny = " << Ny
            << ", tEnd = " << tEnd << "\n";
  std::cout << "Velocity       : (" << velocity(0) << ", " << velocity(1) << ")\n";
  std::cout << "cond(V)        : " << conditionNumber << "\n";
  std::cout << "Weighted L2 error = " << error << "\n";
  std::cout << "Solution CSV   : " << solutionCsvPath << "\n";
  std::cout << "Metadata CSV   : " << metadataCsvPath << "\n";

  return 0;
}
