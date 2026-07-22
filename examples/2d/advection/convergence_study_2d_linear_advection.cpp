#include "dgsem2d.hpp"

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

struct ConvergenceRow {
  int degree = 0;
  int numElementsX = 0;
  int numElementsY = 0;
  double meshSize = 0.0;
  double weightedL2Error = 0.0;
  double observedOrder = std::numeric_limits<double>::quiet_NaN();
  double expectedOrder = 0.0;
};

constexpr double kPi = 3.14159265358979323846;
constexpr double kXLeft = 0.0;
constexpr double kXRight = 1.0;
constexpr double kYBottom = 0.0;
constexpr double kYTop = 1.0;
constexpr double kEndTime = 1.0;
constexpr double kCfl = 0.10;
const Eigen::Vector2d kVelocity(1.0, 1.0);
constexpr std::array<int, 1> kDegrees = {3};
constexpr std::array<int, 8> kMeshSizes = {16, 32, 64, 128, 256, 512, 1024, 2048};

double wrapPeriodic(double x, double left, double right) {
  const double length = right - left;
  double shifted = std::fmod(x - left, length);
  if (shifted < 0.0) {
    shifted += length;
  }
  return shifted + left;
}

double initialCondition(double x, double y) {
  return std::sin(2.0 * kPi * x) * std::sin(2.0 * kPi * y);
}

double exactSolution(double x, double y, double timeValue) {
  const double x0 =
      wrapPeriodic(x - kVelocity(0) * timeValue, kXLeft, kXRight);
  const double y0 =
      wrapPeriodic(y - kVelocity(1) * timeValue, kYBottom, kYTop);
  return initialCondition(x0, y0);
}

double weightedL2Error(const dgsem::CartesianQuadMesh2D& mesh,
                       const dgsem::OrthonormalLegendre2D& reference,
                       const dgsem::Field2D& numerical,
                       const dgsem::Field2D& exact) {
  numerical.assertCompatible(exact, "weightedL2Error");

  double sum = 0.0;
  for (int e = 0; e < mesh.numElements(); ++e) {
    for (int i = 0; i < mesh.numNodesPerElement(); ++i) {
      const double diff = numerical.var(0)(i, e) - exact.var(0)(i, e);
      sum += reference.weights()(i) * mesh.jacobians()(i, e) * diff * diff;
    }
  }
  return std::sqrt(sum);
}

double runCase(int degree, int numElementsPerDirection) {
  const dgsem::OrthonormalLegendre2D reference(degree);
  auto mesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      kXLeft, kXRight, kYBottom, kYTop, numElementsPerDirection,
      numElementsPerDirection, reference, dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(kVelocity);
  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();

  dgsem::DGSpatialOperator2D spatial(reference, mesh, equation, flux, boundary);
  auto integrator = std::make_shared<dgsem::RK4Integrator2D>();
  dgsem::DGSolver2D solver(spatial, integrator);

  const dgsem::Field2D initialState = spatial.sampleScalar(initialCondition);
  const dgsem::Field2D numerical =
      solver.solveHyperbolicWithCfl(initialState, 0.0, kEndTime, kCfl);
  const dgsem::Field2D exact = spatial.sampleScalar([](double x, double y) {
    return exactSolution(x, y, kEndTime);
  });

  return weightedL2Error(*mesh, reference, numerical, exact);
}

void writeCsv(const std::filesystem::path& path,
              const std::vector<ConvergenceRow>& rows) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open convergence CSV output file: " +
                             path.string());
  }

  out << "degree,num_elements_x,num_elements_y,mesh_size,weighted_l2_error,"
         "observed_order,expected_order\n";
  out << std::fixed << std::setprecision(16);
  for (const auto& row : rows) {
    out << row.degree << ',' << row.numElementsX << ',' << row.numElementsY
        << ',' << row.meshSize << ',' << row.weightedL2Error << ',';
    if (std::isnan(row.observedOrder)) {
      out << "nan,";
    } else {
      out << row.observedOrder << ',';
    }
    out << row.expectedOrder << '\n';
  }
}

}  // namespace

int main() {
  std::vector<ConvergenceRow> rows;

  for (int degree : kDegrees) {
    double previousError = 0.0;
    int previousMeshSize = 0;

    for (int meshSize : kMeshSizes) {
      const double error = runCase(degree, meshSize);
      double observedOrder = std::numeric_limits<double>::quiet_NaN();
      if (previousMeshSize > 0) {
        observedOrder =
            std::log(previousError / error) /
            std::log(static_cast<double>(meshSize) /
                     static_cast<double>(previousMeshSize));
      }

      rows.push_back({degree, meshSize, meshSize, 1.0 / meshSize, error,
                      observedOrder, static_cast<double>(degree + 1)});
      previousError = error;
      previousMeshSize = meshSize;
    }
  }

  const std::filesystem::path outputDir = "docs/results/2d/advection/linear_advection_convergence";
  std::filesystem::create_directories(outputDir);
  const std::filesystem::path csvPath =
      outputDir / "linear_advection_2d_convergence.csv";
  writeCsv(csvPath, rows);

  std::cout << "DGSEM 2D linear advection convergence study\n";
  std::cout << "Equation  : LinearAdvection2D\n";
  std::cout << "Flux      : Rusanov\n";
  std::cout << "Boundary  : Periodic\n";
  std::cout << "Integrator: RK4\n";
  std::cout << "Velocity  : (" << kVelocity(0) << ", " << kVelocity(1) << ")\n";
  std::cout << "CSV       : " << csvPath << "\n";

  for (const auto& row : rows) {
    std::cout << "Degree " << row.degree << ", Kx = " << row.numElementsX
              << ", Ky = " << row.numElementsY
              << ", error = " << row.weightedL2Error;
    if (!std::isnan(row.observedOrder)) {
      std::cout << ", order = " << row.observedOrder;
    }
    std::cout << ", expected = " << row.expectedOrder << "\n";
  }

  return 0;
}
