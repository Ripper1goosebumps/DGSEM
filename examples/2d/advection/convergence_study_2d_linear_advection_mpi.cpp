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
  int numRanks = 0;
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

double globalWeightedL2Error(
    const dgsem::DGSpatialOperator2D& spatial,
    const dgsem::Field2D& numerical, double timeValue,
    MPI_Comm communicator) {
  double localSquaredError = 0.0;
  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const double exact = exactSolution(
          spatial.physicalNodesX()(node, element),
          spatial.physicalNodesY()(node, element), timeValue);
      const double difference = numerical.var(0)(node, element) - exact;
      const double weight = spatial.reference().weights()(node) *
                            spatial.mesh().jacobians()(node, element);
      localSquaredError += weight * difference * difference;
    }
  }

  return std::sqrt(
      dgsem::mpiAllReduceSum(localSquaredError, communicator));
}

double runCase(int degree, int numElementsPerDirection,
               const dgsem::MPIEnvironment& mpi) {
  const dgsem::OrthonormalLegendre2D reference(degree);
  auto globalMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      kXLeft, kXRight, kYBottom, kYTop, numElementsPerDirection,
      numElementsPerDirection, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  if (mpi.size() > globalMesh->numElements()) {
    throw std::invalid_argument(
        "Linear-advection MPI convergence requires no more ranks than "
        "global elements.");
  }

  const dgsem::StaticElementPartition2D partition(
      globalMesh->numElements(), mpi.rank(), mpi.size());
  const dgsem::StaticLocalMesh2D localMesh =
      dgsem::buildStaticLocalCartesianMesh2D(*globalMesh, partition,
                                             reference);
  if (!localMesh.hasMesh()) {
    throw std::runtime_error(
        "Linear-advection MPI convergence produced an empty local mesh.");
  }

  auto equation =
      std::make_shared<dgsem::LinearAdvectionEquation2D>(kVelocity);
  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  dgsem::DGSpatialOperator2D spatial(reference, localMesh.meshPtr(), equation,
                                     flux, boundary);
  dgsem::DGSolver2D solver(
      spatial, std::make_shared<dgsem::RK4Integrator2D>());

  const dgsem::Field2D initialState =
      spatial.sampleScalar(initialCondition);
  const dgsem::Field2D numerical =
      solver.solveHyperbolicWithGlobalCflAndMPIInterfaceFaces(
          initialState, 0.0, kEndTime, kCfl, localMesh,
          mpi.communicator());

  const double partitionedElements = dgsem::mpiAllReduceSum(
      static_cast<double>(localMesh.numLocalElements()), mpi.communicator());
  if (static_cast<int>(partitionedElements) != globalMesh->numElements()) {
    throw std::runtime_error(
        "Linear-advection MPI partition does not cover the global mesh.");
  }

  return globalWeightedL2Error(spatial, numerical, kEndTime,
                               mpi.communicator());
}

void writeCsv(const std::filesystem::path& path,
              const std::vector<ConvergenceRow>& rows) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open MPI convergence CSV output file: " +
                             path.string());
  }

  out << "degree,num_elements_x,num_elements_y,num_ranks,mesh_size,"
         "weighted_l2_error,observed_order,expected_order\n";
  out << std::fixed << std::setprecision(16);
  for (const auto& row : rows) {
    out << row.degree << ',' << row.numElementsX << ',' << row.numElementsY
        << ',' << row.numRanks << ',' << row.meshSize << ','
        << row.weightedL2Error << ',';
    if (std::isnan(row.observedOrder)) {
      out << "nan,";
    } else {
      out << row.observedOrder << ',';
    }
    out << row.expectedOrder << '\n';
  }
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  std::vector<ConvergenceRow> rows;

  if (mpi.isRoot()) {
    std::cout << "DGSEM 2D linear advection MPI convergence study\n";
    std::cout << "Equation  : LinearAdvection2D\n";
    std::cout << "Flux      : Rusanov\n";
    std::cout << "Boundary  : Periodic\n";
    std::cout << "Integrator: RK4\n";
    std::cout << "MPI ranks : " << mpi.size() << '\n';
    std::cout << "Velocity  : (" << kVelocity(0) << ", " << kVelocity(1)
              << ")\n";
  }

  for (int degree : kDegrees) {
    double previousError = 0.0;
    int previousMeshSize = 0;

    for (int meshSize : kMeshSizes) {
      if (mpi.isRoot()) {
        std::cout << "Starting degree " << degree << ", Kx = " << meshSize
                  << ", Ky = " << meshSize << std::endl;
      }
      const double error = runCase(degree, meshSize, mpi);
      double observedOrder = std::numeric_limits<double>::quiet_NaN();
      if (previousMeshSize > 0) {
        observedOrder =
            std::log(previousError / error) /
            std::log(static_cast<double>(meshSize) /
                     static_cast<double>(previousMeshSize));
      }

      rows.push_back({degree, meshSize, meshSize, mpi.size(),
                      1.0 / static_cast<double>(meshSize), error,
                      observedOrder, static_cast<double>(degree + 1)});
      if (mpi.isRoot()) {
        std::cout << "Degree " << degree << ", Kx = " << meshSize
                  << ", Ky = " << meshSize << ", error = " << error;
        if (!std::isnan(observedOrder)) {
          std::cout << ", order = " << observedOrder;
        }
        std::cout << ", expected = " << (degree + 1) << std::endl;
      }

      previousError = error;
      previousMeshSize = meshSize;
    }
  }

  if (mpi.isRoot()) {
    const std::filesystem::path outputDir =
        "docs/results/2d/advection/linear_advection_convergence_mpi";
    std::filesystem::create_directories(outputDir);
    const std::filesystem::path csvPath =
        outputDir / "linear_advection_2d_convergence_mpi.csv";
    writeCsv(csvPath, rows);
    std::cout << "CSV       : " << csvPath << std::endl;
  }

  return 0;
}
