#include "dgsem3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct ConvergenceRow {
  int numElements1D = 0;
  long long degreesOfFreedom = 0;
  double meshSize = 0.0;
  double rmsL2Error = 0.0;
  double observedOrder = std::numeric_limits<double>::quiet_NaN();
  double massChange = 0.0;
};

constexpr double kPi = 3.14159265358979323846;
constexpr double kLeft = -1.0;
constexpr double kRight = 1.0;
// The prescribed sine wave has angular frequency
// pi * dot((1, 1, 1), kVelocity) = pi / 2, hence period T = 4.
constexpr double kEndTime = 4.0;
constexpr double kCfl = 0.15;
const Eigen::Vector3d kVelocity(0.7, -0.4, 0.2);

double initialCondition(double x, double y, double z) {
  return 1.0 + 0.2 * std::sin(kPi * (x + y + z));
}

double exactSolution(double x, double y, double z, double time) {
  return initialCondition(x - kVelocity(0) * time,
                          y - kVelocity(1) * time,
                          z - kVelocity(2) * time);
}

double localIntegral(const dgsem::DGSpatialOperator3D& spatial,
                     const dgsem::Field3D& field) {
  double integral = 0.0;
  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      integral += spatial.reference().weights()(node) *
                  spatial.mesh().jacobians()(node, element) *
                  field.var(0)(node, element);
    }
  }
  return integral;
}

ConvergenceRow runCase(int degree, int numElements1D,
                       const dgsem::MPIEnvironment& mpi) {
  const int numGlobalElements =
      dgsem::CartesianHexMeshGenerator3D::numElements(
          numElements1D, numElements1D, numElements1D);
  if (numGlobalElements < mpi.size()) {
    throw std::invalid_argument(
        "Each MPI rank must own at least one hexahedron.");
  }

  const dgsem::OrthonormalLegendre3D reference(degree);
  const dgsem::StaticElementPartition3D partition(
      numElements1D, numElements1D, numElements1D, mpi.rank(), mpi.size());
  if (mpi.isRoot()) {
    const auto grid = partition.processGrid();
    std::cout << "MPI topology: " << grid[0] << " x " << grid[1]
              << " x " << grid[2] << " Cartesian blocks\n";
  }
  const dgsem::StaticLocalMesh3D localMesh =
      dgsem::buildStaticLocalCartesianMesh3D(
          kLeft, kRight, kLeft, kRight, kLeft, kRight, numElements1D,
          numElements1D, numElements1D, reference, partition,
          dgsem::CartesianPeriodicFaces3D{true, true, true});

  auto equation =
      std::make_shared<dgsem::LinearAdvectionEquation3D>(kVelocity);
  auto flux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  dgsem::DGSpatialOperator3D spatial(
      reference, localMesh.meshPtr(), equation, flux, boundary);
  auto integrator =
      std::make_shared<dgsem::CarpenterKennedy2N54Integrator3D>();
  dgsem::DGSolver3D solver(spatial, integrator);

  const dgsem::Field3D initial = spatial.sampleScalar(initialCondition);
  const dgsem::Field3D numerical =
      solver.solveHyperbolicWithGlobalCflAndMPIInterfaceFaces(
          initial, 0.0, kEndTime, kCfl, localMesh, mpi.communicator());
  const dgsem::Field3D exact = spatial.sampleScalar(
      [](double x, double y, double z) {
        return exactSolution(x, y, z, kEndTime);
      });
  const double rmsError = solver.globalVariableL2Norm(
      numerical - exact, 0, mpi.communicator());
  const double initialMass = dgsem::mpiAllReduceSum(
      localIntegral(spatial, initial), mpi.communicator());
  const double finalMass = dgsem::mpiAllReduceSum(
      localIntegral(spatial, numerical), mpi.communicator());
  const long long nodes1D = reference.numNodes1D();
  return {numElements1D,
          static_cast<long long>(numGlobalElements) * nodes1D * nodes1D *
              nodes1D,
          (kRight - kLeft) / static_cast<double>(numElements1D),
          rmsError,
          std::numeric_limits<double>::quiet_NaN(),
          finalMass - initialMass};
}

void writeConvergenceHeader(std::ostream& out) {
  out << "degree,mpi_ranks,num_elements_x,num_elements_y,num_elements_z,"
         "dofs,mesh_size,rms_l2_error,observed_order,expected_order,"
         "mass_change\n";
}

void writeConvergenceRow(std::ostream& out, int degree, int mpiSize,
                         const ConvergenceRow& row) {
  out << std::setprecision(16);
  out << degree << ',' << mpiSize << ',' << row.numElements1D << ','
      << row.numElements1D << ',' << row.numElements1D << ','
      << row.degreesOfFreedom << ',' << row.meshSize << ','
      << row.rmsL2Error << ',';
  if (std::isnan(row.observedOrder)) {
    out << "nan";
  } else {
    out << row.observedOrder;
  }
  out << ',' << degree + 1 << ',' << row.massChange << '\n';
}

void writeCsv(const std::filesystem::path& path, int degree, int mpiSize,
              const std::vector<ConvergenceRow>& rows) {
  if (!path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path());
  }
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open convergence CSV: " + path.string());
  }
  writeConvergenceHeader(out);
  for (const ConvergenceRow& row : rows) {
    writeConvergenceRow(out, degree, mpiSize, row);
  }
}

void writeCompletedCaseLog(std::ostream& out, int degree, int mpiSize,
                           const ConvergenceRow& row) {
  out << "Degree " << degree << ", Kx = " << row.numElements1D
      << ", Ky = " << row.numElements1D
      << ", Kz = " << row.numElements1D
      << ", error = " << std::scientific << std::setprecision(6)
      << row.rmsL2Error;
  if (!std::isnan(row.observedOrder)) {
    out << ", order = " << std::defaultfloat << std::setprecision(6)
        << row.observedOrder;
  }
  out << ", expected = " << degree + 1 << ", MPI ranks = " << mpiSize
      << ", dofs = " << row.degreesOfFreedom
      << ", mesh_size = " << std::scientific << std::setprecision(6)
      << row.meshSize << ", mass_change = " << row.massChange << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  const std::filesystem::path csvPath =
      argc > 1 ? std::filesystem::path(argv[1])
               : std::filesystem::path(
                     "docs/results/3d/advection/linear_advection_mpi/"
                     "linear_advection_3d_mpi_convergence.csv");
  const int degree = argc > 2 ? std::stoi(argv[2]) : 3;
  if (degree < 1) {
    throw std::invalid_argument("Polynomial degree must be >= 1.");
  }
  std::vector<int> meshSizes;
  for (int argument = 3; argument < argc; ++argument) {
    const int size = std::stoi(argv[argument]);
    if (size < 1) {
      throw std::invalid_argument("Mesh sizes must be >= 1.");
    }
    meshSizes.push_back(size);
  }
  if (meshSizes.empty()) {
    meshSizes = {2, 4, 8, 16};
  }

  std::vector<ConvergenceRow> rows;
  if (mpi.isRoot()) {
    const dgsem::LinearAdvectionEquation3D equation(kVelocity);
    const dgsem::RusanovFlux3D flux;
    const dgsem::CarpenterKennedy2N54Integrator3D integrator;
    std::cout << "DGSEM 3D linear advection MPI convergence study\n"
              << "Equation  : " << equation.name() << '\n'
              << "Flux      : " << flux.name() << '\n'
              << "Boundary  : Periodic\n"
              << "Integrator: " << integrator.name() << '\n'
              << "MPI ranks : " << mpi.size() << '\n'
              << "Velocity  : (" << kVelocity(0) << ", " << kVelocity(1)
              << ", " << kVelocity(2) << ")\n"
              << "Time span : [0, " << kEndTime << "] (one wave period)\n"
              << "CFL       : " << kCfl << '\n';
  }
  for (int size : meshSizes) {
    if (mpi.isRoot()) {
      std::cout << "Starting degree " << degree << ", Kx = " << size
                << ", Ky = " << size << ", Kz = " << size << std::endl;
    }
    rows.push_back(runCase(degree, size, mpi));
    if (rows.size() > 1) {
      ConvergenceRow& current = rows.back();
      const ConvergenceRow& previous = rows[rows.size() - 2];
      current.observedOrder =
          std::log(previous.rmsL2Error / current.rmsL2Error) /
          std::log(previous.meshSize / current.meshSize);
    }
    if (mpi.isRoot()) {
      writeCompletedCaseLog(std::cout, degree, mpi.size(), rows.back());
    }
  }

  if (mpi.isRoot()) {
    writeCsv(csvPath, degree, mpi.size(), rows);
    std::cout << "MPI ranks: " << mpi.size() << '\n'
              << "CSV      : " << csvPath << '\n';
  }
  return 0;
}
