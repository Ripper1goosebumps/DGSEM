#include "dgsem3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kLeft = -1.0;
constexpr double kRight = 1.0;
// The prescribed sine wave has angular frequency
// pi * dot((1, 1, 1), kVelocity) = pi / 2, hence period T = 4.
constexpr double kEndTime = 4.0;
constexpr double kCfl = 0.2;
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

void writeAnalysisCsv(const std::filesystem::path& path, int degree,
                      int numElementsX, int numElementsY, int numElementsZ,
                      int mpiRanks, double estimatedDt, int numSteps,
                      double initialMass, double finalMass,
                      double rmsL2Error, double maxError) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("Cannot open MPI analysis CSV: " +
                             path.string());
  }
  output << "degree,num_elements_x,num_elements_y,num_elements_z,mpi_ranks,"
            "cfl,time_end,velocity_x,velocity_y,velocity_z,estimated_dt,"
            "num_steps,initial_mass,final_mass,mass_change,rms_l2_error,"
            "max_error\n";
  output << std::setprecision(16) << degree << ',' << numElementsX << ','
         << numElementsY << ',' << numElementsZ << ',' << mpiRanks << ','
         << kCfl << ',' << kEndTime << ',' << kVelocity(0) << ','
         << kVelocity(1) << ',' << kVelocity(2) << ',' << estimatedDt << ','
         << numSteps << ',' << initialMass << ',' << finalMass << ','
         << finalMass - initialMass << ',' << rmsL2Error << ',' << maxError
         << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  const std::filesystem::path outputDirectory =
      argc > 1
          ? std::filesystem::path(argv[1])
          : std::filesystem::path(
                "docs/results/3d/advection/linear_advection_mpi");
  const int degree = argc > 2 ? std::stoi(argv[2]) : 3;
  const int numElementsX = argc > 3 ? std::stoi(argv[3]) : 6;
  const int numElementsY = argc > 4 ? std::stoi(argv[4]) : 5;
  const int numElementsZ = argc > 5 ? std::stoi(argv[5]) : 4;
  if (degree < 1 || numElementsX < 1 || numElementsY < 1 ||
      numElementsZ < 1) {
    throw std::invalid_argument(
        "Degree and Cartesian element counts must be >= 1.");
  }

  const int numGlobalElements =
      dgsem::CartesianHexMeshGenerator3D::numElements(
          numElementsX, numElementsY, numElementsZ);
  if (numGlobalElements < mpi.size()) {
    throw std::invalid_argument(
        "Each MPI rank must own at least one hexahedron.");
  }

  const dgsem::OrthonormalLegendre3D reference(degree);
  const dgsem::StaticElementPartition3D partition(
      numElementsX, numElementsY, numElementsZ, mpi.rank(), mpi.size());
  const dgsem::StaticLocalMesh3D localMesh =
      dgsem::buildStaticLocalCartesianMesh3D(
          kLeft, kRight, kLeft, kRight, kLeft, kRight, numElementsX,
          numElementsY, numElementsZ, reference, partition,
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
  const double estimatedDt = solver.estimateGlobalHyperbolicDt(
      initial, kCfl, mpi.communicator());
  const int numSteps =
      static_cast<int>(std::ceil(kEndTime / estimatedDt));
  dgsem::writeMPIFieldSolutionVtu3D(
      outputDirectory / "vtk", "linear_advection_3d_initial", reference,
      localMesh.mesh(), localMesh, initial, {"scalar"}, 0.0,
      mpi.communicator());

  const dgsem::Field3D numerical =
      solver.solveHyperbolicWithGlobalCflAndMPIInterfaceFaces(
          initial, 0.0, kEndTime, kCfl, localMesh, mpi.communicator());
  const dgsem::Field3D exact = spatial.sampleScalar(
      [](double x, double y, double z) {
        return exactSolution(x, y, z, kEndTime);
      });
  const dgsem::Field3D error = numerical - exact;
  dgsem::Field3D visualization(3, reference.numNodes(),
                               localMesh.numLocalElements());
  visualization.var(0) = numerical.var(0);
  visualization.var(1) = exact.var(0);
  visualization.var(2) = error.var(0);
  dgsem::writeMPIFieldSolutionVtu3D(
      outputDirectory / "vtk", "linear_advection_3d_final", reference,
      localMesh.mesh(), localMesh, visualization,
      {"scalar", "exact", "error"}, kEndTime, mpi.communicator());

  const double initialMass = dgsem::mpiAllReduceSum(
      localIntegral(spatial, initial), mpi.communicator());
  const double finalMass = dgsem::mpiAllReduceSum(
      localIntegral(spatial, numerical), mpi.communicator());
  const double rmsL2Error =
      solver.globalVariableL2Norm(error, 0, mpi.communicator());
  const double localMaxError = error.var(0).cwiseAbs().maxCoeff();
  const double maxError =
      dgsem::mpiAllReduceMax(localMaxError, mpi.communicator());

  const std::filesystem::path analysisPath =
      outputDirectory / "linear_advection_3d_mpi_analysis.csv";
  if (mpi.isRoot()) {
    const auto processGrid = partition.processGrid();
    writeAnalysisCsv(analysisPath, degree, numElementsX, numElementsY,
                     numElementsZ, mpi.size(), estimatedDt, numSteps,
                     initialMass, finalMass, rmsL2Error, maxError);
    std::cout << "DGSEM 3D periodic linear advection with MPI\n"
              << "MPI ranks      : " << mpi.size() << '\n'
              << "MPI topology   : " << processGrid[0] << " x "
              << processGrid[1] << " x " << processGrid[2]
              << " Cartesian blocks\n"
              << "N / elements  : " << degree << " / " << numElementsX
              << " x " << numElementsY << " x " << numElementsZ << '\n'
              << "RMS L2 error   : " << std::setprecision(12)
              << rmsL2Error << '\n'
              << "Max error      : " << maxError << '\n'
              << "Mass change    : " << finalMass - initialMass << '\n'
              << "Analysis CSV   : " << analysisPath << '\n'
              << "Initial PVTU   : "
              << dgsem::mpiPvtuPath3D(outputDirectory / "vtk",
                                      "linear_advection_3d_initial")
              << '\n'
              << "Final PVTU     : "
              << dgsem::mpiPvtuPath3D(outputDirectory / "vtk",
                                      "linear_advection_3d_final")
              << '\n';
  }
  return 0;
}
