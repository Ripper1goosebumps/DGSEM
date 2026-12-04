#include "dgsem3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

Eigen::Vector3d periodicWarp(double xi, double eta, double zeta) {
  const double warp =
      std::sin(kPi * xi) * std::sin(kPi * eta) * std::sin(kPi * zeta);
  return {xi + 0.08 * warp, eta - 0.06 * warp, zeta + 0.05 * warp};
}

double maxAbs(const dgsem::Field3D& field) {
  double maximum = 0.0;
  for (int variable = 0; variable < field.numVars(); ++variable) {
    maximum = std::max(
        maximum, field.var(variable).cwiseAbs().maxCoeff());
  }
  return maximum;
}

void writeAnalysis(const std::filesystem::path& path, int degree,
                   int numElementsX, int numElementsY, int numElementsZ,
                   int mpiRanks, long long nodalPoints,
                   long long eulerDegreesOfFreedom, double minimumJacobian,
                   double maximumJacobian, double metricResidual,
                   double scalarResidual, double eulerResidual) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open curved free-stream analysis CSV: " +
                             path.string());
  }
  out << "degree,mpi_ranks,num_elements_x,num_elements_y,num_elements_z,"
         "nodal_points,euler_dofs,min_jacobian,max_jacobian,"
         "metric_identity_residual,scalar_rhs_max,euler_rhs_max\n";
  out << std::setprecision(16) << degree << ',' << mpiRanks << ','
      << numElementsX << ',' << numElementsY << ',' << numElementsZ << ','
      << nodalPoints << ',' << eulerDegreesOfFreedom << ','
      << minimumJacobian << ',' << maximumJacobian << ',' << metricResidual
      << ',' << scalarResidual << ',' << eulerResidual << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  const std::filesystem::path outputDirectory =
      argc > 1
          ? std::filesystem::path(argv[1])
          : std::filesystem::path(
                "docs/results/3d/mesh/curvilinear_hex_free_stream");
  const int degree = argc > 2 ? std::stoi(argv[2]) : 4;
  const int numElementsX = argc > 3 ? std::stoi(argv[3]) : 3;
  const int numElementsY = argc > 4 ? std::stoi(argv[4]) : 3;
  const int numElementsZ = argc > 5 ? std::stoi(argv[5]) : 3;
  if (degree < 1 || numElementsX < 1 || numElementsY < 1 ||
      numElementsZ < 1) {
    throw std::invalid_argument(
        "Degree and curvilinear element counts must be >= 1.");
  }

  const dgsem::OrthonormalLegendre3D reference(degree);
  const int numGlobalElements =
      dgsem::CartesianHexMeshGenerator3D::numElements(
          numElementsX, numElementsY, numElementsZ);
  if (numGlobalElements < mpi.size()) {
    throw std::invalid_argument(
        "Curved free-stream example requires at least one element per rank.");
  }
  const dgsem::StaticElementPartition3D partition(
      numElementsX, numElementsY, numElementsZ, mpi.rank(), mpi.size());
  const dgsem::StaticLocalMesh3D localMesh =
      dgsem::buildStaticLocalCurvilinearHexMesh3D(
          numElementsX, numElementsY, numElementsZ, reference, partition,
          periodicWarp,
          dgsem::CartesianPeriodicFaces3D{true, true, true});
  const dgsem::MPIInterfaceExchangeCache3D exchangeCache(
      localMesh, reference, mpi.communicator());

  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  auto scalarEquation = std::make_shared<dgsem::LinearAdvectionEquation3D>(
      Eigen::Vector3d(0.7, -0.4, 0.2));
  dgsem::DGSpatialOperator3D scalarSpatial(
      reference, localMesh.meshPtr(), scalarEquation, surfaceFlux, boundary);
  const dgsem::Field3D scalarState = scalarSpatial.sampleScalar(
      [](double, double, double) { return 1.25; });
  const dgsem::Field3D scalarRhs =
      scalarSpatial.computeHyperbolicRHSWithMPIInterfaceFaces(
          scalarState, 0.0, localMesh, exchangeCache);

  auto eulerEquation = std::make_shared<dgsem::EulerEquation3D>(1.4);
  auto ranochaVolume =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral3D>(
          std::make_shared<dgsem::EulerRanochaFlux3D>());
  dgsem::DGSpatialOperator3D eulerSpatial(
      reference, localMesh.meshPtr(), eulerEquation, surfaceFlux, boundary,
      ranochaVolume);
  const dgsem::EulerState3D freeStream =
      eulerEquation->primitiveToConservative(1.1, 0.3, -0.12, 0.08, 0.95);
  const dgsem::Field3D eulerState = eulerSpatial.sample(
      [&](double, double, double) { return freeStream; });
  const dgsem::Field3D eulerRhs =
      eulerSpatial.computeHyperbolicRHSWithMPIInterfaceFaces(
          eulerState, 0.0, localMesh, exchangeCache);

  const double minimumJacobian = dgsem::mpiAllReduceMin(
      localMesh.mesh().jacobians().minCoeff(), mpi.communicator());
  const double maximumJacobian = dgsem::mpiAllReduceMax(
      localMesh.mesh().jacobians().maxCoeff(), mpi.communicator());
  const double metricResidual = dgsem::mpiAllReduceMax(
      dgsem::maxDiscreteMetricIdentityResidual3D(reference,
                                                 localMesh.mesh()),
      mpi.communicator());
  const double scalarResidual =
      dgsem::mpiAllReduceMax(maxAbs(scalarRhs), mpi.communicator());
  const double eulerResidual =
      dgsem::mpiAllReduceMax(maxAbs(eulerRhs), mpi.communicator());

  dgsem::Field3D visualization(
      4, reference.numNodes(), localMesh.numLocalElements());
  visualization.var(0) = scalarState.var(0);
  visualization.var(1) = eulerState.var(dgsem::EulerEquation3D::kDensityIndex);
  visualization.var(2).setConstant(0.95);
  visualization.var(3) = localMesh.mesh().jacobians();
  dgsem::writeMPIFieldSolutionVtu3D(
      outputDirectory / "vtk", "curvilinear_hex_free_stream_3d", reference,
      localMesh.mesh(), localMesh, visualization,
      {"scalar", "density", "pressure", "jacobian"}, 0.0,
      mpi.communicator());

  const long long nodes1D = reference.numNodes1D();
  const long long nodalPoints =
      static_cast<long long>(numGlobalElements) * nodes1D * nodes1D *
      nodes1D;
  const long long eulerDegreesOfFreedom = 5 * nodalPoints;
  const std::filesystem::path analysisPath =
      outputDirectory / "curvilinear_hex_free_stream_3d_analysis.csv";
  if (mpi.isRoot()) {
    const auto processGrid = partition.processGrid();
    writeAnalysis(analysisPath, degree, numElementsX, numElementsY,
                  numElementsZ, mpi.size(), nodalPoints,
                  eulerDegreesOfFreedom, minimumJacobian, maximumJacobian,
                  metricResidual, scalarResidual, eulerResidual);
    const dgsem::RusanovFlux3D rusanov;
    const dgsem::EulerRanochaFlux3D ranocha;
    std::cout << "DGSEM 3D curvilinear free-stream preservation\n"
              << "Geometry       : isoparametric LGL / invariant-curl metrics\n"
              << "Surface flux   : " << rusanov.name() << '\n'
              << "Euler volume   : " << ranocha.name() << '\n'
              << "MPI ranks      : " << mpi.size() << '\n'
              << "MPI topology   : " << processGrid[0] << " x "
              << processGrid[1] << " x " << processGrid[2]
              << " Cartesian blocks\n"
              << "Degree         : " << degree << '\n'
              << "Elements       : " << numElementsX << " x "
              << numElementsY << " x " << numElementsZ << '\n'
              << "Nodal points   : " << nodalPoints << '\n'
              << "Euler DOFs     : " << eulerDegreesOfFreedom << '\n'
              << std::scientific << std::setprecision(6)
              << "Jacobian range : [" << minimumJacobian << ", "
              << maximumJacobian << "]\n"
              << "Metric residual: " << metricResidual << '\n'
              << "Scalar RHS max : " << scalarResidual << '\n'
              << "Euler RHS max  : " << eulerResidual << '\n'
              << "Analysis CSV   : " << analysisPath << '\n'
              << "PVTU           : "
              << dgsem::mpiPvtuPath3D(
                     outputDirectory / "vtk",
                     "curvilinear_hex_free_stream_3d")
              << '\n';
  }
  return 0;
}
