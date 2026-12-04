#include "dgsem3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

double initialCondition(double x, double y, double z) {
  return 1.0 + 0.13 * std::sin(1.1 * x - 0.8 * y + 0.6 * z);
}

double maxDifference(const dgsem::Field3D& local,
                     const dgsem::Field3D& global,
                     const dgsem::StaticLocalMesh3D& localMesh) {
  double result = 0.0;
  for (int localElement = 0; localElement < localMesh.numLocalElements();
       ++localElement) {
    const int globalElement = localMesh.globalElement(localElement);
    result = std::max(
        result,
        (local.var(0).col(localElement) -
         global.var(0).col(globalElement))
            .cwiseAbs()
            .maxCoeff());
  }
  return result;
}

double maxAbs(const dgsem::Field3D& field) {
  double result = 0.0;
  for (int variable = 0; variable < field.numVars(); ++variable) {
    if (field.var(variable).size() > 0) {
      result = std::max(result,
                        field.var(variable).cwiseAbs().maxCoeff());
    }
  }
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  constexpr int degree = 2;
  constexpr int nx = 4;
  constexpr int ny = 3;
  constexpr int nz = 2;
  const dgsem::OrthonormalLegendre3D reference(degree);

  // The external-mesh object intentionally receives a topology rather than
  // structured dimensions. Its MPI path therefore depends only on the graph.
  const dgsem::CartesianHexMesh3D topologySource(
      -1.0, 1.0, -0.8, 1.2, -0.6, 0.9, nx, ny, nz, reference,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  auto globalMesh = std::make_shared<dgsem::UnstructuredHexMesh3D>(
      topologySource.topology(), reference);
  const std::vector<int> owners =
      dgsem::buildBalancedGraphElementOwners3D(globalMesh->topology(),
                                               mpi.size());
  const dgsem::GraphPartitionQuality3D partitionQuality =
      dgsem::analyzeGraphPartition3D(globalMesh->topology(), owners,
                                     mpi.size());
  require(partitionQuality.maximumElementsPerPart -
                  partitionQuality.minimumElementsPerPart <=
              1,
          "MPI graph partition is not balanced.");
  const dgsem::StaticElementPartition3D partition(owners, mpi.rank(),
                                                   mpi.size());
  require(partition.localNumElements() > 0,
          "MPI unstructured regression needs one cell per rank.");
  const dgsem::StaticLocalMesh3D localMesh =
      dgsem::buildStaticLocalMesh3D(*globalMesh, partition, reference);
  const dgsem::MPIInterfaceExchangeCache3D exchangeCache(
      localMesh, reference, mpi.communicator());

  auto equation = std::make_shared<dgsem::LinearAdvectionEquation3D>(
      Eigen::Vector3d(0.7, -0.4, 0.2));
  auto flux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  dgsem::DGSpatialOperator3D globalSpatial(reference, globalMesh, equation,
                                            flux, boundary);
  dgsem::DGSpatialOperator3D localSpatial(
      reference, localMesh.meshPtr(), equation, flux, boundary);
  const dgsem::Field3D globalState =
      globalSpatial.sampleScalar(initialCondition);
  const dgsem::Field3D localState =
      localSpatial.sampleScalar(initialCondition);
  const dgsem::Field3D serialRhs =
      globalSpatial.computeHyperbolicRHS(globalState, 0.13);
  const dgsem::Field3D parallelRhs =
      localSpatial.computeHyperbolicRHSWithMPIInterfaceFaces(
          localState, 0.13, localMesh, exchangeCache);
  const double rhsDifference = dgsem::mpiAllReduceMax(
      maxDifference(parallelRhs, serialRhs, localMesh),
      mpi.communicator());
  require(rhsDifference < 3.0e-12,
          "Graph-partitioned unstructured MPI RHS differs from serial.");

  const dgsem::Field3D constant = localSpatial.sampleScalar(
      [](double, double, double) { return 1.25; });
  const double freeStreamResidual = dgsem::mpiAllReduceMax(
      maxAbs(localSpatial.computeHyperbolicRHSWithMPIInterfaceFaces(
          constant, 0.0, localMesh, exchangeCache)),
      mpi.communicator());
  require(freeStreamResidual < 2.0e-12,
          "Graph-partitioned external mesh does not preserve free stream.");

  // A different ownership table must preserve the sampled state and MPI RHS
  // without relying on any file I/O or serialized state.
  std::vector<int> rotatedOwners = owners;
  for (int& owner : rotatedOwners) owner = (owner + 1) % mpi.size();
  const dgsem::StaticElementPartition3D rotatedPartition(
      rotatedOwners, mpi.rank(), mpi.size());
  const dgsem::StaticLocalMesh3D rotatedLocalMesh =
      dgsem::buildStaticLocalMesh3D(*globalMesh, rotatedPartition,
                                    reference);
  const dgsem::MPIInterfaceExchangeCache3D rotatedExchangeCache(
      rotatedLocalMesh, reference, mpi.communicator());
  dgsem::DGSpatialOperator3D rotatedSpatial(
      reference, rotatedLocalMesh.meshPtr(), equation, flux, boundary);
  const dgsem::Field3D rotatedState =
      rotatedSpatial.sampleScalar(initialCondition);
  const double stateDifference = dgsem::mpiAllReduceMax(
      maxDifference(rotatedState, globalState, rotatedLocalMesh),
      mpi.communicator());
  require(stateDifference == 0.0,
          "Graph ownership changed the sampled state.");
  const dgsem::Field3D rotatedRhs =
      rotatedSpatial.computeHyperbolicRHSWithMPIInterfaceFaces(
          rotatedState, 0.13, rotatedLocalMesh, rotatedExchangeCache);
  const double rotatedRhsDifference = dgsem::mpiAllReduceMax(
      maxDifference(rotatedRhs, serialRhs, rotatedLocalMesh),
      mpi.communicator());
  require(rotatedRhsDifference < 3.0e-12,
          "Rotated graph ownership changed the MPI RHS.");

  const auto meshPath = std::filesystem::path(DGSEM_SOURCE_DIR) /
                        "tests/data/3d/two_rotated_hexes.mesh";
  const dgsem::ExternalHexMeshData3D imported =
      dgsem::readExternalHexMeshDistributed3D(meshPath,
                                              mpi.communicator());
  require(imported.topology.numElements == 2 &&
              imported.topology.globalElementIds.size() == 2 &&
              imported.topology.globalElementIds[0] == 100 &&
              imported.topology.globalElementIds[1] == 200,
          "Collective external mesh reader changed persistent ids.");
  bool missingFileRejected = false;
  try {
    (void)dgsem::readExternalHexMeshDistributed3D(
        meshPath.string() + ".missing", mpi.communicator());
  } catch (const std::runtime_error&) {
    missingFileRejected = true;
  }
  const double rejectedRanks = dgsem::mpiAllReduceSum(
      missingFileRejected ? 1.0 : 0.0, mpi.communicator());
  require(rejectedRanks == static_cast<double>(mpi.size()),
          "Collective reader did not report a root I/O failure on all ranks.");
  return 0;
}
