#include "dgsem/core/2d/mesh_cache_2d.hpp"
#include "dgsem/core/2d/quad/cartesian_quad_mesh_2d.hpp"
#include "dgsem/core/2d/static_element_partition_2d.hpp"
#include "dgsem/core/2d/static_local_mesh_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void requireNear(double actual, double expected, double tolerance,
                 const char* message) {
  if (std::abs(actual - expected) > tolerance) {
    throw std::runtime_error(message);
  }
}

int countOwnedInteriorInterfaces(const dgsem::MeshTopology2D& topology,
                                 const dgsem::StaticElementPartition2D& partition) {
  int count = 0;
  for (int face = 0; face < topology.numFaces; ++face) {
    const int firstElement = topology.faceToElement(0, face);
    const int secondElement = topology.faceToElement(1, face);
    if (firstElement >= 0 && secondElement >= 0 &&
        partition.ownsGlobalElement(firstElement) &&
        partition.ownsGlobalElement(secondElement)) {
      ++count;
    }
  }
  for (const dgsem::PeriodicFacePair2D& pair : topology.periodicFacePairs) {
    if (partition.ownsGlobalElement(pair.primaryElement) &&
        partition.ownsGlobalElement(pair.secondaryElement)) {
      ++count;
    }
  }
  return count;
}

int countMPIInterfaces(const dgsem::MeshTopology2D& topology,
                       const dgsem::StaticElementPartition2D& partition) {
  int count = 0;
  for (int face = 0; face < topology.numFaces; ++face) {
    const int firstElement = topology.faceToElement(0, face);
    const int secondElement = topology.faceToElement(1, face);
    if (firstElement >= 0 && secondElement >= 0 &&
        partition.ownsGlobalElement(firstElement) !=
            partition.ownsGlobalElement(secondElement)) {
      ++count;
    }
  }
  for (const dgsem::PeriodicFacePair2D& pair : topology.periodicFacePairs) {
    if (partition.ownsGlobalElement(pair.primaryElement) !=
        partition.ownsGlobalElement(pair.secondaryElement)) {
      ++count;
    }
  }
  return count;
}

double localMeshArea(const dgsem::UnstructuredQuadMesh2D& mesh,
                     const dgsem::OrthonormalLegendre2D& reference) {
  double area = 0.0;
  for (int element = 0; element < mesh.numElements(); ++element) {
    area +=
        (reference.weights().array() * mesh.jacobians().col(element).array()).sum();
  }
  return area;
}

void checkNonperiodicPartition(const dgsem::MPIEnvironment& mpi) {
  const dgsem::OrthonormalLegendre2D reference(3);
  const dgsem::CartesianQuadMesh2D globalMesh(0.0, 5.0, -1.0, 1.0, 5, 2,
                                             reference);
  const dgsem::StaticElementPartition2D partition(
      globalMesh.numElements(), mpi.rank(), mpi.size());
  const dgsem::StaticLocalMesh2D local =
      dgsem::buildStaticLocalCartesianMesh2D(globalMesh, partition, reference);

  require(local.numLocalElements() == partition.localNumElements(),
          "StaticLocalMesh2D local element count mismatch.");
  if (partition.localNumElements() == 0) {
    require(!local.hasMesh(), "StaticLocalMesh2D empty ranks should not own a mesh.");
    return;
  }

  require(local.hasMesh(), "StaticLocalMesh2D non-empty rank missing mesh.");
  const dgsem::UnstructuredQuadMesh2D& mesh = local.mesh();
  require(mesh.numElements() == partition.localNumElements(),
          "StaticLocalMesh2D mesh element count mismatch.");

  for (int localElement = 0; localElement < local.numLocalElements();
       ++localElement) {
    const int globalElement = local.globalElement(localElement);
    require(globalElement == partition.globalElement(localElement),
            "StaticLocalMesh2D local-to-global element mapping mismatch.");
    for (int node = 0; node < reference.numNodes(); ++node) {
      requireNear(mesh.x()(node, localElement),
                  globalMesh.x()(node, globalElement), 1.0e-12,
                  "StaticLocalMesh2D local x geometry mismatch.");
      requireNear(mesh.y()(node, localElement),
                  globalMesh.y()(node, globalElement), 1.0e-12,
                  "StaticLocalMesh2D local y geometry mismatch.");
    }
  }

  for (int localFace = 0; localFace < mesh.numFaces(); ++localFace) {
    const int globalFace = local.globalFace(localFace);
    require(globalFace >= 0 && globalFace < globalMesh.numFaces(),
            "StaticLocalMesh2D local-to-global face out of range.");
  }

  const dgsem::MeshComputationCache2D cache =
      dgsem::buildMeshComputationCache2D(mesh.topology());
  require(static_cast<int>(cache.interfaces.size()) ==
              countOwnedInteriorInterfaces(globalMesh.topology(), partition),
          "StaticLocalMesh2D local interface count mismatch.");
  require(static_cast<int>(local.mpiInterfaceFaces().size()) ==
              countMPIInterfaces(globalMesh.topology(), partition),
          "StaticLocalMesh2D MPI interface count mismatch.");

  for (const dgsem::StaticMeshMPIInterfaceFace2D& interfaceFace :
       local.mpiInterfaceFaces()) {
    require(interfaceFace.localElement >= 0 &&
                interfaceFace.localElement < local.numLocalElements(),
            "StaticLocalMesh2D MPI interface local element out of range.");
    require(interfaceFace.neighborRank >= 0 &&
                interfaceFace.neighborRank < mpi.size() &&
                interfaceFace.neighborRank != mpi.rank(),
            "StaticLocalMesh2D MPI interface neighbor rank mismatch.");
    require(interfaceFace.boundaryName ==
                "mpi_rank_" + std::to_string(interfaceFace.neighborRank),
            "StaticLocalMesh2D MPI interface boundary name mismatch.");
  }

  const double globalArea =
      dgsem::mpiAllReduceSum(localMeshArea(mesh, reference), mpi.communicator());
  requireNear(globalArea, 10.0, 1.0e-12,
              "StaticLocalMesh2D partitioned area mismatch.");
}

void checkPeriodicPartition(const dgsem::MPIEnvironment& mpi) {
  const dgsem::OrthonormalLegendre2D reference(2);
  dgsem::CartesianPeriodicFaces2D periodicFaces;
  periodicFaces.x = true;
  const dgsem::CartesianQuadMesh2D globalMesh(
      0.0, 4.0, 0.0, 1.0, 4, 1, reference, periodicFaces);

  const dgsem::StaticElementPartition2D allOwnedPartition(
      globalMesh.numElements(), 0, 1);
  const dgsem::StaticLocalMesh2D allOwned =
      dgsem::buildStaticLocalCartesianMesh2D(globalMesh, allOwnedPartition,
                                             reference);
  require(allOwned.hasMesh(), "StaticLocalMesh2D full periodic mesh missing.");
  require(static_cast<int>(allOwned.mesh().topology().periodicFacePairs.size()) ==
              static_cast<int>(globalMesh.topology().periodicFacePairs.size()),
          "StaticLocalMesh2D local periodic pair count mismatch.");

  const dgsem::StaticElementPartition2D partition(
      globalMesh.numElements(), mpi.rank(), mpi.size());
  const dgsem::StaticLocalMesh2D local =
      dgsem::buildStaticLocalCartesianMesh2D(globalMesh, partition, reference);
  int localPeriodicMPI = 0;
  for (const dgsem::StaticMeshMPIInterfaceFace2D& interfaceFace :
       local.mpiInterfaceFaces()) {
    if (interfaceFace.periodic) {
      ++localPeriodicMPI;
      require(interfaceFace.boundaryName ==
                  "mpi_periodic_rank_" +
                      std::to_string(interfaceFace.neighborRank),
              "StaticLocalMesh2D periodic MPI boundary name mismatch.");
    }
  }
  const double globalPeriodicMPI =
      dgsem::mpiAllReduceSum(static_cast<double>(localPeriodicMPI),
                             mpi.communicator());
  if (mpi.size() > 1) {
    require(static_cast<int>(globalPeriodicMPI) == 2,
            "StaticLocalMesh2D periodic MPI interface count mismatch.");
  }
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  checkNonperiodicPartition(mpi);
  checkPeriodicPartition(mpi);
  return 0;
}
