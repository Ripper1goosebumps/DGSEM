#include "dgsem/core/2d/quad/cartesian_quad_mesh_2d.hpp"
#include "dgsem/core/2d/static_element_partition_2d.hpp"
#include "dgsem/core/2d/static_local_mesh_2d.hpp"
#include "dgsem/equations/2d/euler_2d.hpp"
#include "dgsem/fluxes/2d/hyperbolic_numerical_flux_2d.hpp"
#include "dgsem/operators/2d/solver_2d.hpp"
#include "dgsem/operators/2d/spatial_operator_2d.hpp"
#include "dgsem/time/2d/time_integrator_2d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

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

dgsem::Field2D sampleEulerState(const dgsem::EulerEquation2D& equation,
                                const dgsem::Mesh2D& mesh) {
  dgsem::Field2D state(equation.numVars(), mesh.numNodesPerElement(),
                       mesh.numElements());
  for (int element = 0; element < mesh.numElements(); ++element) {
    for (int node = 0; node < mesh.numNodesPerElement(); ++node) {
      const double x = mesh.x()(node, element);
      const double y = mesh.y()(node, element);
      const double rho = 1.0 + 0.07 * std::sin(0.9 * x + 1.3 * y);
      const double velocityX = 0.28 + 0.05 * std::cos(1.1 * x - 0.2 * y);
      const double velocityY = -0.11 + 0.04 * std::sin(0.4 * x + 1.7 * y);
      const double pressure = 1.0 + 0.05 * std::cos(0.6 * x - 0.8 * y);
      const Eigen::Vector4d conservative =
          equation.primitiveToConservative(rho, velocityX, velocityY,
                                           pressure);
      for (int variable = 0; variable < equation.numVars(); ++variable) {
        state.var(variable)(node, element) = conservative(variable);
      }
    }
  }
  return state;
}

int periodicNeighbor(const dgsem::MeshTopology2D& topology, int element,
                     int face) {
  for (const dgsem::PeriodicFacePair2D& pair : topology.periodicFacePairs) {
    if (pair.primaryElement == element && pair.primaryFace == face) {
      return pair.secondaryElement;
    }
    if (pair.secondaryElement == element && pair.secondaryFace == face) {
      return pair.primaryElement;
    }
  }
  return -1;
}

bool hasOnlyOwnedNeighbors(const dgsem::MeshTopology2D& topology,
                           const dgsem::StaticElementPartition2D& partition,
                           int globalElement) {
  for (int localFace = 0; localFace < topology.numFacesPerElement;
       ++localFace) {
    const int face = topology.elementToFace(localFace, globalElement);
    int neighbor = -1;
    const int firstElement = topology.faceToElement(0, face);
    const int secondElement = topology.faceToElement(1, face);
    if (firstElement >= 0 && secondElement >= 0) {
      neighbor = firstElement == globalElement ? secondElement : firstElement;
    } else {
      neighbor = periodicNeighbor(topology, globalElement, face);
    }

    if (neighbor < 0 || !partition.ownsGlobalElement(neighbor)) {
      return false;
    }
  }
  return true;
}

double compareFullyLocalElements(
    const dgsem::Field2D& localRhs, const dgsem::Field2D& globalRhs,
    const dgsem::StaticLocalMesh2D& localMesh,
    const dgsem::MeshTopology2D& globalTopology, int& comparedElements) {
  double maximum = 0.0;
  for (int localElement = 0; localElement < localMesh.numLocalElements();
       ++localElement) {
    const int globalElement = localMesh.globalElement(localElement);
    if (!hasOnlyOwnedNeighbors(globalTopology, localMesh.partition(),
                               globalElement)) {
      continue;
    }
    ++comparedElements;
    for (int variable = 0; variable < localRhs.numVars(); ++variable) {
      const double diff =
          (localRhs.var(variable).col(localElement) -
           globalRhs.var(variable).col(globalElement))
              .cwiseAbs()
              .maxCoeff();
      maximum = std::max(maximum, diff);
    }
  }
  return maximum;
}

double compareAllLocalElements(const dgsem::Field2D& localRhs,
                               const dgsem::Field2D& globalRhs,
                               const dgsem::StaticLocalMesh2D& localMesh) {
  double maximum = 0.0;
  for (int localElement = 0; localElement < localMesh.numLocalElements();
       ++localElement) {
    const int globalElement = localMesh.globalElement(localElement);
    for (int variable = 0; variable < localRhs.numVars(); ++variable) {
      const double diff =
          (localRhs.var(variable).col(localElement) -
           globalRhs.var(variable).col(globalElement))
              .cwiseAbs()
              .maxCoeff();
      maximum = std::max(maximum, diff);
    }
  }
  return maximum;
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);

  const dgsem::OrthonormalLegendre2D reference(3);
  auto equation = std::make_shared<dgsem::EulerEquation2D>(1.4);
  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto globalBoundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  dgsem::CartesianPeriodicFaces2D periodicFaces;
  periodicFaces.x = true;
  periodicFaces.y = true;
  auto globalMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      0.0, 2.0, -1.0, 1.0, 8, 16, reference, periodicFaces);
  dgsem::DGSpatialOperator2D globalSpatial(reference, globalMesh, equation,
                                           flux, globalBoundary);
  constexpr double cfl = 0.2;
  constexpr double timeAdvanceCfl = 0.05;
  constexpr double finalTime = 0.01;
  const dgsem::Field2D globalState =
      sampleEulerState(*equation, *globalMesh);
  const dgsem::Field2D globalRhs =
      globalSpatial.computeHyperbolicRHS(globalState);
  const double globalDt =
      globalSpatial.estimateHyperbolicDt(globalState, cfl);
  const double globalDensityResidualL2 = globalSpatial.variableL2Norm(
      globalRhs, dgsem::EulerEquation2D::kDensityIndex);
  dgsem::DGSolver2D globalSolver(
      globalSpatial, std::make_shared<dgsem::SSPRK3Integrator2D>());
  const dgsem::Field2D globalAdvancedState =
      globalSolver.solveHyperbolicWithCfl(globalState, 0.0, finalTime,
                                          timeAdvanceCfl);

  const dgsem::StaticElementPartition2D partition(
      globalMesh->numElements(), mpi.rank(), mpi.size());
  const dgsem::StaticLocalMesh2D localMesh =
      dgsem::buildStaticLocalCartesianMesh2D(*globalMesh, partition,
                                             reference);

  double localInteriorMaximum = 0.0;
  double localPartitionedMaximum = 0.0;
  double localAdvancedStateMaximum = 0.0;
  double localGlobalDtDifference = 0.0;
  double localGlobalDensityResidualL2Difference = 0.0;
  int localComparedInteriorElements = 0;
  if (localMesh.hasMesh()) {
    auto localMeshPtr =
        std::make_shared<dgsem::UnstructuredQuadMesh2D>(localMesh.mesh().topology(),
                                                       reference);
    auto localBoundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    dgsem::DGSpatialOperator2D localSpatial(reference, localMeshPtr, equation,
                                            flux, localBoundary);
    const dgsem::Field2D localState =
        dgsem::extractLocalField2D(globalState, localMesh);
    dgsem::DGSolver2D localSolver(
        localSpatial, std::make_shared<dgsem::SSPRK3Integrator2D>());

    const dgsem::Field2D localInteriorRhs =
        localSpatial.computeHyperbolicRHSWithInteriorFaces(localState);
    localInteriorMaximum = compareFullyLocalElements(
        localInteriorRhs, globalRhs, localMesh, globalMesh->topology(),
        localComparedInteriorElements);

    const dgsem::Field2D localPartitionedRhs =
        localSpatial.computeHyperbolicRHSWithMPIInterfaceFaces(
            localState, localMesh, mpi.communicator());
    localPartitionedMaximum = compareAllLocalElements(
        localPartitionedRhs, globalRhs, localMesh);

    const double partitionedGlobalDt =
        localSpatial.estimateGlobalHyperbolicDt(localState, cfl,
                                                mpi.communicator());
    const double partitionedDensityResidualL2 =
        localSpatial.globalVariableL2Norm(
            localPartitionedRhs, dgsem::EulerEquation2D::kDensityIndex,
            mpi.communicator());
    localGlobalDtDifference = std::abs(partitionedGlobalDt - globalDt);
    localGlobalDensityResidualL2Difference =
        std::abs(partitionedDensityResidualL2 - globalDensityResidualL2);

    const dgsem::Field2D localAdvancedState =
        localSolver.solveHyperbolicWithGlobalCflAndMPIInterfaceFaces(
            localState, 0.0, finalTime, timeAdvanceCfl, localMesh,
            mpi.communicator());
    localAdvancedStateMaximum = compareAllLocalElements(
        localAdvancedState, globalAdvancedState, localMesh);
  }

  const double globalInteriorMaximum =
      dgsem::mpiAllReduceMax(localInteriorMaximum, mpi.communicator());
  const double globalPartitionedMaximum =
      dgsem::mpiAllReduceMax(localPartitionedMaximum, mpi.communicator());
  const double globalAdvancedStateMaximum =
      dgsem::mpiAllReduceMax(localAdvancedStateMaximum, mpi.communicator());
  const double globalComparedInteriorElements =
      dgsem::mpiAllReduceSum(static_cast<double>(localComparedInteriorElements),
                             mpi.communicator());
  const double globalDtDifference =
      dgsem::mpiAllReduceMax(localGlobalDtDifference, mpi.communicator());
  const double globalDensityResidualL2Difference =
      dgsem::mpiAllReduceMax(localGlobalDensityResidualL2Difference,
                             mpi.communicator());
  require(globalComparedInteriorElements > 0.0,
          "Partitioned Euler RHS test did not compare interior-only elements.");
  require(globalInteriorMaximum < 1.0e-11,
          "Local interior-face Euler RHS must match global RHS on fully local elements.");
  require(globalPartitionedMaximum < 1.0e-11,
          "Partitioned Euler RHS with MPI ghost interfaces must match global RHS.");
  require(globalAdvancedStateMaximum < 5.0e-11,
          "Partitioned Euler time advance must match global serial time advance.");
  requireNear(globalDtDifference, 0.0, 1.0e-13,
              "Partitioned global Euler dt must match global mesh dt.");
  requireNear(globalDensityResidualL2Difference, 0.0, 1.0e-12,
              "Partitioned global density residual L2 must match global mesh residual L2.");

  return 0;
}
