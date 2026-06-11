#include "dgsem/core/2d/quad/cartesian_quad_mesh_2d.hpp"
#include "dgsem/core/2d/static_element_partition_2d.hpp"
#include "dgsem/core/2d/static_local_mesh_2d.hpp"
#include "dgsem/equations/2d/euler_2d.hpp"
#include "dgsem/operators/2d/volume_integral_2d.hpp"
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

dgsem::Field2D sampleEulerState(const dgsem::EulerEquation2D& equation,
                                const dgsem::Mesh2D& mesh) {
  dgsem::Field2D state(equation.numVars(), mesh.numNodesPerElement(),
                       mesh.numElements());
  for (int element = 0; element < mesh.numElements(); ++element) {
    for (int node = 0; node < mesh.numNodesPerElement(); ++node) {
      const double x = mesh.x()(node, element);
      const double y = mesh.y()(node, element);
      const double rho = 1.0 + 0.08 * std::sin(1.7 * x + 0.3 * y);
      const double velocityX = 0.25 + 0.04 * std::cos(0.5 * x - 1.2 * y);
      const double velocityY = -0.15 + 0.03 * std::sin(1.1 * x + 0.9 * y);
      const double pressure = 1.0 + 0.06 * std::cos(0.7 * x + 0.4 * y);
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

double localMaxDifference(const dgsem::Field2D& localRhs,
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

void checkVolumeIntegral(
    const dgsem::VolumeIntegral2D& volumeIntegral,
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::CartesianQuadMesh2D& globalMesh,
    const dgsem::EulerEquation2D& equation,
    const dgsem::Field2D& globalState,
    const dgsem::StaticLocalMesh2D& localMesh,
    const dgsem::MPIEnvironment& mpi) {
  const dgsem::Field2D globalRhs =
      volumeIntegral.computeVolumeRHS(reference, globalMesh, equation,
                                      globalState);

  double localMaximum = 0.0;
  if (localMesh.hasMesh()) {
    const dgsem::Field2D localState =
        dgsem::extractLocalField2D(globalState, localMesh);
    const dgsem::Field2D localRhs =
        volumeIntegral.computeVolumeRHS(reference, localMesh.mesh(), equation,
                                        localState);
    localMaximum = localMaxDifference(localRhs, globalRhs, localMesh);
  }

  const double globalMaximum =
      dgsem::mpiAllReduceMax(localMaximum, mpi.communicator());
  require(globalMaximum < 1.0e-11,
          "Local Euler volume RHS must match restricted global volume RHS.");
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);

  const dgsem::OrthonormalLegendre2D reference(3);
  const dgsem::EulerEquation2D equation(1.4);
  const dgsem::CartesianQuadMesh2D globalMesh(0.0, 2.0, -0.5, 1.0, 5, 3,
                                             reference);
  const dgsem::StaticElementPartition2D partition(
      globalMesh.numElements(), mpi.rank(), mpi.size());
  const dgsem::StaticLocalMesh2D localMesh =
      dgsem::buildStaticLocalCartesianMesh2D(globalMesh, partition, reference);
  const dgsem::Field2D globalState = sampleEulerState(equation, globalMesh);

  const dgsem::StandardVolumeIntegral2D standardVolumeIntegral;
  checkVolumeIntegral(standardVolumeIntegral, reference, globalMesh, equation,
                      globalState, localMesh, mpi);

  const dgsem::FluxDifferencingVolumeIntegral2D fluxDifferencingVolumeIntegral(
      std::make_shared<dgsem::EulerRanochaFlux2D>());
  checkVolumeIntegral(fluxDifferencingVolumeIntegral, reference, globalMesh,
                      equation, globalState, localMesh, mpi);

  return 0;
}
