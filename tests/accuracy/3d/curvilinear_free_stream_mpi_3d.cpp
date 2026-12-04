#include "dgsem3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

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

void requireExactOppositeMPIMetrics(
    const dgsem::StaticLocalMesh3D& localMesh,
    const dgsem::OrthonormalLegendre3D& reference,
    const dgsem::MPIInterfaceExchangeCache3D& exchangeCache) {
  dgsem::Field3D faceMetrics(3, reference.numNodes(),
                             localMesh.numLocalElements());
  for (int variable = 0; variable < 3; ++variable) {
    faceMetrics.var(variable).setZero();
  }
  const Eigen::MatrixXi& faceNodeIndices = reference.faceNodeIndices();
  for (int interfaceIndex = 0;
       interfaceIndex <
       static_cast<int>(localMesh.mpiInterfaceFaces().size());
       ++interfaceIndex) {
    const dgsem::StaticMeshMPIInterfaceFace3D& face =
        localMesh.mpiInterfaceFaces()[interfaceIndex];
    const Eigen::MatrixXd& canonical =
        exchangeCache.canonicalScaledNormals()[interfaceIndex];
    for (int v = 1; v + 1 < reference.numNodes1D(); ++v) {
      for (int u = 1; u + 1 < reference.numNodes1D(); ++u) {
        const int faceNode = reference.faceLocalNodeIndex(u, v);
        const int volumeNode =
            faceNodeIndices(face.localFaceInElement, faceNode);
        for (int component = 0; component < 3; ++component) {
          faceMetrics.var(component)(volumeNode, face.localElement) =
              canonical(faceNode, component);
        }
      }
    }
  }
  const std::vector<Eigen::MatrixXd>& remoteMetrics =
      exchangeCache.exchangeFaceStates(faceMetrics);
  for (int interfaceIndex = 0;
       interfaceIndex < static_cast<int>(remoteMetrics.size());
       ++interfaceIndex) {
    const Eigen::MatrixXd& local =
        exchangeCache.canonicalScaledNormals()[interfaceIndex];
    for (int v = 1; v + 1 < reference.numNodes1D(); ++v) {
      for (int u = 1; u + 1 < reference.numNodes1D(); ++u) {
        const int node = reference.faceLocalNodeIndex(u, v);
        require((local.row(node) + remoteMetrics[interfaceIndex].row(node))
                        .cwiseAbs()
                        .maxCoeff() == 0.0,
                "MPI common scaled normals are not exact negatives.");
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  constexpr int degree = 4;
  constexpr int numElementsX = 3;
  constexpr int numElementsY = 2;
  constexpr int numElementsZ = 2;
  const dgsem::OrthonormalLegendre3D reference(degree);
  auto globalMesh = std::make_shared<dgsem::CurvilinearHexMesh3D>(
      numElementsX, numElementsY, numElementsZ, reference, periodicWarp,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  const dgsem::StaticElementPartition3D partition(
      numElementsX, numElementsY, numElementsZ, mpi.rank(), mpi.size());
  require(partition.localNumElements() > 0,
          "Curved MPI free-stream test needs at least one cell per rank.");
  const dgsem::StaticLocalMesh3D extractedLocalMesh =
      dgsem::buildStaticLocalMesh3D(*globalMesh, partition, reference);
  const dgsem::StaticLocalMesh3D localMesh =
      dgsem::buildStaticLocalCurvilinearHexMesh3D(
          numElementsX, numElementsY, numElementsZ, reference, partition,
          periodicWarp,
          dgsem::CartesianPeriodicFaces3D{true, true, true});
  require(localMesh.localToGlobalElement() ==
                  extractedLocalMesh.localToGlobalElement() &&
              localMesh.localToGlobalNode() ==
                  extractedLocalMesh.localToGlobalNode() &&
              localMesh.localToGlobalFace() ==
                  extractedLocalMesh.localToGlobalFace(),
          "Direct and extracted curved local-mesh ids differ.");
  double localGeometryDifference = 0.0;
#define DGSEM_ACCUMULATE_GEOMETRY_DIFFERENCE(accessor)                    \
  localGeometryDifference = std::max(                                    \
      localGeometryDifference,                                           \
      (localMesh.mesh().accessor() -                                     \
       extractedLocalMesh.mesh().accessor())                             \
          .cwiseAbs()                                                     \
          .maxCoeff())
  DGSEM_ACCUMULATE_GEOMETRY_DIFFERENCE(x);
  DGSEM_ACCUMULATE_GEOMETRY_DIFFERENCE(y);
  DGSEM_ACCUMULATE_GEOMETRY_DIFFERENCE(z);
  DGSEM_ACCUMULATE_GEOMETRY_DIFFERENCE(jacobians);
  DGSEM_ACCUMULATE_GEOMETRY_DIFFERENCE(ja1x);
  DGSEM_ACCUMULATE_GEOMETRY_DIFFERENCE(ja1y);
  DGSEM_ACCUMULATE_GEOMETRY_DIFFERENCE(ja1z);
  DGSEM_ACCUMULATE_GEOMETRY_DIFFERENCE(ja2x);
  DGSEM_ACCUMULATE_GEOMETRY_DIFFERENCE(ja2y);
  DGSEM_ACCUMULATE_GEOMETRY_DIFFERENCE(ja2z);
  DGSEM_ACCUMULATE_GEOMETRY_DIFFERENCE(ja3x);
  DGSEM_ACCUMULATE_GEOMETRY_DIFFERENCE(ja3y);
  DGSEM_ACCUMULATE_GEOMETRY_DIFFERENCE(ja3z);
  DGSEM_ACCUMULATE_GEOMETRY_DIFFERENCE(faceScaledNormalsX);
  DGSEM_ACCUMULATE_GEOMETRY_DIFFERENCE(faceScaledNormalsY);
  DGSEM_ACCUMULATE_GEOMETRY_DIFFERENCE(faceScaledNormalsZ);
#undef DGSEM_ACCUMULATE_GEOMETRY_DIFFERENCE
  require(dgsem::mpiAllReduceMax(localGeometryDifference,
                                 mpi.communicator()) < 4.0e-13,
          "Direct curved local geometry differs from global extraction.");
  const dgsem::MPIInterfaceExchangeCache3D exchangeCache(
      localMesh, reference, mpi.communicator());
  requireExactOppositeMPIMetrics(localMesh, reference, exchangeCache);

  const double metricResidual = dgsem::mpiAllReduceMax(
      dgsem::maxDiscreteMetricIdentityResidual3D(reference,
                                                 localMesh.mesh()),
      mpi.communicator());
  require(metricResidual < 4.0e-11,
          "MPI-local curved metrics violate the discrete metric identity.");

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
  const double scalarResidual =
      dgsem::mpiAllReduceMax(maxAbs(scalarRhs), mpi.communicator());
  require(scalarResidual < 3.0e-10,
          "MPI DGSEM failed to preserve a scalar curved-mesh free stream.");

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
  const double eulerResidual =
      dgsem::mpiAllReduceMax(maxAbs(eulerRhs), mpi.communicator());
  require(eulerResidual < 1.0e-9,
          "MPI DGSEM failed to preserve an Euler curved-mesh free stream.");

  // Exercise a fixed fifth-degree geometry with a third-degree solution on
  // the direct local construction path used by production MPI examples.
  const dgsem::OrthonormalLegendre3D mixedSolutionReference(3);
  const dgsem::OrthonormalLegendre3D mixedGeometryReference(5);
  const dgsem::StaticLocalMesh3D mixedLocalMesh =
      dgsem::buildStaticLocalCurvilinearHexMesh3D(
          numElementsX, numElementsY, numElementsZ,
          mixedSolutionReference, mixedGeometryReference, partition,
          periodicWarp,
          dgsem::CartesianPeriodicFaces3D{true, true, true});
  const dgsem::MPIInterfaceExchangeCache3D mixedExchangeCache(
      mixedLocalMesh, mixedSolutionReference, mpi.communicator());
  auto mixedEquation =
      std::make_shared<dgsem::LinearAdvectionEquation3D>(
          Eigen::Vector3d(0.7, -0.4, 0.2));
  dgsem::DGSpatialOperator3D mixedSpatial(
      mixedSolutionReference, mixedLocalMesh.meshPtr(), mixedEquation,
      surfaceFlux, boundary);
  const dgsem::Field3D mixedState = mixedSpatial.sampleScalar(
      [](double, double, double) { return 1.25; });
  const double mixedResidual = dgsem::mpiAllReduceMax(
      maxAbs(mixedSpatial.computeHyperbolicRHSWithMPIInterfaceFaces(
          mixedState, 0.0, mixedLocalMesh, mixedExchangeCache)),
      mpi.communicator());
  require(mixedResidual < 1.0e-9,
          "Mixed geometry/solution degree failed MPI free-stream "
          "preservation.");
  return 0;
}
