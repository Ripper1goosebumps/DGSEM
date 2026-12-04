#include "dgsem3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

double maxDifference(const dgsem::Field3D& local,
                     const dgsem::Field3D& global,
                     const dgsem::StaticLocalMesh3D& localMesh) {
  double result = 0.0;
  for (int element = 0; element < localMesh.numLocalElements(); ++element) {
    const int globalElement = localMesh.globalElement(element);
    for (int variable = 0; variable < local.numVars(); ++variable) {
      result = std::max(
          result,
          (local.var(variable).col(element) -
           global.var(variable).col(globalElement))
              .cwiseAbs()
              .maxCoeff());
    }
  }
  return result;
}

double initialCondition(double x, double y, double z) {
  return 1.0 + 0.17 * std::sin(1.3 * x - 0.7 * y + 0.9 * z) +
         0.05 * std::cos(0.4 * x + 1.1 * y - 0.6 * z);
}

void requireMatrixNear(const Eigen::MatrixXd& actual,
                       const Eigen::MatrixXd& expected, double tolerance,
                       const char* message) {
  require(actual.rows() == expected.rows() &&
              actual.cols() == expected.cols(),
          message);
  if (actual.size() > 0) {
    require((actual - expected).cwiseAbs().maxCoeff() <= tolerance, message);
  }
}

bool samePermutation(const dgsem::FacePermutation3D& first,
                     const dgsem::FacePermutation3D& second) {
  return first.swapUV == second.swapUV && first.flipU == second.flipU &&
         first.flipV == second.flipV;
}

void requireEquivalentLocalMeshes(const dgsem::StaticLocalMesh3D& direct,
                                  const dgsem::StaticLocalMesh3D& extracted) {
  require(direct.localToGlobalElement() == extracted.localToGlobalElement(),
          "Direct local Cartesian element ids differ from extraction.");
  require(direct.localToGlobalNode() == extracted.localToGlobalNode(),
          "Direct local Cartesian node ids differ from extraction.");
  require(direct.localToGlobalFace() == extracted.localToGlobalFace(),
          "Direct local Cartesian face ids differ from extraction.");
  require(direct.hasMesh() == extracted.hasMesh(),
          "Direct local Cartesian empty-mesh state differs from extraction.");
  if (!direct.hasMesh()) {
    return;
  }

  const dgsem::MeshTopology3D& actual = direct.mesh().topology();
  const dgsem::MeshTopology3D& expected = extracted.mesh().topology();
  require(actual.numElements == expected.numElements &&
              actual.numGlobalNodes == expected.numGlobalNodes &&
              actual.numFaces == expected.numFaces &&
              actual.numFacesPerElement == expected.numFacesPerElement &&
              actual.numFaceNodes == expected.numFaceNodes,
          "Direct local Cartesian topology counts differ from extraction.");
  require(actual.elementToNode == expected.elementToNode &&
              actual.faceToNode == expected.faceToNode &&
              actual.faceToElement == expected.faceToElement &&
              actual.elementToFace == expected.elementToFace,
          "Direct local Cartesian connectivity differs from extraction.");
  require(actual.faceBoundaryNames == expected.faceBoundaryNames,
          "Direct local Cartesian boundary names differ from extraction.");
  require(actual.faceSecondaryPermutations.size() ==
              expected.faceSecondaryPermutations.size(),
          "Direct local Cartesian face permutation count differs.");
  for (int face = 0; face < actual.numFaces; ++face) {
    require(samePermutation(actual.faceSecondaryPermutations[face],
                            expected.faceSecondaryPermutations[face]),
            "Direct local Cartesian face permutation differs.");
  }

  require(actual.periodicFacePairs.size() ==
              expected.periodicFacePairs.size(),
          "Direct local Cartesian periodic-pair count differs.");
  for (int index = 0;
       index < static_cast<int>(actual.periodicFacePairs.size()); ++index) {
    const dgsem::PeriodicFacePair3D& first =
        actual.periodicFacePairs[index];
    const dgsem::PeriodicFacePair3D& second =
        expected.periodicFacePairs[index];
    require(first.primaryFace == second.primaryFace &&
                first.secondaryFace == second.secondaryFace &&
                first.primaryElement == second.primaryElement &&
                first.secondaryElement == second.secondaryElement &&
                first.primaryLocalFace == second.primaryLocalFace &&
                first.secondaryLocalFace == second.secondaryLocalFace &&
                samePermutation(first.secondaryPermutation,
                                second.secondaryPermutation) &&
                (first.translation - second.translation).norm() < 1.0e-15,
            "Direct local Cartesian periodic pair differs.");
  }

  const auto& actualInterfaces = direct.mpiInterfaceFaces();
  const auto& expectedInterfaces = extracted.mpiInterfaceFaces();
  require(actualInterfaces.size() == expectedInterfaces.size(),
          "Direct local Cartesian MPI-interface count differs.");
  for (int index = 0; index < static_cast<int>(actualInterfaces.size());
       ++index) {
    const auto& first = actualInterfaces[index];
    const auto& second = expectedInterfaces[index];
    require(first.localFace == second.localFace &&
                first.globalFace == second.globalFace &&
                first.localElement == second.localElement &&
                first.localFaceInElement == second.localFaceInElement &&
                first.neighborRank == second.neighborRank &&
                first.neighborGlobalElement ==
                    second.neighborGlobalElement &&
                first.neighborLocalFaceInElement ==
                    second.neighborLocalFaceInElement &&
                samePermutation(first.neighborPermutation,
                                second.neighborPermutation) &&
                first.periodic == second.periodic &&
                (first.ownedToNeighborTranslation -
                 second.ownedToNeighborTranslation)
                        .norm() < 1.0e-15 &&
                first.boundaryName == second.boundaryName,
            "Direct local Cartesian MPI interface differs.");
  }

  const dgsem::Mesh3D& actualMesh = direct.mesh();
  const dgsem::Mesh3D& expectedMesh = extracted.mesh();
#define DGSEM_REQUIRE_GEOMETRY_NEAR(accessor)                              \
  requireMatrixNear(actualMesh.accessor(), expectedMesh.accessor(),        \
                    2.0e-14,                                              \
                    "Direct local Cartesian " #accessor " differs.")
  DGSEM_REQUIRE_GEOMETRY_NEAR(x);
  DGSEM_REQUIRE_GEOMETRY_NEAR(y);
  DGSEM_REQUIRE_GEOMETRY_NEAR(z);
  DGSEM_REQUIRE_GEOMETRY_NEAR(xr);
  DGSEM_REQUIRE_GEOMETRY_NEAR(xs);
  DGSEM_REQUIRE_GEOMETRY_NEAR(xt);
  DGSEM_REQUIRE_GEOMETRY_NEAR(yr);
  DGSEM_REQUIRE_GEOMETRY_NEAR(ys);
  DGSEM_REQUIRE_GEOMETRY_NEAR(yt);
  DGSEM_REQUIRE_GEOMETRY_NEAR(zr);
  DGSEM_REQUIRE_GEOMETRY_NEAR(zs);
  DGSEM_REQUIRE_GEOMETRY_NEAR(zt);
  DGSEM_REQUIRE_GEOMETRY_NEAR(jacobians);
  DGSEM_REQUIRE_GEOMETRY_NEAR(rx);
  DGSEM_REQUIRE_GEOMETRY_NEAR(sx);
  DGSEM_REQUIRE_GEOMETRY_NEAR(tx);
  DGSEM_REQUIRE_GEOMETRY_NEAR(ry);
  DGSEM_REQUIRE_GEOMETRY_NEAR(sy);
  DGSEM_REQUIRE_GEOMETRY_NEAR(ty);
  DGSEM_REQUIRE_GEOMETRY_NEAR(rz);
  DGSEM_REQUIRE_GEOMETRY_NEAR(sz);
  DGSEM_REQUIRE_GEOMETRY_NEAR(tz);
  DGSEM_REQUIRE_GEOMETRY_NEAR(ja1x);
  DGSEM_REQUIRE_GEOMETRY_NEAR(ja1y);
  DGSEM_REQUIRE_GEOMETRY_NEAR(ja1z);
  DGSEM_REQUIRE_GEOMETRY_NEAR(ja2x);
  DGSEM_REQUIRE_GEOMETRY_NEAR(ja2y);
  DGSEM_REQUIRE_GEOMETRY_NEAR(ja2z);
  DGSEM_REQUIRE_GEOMETRY_NEAR(ja3x);
  DGSEM_REQUIRE_GEOMETRY_NEAR(ja3y);
  DGSEM_REQUIRE_GEOMETRY_NEAR(ja3z);
  DGSEM_REQUIRE_GEOMETRY_NEAR(faceNodeX);
  DGSEM_REQUIRE_GEOMETRY_NEAR(faceNodeY);
  DGSEM_REQUIRE_GEOMETRY_NEAR(faceNodeZ);
  DGSEM_REQUIRE_GEOMETRY_NEAR(faceNormalsX);
  DGSEM_REQUIRE_GEOMETRY_NEAR(faceNormalsY);
  DGSEM_REQUIRE_GEOMETRY_NEAR(faceNormalsZ);
  DGSEM_REQUIRE_GEOMETRY_NEAR(faceJacobians);
#undef DGSEM_REQUIRE_GEOMETRY_NEAR
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  constexpr int degree = 2;
  constexpr int numElementsX = 4;
  constexpr int numElementsY = 3;
  constexpr int numElementsZ = 2;
  constexpr double cfl = 0.18;
  constexpr double dt = 1.0e-3;
  const Eigen::Vector3d velocity(0.7, -0.4, 0.2);

  const dgsem::OrthonormalLegendre3D reference(degree);
  auto globalMesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      -1.0, 1.0, -0.8, 1.2, -0.6, 0.9, numElementsX,
      numElementsY, numElementsZ, reference,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  auto equation =
      std::make_shared<dgsem::LinearAdvectionEquation3D>(velocity);
  auto flux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  const dgsem::SourceTermFunction3D sourceTerm =
      [](const dgsem::HyperbolicEquation3D&, const Eigen::VectorXd& state,
         const Eigen::Vector3d& coordinate, double time) {
        Eigen::VectorXd source(1);
        source(0) = 0.03 * state(0) + 0.02 * coordinate.x() -
                    0.01 * coordinate.y() + 0.015 * coordinate.z() +
                    0.025 * time;
        return source;
      };
  dgsem::DGSpatialOperator3D globalSpatial(
      reference, globalMesh, equation, flux, boundary,
      std::make_shared<dgsem::StandardVolumeIntegral3D>(), sourceTerm);

  const dgsem::StaticElementPartition3D partition(
      numElementsX, numElementsY, numElementsZ, mpi.rank(), mpi.size());
  require(partition.localNumElements() > 0,
          "MPI regression needs at least one element per rank.");
  if (mpi.size() == 4) {
    require(partition.processGrid() ==
                std::array<int, 3>{{2, 2, 1}},
            "3D MPI regression expected a 2x2x1 block process grid.");
  }
  const dgsem::StaticLocalMesh3D extractedLocalMesh =
      dgsem::buildStaticLocalMesh3D(*globalMesh, partition, reference);
  const dgsem::StaticLocalMesh3D localMesh =
      dgsem::buildStaticLocalCartesianMesh3D(
          -1.0, 1.0, -0.8, 1.2, -0.6, 0.9, numElementsX,
          numElementsY, numElementsZ, reference, partition,
          dgsem::CartesianPeriodicFaces3D{true, true, true});
  requireEquivalentLocalMeshes(localMesh, extractedLocalMesh);

  for (const dgsem::CartesianPeriodicFaces3D periodicFaces :
       {dgsem::CartesianPeriodicFaces3D{},
        dgsem::CartesianPeriodicFaces3D{true, false, true}}) {
    const auto comparisonGlobal =
        std::make_shared<dgsem::CartesianHexMesh3D>(
            -1.0, 1.0, -0.8, 1.2, -0.6, 0.9, numElementsX,
            numElementsY, numElementsZ, reference, periodicFaces);
    const dgsem::StaticLocalMesh3D comparisonExtracted =
        dgsem::buildStaticLocalMesh3D(*comparisonGlobal, partition,
                                      reference);
    const dgsem::StaticLocalMesh3D comparisonDirect =
        dgsem::buildStaticLocalCartesianMesh3D(
            -1.0, 1.0, -0.8, 1.2, -0.6, 0.9, numElementsX,
            numElementsY, numElementsZ, reference, partition,
            periodicFaces);
    requireEquivalentLocalMeshes(comparisonDirect, comparisonExtracted);
  }
  dgsem::DGSpatialOperator3D localSpatial(
      reference, localMesh.meshPtr(), equation, flux, boundary,
      std::make_shared<dgsem::StandardVolumeIntegral3D>(), sourceTerm);
  const dgsem::MPIInterfaceExchangeCache3D exchangeCache(
      localMesh, reference, mpi.communicator());

  const dgsem::Field3D globalState =
      globalSpatial.sampleScalar(initialCondition);
  const dgsem::Field3D localState =
      localSpatial.sampleScalar(initialCondition);
  const std::vector<Eigen::MatrixXd>& firstGhostStates =
      exchangeCache.exchangeFaceStates(localState);
  const std::vector<Eigen::MatrixXd> expectedGhostStates =
      firstGhostStates;
  require(!exchangeCache.exchangeInProgress(),
          "Completed 3D face exchange is still marked active.");
  exchangeCache.beginExchangeFaceStates(localState);
  require(exchangeCache.exchangeInProgress(),
          "Split-phase 3D face exchange was not marked active.");
  bool nestedExchangeRejected = false;
  try {
    exchangeCache.beginExchangeFaceStates(localState);
  } catch (const std::logic_error&) {
    nestedExchangeRejected = true;
  }
  require(nestedExchangeRejected,
          "3D face exchange cache accepted overlapping exchanges.");
  const std::vector<Eigen::MatrixXd>& secondGhostStates =
      exchangeCache.finishExchangeFaceStates();
  require(&firstGhostStates == &secondGhostStates,
          "3D face exchange did not reuse its ghost-state container.");
  require(secondGhostStates.size() == expectedGhostStates.size(),
          "Repeated 3D face exchange changed the ghost-state count.");
  for (int interfaceIndex = 0;
       interfaceIndex < static_cast<int>(secondGhostStates.size());
       ++interfaceIndex) {
    requireMatrixNear(secondGhostStates[interfaceIndex],
                      expectedGhostStates[interfaceIndex], 0.0,
                      "Repeated split-phase 3D face exchange changed data.");
  }
  const double stateError = dgsem::mpiAllReduceMax(
      maxDifference(localState, globalState, localMesh), mpi.communicator());
  require(stateError < 2.0e-14,
          "Direct local Cartesian sampling differs from serial.");
  const dgsem::Field3D globalRhs =
      globalSpatial.computeHyperbolicRHS(globalState, 0.13);
  const dgsem::Field3D localRhs =
      localSpatial.computeHyperbolicRHSWithMPIInterfaceFaces(
          localState, 0.13, localMesh, exchangeCache);
  const double rhsError = dgsem::mpiAllReduceMax(
      maxDifference(localRhs, globalRhs, localMesh), mpi.communicator());
  require(rhsError < 2.0e-12,
          "3D MPI RHS differs from the serial conforming-face RHS.");
  const Eigen::VectorXd serialSourceIntegral =
      globalSpatial.localSourceIntegral(globalState, 0.13);
  const Eigen::VectorXd parallelSourceIntegral =
      localSpatial.globalSourceIntegral(localState, 0.13,
                                        mpi.communicator());
  require((serialSourceIntegral - parallelSourceIntegral).norm() < 2.0e-13,
          "3D MPI source integral differs from serial.");

  const double serialDt = globalSpatial.estimateHyperbolicDt(globalState, cfl);
  const double parallelDt = localSpatial.estimateGlobalHyperbolicDt(
      localState, cfl, mpi.communicator());
  require(std::abs(serialDt - parallelDt) < 1.0e-14,
          "3D MPI global CFL reduction differs from serial CFL.");

  const double serialNorm = globalSpatial.variableL2Norm(globalState, 0);
  const double parallelNorm = localSpatial.globalVariableL2Norm(
      localState, 0, mpi.communicator());
  require(std::abs(serialNorm - parallelNorm) < 2.0e-14,
          "3D MPI global L2 norm differs from serial L2 norm.");

  const std::vector<std::shared_ptr<dgsem::HyperbolicTimeIntegrator3D>>
      integrators = {
          std::make_shared<dgsem::RK1Integrator3D>(),
          std::make_shared<dgsem::RK4Integrator3D>(),
          std::make_shared<dgsem::SSPRK3Integrator3D>(),
          std::make_shared<dgsem::SSPRK54Integrator3D>(),
          std::make_shared<dgsem::CarpenterKennedy2N54Integrator3D>()};
  for (const auto& integrator : integrators) {
    dgsem::DGSolver3D globalSolver(globalSpatial, integrator);
    dgsem::DGSolver3D localSolver(localSpatial, integrator);
    dgsem::Field3D globalAdvanced = globalState;
    dgsem::Field3D localAdvanced = localState;
    globalSolver.advanceOneStepHyperbolic(globalAdvanced, 0.13, dt);
    localSolver.advanceOneStepHyperbolicWithMPIInterfaceFaces(
        localAdvanced, 0.13, dt, localMesh, exchangeCache);
    const double stepError = dgsem::mpiAllReduceMax(
        maxDifference(localAdvanced, globalAdvanced, localMesh),
        mpi.communicator());
    require(stepError < 3.0e-12,
            "A 3D MPI time-integrator step differs from serial.");
  }

  const int localInterfaces =
      static_cast<int>(localMesh.mpiInterfaceFaces().size());
  const double globalInterfaceCount = dgsem::mpiAllReduceSum(
      static_cast<double>(localInterfaces), mpi.communicator());
  if (mpi.size() > 1) {
    require(globalInterfaceCount > 0.0,
            "Multi-rank 3D mesh should contain MPI interfaces.");
  } else {
    require(globalInterfaceCount == 0.0,
            "Single-rank 3D mesh should not contain MPI interfaces.");
  }
  return 0;
}
