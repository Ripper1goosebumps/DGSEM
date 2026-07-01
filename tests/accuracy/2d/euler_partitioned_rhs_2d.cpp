#include "dgsem/boundaries/2d/euler_boundary_2d.hpp"
#include "dgsem/core/2d/quad/cartesian_quad_mesh_2d.hpp"
#include "dgsem/core/2d/quad/curvilinear_quad_mesh_2d.hpp"
#include "dgsem/core/2d/quad/hohq_mesh_reader_2d.hpp"
#include "dgsem/core/2d/static_element_partition_2d.hpp"
#include "dgsem/core/2d/static_local_mesh_2d.hpp"
#include "dgsem/equations/2d/euler_2d.hpp"
#include "dgsem/equations/2d/navier_stokes_2d.hpp"
#include "dgsem/fluxes/2d/hyperbolic_numerical_flux_2d.hpp"
#include "dgsem/indicators/2d/shock_indicator_2d.hpp"
#include "dgsem/limiters/2d/hyperbolic_limiters_2d.hpp"
#include "dgsem/operators/2d/br1_parabolic_operator_2d.hpp"
#include "dgsem/operators/2d/br2_parabolic_operator_2d.hpp"
#include "dgsem/operators/2d/hyperbolic_parabolic_operator_2d.hpp"
#include "dgsem/operators/2d/hyperbolic_parabolic_solver_2d.hpp"
#include "dgsem/operators/2d/parabolic_gradient_2d.hpp"
#include "dgsem/operators/2d/solver_2d.hpp"
#include "dgsem/operators/2d/spatial_operator_2d.hpp"
#include "dgsem/operators/2d/volume_integral_2d.hpp"
#include "dgsem/time/2d/time_integrator_2d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <memory>
#include <set>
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

dgsem::Field2D constantEulerState(const dgsem::EulerEquation2D& equation,
                                  const dgsem::Mesh2D& mesh, double density,
                                  double velocityX, double velocityY,
                                  double pressure) {
  dgsem::Field2D state(equation.numVars(), mesh.numNodesPerElement(),
                       mesh.numElements());
  const Eigen::Vector4d conservative =
      equation.primitiveToConservative(density, velocityX, velocityY,
                                       pressure);
  for (int element = 0; element < mesh.numElements(); ++element) {
    for (int node = 0; node < mesh.numNodesPerElement(); ++node) {
      for (int variable = 0; variable < equation.numVars(); ++variable) {
        state.var(variable)(node, element) = conservative(variable);
      }
    }
  }
  return state;
}

Eigen::Vector4d stateAtNode(const dgsem::Field2D& field, int node,
                            int element) {
  Eigen::Vector4d state = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    state(variable) = field.var(variable)(node, element);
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

double compareAllLocalElements(const Eigen::VectorXd& localValues,
                               const Eigen::VectorXd& globalValues,
                               const dgsem::StaticLocalMesh2D& localMesh) {
  double maximum = 0.0;
  for (int localElement = 0; localElement < localMesh.numLocalElements();
       ++localElement) {
    const int globalElement = localMesh.globalElement(localElement);
    maximum = std::max(
        maximum, std::abs(localValues(localElement) - globalValues(globalElement)));
  }
  return maximum;
}

double maxAbs(const dgsem::Field2D& field) {
  double maximum = 0.0;
  for (int variable = 0; variable < field.numVars(); ++variable) {
    maximum = std::max(maximum, field.var(variable).cwiseAbs().maxCoeff());
  }
  return maximum;
}

std::shared_ptr<dgsem::HyperbolicBoundaryRegistry2D> makeCopyBoundaries(
    const dgsem::Mesh2D& mesh) {
  auto registry =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  auto copyBoundary =
      std::make_shared<dgsem::SupersonicOutflowEulerBoundary2D>();
  std::set<std::string> registeredNames;
  for (const std::string& boundaryName : mesh.faceBoundaryNames()) {
    if (!boundaryName.empty() && registeredNames.insert(boundaryName).second) {
      registry->registerBoundary(boundaryName, copyBoundary);
    }
  }
  return registry;
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);

  const dgsem::OrthonormalLegendre2D reference(3);
  auto equation = std::make_shared<dgsem::EulerEquation2D>(1.4);
  auto diffusion =
      std::make_shared<dgsem::CompressibleNavierStokesDiffusion2D>(
          *equation, 0.01, 0.72);
  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto globalBoundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  dgsem::CartesianPeriodicFaces2D periodicFaces;
  periodicFaces.x = true;
  periodicFaces.y = true;
  auto globalMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      0.0, 2.0, -1.0, 1.0, 8, 16, reference, periodicFaces);
  dgsem::DGSpatialOperator2D globalSpatial(reference, globalMesh, equation,
                                           flux, globalBoundary);
  auto globalParabolic = std::make_shared<dgsem::BR1ParabolicOperator2D>(
      reference, globalMesh, diffusion);
  auto globalBr2Parabolic = std::make_shared<dgsem::BR2ParabolicOperator2D>(
      reference, globalMesh, diffusion);
  constexpr double cfl = 0.2;
  constexpr double timeAdvanceCfl = 0.05;
  constexpr double finalTime = 0.01;
  const dgsem::Field2D globalState =
      sampleEulerState(*equation, *globalMesh);
  dgsem::Field2D globalLimitedState = globalState;
  const dgsem::TVBMinmodLimiter2D tvbLimiter(0.0);
  tvbLimiter.apply(globalSpatial, globalLimitedState);

  dgsem::Field2D globalHgState =
      constantEulerState(*equation, *globalMesh, 1.0, 0.12, -0.04, 1.0);
  const int hgPerturbedElement = globalMesh->numElements() / 2;
  const int highestMode = reference.numNodes() - 1;
  for (int node = 0; node < reference.numNodes(); ++node) {
    const double density =
        1.0 + 0.2 * reference.vandermonde()(node, highestMode);
    const Eigen::Vector4d conservative =
        equation->primitiveToConservative(density, 0.12, -0.04, 1.0);
    for (int variable = 0; variable < equation->numVars(); ++variable) {
      globalHgState.var(variable)(node, hgPerturbedElement) =
          conservative(variable);
    }
    require(equation->density(
                stateAtNode(globalHgState, node, hgPerturbedElement)) > 0.0,
            "HG MPI regression state should stay positive.");
  }
  const dgsem::HennemannGassnerShockIndicator2D hgIndicator(
      0.5, 0.001, true,
      dgsem::HennemannGassnerVariable2D::kDensityPressure);
  const Eigen::VectorXd globalHgAlpha =
      hgIndicator.computeAlpha(reference, *globalMesh, *equation,
                               globalHgState);
  auto highOrderVolumeIntegral =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
          std::make_shared<dgsem::EulerRanochaFlux2D>());
  auto hgVolumeIntegral =
      std::make_shared<dgsem::VolumeIntegralShockCapturingHG2D>(
          hgIndicator, highOrderVolumeIntegral, flux);
  dgsem::DGSpatialOperator2D globalHgSpatial(
      reference, globalMesh, equation, flux, globalBoundary, hgVolumeIntegral);
  const dgsem::Field2D globalHgRhs =
      globalHgSpatial.computeHyperbolicRHS(globalHgState);

  const dgsem::Field2D globalRhs =
      globalSpatial.computeHyperbolicRHS(globalState);
  const dgsem::ParabolicGradient2D globalGradient =
      globalParabolic->computeGradient(globalState);
  const dgsem::Field2D globalParabolicRhs =
      globalParabolic->computeParabolicRHS(globalState);
  const dgsem::Field2D globalBr2ParabolicRhs =
      globalBr2Parabolic->computeParabolicRHS(globalState);
  const double globalDt =
      globalSpatial.estimateHyperbolicDt(globalState, cfl);
  const double globalDensityResidualL2 = globalSpatial.variableL2Norm(
      globalRhs, dgsem::EulerEquation2D::kDensityIndex);
  dgsem::DGSolver2D globalSolver(
      globalSpatial, std::make_shared<dgsem::SSPRK3Integrator2D>());
  const dgsem::Field2D globalAdvancedState =
      globalSolver.solveHyperbolicWithCfl(globalState, 0.0, finalTime,
                                          timeAdvanceCfl);
  constexpr double hpCfl = 0.05;
  constexpr double hpCflParabolic = 0.1;
  dgsem::DGHyperbolicParabolicOperator2D globalHpSpatial(globalSpatial,
                                                         globalParabolic);
  dgsem::DGHyperbolicParabolicSolver2D globalHpSolver(
      globalHpSpatial,
      std::make_shared<dgsem::SSPRK3HyperbolicParabolicIntegrator2D>());
  const dgsem::Field2D globalHpAdvancedState =
      globalHpSolver.solveWithCfl(globalState, 0.0, finalTime, hpCfl,
                                  hpCflParabolic);

  const dgsem::StaticElementPartition2D partition(
      globalMesh->numElements(), mpi.rank(), mpi.size());
  const dgsem::StaticLocalMesh2D localMesh =
      dgsem::buildStaticLocalCartesianMesh2D(*globalMesh, partition,
                                             reference);

  double localInteriorMaximum = 0.0;
  double localPartitionedMaximum = 0.0;
  double localAdvancedStateMaximum = 0.0;
  double localPartitionedGradientMaximum = 0.0;
  double localPartitionedParabolicMaximum = 0.0;
  double localPartitionedBr2ParabolicMaximum = 0.0;
  double localHpAdvancedStateMaximum = 0.0;
  double localLimitedStateMaximum = 0.0;
  double localHgAlphaMaximum = 0.0;
  double localHgRhsMaximum = 0.0;
  double localGlobalHpDtDifference = 0.0;
  double localGlobalDtDifference = 0.0;
  double localGlobalDensityResidualL2Difference = 0.0;
  int localComparedInteriorElements = 0;
  if (localMesh.hasMesh()) {
    auto localMeshPtr = localMesh.meshPtr();
    auto localBoundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    dgsem::DGSpatialOperator2D localSpatial(reference, localMeshPtr, equation,
                                            flux, localBoundary);
    auto localParabolic = std::make_shared<dgsem::BR1ParabolicOperator2D>(
        reference, localMeshPtr, diffusion);
    auto localBr2Parabolic = std::make_shared<dgsem::BR2ParabolicOperator2D>(
        reference, localMeshPtr, diffusion);
    const dgsem::Field2D localState =
        dgsem::extractLocalField2D(globalState, localMesh);
    dgsem::Field2D localLimitedState = localState;
    tvbLimiter.applyWithMPIInterfaceFaces(localSpatial, localLimitedState,
                                          localMesh, mpi.communicator());
    localLimitedStateMaximum = compareAllLocalElements(
        localLimitedState, globalLimitedState, localMesh);

    const dgsem::Field2D localHgState =
        dgsem::extractLocalField2D(globalHgState, localMesh);
    const Eigen::VectorXd localHgAlpha =
        hgIndicator.computeAlphaWithMPIInterfaceFaces(
            reference, *localMeshPtr, *equation, localHgState, localMesh,
            mpi.communicator());
    localHgAlphaMaximum = compareAllLocalElements(localHgAlpha, globalHgAlpha,
                                                  localMesh);
    dgsem::DGSpatialOperator2D localHgSpatial(
        reference, localMeshPtr, equation, flux, localBoundary,
        hgVolumeIntegral);
    const dgsem::Field2D localHgRhs =
        localHgSpatial.computeHyperbolicRHSWithMPIInterfaceFaces(
            localHgState, localMesh, mpi.communicator());
    localHgRhsMaximum = compareAllLocalElements(localHgRhs, globalHgRhs,
                                                localMesh);

    dgsem::DGSolver2D localSolver(
        localSpatial, std::make_shared<dgsem::SSPRK3Integrator2D>());
    dgsem::DGHyperbolicParabolicOperator2D localHpSpatial(localSpatial,
                                                          localParabolic);
    dgsem::DGHyperbolicParabolicSolver2D localHpSolver(
        localHpSpatial,
        std::make_shared<dgsem::SSPRK3HyperbolicParabolicIntegrator2D>());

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

    const dgsem::ParabolicGradient2D localPartitionedGradient =
        localParabolic->computeGradientWithMPIInterfaceFaces(
            localState, localMesh, mpi.communicator());
    localPartitionedGradientMaximum = std::max(
        compareAllLocalElements(localPartitionedGradient.dWdx(),
                                globalGradient.dWdx(), localMesh),
        compareAllLocalElements(localPartitionedGradient.dWdy(),
                                globalGradient.dWdy(), localMesh));

    const dgsem::Field2D localPartitionedParabolicRhs =
        localParabolic->computeParabolicRHSWithMPIInterfaceFaces(
            localState, localMesh, mpi.communicator());
    localPartitionedParabolicMaximum = compareAllLocalElements(
        localPartitionedParabolicRhs, globalParabolicRhs, localMesh);

    const dgsem::Field2D localPartitionedBr2ParabolicRhs =
        localBr2Parabolic->computeParabolicRHSWithMPIInterfaceFaces(
            localState, localMesh, mpi.communicator());
    localPartitionedBr2ParabolicMaximum = compareAllLocalElements(
        localPartitionedBr2ParabolicRhs, globalBr2ParabolicRhs, localMesh);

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

    const double partitionedGlobalHpDt =
        localHpSolver.estimateGlobalHyperbolicParabolicDt(
            localState, hpCfl, hpCflParabolic, mpi.communicator());
    localGlobalHpDtDifference = std::abs(
        partitionedGlobalHpDt -
        globalHpSpatial.estimateHyperbolicParabolicDt(globalState, hpCfl,
                                                      hpCflParabolic));
    const dgsem::Field2D localHpAdvancedState =
        localHpSolver.solveWithGlobalCflAndMPIInterfaceFaces(
            localState, 0.0, finalTime, hpCfl, hpCflParabolic, localMesh,
            mpi.communicator());
    localHpAdvancedStateMaximum = compareAllLocalElements(
        localHpAdvancedState, globalHpAdvancedState, localMesh);
  }

  const double globalInteriorMaximum =
      dgsem::mpiAllReduceMax(localInteriorMaximum, mpi.communicator());
  const double globalPartitionedMaximum =
      dgsem::mpiAllReduceMax(localPartitionedMaximum, mpi.communicator());
  const double globalAdvancedStateMaximum =
      dgsem::mpiAllReduceMax(localAdvancedStateMaximum, mpi.communicator());
  const double globalPartitionedGradientMaximum =
      dgsem::mpiAllReduceMax(localPartitionedGradientMaximum,
                             mpi.communicator());
  const double globalPartitionedParabolicMaximum =
      dgsem::mpiAllReduceMax(localPartitionedParabolicMaximum,
                             mpi.communicator());
  const double globalPartitionedBr2ParabolicMaximum =
      dgsem::mpiAllReduceMax(localPartitionedBr2ParabolicMaximum,
                             mpi.communicator());
  const double globalHpAdvancedStateMaximum =
      dgsem::mpiAllReduceMax(localHpAdvancedStateMaximum, mpi.communicator());
  const double globalLimitedStateMaximum =
      dgsem::mpiAllReduceMax(localLimitedStateMaximum, mpi.communicator());
  const double globalHgAlphaMaximum =
      dgsem::mpiAllReduceMax(localHgAlphaMaximum, mpi.communicator());
  const double globalHgRhsMaximum =
      dgsem::mpiAllReduceMax(localHgRhsMaximum, mpi.communicator());
  const double globalComparedInteriorElements =
      dgsem::mpiAllReduceSum(static_cast<double>(localComparedInteriorElements),
                             mpi.communicator());
  const double globalDtDifference =
      dgsem::mpiAllReduceMax(localGlobalDtDifference, mpi.communicator());
  const double globalDensityResidualL2Difference =
      dgsem::mpiAllReduceMax(localGlobalDensityResidualL2Difference,
                             mpi.communicator());
  const double globalHpDtDifference =
      dgsem::mpiAllReduceMax(localGlobalHpDtDifference, mpi.communicator());
  require(globalComparedInteriorElements > 0.0,
          "Partitioned Euler RHS test did not compare interior-only elements.");
  require(globalInteriorMaximum < 1.0e-11,
          "Local interior-face Euler RHS must match global RHS on fully local elements.");
  require(globalPartitionedMaximum < 1.0e-11,
          "Partitioned Euler RHS with MPI ghost interfaces must match global RHS.");
  require(globalPartitionedGradientMaximum < 1.0e-11,
          "Partitioned BR1 gradient with MPI ghost interfaces must match global gradient.");
  require(globalPartitionedParabolicMaximum < 1.0e-10,
          "Partitioned BR1 parabolic RHS with MPI ghost interfaces must match global parabolic RHS.");
  require(globalPartitionedBr2ParabolicMaximum < 1.0e-10,
          "Partitioned BR2 parabolic RHS with MPI corrected-gradient interfaces must match global parabolic RHS.");
  require(globalAdvancedStateMaximum < 5.0e-11,
          "Partitioned Euler time advance must match global serial time advance.");
  require(globalHpAdvancedStateMaximum < 5.0e-10,
          "Partitioned hyperbolic-parabolic time advance must match global serial time advance.");
  require(globalLimitedStateMaximum < 1.0e-11,
          "Partitioned TVB limiter with MPI neighbor averages must match global limiter.");
  require(globalHgAlphaMaximum < 1.0e-12,
          "Partitioned HG shock indicator smoothing must match global smoothing.");
  require(globalHgRhsMaximum < 1.0e-11,
          "Partitioned HG shock-capturing Euler RHS must match global RHS.");
  requireNear(globalDtDifference, 0.0, 1.0e-13,
              "Partitioned global Euler dt must match global mesh dt.");
  requireNear(globalHpDtDifference, 0.0, 1.0e-13,
              "Partitioned global hyperbolic-parabolic dt must match global mesh dt.");
  requireNear(globalDensityResidualL2Difference, 0.0, 1.0e-12,
              "Partitioned global density residual L2 must match global mesh residual L2.");

  const dgsem::OrthonormalLegendre2D curvedReference(4);
  const std::filesystem::path curvedMeshPath =
      std::filesystem::path(DGSEM_SOURCE_DIR) / "examples/2d/mesh/data" /
      "hohq_cylinder_quad.mesh";
  const dgsem::CurvilinearQuadMeshData2D curvedData =
      dgsem::readHohqMesh2D(curvedMeshPath);
  auto curvedGlobalMesh = std::make_shared<dgsem::CurvilinearQuadMesh2D>(
      curvedData, curvedReference);
  auto curvedBoundary = makeCopyBoundaries(*curvedGlobalMesh);
  auto curvedSurfaceFlux = std::make_shared<dgsem::HLLCFlux2D>();
  auto curvedVolumeIntegral =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
          std::make_shared<dgsem::EulerRanochaFlux2D>());
  dgsem::DGSpatialOperator2D curvedGlobalSpatial(
      curvedReference, curvedGlobalMesh, equation, curvedSurfaceFlux,
      curvedBoundary, curvedVolumeIntegral);
  const dgsem::Field2D curvedGlobalState = constantEulerState(
      *equation, *curvedGlobalMesh, 1.2, 0.35, -0.08, 1.0);
  const dgsem::Field2D curvedGlobalRhs =
      curvedGlobalSpatial.computeHyperbolicRHS(curvedGlobalState);
  require(maxAbs(curvedGlobalRhs) < 1.0e-10,
          "Global HOHQ cylinder mesh must preserve Euler free stream.");

  const dgsem::StaticElementPartition2D curvedPartition(
      curvedGlobalMesh->numElements(), mpi.rank(), mpi.size());
  const dgsem::StaticLocalMesh2D curvedLocalMesh =
      dgsem::buildStaticLocalCurvilinearQuadMesh2D(
          *curvedGlobalMesh, curvedPartition, curvedReference);
  double localCurvedRhsDifference = 0.0;
  double localCurvedRhsMaximum = 0.0;
  if (curvedLocalMesh.hasMesh()) {
    auto curvedLocalMeshPtr = curvedLocalMesh.meshPtr();
    dgsem::DGSpatialOperator2D curvedLocalSpatial(
        curvedReference, curvedLocalMeshPtr, equation, curvedSurfaceFlux,
        curvedBoundary, curvedVolumeIntegral);
    const dgsem::Field2D curvedLocalState =
        dgsem::extractLocalField2D(curvedGlobalState, curvedLocalMesh);
    const dgsem::Field2D curvedLocalRhs =
        curvedLocalSpatial.computeHyperbolicRHSWithMPIInterfaceFaces(
            curvedLocalState, curvedLocalMesh, mpi.communicator());
    localCurvedRhsDifference = compareAllLocalElements(
        curvedLocalRhs, curvedGlobalRhs, curvedLocalMesh);
    localCurvedRhsMaximum = maxAbs(curvedLocalRhs);
  }
  const double globalCurvedRhsDifference = dgsem::mpiAllReduceMax(
      localCurvedRhsDifference, mpi.communicator());
  const double globalCurvedRhsMaximum = dgsem::mpiAllReduceMax(
      localCurvedRhsMaximum, mpi.communicator());
  require(globalCurvedRhsDifference < 1.0e-10,
          "Partitioned HOHQ Euler RHS must match the global curved-mesh RHS.");
  require(globalCurvedRhsMaximum < 1.0e-10,
          "Partitioned HOHQ cylinder mesh must preserve Euler free stream.");

  return 0;
}
