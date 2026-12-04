#include "examples/3d/euler/parallel_wall_blast_problem.hpp"
#include "dgsem/utils/mpi_environment.hpp"
#include "tests/common/test_utils_3d.hpp"

#include <algorithm>
#include <array>
#include <string>
#include <utility>
#include <cmath>
#include <iostream>
#include <memory>

namespace {

using dgsem::test::require;
using dgsem::test::requireNear;

void testInitialStateAndBoundaries() {
  const dgsem::EulerEquation3D equation(1.4);
  for (const Eigen::Vector3d position :
       {Eigen::Vector3d(0.0, 0.0, 0.4), Eigen::Vector3d(0.2, 0.0, 0.4),
        Eigen::Vector3d(0.1, 0.1, 0.4)}) {
    const auto state = dgsem::examples::parallelWallBlastInitialState3D(
        equation, position.x(), position.y(), position.z());
    requireNear(equation.density(state), 1.0, 1.0e-14, "Du interior density differs.");
    requireNear(equation.pressure(state), 5.0, 1.0e-14, "Du interior pressure differs.");
    requireNear(equation.velocity(state).norm(), 0.0, 1.0e-14, "Initial velocity is nonzero.");
  }
  // In particular, the origin is OUTSIDE: the center is z=0.4, not z=0.
  for (const Eigen::Vector3d position :
       {Eigen::Vector3d::Zero().eval(), Eigen::Vector3d(0.0, 0.0, 0.61),
        Eigen::Vector3d(0.15, 0.15, 0.4)}) {
    const auto state = dgsem::examples::parallelWallBlastInitialState3D(
        equation, position.x(), position.y(), position.z());
    requireNear(equation.density(state), 1.0, 1.0e-14, "Du exterior density differs.");
    requireNear(equation.pressure(state), 1.0, 1.0e-14, "Offset Euclidean sphere classification differs.");
  }
  const auto custom = dgsem::examples::parallelWallBlastInitialState3D(
      equation, 0.1, 0.0, 0.4, 0.05, 2.0, 3.0, 0.4, 0.2);
  requireNear(equation.density(custom), 0.4, 1.0e-14, "Custom sphere parameters ignored.");
  const auto boundaries = dgsem::examples::makeParallelWallBlastBoundaries3D();
  const auto interior = equation.primitiveToConservative(1.0, 0.3, -0.2, 0.1, 2.0);
  for (const auto& entry : std::array<std::pair<const char*, Eigen::Vector3d>, 4>{
           std::make_pair("left", -Eigen::Vector3d::UnitX().eval()),
           std::make_pair("bottom", -Eigen::Vector3d::UnitY().eval()),
           std::make_pair("back", -Eigen::Vector3d::UnitZ().eval()),
           std::make_pair("front", Eigen::Vector3d::UnitZ().eval())}) {
    dgsem::HyperbolicFaceGeometry3D face;
    face.boundaryName = entry.first;
    face.outwardNormal = entry.second;
    const auto reflected = boundaries.exteriorState(equation, face, interior);
    const auto expected = equation.velocity(interior) -
        2.0 * equation.velocity(interior).dot(face.outwardNormal) * face.outwardNormal;
    require((equation.velocity(reflected) - expected).norm() < 1.0e-14,
            "Wall/symmetry must reverse only normal velocity.");
    requireNear(equation.pressure(reflected), 2.0, 1.0e-14, "Reflection changed pressure.");
    requireNear(equation.density(reflected), 1.0, 1.0e-14, "Reflection changed density.");
    if (face.boundaryName == "back" || face.boundaryName == "front")
      require(dynamic_cast<const dgsem::ReflectingWallEulerBoundary3D*>(
                  &boundaries.boundaryForName(entry.first)) != nullptr,
              "BOTH z faces must be reflecting walls, not farfield/outflow.");
  }
  for (const char* name : {"right", "top"}) {
    dgsem::HyperbolicFaceGeometry3D face;
    face.boundaryName = name;
    face.outwardNormal = name == std::string("right")
                             ? Eigen::Vector3d::UnitX().eval() : Eigen::Vector3d::UnitY().eval();
    require((boundaries.exteriorState(equation, face, interior) - interior).norm() < 1.0e-14,
            "Outflow must copy the interior state.");
  }
  const auto radial = dgsem::examples::parallelWallBlastVelocity3D(
      Eigen::Vector3d(3.0, 4.0, 0.4), Eigen::Vector3d(0.6, 0.8, 2.0));
  requireNear(radial.radial, 1.0, 1.0e-14, "Cylindrical radial projection differs.");
  requireNear(radial.azimuthal, 0.0, 1.0e-14, "Radial motion has artificial swirl.");
  requireNear(radial.axial, 2.0, 1.0e-14, "Axial velocity differs.");
  const auto swirl = dgsem::examples::parallelWallBlastVelocity3D(
      Eigen::Vector3d(3.0, 4.0, 0.4), Eigen::Vector3d(-0.8, 0.6, 0.0));
  requireNear(swirl.azimuthal, 1.0, 1.0e-14, "Azimuthal projection differs.");
  const auto axis = dgsem::examples::parallelWallBlastVelocity3D(
      Eigen::Vector3d(0.0, 0.0, 0.4), Eigen::Vector3d(0.0, 0.0, 2.0));
  requireNear(axis.radial, 0.0, 0.0, "Axis radial diagnostic must be finite.");
  requireNear(axis.azimuthal, 0.0, 0.0, "Axis azimuthal diagnostic must be finite.");
}

double fieldDifference(const dgsem::Field3D& global,
                       const dgsem::Field3D& local,
                       const dgsem::StaticElementPartition3D& partition) {
  double difference = 0.0;
  for (int element = 0; element < local.numElements(); ++element) {
    for (int variable = 0; variable < local.numVars(); ++variable) {
      difference = std::max(difference,
          (local.var(variable).col(element) -
           global.var(variable).col(partition.globalElement(element)))
              .cwiseAbs().maxCoeff());
    }
  }
  return difference;
}

void testPartitionedEvolution(const dgsem::MPIEnvironment& mpi) {
  // Odd K also exercises unequal Cartesian block sizes with four MPI ranks.
  constexpr int elementsX = 5, elementsY = 5, elementsZ = 4;
  const dgsem::OrthonormalLegendre3D reference(3);
  const dgsem::StaticElementPartition3D partition(
      elementsX, elementsY, elementsZ, mpi.rank(), mpi.size());
  const auto localMesh = dgsem::buildStaticLocalCartesianMesh3D(
      0.0, 1.5, 0.0, 1.5, 0.0, 1.0,
      elementsX, elementsY, elementsZ, reference, partition);
  auto globalMesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      0.0, 1.5, 0.0, 1.5, 0.0, 1.0,
      elementsX, elementsY, elementsZ, reference);
  auto equation = std::make_shared<dgsem::EulerEquation3D>(1.4);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundaries = std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>(
      dgsem::examples::makeParallelWallBlastBoundaries3D());
  const dgsem::HennemannGassnerShockIndicator3D indicator(
      0.5, 0.001, true, dgsem::HennemannGassnerVariable3D::kDensityPressure);
  auto highOrder = std::make_shared<dgsem::FluxDifferencingVolumeIntegral3D>(
      std::make_shared<dgsem::EulerRanochaFlux3D>());
  auto hybrid = std::make_shared<dgsem::VolumeIntegralShockCapturingHG3D>(
      indicator, highOrder, std::make_shared<dgsem::HLLCFlux3D>(), nullptr,
      dgsem::SubcellFiniteVolumeReconstruction3D::kMUSCLMonotonizedCentralPrimitiveInner);
  dgsem::DGSpatialOperator3D globalSpatial(
      reference, globalMesh, equation, surfaceFlux, boundaries, hybrid);
  dgsem::DGSpatialOperator3D localSpatial(
      reference, localMesh.meshPtr(), equation, surfaceFlux, boundaries, hybrid);
  auto globalState = globalSpatial.sample([&](double x, double y, double z) {
    return dgsem::examples::parallelWallBlastInitialState3D(*equation, x, y, z);
  });
  auto localState = localSpatial.sample([&](double x, double y, double z) {
    return dgsem::examples::parallelWallBlastInitialState3D(*equation, x, y, z);
  });
  const dgsem::MPIInterfaceExchangeCache3D exchange(
      localMesh, reference, mpi.communicator());
  const auto globalRhs = globalSpatial.computeHyperbolicRHS(globalState);
  const auto localRhs = localSpatial.computeHyperbolicRHSWithMPIInterfaceFaces(
      localState, 0.0, localMesh, exchange);
  require(dgsem::mpiAllReduceMax(fieldDifference(globalRhs, localRhs, partition),
                                 mpi.communicator()) < 2.0e-10,
          "Parallel-wall blast MPI RHS differs from serial RHS.");

  requireNear(localSpatial.estimateGlobalHyperbolicDt(localState, 0.08, mpi.communicator()),
              globalSpatial.estimateHyperbolicDt(globalState, 0.08), 1.0e-14,
              "Global MPI CFL differs from serial CFL.");

  // Initial external state is at rest, so no mass/energy crosses the boundary.
  for (const int variable : {0, 4}) {
    double integral = 0.0;
    for (int element = 0; element < localState.numElements(); ++element) {
      integral += (reference.weights().array() *
          localMesh.mesh().jacobians().col(element).array() *
          localRhs.var(variable).col(element).array()).sum();
    }
    require(std::abs(dgsem::mpiAllReduceSum(integral, mpi.communicator())) < 2.0e-10,
            "Parallel-wall blast initial RHS does not conserve mass/energy.");
  }

  auto integrator = std::make_shared<dgsem::SSPRK54Integrator3D>();
  auto globalLimiter = std::make_shared<dgsem::EulerPositivityPreservingHook3D>(1.0e-12, 1.0e-12);
  auto localLimiter = std::make_shared<dgsem::EulerPositivityPreservingHook3D>(1.0e-12, 1.0e-12);
  dgsem::DGSolver3D globalSolver(globalSpatial, integrator, globalLimiter);
  dgsem::DGSolver3D localSolver(localSpatial, integrator, localLimiter);
  constexpr double dt = 1.0e-4;
  for (int step = 0; step < 4; ++step) {
    globalSolver.advanceOneStepHyperbolic(globalState, step * dt, dt);
    localSolver.advanceOneStepHyperbolicWithMPIInterfaceFaces(
        localState, step * dt, dt, localMesh, exchange);
  }
  require(dgsem::mpiAllReduceMax(fieldDifference(globalState, localState, partition),
                                 mpi.communicator()) < 2.0e-11,
          "Parallel-wall blast MPI SSPRK evolution differs from serial evolution.");
  for (int element = 0; element < localState.numElements(); ++element) {
    for (int node = 0; node < reference.numNodes(); ++node) {
      dgsem::EulerState3D value;
      for (int variable = 0; variable < 5; ++variable) {
        value(variable) = localState.var(variable)(node, element);
      }
      require(equation->density(value) >= 1.0e-12 &&
              equation->pressure(value) >= 1.0e-12 && value.allFinite(),
              "Parallel-wall blast smoke evolution lost Euler admissibility.");
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  try {
    testInitialStateAndBoundaries();
    testPartitionedEvolution(mpi);
    if (mpi.isRoot()) {
      std::cout << "Parallel-wall blast Riemann initial/boundary/partition/evolution regression passed.\n";
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[rank " << mpi.rank() << "] " << error.what() << std::endl;
#if DGSEM_USE_MPI
    MPI_Abort(mpi.communicator(), 1);
#endif
    return 1;
  }
}
