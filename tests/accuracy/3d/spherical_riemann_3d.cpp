#include "examples/3d/euler/spherical_riemann_problem.hpp"
#include "dgsem/utils/mpi_environment.hpp"
#include "tests/common/test_utils_3d.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>

namespace {

using dgsem::test::require;
using dgsem::test::requireNear;

void testInitialStateAndBoundaries() {
  const dgsem::EulerEquation3D equation(1.4);
  for (const Eigen::Vector3d position :
       {Eigen::Vector3d::Zero().eval(), Eigen::Vector3d(0.5, 0.0, 0.0),
        Eigen::Vector3d(0.1, 0.2, 0.3)}) {
    const auto state = dgsem::examples::sphericalRiemannInitialState3D(
        equation, position.x(), position.y(), position.z());
    requireNear(equation.density(state), 1.0, 1.0e-14,
                "Spherical interior density differs from Pan-Xu.");
    requireNear(equation.pressure(state), 1.0, 1.0e-14,
                "Spherical interior pressure differs from Pan-Xu.");
    requireNear(equation.velocity(state).norm(), 0.0, 1.0e-14,
                "Spherical initial velocity is nonzero.");
  }
  const auto outside = dgsem::examples::sphericalRiemannInitialState3D(
      equation, 0.4, 0.4, 0.0);
  requireNear(equation.density(outside), 0.125, 1.0e-14,
              "Spherical classification must use Euclidean radius.");
  requireNear(equation.pressure(outside), 0.1, 1.0e-14,
              "Spherical exterior pressure differs from Pan-Xu.");
  const auto custom = dgsem::examples::sphericalRiemannInitialState3D(
      equation, 0.2, 0.0, 0.0, 0.1, 2.0, 3.0, 0.4, 0.2);
  requireNear(equation.density(custom), 0.4, 1.0e-14,
              "Runtime sphere/exterior parameters are ignored.");

  const auto boundaries = dgsem::examples::makeSphericalRiemannBoundaries3D();
  const auto interior = equation.primitiveToConservative(1.0, 0.3, -0.2, 0.1, 1.0);
  int axis = 0;
  for (const char* name : {"left", "bottom", "back"}) {
    require(dynamic_cast<const dgsem::SlipWallEulerBoundary3D*>(
                &boundaries.boundaryForName(name)) != nullptr,
            "Coordinate-zero boundaries must implement symmetry.");
    dgsem::HyperbolicFaceGeometry3D face;
    face.boundaryName = name;
    face.outwardNormal = -Eigen::Vector3d::Unit(axis);
    const auto reflected = boundaries.exteriorState(equation, face, interior);
    const auto expected = equation.velocity(interior) -
        2.0 * equation.velocity(interior).dot(face.outwardNormal) * face.outwardNormal;
    require((equation.velocity(reflected) - expected).norm() < 1.0e-14,
            "Symmetry must reverse only the normal velocity component.");
    ++axis;
  }
  axis = 0;
  for (const char* name : {"right", "top", "front"}) {
    require(dynamic_cast<const dgsem::CharacteristicFarfieldEulerBoundary3D*>(
                &boundaries.boundaryForName(name)) != nullptr,
            "Outer boundaries must be characteristic farfield, not walls.");
    dgsem::HyperbolicFaceGeometry3D face;
    face.boundaryName = name;
    face.outwardNormal = Eigen::Vector3d::Unit(axis++);
    const auto exterior = boundaries.exteriorState(equation, face, outside);
    require((exterior - outside).norm() < 1.0e-14,
            "Characteristic boundary must preserve the exterior rest state.");
  }

  const Eigen::Vector3d position(1.0, 2.0, 3.0);
  const Eigen::Vector3d radialVelocity = 0.7 * position.normalized();
  requireNear(dgsem::examples::sphericalRadialVelocity3D(position, radialVelocity),
              0.7, 1.0e-14, "Radial velocity is incorrectly projected.");
  requireNear(dgsem::examples::sphericalTangentialSpeed3D(position, radialVelocity),
              0.0, 1.0e-14, "Radial velocity has a spurious tangential component.");
  requireNear(dgsem::examples::sphericalRadialVelocity3D(
                  Eigen::Vector3d::Zero(), radialVelocity),
              0.0, 1.0e-14, "Origin diagnostics must not divide by zero.");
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
  constexpr int elements = 5;
  const dgsem::OrthonormalLegendre3D reference(3);
  const dgsem::StaticElementPartition3D partition(
      elements, elements, elements, mpi.rank(), mpi.size());
  const auto localMesh = dgsem::buildStaticLocalCartesianMesh3D(
      0.0, 1.0, 0.0, 1.0, 0.0, 1.0,
      elements, elements, elements, reference, partition);
  auto globalMesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      0.0, 1.0, 0.0, 1.0, 0.0, 1.0,
      elements, elements, elements, reference);
  auto equation = std::make_shared<dgsem::EulerEquation3D>(1.4);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundaries = std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>(
      dgsem::examples::makeSphericalRiemannBoundaries3D());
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
    return dgsem::examples::sphericalRiemannInitialState3D(*equation, x, y, z);
  });
  auto localState = localSpatial.sample([&](double x, double y, double z) {
    return dgsem::examples::sphericalRiemannInitialState3D(*equation, x, y, z);
  });
  const dgsem::MPIInterfaceExchangeCache3D exchange(
      localMesh, reference, mpi.communicator());
  const auto globalRhs = globalSpatial.computeHyperbolicRHS(globalState);
  const auto localRhs = localSpatial.computeHyperbolicRHSWithMPIInterfaceFaces(
      localState, 0.0, localMesh, exchange);
  require(dgsem::mpiAllReduceMax(fieldDifference(globalRhs, localRhs, partition),
                                 mpi.communicator()) < 2.0e-10,
          "Spherical MPI RHS differs from serial RHS.");

  // Initial external state is at rest, so no mass/energy crosses the boundary.
  for (const int variable : {0, 4}) {
    double integral = 0.0;
    for (int element = 0; element < localState.numElements(); ++element) {
      integral += (reference.weights().array() *
          localMesh.mesh().jacobians().col(element).array() *
          localRhs.var(variable).col(element).array()).sum();
    }
    require(std::abs(dgsem::mpiAllReduceSum(integral, mpi.communicator())) < 2.0e-10,
            "Spherical initial RHS does not conserve mass/energy.");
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
          "Spherical MPI SSPRK evolution differs from serial evolution.");
  for (int element = 0; element < localState.numElements(); ++element) {
    for (int node = 0; node < reference.numNodes(); ++node) {
      dgsem::EulerState3D value;
      for (int variable = 0; variable < 5; ++variable) {
        value(variable) = localState.var(variable)(node, element);
      }
      require(equation->density(value) >= 1.0e-12 &&
              equation->pressure(value) >= 1.0e-12 && value.allFinite(),
              "Spherical smoke evolution lost Euler admissibility.");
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
      std::cout << "Spherical Riemann initial/boundary/partition/evolution regression passed.\n";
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
