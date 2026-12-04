#include "examples/3d/euler/sedov_pan_xu_problem.hpp"
#include "dgsem/utils/mpi_environment.hpp"
#include "tests/common/test_utils_3d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <memory>

namespace {

using dgsem::test::require;
using dgsem::test::requireNear;
namespace problem = dgsem::examples;

double integral(const dgsem::OrthonormalLegendre3D& reference,
                const dgsem::Mesh3D& mesh, const dgsem::Field3D& state,
                int variable) {
  double result = 0.0;
  for (int element = 0; element < state.numElements(); ++element) {
    result += (reference.weights().array() *
               mesh.jacobians().col(element).array() *
               state.var(variable).col(element).array()).sum();
  }
  return result;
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

void testSingleCellEnergy(const dgsem::MPIEnvironment& mpi) {
  const dgsem::EulerEquation3D equation(problem::kPanXuSedovGamma3D);
  for (const int degree : {2, 3}) {
    for (const std::array<int, 3> shape :
         {std::array<int, 3>{4, 4, 4}, std::array<int, 3>{5, 4, 3}}) {
      const dgsem::OrthonormalLegendre3D reference(degree);
      const dgsem::StaticElementPartition3D partition(
          shape[0], shape[1], shape[2], mpi.rank(), mpi.size());
      const auto localMesh = dgsem::buildStaticLocalCartesianMesh3D(
          0.0, 1.2, 0.0, 1.2, 0.0, 1.2,
          shape[0], shape[1], shape[2], reference, partition);
      const double volume = problem::panXuSedovHotCellVolume3D(
          shape[0], shape[1], shape[2]);
      const double pressure = problem::panXuSedovHotCellPressure3D(1.4, volume);
      const auto state = problem::panXuSedovInitialField3D(
          equation, localMesh.mesh(), partition, volume);
      double localHotElements = 0.0;
      double localHotEnergy = 0.0;
      for (int element = 0; element < state.numElements(); ++element) {
        const bool hot = partition.globalElement(element) == 0;
        localHotElements += hot ? 1.0 : 0.0;
        for (int node = 0; node < reference.numNodes(); ++node) {
          dgsem::EulerState3D value;
          for (int variable = 0; variable < 5; ++variable) {
            value(variable) = state.var(variable)(node, element);
          }
          requireNear(equation.density(value), 1.0, 1.0e-14,
                      "Pan-Xu Sedov initial density must be one.");
          requireNear(equation.velocity(value).norm(), 0.0, 1.0e-14,
                      "Pan-Xu Sedov initial velocity must vanish.");
          requireNear(equation.pressure(value),
                      hot ? pressure : problem::kPanXuSedovAmbientPressure3D,
                      1.0e-12,
                      "Hot-cell classification leaked into neighboring LGL traces.");
          if (hot) {
            localHotEnergy += reference.weights()(node) *
                localMesh.mesh().jacobians()(node, element) * value(4);
          }
        }
      }
      requireNear(dgsem::mpiAllReduceSum(localHotElements, mpi.communicator()),
                  1.0, 0.0, "MPI must deposit energy into exactly one element.");
      requireNear(dgsem::mpiAllReduceSum(localHotEnergy, mpi.communicator()),
                  problem::kPanXuSedovOctantEnergy3D, 1.0e-13,
                  "Hot-cell energy changes with degree, mesh, or rank count.");
      const double mass = dgsem::mpiAllReduceSum(
          integral(reference, localMesh.mesh(), state, 0), mpi.communicator());
      const double energy = dgsem::mpiAllReduceSum(
          integral(reference, localMesh.mesh(), state, 4), mpi.communicator());
      requireNear(mass, std::pow(1.2, 3), 1.0e-12,
                  "Pan-Xu octant mass is incorrect.");
      requireNear(energy, problem::kPanXuSedovOctantEnergy3D +
                      1.0e-6 * (std::pow(1.2, 3) - volume) / 0.4,
                  1.0e-12, "Background pressure was added inside the hot cell.");
    }
  }
  requireNear(problem::panXuSedovHotCellPressure3D(
                  1.4, problem::panXuSedovHotCellVolume3D(20, 20, 20)),
              197.0074074074074, 1.0e-11,
              "Paper 20^3 hot-cell pressure is incorrect.");
}

void testBoundariesAndSchedule() {
  const dgsem::EulerEquation3D equation(1.4);
  const auto boundaries = problem::makePanXuSedovBoundaries3D();
  const auto moving = equation.primitiveToConservative(1.0, 0.3, -0.2, 0.1, 1.0);
  int axis = 0;
  for (const char* name : {"left", "bottom", "back"}) {
    require(dynamic_cast<const dgsem::SlipWallEulerBoundary3D*>(
                &boundaries.boundaryForName(name)) != nullptr,
            "Origin planes must use symmetry, not farfield.");
    dgsem::HyperbolicFaceGeometry3D face;
    face.outwardNormal = -Eigen::Vector3d::Unit(axis++);
    face.boundaryName = name;
    const auto exterior = boundaries.exteriorState(equation, face, moving);
    const auto expected = equation.velocity(moving) -
        2.0 * equation.velocity(moving).dot(face.outwardNormal) * face.outwardNormal;
    require((equation.velocity(exterior) - expected).norm() < 1.0e-14,
            "Sedov symmetry reflection is incorrect.");
  }
  const auto ambient = equation.primitiveToConservative(1.0, 0.0, 0.0, 0.0, 1.0e-6);
  axis = 0;
  for (const char* name : {"right", "top", "front"}) {
    require(dynamic_cast<const dgsem::CharacteristicFarfieldEulerBoundary3D*>(
                &boundaries.boundaryForName(name)) != nullptr,
            "Outer faces must not be reflecting walls.");
    dgsem::HyperbolicFaceGeometry3D face;
    face.outwardNormal = Eigen::Vector3d::Unit(axis++);
    face.boundaryName = name;
    require((boundaries.exteriorState(equation, face, ambient) - ambient).norm() <
                1.0e-13, "Farfield must preserve the ambient rest state.");
  }
  for (long long accepted = 0; accepted < 10; ++accepted) {
    requireNear(problem::panXuSedovCfl3D(accepted, 10, 0.01, 0.35),
                0.01, 0.0, "Startup CFL must last ten accepted steps.");
  }
  requireNear(problem::panXuSedovCfl3D(10, 10, 0.01, 0.35), 0.35, 0.0,
              "Normal CFL must begin at step eleven.");
  requireNear(problem::panXuSedovCfl3D(0, 0, 0.01, 0.35), 0.35, 0.0,
              "Zero startup steps must disable the startup phase.");
  requireNear(problem::panXuSedovSimilarityRadius3D(0.0), 0.0, 0.0,
              "Similarity radius at zero time is incorrect.");
  requireNear(problem::panXuSedovSimilarityRadius3D(1.0), 1.0, 0.0,
              "Paper normalization R(1)=1 is not respected.");
  requireNear(problem::panXuSedovSimilarityRadius3D(0.25), std::pow(0.25, 0.4),
              1.0e-14, "Sedov similarity exponent must be 2/5 in 3D.");
}

void testPartitionedEvolution(const dgsem::MPIEnvironment& mpi) {
  constexpr int elements = 5;
  const dgsem::OrthonormalLegendre3D reference(3);
  const dgsem::StaticElementPartition3D partition(
      elements, elements, elements, mpi.rank(), mpi.size());
  const dgsem::StaticElementPartition3D serialPartition(
      elements, elements, elements, 0, 1);
  const auto localMesh = dgsem::buildStaticLocalCartesianMesh3D(
      0.0, 1.2, 0.0, 1.2, 0.0, 1.2,
      elements, elements, elements, reference, partition);
  auto globalMesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      0.0, 1.2, 0.0, 1.2, 0.0, 1.2,
      elements, elements, elements, reference);
  auto equation = std::make_shared<dgsem::EulerEquation3D>(1.4);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundaries = std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>(
      problem::makePanXuSedovBoundaries3D());
  const dgsem::MPIInterfaceExchangeCache3D exchange(
      localMesh, reference, mpi.communicator());
  const double volume = problem::panXuSedovHotCellVolume3D(elements, elements, elements);
  for (const bool fullFv : {false, true}) {
    const dgsem::HennemannGassnerShockIndicator3D indicator(
        0.5, 0.001, true, dgsem::HennemannGassnerVariable3D::kDensityPressure);
    auto highOrder = std::make_shared<dgsem::FluxDifferencingVolumeIntegral3D>(
        std::make_shared<dgsem::EulerRanochaFlux3D>());
    auto volumeIntegral = std::make_shared<dgsem::VolumeIntegralShockCapturingHG3D>(
        indicator, highOrder, surfaceFlux, nullptr,
        dgsem::SubcellFiniteVolumeReconstruction3D::kFirstOrder,
        fullFv ? dgsem::HybridVolumeMode3D::kFullFiniteVolume
               : dgsem::HybridVolumeMode3D::kIndicatorBlend);
    dgsem::DGSpatialOperator3D globalSpatial(
        reference, globalMesh, equation, surfaceFlux, boundaries, volumeIntegral);
    dgsem::DGSpatialOperator3D localSpatial(
        reference, localMesh.meshPtr(), equation, surfaceFlux, boundaries, volumeIntegral);
    auto globalState = problem::panXuSedovInitialField3D(
        *equation, *globalMesh, serialPartition, volume);
    auto localState = problem::panXuSedovInitialField3D(
        *equation, localMesh.mesh(), partition, volume);
    const auto globalRhs = globalSpatial.computeHyperbolicRHS(globalState);
    const auto localRhs = localSpatial.computeHyperbolicRHSWithMPIInterfaceFaces(
        localState, 0.0, localMesh, exchange);
    require(dgsem::mpiAllReduceMax(fieldDifference(globalRhs, localRhs, partition),
                                   mpi.communicator()) < 2.0e-10,
            "Pan-Xu Sedov MPI residual differs from serial residual.");
    const double initialMass = integral(reference, *globalMesh, globalState, 0);
    const double initialEnergy = integral(reference, *globalMesh, globalState, 4);
    auto integrator = std::make_shared<dgsem::SSPRK54Integrator3D>();
    auto globalHook = std::make_shared<dgsem::EulerPositivityPreservingHook3D>(1e-12, 1e-12);
    auto localHook = std::make_shared<dgsem::EulerPositivityPreservingHook3D>(1e-12, 1e-12);
    dgsem::DGSolver3D globalSolver(globalSpatial, integrator, globalHook);
    dgsem::DGSolver3D localSolver(localSpatial, integrator, localHook);
    double time = 0.0;
    for (int step = 0; step < 4; ++step) {
      const auto serialStep = globalSolver.advanceOneStepHyperbolicWithRetry(
          globalState, time, 1.0e-6);
      const auto mpiStep = localSolver.advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(
          localState, time, 1.0e-6, localMesh, exchange);
      requireNear(mpiStep.acceptedTimeStep, serialStep.acceptedTimeStep, 0.0,
                  "Serial and MPI positivity retry schedules differ.");
      time += mpiStep.acceptedTimeStep;
    }
    require(dgsem::mpiAllReduceMax(fieldDifference(globalState, localState, partition),
                                   mpi.communicator()) < 2.0e-10,
            "Pan-Xu Sedov MPI SSPRK evolution differs from serial evolution.");
    requireNear(dgsem::mpiAllReduceSum(
                    integral(reference, localMesh.mesh(), localState, 0), mpi.communicator()),
                initialMass, 1.0e-11, "Sedov smoke evolution does not conserve mass.");
    requireNear(dgsem::mpiAllReduceSum(
                    integral(reference, localMesh.mesh(), localState, 4), mpi.communicator()),
                initialEnergy, 1.0e-11, "Sedov smoke evolution does not conserve energy.");
    for (int element = 0; element < localState.numElements(); ++element) {
      for (int node = 0; node < reference.numNodes(); ++node) {
        dgsem::EulerState3D value;
        for (int variable = 0; variable < 5; ++variable) {
          value(variable) = localState.var(variable)(node, element);
        }
        require(value.allFinite() && equation->density(value) >= 1e-12 &&
                    equation->pressure(value) >= 1e-12,
                "Sedov smoke evolution lost positivity.");
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  try {
    testSingleCellEnergy(mpi);
    testBoundariesAndSchedule();
    testPartitionedEvolution(mpi);
    if (mpi.isRoot()) {
      std::cout << "Pan-Xu Sedov single-cell energy/boundary/CFL/MPI evolution regression passed.\n";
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
