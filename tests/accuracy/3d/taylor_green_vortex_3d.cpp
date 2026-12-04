#include "examples/3d/euler/taylor_green_vortex_problem.hpp"
#include "dgsem/utils/mpi_environment.hpp"
#include "tests/common/test_utils_3d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <string>

namespace {

using dgsem::test::require;
using dgsem::test::requireNear;
constexpr double kPi = dgsem::examples::kTaylorGreenPi3D;
constexpr double kLength = dgsem::examples::kTaylorGreenLength3D;

dgsem::EulerState3D nodeState(const dgsem::Field3D& field, int node, int element) {
  dgsem::EulerState3D state;
  for (int variable = 0; variable < 5; ++variable)
    state(variable) = field.var(variable)(node, element);
  return state;
}

double integral(const dgsem::OrthonormalLegendre3D& reference,
    const dgsem::Mesh3D& mesh, const dgsem::Field3D& field, int variable) {
  double value = 0.0;
  for (int e = 0; e < field.numElements(); ++e)
    value += (reference.weights().array() * mesh.jacobians().col(e).array() *
              field.var(variable).col(e).array()).sum();
  return value;
}

void testInitialAndPolynomialDerivatives() {
  const dgsem::EulerEquation3D equation(1.4);
  const auto origin = dgsem::examples::taylorGreenInitialState3D(equation, 0.0, 0.0, 0.0);
  requireNear(equation.density(origin), 1.0, 1.0e-14, "TGV initial density differs.");
  requireNear(equation.pressure(origin), 100.25, 1.0e-12, "Missing Shu pressure offset -2/16.");
  const auto minimum = dgsem::examples::taylorGreenInitialState3D(equation, kPi / 2.0, kPi / 2.0, 0.0);
  requireNear(equation.pressure(minimum), 99.5, 1.0e-12, "TGV pressure minimum differs.");
  const auto moving = dgsem::examples::taylorGreenInitialState3D(equation, kPi / 2.0, 0.0, 0.0);
  requireNear(equation.velocity(moving).x(), 1.0, 1.0e-14, "TGV velocity amplitude differs.");
  requireNear(equation.velocity(moving).z(), 0.0, 0.0, "TGV initial w must be zero.");
  const auto periodic = dgsem::examples::taylorGreenInitialState3D(equation, kLength, 0.0, 0.0);
  require((periodic - origin).norm() < 1.0e-13, "TGV initial state is not periodic.");

  const dgsem::OrthonormalLegendre3D reference(3);
  const dgsem::CartesianHexMesh3D mesh(-0.7, 1.4, -1.0, 2.0, 0.2, 2.7, 2, 3, 2, reference);
  dgsem::Field3D state(5, reference.numNodes(), mesh.numElements());
  for (int e = 0; e < mesh.numElements(); ++e) {
    for (int n = 0; n < reference.numNodes(); ++n) {
      const double x = mesh.x()(n, e), y = mesh.y()(n, e), z = mesh.z()(n, e);
      const auto value = equation.primitiveToConservative(
          1.0, 2.0 * x + 3.0 * y - z, -x + 4.0 * y + 2.0 * z,
          5.0 * x - 2.0 * y + 3.0 * z, 100.0);
      for (int v = 0; v < 5; ++v) state.var(v)(n, e) = value(v);
    }
  }
  const auto d = dgsem::examples::taylorGreenVelocityDerivatives3D(reference, mesh, equation, state);
  const std::array<double, 4> expected{-4.0, -6.0, -4.0, 9.0};
  for (int v = 0; v < 4; ++v)
    require((d.var(v).array() - expected[v]).abs().maxCoeff() < 2.0e-12,
            "Physical curl/divergence derivative or metric direction is incorrect.");
}

double testInitialIntegrals(int elements) {
  const dgsem::OrthonormalLegendre3D reference(3);
  const dgsem::CartesianHexMesh3D mesh(0.0, kLength, 0.0, kLength, 0.0, kLength,
      elements, elements, elements, reference, {true, true, true});
  const dgsem::EulerEquation3D equation(1.4);
  dgsem::Field3D state(5, reference.numNodes(), mesh.numElements());
  for (int e = 0; e < mesh.numElements(); ++e)
    for (int n = 0; n < reference.numNodes(); ++n) {
      const auto value = dgsem::examples::taylorGreenInitialState3D(
          equation, mesh.x()(n, e), mesh.y()(n, e), mesh.z()(n, e));
      for (int v = 0; v < 5; ++v) state.var(v)(n, e) = value(v);
    }
  const auto d = dgsem::examples::taylorGreenVelocityDerivatives3D(reference, mesh, equation, state);
  double kinetic = 0.0, enstrophy = 0.0, error = 0.0;
  for (int e = 0; e < mesh.numElements(); ++e)
    for (int n = 0; n < reference.numNodes(); ++n) {
      const double weight = reference.weights()(n) * mesh.jacobians()(n, e);
      const Eigen::Vector3d omega(d.var(0)(n, e), d.var(1)(n, e), d.var(2)(n, e));
      const auto exact = dgsem::examples::taylorGreenInitialVorticity3D(
          mesh.x()(n, e), mesh.y()(n, e), mesh.z()(n, e));
      kinetic += weight * 0.5 * equation.velocity(nodeState(state, n, e)).squaredNorm();
      enstrophy += weight * 0.5 * omega.squaredNorm();
      error += weight * (omega - exact).squaredNorm();
    }
  const double pi3 = std::pow(kPi, 3);
  requireNear(integral(reference, mesh, state, 0), 8.0 * pi3, 1.0e-9, "TGV initial mass differs.");
  requireNear(integral(reference, mesh, state, 4),
      (8.0 * (100.0 - 0.125) / 0.4 + 1.0) * pi3, 1.0e-8, "TGV initial total energy differs.");
  requireNear(kinetic, pi3, 1.0e-10, "TGV kinetic energy integral differs.");
  if (elements == 8)
    require(std::abs(enstrophy / (3.0 * pi3) - 1.0) < 1.0e-3,
            "Initial enstrophy must approach 3*pi^3 WITHOUT a density factor.");
  return std::sqrt(error);
}

double difference(const dgsem::Field3D& global, const dgsem::Field3D& local,
    const dgsem::StaticElementPartition3D& partition) {
  double result = 0.0;
  for (int e = 0; e < local.numElements(); ++e)
    for (int v = 0; v < local.numVars(); ++v)
      result = std::max(result, (local.var(v).col(e) -
          global.var(v).col(partition.globalElement(e))).cwiseAbs().maxCoeff());
  return result;
}

void testMPIEvolution(const dgsem::MPIEnvironment& mpi, const std::string& mode) {
  const dgsem::OrthonormalLegendre3D reference(3);
  const dgsem::StaticElementPartition3D partition(5, 4, 3, mpi.rank(), mpi.size());
  const auto localMesh = dgsem::buildStaticLocalCartesianMesh3D(
      0.0, kLength, 0.0, kLength, 0.0, kLength, 5, 4, 3, reference, partition, {true, true, true});
  auto globalMesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      0.0, kLength, 0.0, kLength, 0.0, kLength, 5, 4, 3, reference,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  auto equation = std::make_shared<dgsem::EulerEquation3D>(1.4);
  auto surface = std::make_shared<dgsem::EulerRanochaRusanovFlux3D>();
  auto boundaries = std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  std::shared_ptr<dgsem::VolumeIntegral3D> volume =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral3D>(std::make_shared<dgsem::EulerRanochaFlux3D>());
  if (mode != "dg")
    volume = std::make_shared<dgsem::VolumeIntegralShockCapturingHG3D>(
        dgsem::HennemannGassnerShockIndicator3D(), volume, std::make_shared<dgsem::RusanovFlux3D>(),
        nullptr, dgsem::SubcellFiniteVolumeReconstruction3D::kFirstOrder, mode == "hybrid"
            ? dgsem::HybridVolumeMode3D::kIndicatorBlend : dgsem::HybridVolumeMode3D::kFullFiniteVolume);
  dgsem::DGSpatialOperator3D globalSpatial(reference, globalMesh, equation, surface, boundaries, volume);
  dgsem::DGSpatialOperator3D localSpatial(reference, localMesh.meshPtr(), equation, surface, boundaries, volume);
  auto initializer = [&](double x, double y, double z) {
    return dgsem::examples::taylorGreenInitialState3D(*equation, x, y, z);
  };
  auto globalState = globalSpatial.sample(initializer);
  auto localState = localSpatial.sample(initializer);
  const dgsem::MPIInterfaceExchangeCache3D exchange(localMesh, reference, mpi.communicator());
  requireNear(localSpatial.estimateGlobalHyperbolicDt(localState, 0.15, mpi.communicator()),
      globalSpatial.estimateHyperbolicDt(globalState, 0.15), 1.0e-14, "TGV global CFL differs from serial.");
  const auto globalRhs = globalSpatial.computeHyperbolicRHS(globalState);
  const auto localRhs = localSpatial.computeHyperbolicRHSWithMPIInterfaceFaces(localState, 0.0, localMesh, exchange);
  require(dgsem::mpiAllReduceMax(difference(globalRhs, localRhs, partition), mpi.communicator()) < 5.0e-10,
          "Periodic TGV MPI RHS differs from serial.");
  require(globalRhs.var(3).cwiseAbs().maxCoeff() > 1.0e-3,
          "TGV pressure gradient must immediately generate a nonzero z-momentum RHS.");
  for (int variable = 0; variable < 5; ++variable)
    require(std::abs(dgsem::mpiAllReduceSum(integral(reference, localMesh.mesh(), localRhs, variable),
        mpi.communicator())) < 5.0e-8, "Periodic TGV RHS is not conservative.");
  const auto globalDerivative = dgsem::examples::taylorGreenVelocityDerivatives3D(
      reference, *globalMesh, *equation, globalState);
  const auto localDerivative = dgsem::examples::taylorGreenVelocityDerivatives3D(
      reference, localMesh.mesh(), *equation, localState);
  require(dgsem::mpiAllReduceMax(difference(globalDerivative, localDerivative, partition), mpi.communicator()) < 1.0e-12,
          "TGV MPI vorticity differs from serial.");
  auto integrator = std::make_shared<dgsem::CarpenterKennedy2N54Integrator3D>();
  auto globalLimiter = std::make_shared<dgsem::EulerPositivityPreservingHook3D>();
  auto localLimiter = std::make_shared<dgsem::EulerPositivityPreservingHook3D>();
  dgsem::DGSolver3D globalSolver(globalSpatial, integrator, globalLimiter);
  dgsem::DGSolver3D localSolver(localSpatial, integrator, localLimiter);
  for (int step = 0; step < 4; ++step) {
    globalSolver.advanceOneStepHyperbolic(globalState, step * 1.0e-5, 1.0e-5);
    localSolver.advanceOneStepHyperbolicWithMPIInterfaceFaces(
        localState, step * 1.0e-5, 1.0e-5, localMesh, exchange);
  }
  require(dgsem::mpiAllReduceMax(difference(globalState, localState, partition), mpi.communicator()) < 5.0e-11,
          "TGV MPI CK54 evolution differs from serial.");
  for (int e = 0; e < localState.numElements(); ++e)
    for (int n = 0; n < reference.numNodes(); ++n) {
      const auto state = nodeState(localState, n, e);
      require(state.allFinite() && equation->density(state) > 0.0 && equation->pressure(state) > 0.0,
              "TGV smoke lost positivity/finite state.");
    }
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  try {
    testInitialAndPolynomialDerivatives();
    const double coarse = testInitialIntegrals(4), fine = testInitialIntegrals(8);
    require(fine < coarse / 4.0, "Initial TGV vorticity derivative does not improve under refinement.");
    for (const auto& mode : {"dg", "hybrid", "full-fv"}) testMPIEvolution(mpi, mode);
    if (mpi.isRoot()) std::cout << "TGV initial/derivative/periodic MPI short-step regression passed.\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[rank " << mpi.rank() << "] " << error.what() << std::endl;
#if DGSEM_USE_MPI
    MPI_Abort(mpi.communicator(), 1);
#endif
    return 1;
  }
}
