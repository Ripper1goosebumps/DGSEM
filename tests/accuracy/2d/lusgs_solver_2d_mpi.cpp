#include "tests/common/test_utils_2d.hpp"

#include <algorithm>
#include <cmath>
#include <memory>

namespace {

double maximumAbsoluteValue(const dgsem::Field2D& field) {
  double result = 0.0;
  for (int variable = 0; variable < field.numVars(); ++variable) {
    result = std::max(
        result, field.var(variable).cwiseAbs().maxCoeff());
  }
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre2D reference(2);
  const dgsem::CartesianPeriodicFaces2D periodic{true, true};
  const dgsem::CartesianQuadMesh2D globalMesh(
      0.0, 1.0, 0.0, 1.0, 4, 2, reference, periodic);
  const dgsem::StaticElementPartition2D partition(
      globalMesh.numElements(), mpi.rank(), mpi.size());
  const dgsem::StaticLocalMesh2D localMesh =
      dgsem::buildStaticLocalCartesianMesh2D(globalMesh, partition,
                                             reference);
  require(localMesh.hasMesh(),
          "MPI LU-SGS test expects every rank to own elements.");

  auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(
      Eigen::Vector2d(0.7, -0.25));
  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  dgsem::DGSpatialOperator2D spatial(
      reference, localMesh.meshPtr(), equation, flux, boundary);
  const dgsem::MPIInterfaceExchangeCache2D exchangeCache(
      localMesh, reference, mpi.communicator());
  dgsem::LUSGSOptions2D options;
  options.cfl = 0.2;
  dgsem::LUSGSSteadySolver2D solver(spatial, options);

  dgsem::Field2D state = spatial.sampleScalar(
      [](double, double) { return 1.375; });
  const dgsem::Field2D original = state;
  solver.iterateWithMPIInterfaceFaces(state, 0.0, localMesh,
                                      exchangeCache);
  const double globalDifference = dgsem::mpiAllReduceMax(
      maximumAbsoluteValue(state - original), mpi.communicator());
  require(globalDifference < 1.0e-11,
          "MPI LU-SGS should preserve a constant periodic state.");
  return 0;
}
