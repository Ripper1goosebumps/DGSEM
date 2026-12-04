#include "dgsem3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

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
  return {xi + 0.08 * warp, eta - 0.06 * warp,
          zeta + 0.05 * warp};
}

void fillEulerField(const dgsem::EulerEquation3D& equation,
                    dgsem::Field3D& state) {
  const dgsem::EulerState3D background =
      equation.primitiveToConservative(1.0, 0.2, -0.08, 0.04, 1.0);
  for (int variable = 0; variable < state.numVars(); ++variable) {
    state.var(variable).setConstant(background(variable));
  }
}

void setHighestDensityMode(
    const dgsem::OrthonormalLegendre3D& reference,
    const dgsem::EulerEquation3D& equation, dgsem::Field3D& state,
    int element) {
  const int numNodes1D = reference.numNodes1D();
  const Eigen::MatrixXd& vandermonde =
      reference.lineReference().vandermonde();
  for (int k = 0; k < numNodes1D; ++k) {
    for (int j = 0; j < numNodes1D; ++j) {
      for (int i = 0; i < numNodes1D; ++i) {
        const double density =
            1.0 + 0.15 * vandermonde(i, reference.degree());
        const dgsem::EulerState3D value =
            equation.primitiveToConservative(
                density, 0.2, -0.08, 0.04, 1.0);
        const int node = reference.volumeNodeIndex(i, j, k);
        for (int variable = 0; variable < state.numVars(); ++variable) {
          state.var(variable)(node, element) = value(variable);
        }
      }
    }
  }
}

Eigen::VectorXd weightedIntegral(
    const dgsem::OrthonormalLegendre3D& reference,
    const dgsem::Mesh3D& mesh, const dgsem::Field3D& field) {
  Eigen::VectorXd integral = Eigen::VectorXd::Zero(field.numVars());
  for (int element = 0; element < mesh.numElements(); ++element) {
    for (int node = 0; node < reference.numNodes(); ++node) {
      const double weight =
          reference.weights()(node) * mesh.jacobians()(node, element);
      for (int variable = 0; variable < field.numVars(); ++variable) {
        integral(variable) +=
            weight * field.var(variable)(node, element);
      }
    }
  }
  return integral;
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  require(mpi.size() == 4,
          "MPI HG3D volume regression requires exactly four ranks.");

  constexpr int degree = 3;
  constexpr int numElementsX = 4;
  constexpr int numElementsY = 2;
  constexpr int numElementsZ = 2;
  constexpr int troubledGlobalElement = 0;
  const int numGlobalElements =
      numElementsX * numElementsY * numElementsZ;
  const dgsem::OrthonormalLegendre3D reference(degree);
  auto globalMesh = std::make_shared<dgsem::CurvilinearHexMesh3D>(
      numElementsX, numElementsY, numElementsZ, reference, periodicWarp,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  const dgsem::StaticElementPartition3D partition(
      numElementsX, numElementsY, numElementsZ, mpi.rank(), mpi.size());
  const dgsem::StaticLocalMesh3D localMesh =
      dgsem::buildStaticLocalCurvilinearHexMesh3D(
          numElementsX, numElementsY, numElementsZ, reference, partition,
          periodicWarp,
          dgsem::CartesianPeriodicFaces3D{true, true, true});

  auto equation = std::make_shared<dgsem::EulerEquation3D>(1.4);
  dgsem::Field3D globalState(
      equation->numVars(), reference.numNodes(), numGlobalElements);
  fillEulerField(*equation, globalState);
  setHighestDensityMode(reference, *equation, globalState,
                        troubledGlobalElement);
  const dgsem::Field3D localState =
      dgsem::extractLocalField3D(globalState, localMesh);

  const dgsem::HennemannGassnerShockIndicator3D indicator(
      0.5, 0.001, true,
      dgsem::HennemannGassnerVariable3D::kDensityPressure);
  auto highOrder =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral3D>(
          std::make_shared<dgsem::EulerRanochaFlux3D>());
  auto surfaceAndLowOrderFlux = std::make_shared<dgsem::RusanovFlux3D>();
  auto hybrid = std::make_shared<dgsem::VolumeIntegralShockCapturingHG3D>(
      indicator, highOrder, surfaceAndLowOrderFlux);
  auto globalBoundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  auto localBoundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  dgsem::DGSpatialOperator3D globalSpatial(
      reference, globalMesh, equation, surfaceAndLowOrderFlux,
      globalBoundary, hybrid);
  dgsem::DGSpatialOperator3D localSpatial(
      reference, localMesh.meshPtr(), equation, surfaceAndLowOrderFlux,
      localBoundary, hybrid);

  const dgsem::Field3D globalRhs =
      globalSpatial.computeHyperbolicRHS(globalState);
  const dgsem::MPIInterfaceExchangeCache3D exchangeCache(
      localMesh, reference, mpi.communicator());
  const dgsem::Field3D localRhs =
      localSpatial.computeHyperbolicRHSWithMPIInterfaceFaces(
          localState, 0.0, localMesh, exchangeCache);

  double localDifference = 0.0;
  for (int localElement = 0;
       localElement < partition.localNumElements(); ++localElement) {
    const int globalElement = partition.globalElement(localElement);
    for (int variable = 0; variable < equation->numVars(); ++variable) {
      localDifference = std::max(
          localDifference,
          (localRhs.var(variable).col(localElement) -
           globalRhs.var(variable).col(globalElement))
              .cwiseAbs()
              .maxCoeff());
    }
  }
  const double globalDifference = dgsem::mpiAllReduceMax(
      localDifference, mpi.communicator());
  require(globalDifference < 2.0e-10,
          "MPI HG3D DG/FV RHS differs from the serial global RHS.");

  const Eigen::VectorXd localConservation =
      weightedIntegral(reference, localMesh.mesh(), localRhs);
  Eigen::VectorXd globalConservation =
      Eigen::VectorXd::Zero(equation->numVars());
  for (int variable = 0; variable < equation->numVars(); ++variable) {
    globalConservation(variable) = dgsem::mpiAllReduceSum(
        localConservation(variable), mpi.communicator());
  }
  require(globalConservation.norm() < 5.0e-10,
          "MPI periodic HG3D DG/FV RHS is not globally conservative.");

  return 0;
}
