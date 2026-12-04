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
      equation.primitiveToConservative(1.0, 0.1, -0.05, 0.025, 1.0);
  for (int variable = 0; variable < background.size(); ++variable) {
    state.var(variable).setConstant(background(variable));
  }
}

void setHighestMode(const dgsem::OrthonormalLegendre3D& reference,
                    const dgsem::EulerEquation3D& equation,
                    dgsem::Field3D& state, int element) {
  const int n = reference.numNodes1D();
  const Eigen::MatrixXd& vandermonde =
      reference.lineReference().vandermonde();
  for (int k = 0; k < n; ++k) {
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        const double density =
            1.0 + 0.2 * vandermonde(i, reference.degree());
        const dgsem::EulerState3D value =
            equation.primitiveToConservative(
                density, 0.1, -0.05, 0.025, 1.0);
        const int node = reference.volumeNodeIndex(i, j, k);
        for (int variable = 0; variable < value.size(); ++variable) {
          state.var(variable)(node, element) = value(variable);
        }
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);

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
  require(partition.localNumElements() > 0,
          "MPI HG regression requires nonempty local partitions.");
  const dgsem::StaticLocalMesh3D localMesh =
      dgsem::buildStaticLocalCurvilinearHexMesh3D(
          numElementsX, numElementsY, numElementsZ, reference, partition,
          periodicWarp,
          dgsem::CartesianPeriodicFaces3D{true, true, true});
  require(localMesh.mesh().jacobians().maxCoeff() -
              localMesh.mesh().jacobians().minCoeff() >
              1.0e-7,
          "MPI HG regression should exercise curved local geometry.");

  auto equation = std::make_shared<dgsem::EulerEquation3D>(1.4);
  dgsem::Field3D globalState(
      equation->numVars(), reference.numNodes(), numGlobalElements);
  dgsem::Field3D localState(
      equation->numVars(), reference.numNodes(),
      partition.localNumElements());
  fillEulerField(*equation, globalState);
  fillEulerField(*equation, localState);
  setHighestMode(reference, *equation, globalState,
                 troubledGlobalElement);
  if (partition.ownsGlobalElement(troubledGlobalElement)) {
    setHighestMode(reference, *equation, localState,
                   partition.localIndex(troubledGlobalElement));
  }

  const dgsem::HennemannGassnerShockIndicator3D indicator(
      0.5, 0.001, true,
      dgsem::HennemannGassnerVariable3D::kDensityPressure);
  const Eigen::VectorXd globalAlpha = indicator.computeAlpha(
      reference, *globalMesh, *equation, globalState);
  const dgsem::MPIInterfaceExchangeCache3D exchangeCache(
      localMesh, reference, mpi.communicator());
  const Eigen::VectorXd localAlpha =
      indicator.computeAlphaWithMPIInterfaceFaces(
          reference, localMesh.mesh(), *equation, localState, localMesh,
          exchangeCache);

  double localDifference = 0.0;
  for (int localElement = 0;
       localElement < partition.localNumElements(); ++localElement) {
    localDifference = std::max(
        localDifference,
        std::abs(localAlpha(localElement) -
                 globalAlpha(partition.globalElement(localElement))));
  }
  const double globalDifference = dgsem::mpiAllReduceMax(
      localDifference, mpi.communicator());
  require(globalDifference < 2.0e-14,
          "MPI-smoothed 3D HG coefficients differ from serial values.");

  const dgsem::HennemannGassnerIndicatorStats3D serialStatistics =
      indicator.summarize(globalAlpha);
  const dgsem::HennemannGassnerIndicatorStats3D mpiStatistics =
      indicator.summarizeGlobal(localAlpha, mpi.communicator());
  require(mpiStatistics.totalElements == serialStatistics.totalElements &&
              mpiStatistics.activeElements ==
                  serialStatistics.activeElements &&
              std::abs(mpiStatistics.minAlpha -
                       serialStatistics.minAlpha) < 2.0e-14 &&
              std::abs(mpiStatistics.maxAlpha -
                       serialStatistics.maxAlpha) < 2.0e-14 &&
              std::abs(mpiStatistics.meanAlpha -
                       serialStatistics.meanAlpha) < 2.0e-14 &&
              std::abs(mpiStatistics.activeFraction -
                       serialStatistics.activeFraction) < 2.0e-14,
          "Global MPI HG statistics differ from serial statistics.");
  require(mpiStatistics.activeElements > 1 &&
              mpiStatistics.maxAlpha > 0.49,
          "MPI HG regression did not exercise neighbor smoothing.");

  return 0;
}
