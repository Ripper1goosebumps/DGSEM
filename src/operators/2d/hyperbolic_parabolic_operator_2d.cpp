#include "dgsem/operators/2d/hyperbolic_parabolic_operator_2d.hpp"

#include "dgsem/core/2d/mpi_interface_exchange_2d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace dgsem {

DGHyperbolicParabolicOperator2D::DGHyperbolicParabolicOperator2D(
    DGSpatialOperator2D hyperbolicOperator,
    std::shared_ptr<ParabolicOperator2D> parabolicOperator)
    : hyperbolicOperator_(std::move(hyperbolicOperator)),
      parabolicOperator_(std::move(parabolicOperator)) {
  if (!parabolicOperator_) {
    throw std::invalid_argument(
        "DGHyperbolicParabolicOperator2D requires a non-null parabolic "
        "operator.");
  }
  validateCompatibility();
}

void DGHyperbolicParabolicOperator2D::validateCompatibility() const {
  if (&hyperbolicOperator_.mesh() != &parabolicOperator_->mesh()) {
    throw std::invalid_argument(
        "DGHyperbolicParabolicOperator2D requires both operators to share the "
        "same Mesh2D instance.");
  }
  if (hyperbolicOperator_.numVariables() !=
          parabolicOperator_->numVariables() ||
      hyperbolicOperator_.numNodesPerElement() !=
          parabolicOperator_->numNodesPerElement() ||
      hyperbolicOperator_.numFaceNodes() !=
          parabolicOperator_->numFaceNodes() ||
      hyperbolicOperator_.numElements() != parabolicOperator_->numElements()) {
    throw std::invalid_argument(
        "DGHyperbolicParabolicOperator2D operator shape mismatch.");
  }
  parabolicOperator_->diffusion().validateForEquation(
      hyperbolicOperator_.equation());
}

Field2D DGHyperbolicParabolicOperator2D::sample(
    const std::function<Eigen::VectorXd(double, double)>& initializer) const {
  return hyperbolicOperator_.sample(initializer);
}

Field2D DGHyperbolicParabolicOperator2D::sampleScalar(
    const std::function<double(double, double)>& initializer) const {
  return hyperbolicOperator_.sampleScalar(initializer);
}

double DGHyperbolicParabolicOperator2D::estimateHyperbolicDt(
    const Field2D& state, double cfl) const {
  return hyperbolicOperator_.estimateHyperbolicDt(state, cfl);
}

double DGHyperbolicParabolicOperator2D::estimateParabolicDt(
    const Field2D& state, double cflParabolic) const {
  return parabolicOperator_->estimateParabolicDt(state, cflParabolic);
}

double DGHyperbolicParabolicOperator2D::estimateHyperbolicParabolicDt(
    const Field2D& state, double cfl, double cflParabolic) const {
  return std::min(estimateHyperbolicDt(state, cfl),
                  estimateParabolicDt(state, cflParabolic));
}

double DGHyperbolicParabolicOperator2D::estimateGlobalHyperbolicParabolicDt(
    const Field2D& state, double cfl, double cflParabolic,
    MPI_Comm communicator) const {
  const double localDt =
      estimateHyperbolicParabolicDt(state, cfl, cflParabolic);
  return mpiAllReduceMin(localDt, communicator);
}

Field2D DGHyperbolicParabolicOperator2D::computeHyperbolicRHS(
    const Field2D& state) const {
  return hyperbolicOperator_.computeHyperbolicRHS(state);
}

Field2D DGHyperbolicParabolicOperator2D::computeHyperbolicRHS(
    const Field2D& state, double time) const {
  return hyperbolicOperator_.computeHyperbolicRHS(state, time);
}

Field2D
DGHyperbolicParabolicOperator2D::computeHyperbolicRHSWithMPIInterfaceFaces(
    const Field2D& state, const StaticLocalMesh2D& localMesh,
    MPI_Comm communicator) const {
  return computeHyperbolicRHSWithMPIInterfaceFaces(state, 0.0, localMesh,
                                                   communicator);
}

Field2D
DGHyperbolicParabolicOperator2D::computeHyperbolicRHSWithMPIInterfaceFaces(
    const Field2D& state, double time, const StaticLocalMesh2D& localMesh,
    MPI_Comm communicator) const {
  const MPIInterfaceExchangeCache2D exchangeCache(localMesh, reference(),
                                                  communicator);
  return computeHyperbolicRHSWithMPIInterfaceFaces(state, time, localMesh,
                                                   exchangeCache);
}

Field2D
DGHyperbolicParabolicOperator2D::computeHyperbolicRHSWithMPIInterfaceFaces(
    const Field2D& state, const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  return computeHyperbolicRHSWithMPIInterfaceFaces(state, 0.0, localMesh,
                                                   exchangeCache);
}

Field2D
DGHyperbolicParabolicOperator2D::computeHyperbolicRHSWithMPIInterfaceFaces(
    const Field2D& state, double time, const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  return hyperbolicOperator_.computeHyperbolicRHSWithMPIInterfaceFaces(
      state, time, localMesh, exchangeCache);
}

Field2D DGHyperbolicParabolicOperator2D::computeParabolicRHS(
    const Field2D& state) const {
  return parabolicOperator_->computeParabolicRHS(state);
}

Field2D DGHyperbolicParabolicOperator2D::computeParabolicRHS(
    const Field2D& state, double time) const {
  return parabolicOperator_->computeParabolicRHS(state, time);
}

Field2D
DGHyperbolicParabolicOperator2D::computeParabolicRHSWithMPIInterfaceFaces(
    const Field2D& state, const StaticLocalMesh2D& localMesh,
    MPI_Comm communicator) const {
  return computeParabolicRHSWithMPIInterfaceFaces(state, 0.0, localMesh,
                                                  communicator);
}

Field2D
DGHyperbolicParabolicOperator2D::computeParabolicRHSWithMPIInterfaceFaces(
    const Field2D& state, double time, const StaticLocalMesh2D& localMesh,
    MPI_Comm communicator) const {
  const MPIInterfaceExchangeCache2D exchangeCache(localMesh, reference(),
                                                  communicator);
  return computeParabolicRHSWithMPIInterfaceFaces(state, time, localMesh,
                                                  exchangeCache);
}

Field2D
DGHyperbolicParabolicOperator2D::computeParabolicRHSWithMPIInterfaceFaces(
    const Field2D& state, const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  return computeParabolicRHSWithMPIInterfaceFaces(state, 0.0, localMesh,
                                                  exchangeCache);
}

Field2D
DGHyperbolicParabolicOperator2D::computeParabolicRHSWithMPIInterfaceFaces(
    const Field2D& state, double time, const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  return parabolicOperator_->computeParabolicRHSWithMPIInterfaceFaces(
      state, time, localMesh, exchangeCache);
}

Field2D DGHyperbolicParabolicOperator2D::computeRHS(
    const Field2D& state) const {
  return computeRHS(state, 0.0);
}

Field2D DGHyperbolicParabolicOperator2D::computeRHS(
    const Field2D& state, double time) const {
  Field2D rhs = computeHyperbolicRHS(state, time);
  rhs += computeParabolicRHS(state, time);
  return rhs;
}

Field2D DGHyperbolicParabolicOperator2D::computeRHSWithMPIInterfaceFaces(
    const Field2D& state, const StaticLocalMesh2D& localMesh,
    MPI_Comm communicator) const {
  return computeRHSWithMPIInterfaceFaces(state, 0.0, localMesh, communicator);
}

Field2D DGHyperbolicParabolicOperator2D::computeRHSWithMPIInterfaceFaces(
    const Field2D& state, double time, const StaticLocalMesh2D& localMesh,
    MPI_Comm communicator) const {
  const MPIInterfaceExchangeCache2D exchangeCache(localMesh, reference(),
                                                  communicator);
  return computeRHSWithMPIInterfaceFaces(state, time, localMesh,
                                         exchangeCache);
}

Field2D DGHyperbolicParabolicOperator2D::computeRHSWithMPIInterfaceFaces(
    const Field2D& state, const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  return computeRHSWithMPIInterfaceFaces(state, 0.0, localMesh, exchangeCache);
}

Field2D DGHyperbolicParabolicOperator2D::computeRHSWithMPIInterfaceFaces(
    const Field2D& state, double time, const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  Field2D rhs =
      computeHyperbolicRHSWithMPIInterfaceFaces(state, time, localMesh,
                                                exchangeCache);
  rhs += computeParabolicRHSWithMPIInterfaceFaces(state, time, localMesh,
                                                  exchangeCache);
  return rhs;
}

Field2D DGHyperbolicParabolicOperator2D::computeGradientVariables(
    const Field2D& state) const {
  return parabolicOperator_->computeGradientVariables(state);
}

ParabolicGradient2D DGHyperbolicParabolicOperator2D::computeGradient(
    const Field2D& state) const {
  return parabolicOperator_->computeGradient(state);
}

ParabolicGradient2D DGHyperbolicParabolicOperator2D::computeGradient(
    const Field2D& state, double time) const {
  return parabolicOperator_->computeGradient(state, time);
}

ParabolicGradient2D
DGHyperbolicParabolicOperator2D::computeGradientWithMPIInterfaceFaces(
    const Field2D& state, const StaticLocalMesh2D& localMesh,
    MPI_Comm communicator) const {
  return computeGradientWithMPIInterfaceFaces(state, 0.0, localMesh,
                                              communicator);
}

ParabolicGradient2D
DGHyperbolicParabolicOperator2D::computeGradientWithMPIInterfaceFaces(
    const Field2D& state, double time, const StaticLocalMesh2D& localMesh,
    MPI_Comm communicator) const {
  const MPIInterfaceExchangeCache2D exchangeCache(localMesh, reference(),
                                                  communicator);
  return computeGradientWithMPIInterfaceFaces(state, time, localMesh,
                                              exchangeCache);
}

ParabolicGradient2D
DGHyperbolicParabolicOperator2D::computeGradientWithMPIInterfaceFaces(
    const Field2D& state, const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  return computeGradientWithMPIInterfaceFaces(state, 0.0, localMesh,
                                              exchangeCache);
}

ParabolicGradient2D
DGHyperbolicParabolicOperator2D::computeGradientWithMPIInterfaceFaces(
    const Field2D& state, double time, const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  return parabolicOperator_->computeGradientWithMPIInterfaceFaces(
      state, time, localMesh, exchangeCache);
}

}  // namespace dgsem
