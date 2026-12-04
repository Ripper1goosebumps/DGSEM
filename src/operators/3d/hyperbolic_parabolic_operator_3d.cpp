#include "dgsem/operators/3d/hyperbolic_parabolic_operator_3d.hpp"
#include "dgsem/core/3d/mpi_interface_exchange_3d.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace dgsem {

DGHyperbolicParabolicOperator3D::DGHyperbolicParabolicOperator3D(
    DGSpatialOperator3D hyperbolic, std::shared_ptr<ParabolicOperator3D> parabolic)
    : hyperbolic_(std::move(hyperbolic)), parabolic_(std::move(parabolic)) {
  if (!parabolic_ || &hyperbolic_.mesh() != &parabolic_->mesh() ||
      hyperbolic_.reference().degree() != parabolic_->reference().degree() ||
      hyperbolic_.numVariables() != parabolic_->numVariables() ||
      hyperbolic_.numNodesPerElement() != parabolic_->numNodesPerElement() ||
      hyperbolic_.numElements() != parabolic_->numElements()) {
    throw std::invalid_argument("DGHyperbolicParabolicOperator3D: incompatible operators/mesh.");
  }
  parabolic_->diffusion().validateForEquation(hyperbolic_.equation());
}
Field3D DGHyperbolicParabolicOperator3D::computeHyperbolicRHS(
    const Field3D& state, double time) const {
  return hyperbolic_.computeHyperbolicRHS(state, time);
}
double DGHyperbolicParabolicOperator3D::estimateHyperbolicDt(
    const Field3D& state, double cfl) const {
  return hyperbolic_.estimateHyperbolicDt(state, cfl);
}
double DGHyperbolicParabolicOperator3D::estimateParabolicDt(
    const Field3D& state, double cflParabolic) const {
  return parabolic_->estimateParabolicDt(state, cflParabolic);
}
double DGHyperbolicParabolicOperator3D::estimateHyperbolicParabolicDt(
    const Field3D& state, double cfl, double cflParabolic) const {
  // Evaluate both constraints even when one is zero/infinite; never let min()
  // hide invalid input or a failed state-dependent diffusivity calculation.
  const double hyperbolic = estimateHyperbolicDt(state, cfl);
  const double parabolic = estimateParabolicDt(state, cflParabolic);
  return std::min(hyperbolic, parabolic);
}
Field3D DGHyperbolicParabolicOperator3D::computeParabolicRHS(
    const Field3D& state, double time) const {
  return parabolic_->computeParabolicRHS(state, time);
}
Field3D DGHyperbolicParabolicOperator3D::computeRHS(const Field3D& state, double time) const {
  // The existing hyperbolic RHS already includes its source at the supplied
  // stage time. Do not add that source again in the parabolic path.
  return computeHyperbolicRHS(state, time) + computeParabolicRHS(state, time);
}

double DGHyperbolicParabolicOperator3D::estimateGlobalHyperbolicDt(
    const Field3D& state, double cfl, MPI_Comm communicator) const {
  double local=0;
  mpiCollectiveTry(communicator,"NS3D hyperbolic CFL",[&] { local=estimateHyperbolicDt(state,cfl); });
  return mpiAllReduceMin(local,communicator);
}
double DGHyperbolicParabolicOperator3D::estimateGlobalParabolicDt(
    const Field3D& state, double cfl, MPI_Comm communicator) const {
  double local=0;
  mpiCollectiveTry(communicator,"NS3D parabolic CFL",[&] { local=estimateParabolicDt(state,cfl); });
  return mpiAllReduceMin(local,communicator);
}
double DGHyperbolicParabolicOperator3D::estimateGlobalHyperbolicParabolicDt(
    const Field3D& state, double cfl, double cflParabolic, MPI_Comm communicator) const {
  double local=0;
  mpiCollectiveTry(communicator,"NS3D combined CFL",[&] {
    local=estimateHyperbolicParabolicDt(state,cfl,cflParabolic);
  });
  return mpiAllReduceMin(local,communicator);
}

Field3D DGHyperbolicParabolicOperator3D::computeHyperbolicRHSWithMPIInterfaceFaces(
    const Field3D& state, double time, const StaticLocalMesh3D& localMesh,
    const MPIInterfaceExchangeCache3D& exchange) const {
  Field3D rhs,source;
  mpiCollectiveTry(exchange.communicator(),"NS3D Euler local RHS",[&] {
    exchange.validateFor(localMesh,reference());
    if (localMesh.meshPtr().get()!=&mesh() || !std::isfinite(time))
      throw std::invalid_argument("NS3D MPI RHS: invalid mesh or time.");
    if (state.numVars()!=numVariables() || state.numNodesPerElement()!=numNodesPerElement() ||
        state.numElements()!=numElements())
      throw std::invalid_argument("NS3D MPI RHS: field shape mismatch.");
  });
  // HG smooths its indicator across MPI faces before blending. Its MPI volume
  // implementation guards local work before entering those exchanges.
  rhs=hyperbolic_.volumeIntegral().computeVolumeRHSWithMPIInterfaceFaces(
      reference(),mesh(),equation(),state,localMesh,exchange);
  mpiCollectiveTry(exchange.communicator(),"NS3D Euler local surfaces/source",[&] {
    hyperbolic_.surfaceIntegral().addSurfaceRHS(reference(),mesh(),hyperbolic_.meshCache(),
        equation(),hyperbolic_.numericalFlux(),hyperbolic_.hyperbolicBoundary(),state,rhs,time,
        HyperbolicBoundaryAssembly3D::kPhysicalOnly);
    if (hyperbolic_.hasSourceTerm()) source=hyperbolic_.evaluateSourceTerm(state,time);
  });
  const auto& remote=exchange.exchangeFaceStates(state);
  mpiCollectiveTry(exchange.communicator(),"NS3D Euler MPI faces",[&] {
    hyperbolic_.surfaceIntegral().addMPIInterfaceRHS(reference(),mesh(),equation(),
        hyperbolic_.numericalFlux(),localMesh,exchange,remote,state,rhs);
    // Evaluate the source before communication for collective error safety,
    // but add it in the same order as the existing Euler MPI RHS.
    if (hyperbolic_.hasSourceTerm()) rhs+=source;
  });
  return rhs;
}

Field3D DGHyperbolicParabolicOperator3D::computeParabolicRHSWithMPIInterfaceFaces(
    const Field3D& state, double time, const StaticLocalMesh3D& localMesh,
    const MPIInterfaceExchangeCache3D& exchange) const {
  return parabolic_->computeParabolicRHSWithMPIInterfaceFaces(state,time,localMesh,exchange);
}

Field3D DGHyperbolicParabolicOperator3D::computeRHSWithMPIInterfaceFaces(
    const Field3D& state, double time, const StaticLocalMesh3D& localMesh,
    const MPIInterfaceExchangeCache3D& exchange) const {
  auto rhs=computeHyperbolicRHSWithMPIInterfaceFaces(state,time,localMesh,exchange);
  rhs+=computeParabolicRHSWithMPIInterfaceFaces(state,time,localMesh,exchange);
  return rhs;
}

}  // namespace dgsem
