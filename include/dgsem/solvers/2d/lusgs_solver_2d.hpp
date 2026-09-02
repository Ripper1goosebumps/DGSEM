#pragma once

#include "dgsem/core/2d/field_2d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

#include <Eigen/Dense>

#include <cstddef>
#include <functional>
#include <string>

namespace dgsem {

class DGSpatialOperator2D;
class DistributedAdaptiveAMRState2D;
class DistributedAdaptiveDGSolver2D;
class MPIInterfaceExchangeCache2D;
class StaticLocalMesh2D;

using LUSGSStateAdmissibility2D =
    std::function<bool(const Eigen::VectorXd&)>;

struct LUSGSOptions2D {
  double cfl = 1.0;
  double relaxation = 1.0;
  double finiteDifferenceRelativeStep = 1.0e-7;
  double minimumDiagonalShift = 1.0e-12;
  int maximumBacktracks = 20;
  LUSGSStateAdmissibility2D stateIsAdmissible;
};

struct LUSGSIterationResult2D {
  double cfl = 0.0;
  double minimumLocalPseudoTimeStep = 0.0;
  double maximumLocalPseudoTimeStep = 0.0;
  double appliedRelaxation = 0.0;
  double maximumAbsoluteCorrection = 0.0;
};

// Point-block lower-upper symmetric Gauss-Seidel iteration for steady
// hyperbolic DG problems. Each point block has equation.numVars() unknowns;
// the number of points is obtained from the reference element at run time.
// Consequently, this solver does not assume a particular polynomial degree.
//
// The nonlinear residual is always evaluated with the configured DG spatial
// operator. Its LU-SGS linearization uses numerical flux Jacobians and the
// strong-form DG volume Jacobian as a preconditioner. This remains a valid
// defect-correction iteration for alternative volume integrals.
class LUSGSSteadySolver2D final {
 public:
  explicit LUSGSSteadySolver2D(
      const DGSpatialOperator2D& spatial,
      LUSGSOptions2D options = {});

  std::string name() const { return "PointBlockLUSGS2D"; }
  const DGSpatialOperator2D& spatialOperator() const noexcept {
    return *spatial_;
  }
  const LUSGSOptions2D& options() const noexcept { return options_; }

  void setCfl(double cfl);
  void setRelaxation(double relaxation);

  LUSGSIterationResult2D iterate(Field2D& state, double time = 0.0) const;

  // MPI uses local LU-SGS sweeps and treats inter-rank couplings with a
  // parallel block-Jacobi split. The forward correction is exchanged once
  // and used by the backward sweep.
  LUSGSIterationResult2D iterateWithMPIInterfaceFaces(
      Field2D& state, double time, const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const;

 private:
  const DGSpatialOperator2D* spatial_ = nullptr;
  LUSGSOptions2D options_;
};

// Point-block LU-SGS defect correction for a fixed publication of a
// distributed adaptive Navier--Stokes mesh. The nonlinear defect is the
// complete hyperbolic plus BR1 residual, including local/MPI mortars. The
// approximate Jacobian contains the element volume and local conforming-face
// hyperbolic couplings. Remote-rank and nonconforming couplings are lagged,
// while the parabolic spectral radius is retained in the pseudo-time
// diagonal. Consequently, every converged fixed point satisfies the complete
// adaptive Navier--Stokes discretization even though the preconditioner is
// deliberately cheaper than its exact Jacobian.
//
// Mesh adaptation must occur between calls to iterate(). A mesh transaction
// invalidates the previous linearization, but iterate() rebuilds all
// point-block data from the newly published state on its next call.
class DistributedAdaptiveNavierStokesLUSGSSteadySolver2D final {
 public:
  explicit DistributedAdaptiveNavierStokesLUSGSSteadySolver2D(
      const DistributedAdaptiveDGSolver2D& solver,
      LUSGSOptions2D options = {});

  std::string name() const {
    return "DistributedAdaptiveNavierStokesPointBlockLUSGS2D";
  }
  const DistributedAdaptiveDGSolver2D& solver() const noexcept {
    return *solver_;
  }
  const LUSGSOptions2D& options() const noexcept { return options_; }

  void setCfl(double cfl);
  void setRelaxation(double relaxation);

  LUSGSIterationResult2D iterate(
      DistributedAdaptiveAMRState2D& state, double pseudoTime = 0.0,
      std::size_t attemptedIteration = 0) const;

 private:
  const DistributedAdaptiveDGSolver2D* solver_ = nullptr;
  LUSGSOptions2D options_;
};

}  // namespace dgsem
