#pragma once

#include "dgsem/core/2d/field_2d.hpp"

#include <Eigen/Dense>

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace dgsem {

class DistributedAdaptiveAMRState2D;
class DistributedAdaptiveDGSolver2D;

enum class ExplicitLTSScheme2D {
  kForwardEuler,
  kSSPRK3,
};

using ExplicitLTSStateAdmissibility2D =
    std::function<bool(const Eigen::VectorXd&)>;

struct ExplicitLTSOptions2D {
  ExplicitLTSScheme2D scheme = ExplicitLTSScheme2D::kForwardEuler;
  double cfl = 0.02;
  int maximumBacktracks = 20;
  ExplicitLTSStateAdmissibility2D stateIsAdmissible;
};

struct ExplicitLTSIterationResult2D {
  double cfl = 0.0;
  double minimumLocalPseudoTimeStep = 0.0;
  double maximumLocalPseudoTimeStep = 0.0;
  double maximumAbsoluteCorrection = 0.0;
  int rhsEvaluations = 0;
  int backtracks = 0;
};

// Compute one pseudo-time step per owned element. Convective and viscous
// spectral radii include local face-neighbor data, including MPI traces. No
// global minimum is applied to the returned element-local values.
std::vector<double> estimateNavierStokesLTSLocalTimeSteps2D(
    const DistributedAdaptiveDGSolver2D& solver,
    const DistributedAdaptiveAMRState2D& state, double cfl);

// Explicit pseudo-transient iteration with one local step per element.
// SSPRK3 recomputes the state-dependent local steps at every stage. A failed
// stage is rejected globally, the initial state is restored, and the trial
// CFL is halved before retrying.
class DistributedAdaptiveNavierStokesExplicitLTSSteadySolver2D final {
 public:
  explicit DistributedAdaptiveNavierStokesExplicitLTSSteadySolver2D(
      const DistributedAdaptiveDGSolver2D& solver,
      ExplicitLTSOptions2D options = {});

  std::string name() const;
  const DistributedAdaptiveDGSolver2D& solver() const noexcept {
    return *solver_;
  }
  const ExplicitLTSOptions2D& options() const noexcept { return options_; }

  void setCfl(double cfl);

  ExplicitLTSIterationResult2D iterate(
      DistributedAdaptiveAMRState2D& state, double pseudoTime = 0.0,
      std::size_t attemptedIteration = 0) const;

 private:
  const DistributedAdaptiveDGSolver2D* solver_ = nullptr;
  ExplicitLTSOptions2D options_;
};

}  // namespace dgsem
