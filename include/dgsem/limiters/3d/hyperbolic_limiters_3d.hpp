#pragma once

#include "dgsem/time/3d/time_integrator_3d.hpp"

#include <memory>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace dgsem {

// Applies several local stage hooks in their insertion order. This keeps the
// three-dimensional solver ready for the usual shock-capturing/positivity
// composition while retaining a single hook in the time-integrator API.
class SequentialHyperbolicStageHook3D final : public HyperbolicStageHook3D {
 public:
  SequentialHyperbolicStageHook3D() = default;
  explicit SequentialHyperbolicStageHook3D(
      std::vector<std::shared_ptr<HyperbolicStageHook3D>> hooks);

  std::string name() const override { return "Sequential"; }
  void apply(const DGSpatialOperator3D& spatial,
             Field3D& state) const override;
  void applyWithMPI(const DGSpatialOperator3D& spatial, Field3D& state,
                    MPI_Comm communicator) const override;

  void append(std::shared_ptr<HyperbolicStageHook3D> hook);
  const std::vector<std::shared_ptr<HyperbolicStageHook3D>>& hooks()
      const noexcept {
    return hooks_;
  }

 private:
  std::vector<std::shared_ptr<HyperbolicStageHook3D>> hooks_;
};

// Thrown when conservative scaling cannot recover an Euler stage because an
// element mean is already inadmissible, or when the post-limit state still
// violates a floor. DGSolver3D catches only this specific failure for
// transactional time-step retries; unrelated programming/runtime errors are
// never hidden by the retry path.
class HyperbolicPositivityFailure3D : public std::runtime_error {
 public:
  explicit HyperbolicPositivityFailure3D(const std::string& message):std::runtime_error(message) {}
};

class EulerPositivityFailure3D final : public HyperbolicPositivityFailure3D {
 public:
  explicit EulerPositivityFailure3D(const std::string& message)
      : HyperbolicPositivityFailure3D(message) {}
};

struct EulerPositivityStatistics3D {
  std::int64_t stageApplications = 0;
  std::int64_t limitedElements = 0;
  std::int64_t densityLimitedElements = 0;
  std::int64_t pressureLimitedElements = 0;
  std::int64_t failedElements = 0;
  double minimumDensityBefore = std::numeric_limits<double>::infinity();
  double minimumPressureBefore = std::numeric_limits<double>::infinity();
  double minimumDensityAfter = std::numeric_limits<double>::infinity();
  double minimumPressureAfter = std::numeric_limits<double>::infinity();
};

// Zhang--Shu-type stage limiter for Euler3D. Density is limited first and
// pressure second, always by scaling the complete conservative state toward
// its physical Jacobian-weighted element mean. Thus every conservative cell
// integral is unchanged up to roundoff. The operation is element-local, so
// the same hook is used without communication by serial and MPI RK paths.
class EulerPositivityPreservingHook3D final : public HyperbolicStageHook3D {
 public:
  EulerPositivityPreservingHook3D(double densityFloor = 1.0e-12,
                                  double pressureFloor = 1.0e-12);

  std::string name() const override { return "EulerPositivity"; }
  void apply(const DGSpatialOperator3D& spatial,
             Field3D& state) const override;
  void applyWithMPI(const DGSpatialOperator3D& spatial, Field3D& state,
                    MPI_Comm communicator) const override;

  double densityFloor() const noexcept { return densityFloor_; }
  double pressureFloor() const noexcept { return pressureFloor_; }
  const EulerPositivityStatistics3D& lastStatistics() const noexcept {
    return lastStatistics_;
  }
  const EulerPositivityStatistics3D& cumulativeStatistics() const noexcept {
    return cumulativeStatistics_;
  }
  EulerPositivityStatistics3D globalLastStatistics(
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  EulerPositivityStatistics3D globalCumulativeStatistics(
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  void resetStatistics() const noexcept;

 private:
  void applyImpl(const DGSpatialOperator3D& spatial, Field3D& state,
                 MPI_Comm communicator, bool collective) const;

  double densityFloor_ = 0.0;
  double pressureFloor_ = 0.0;
  mutable EulerPositivityStatistics3D lastStatistics_;
  mutable EulerPositivityStatistics3D cumulativeStatistics_;
};

}  // namespace dgsem
