#pragma once

#include <memory>
#include <vector>

#include "dgsem/time/1d/time_integrator_1d.hpp"

namespace dgsem {

class SequentialHyperbolicStageHook1D final : public HyperbolicStageHook1D {
 public:
  SequentialHyperbolicStageHook1D() = default;
  explicit SequentialHyperbolicStageHook1D(
      std::vector<std::shared_ptr<HyperbolicStageHook1D>> hooks);

  std::string name() const override { return "Sequential"; }
  void apply(const DGSpatialOperator1D& spatial, Field1D& state) const override;

  void append(std::shared_ptr<HyperbolicStageHook1D> hook);
  const std::vector<std::shared_ptr<HyperbolicStageHook1D>>& hooks() const noexcept {
    return hooks_;
  }

 private:
  std::vector<std::shared_ptr<HyperbolicStageHook1D>> hooks_;
};

class TVBMinmodLimiter1D final : public HyperbolicStageHook1D {
 public:
  explicit TVBMinmodLimiter1D(double tvbConstant);

  std::string name() const override { return "TVBMinmod"; }
  void apply(const DGSpatialOperator1D& spatial, Field1D& state) const override;

  double tvbConstant() const noexcept { return tvbConstant_; }

 private:
  double tvbConstant_ = 0.0;
};

class EulerPositivityPreservingHook1D final : public HyperbolicStageHook1D {
 public:
  EulerPositivityPreservingHook1D(double densityFloor = 1.0e-12,
                                  double pressureFloor = 1.0e-12);

  std::string name() const override { return "EulerPositivity"; }
  void apply(const DGSpatialOperator1D& spatial, Field1D& state) const override;

  double densityFloor() const noexcept { return densityFloor_; }
  double pressureFloor() const noexcept { return pressureFloor_; }

 private:
  double densityFloor_ = 0.0;
  double pressureFloor_ = 0.0;
};

}  // namespace dgsem
