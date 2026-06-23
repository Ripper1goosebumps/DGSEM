#pragma once

#include <memory>
#include <vector>

#include "dgsem/time/2d/time_integrator_2d.hpp"

namespace dgsem {

class SequentialHyperbolicStageHook2D final : public HyperbolicStageHook2D {
 public:
  SequentialHyperbolicStageHook2D() = default;
  explicit SequentialHyperbolicStageHook2D(
      std::vector<std::shared_ptr<HyperbolicStageHook2D>> hooks);

  std::string name() const override { return "Sequential"; }
  void apply(const DGSpatialOperator2D& spatial, Field2D& state) const override;
  void applyWithMPIInterfaceFaces(
      const DGSpatialOperator2D& spatial, Field2D& state,
      const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const override;
  void applyWithMPIInterfaceFaces(
      const DGSpatialOperator2D& spatial, Field2D& state,
      const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const override;

  void append(std::shared_ptr<HyperbolicStageHook2D> hook);
  const std::vector<std::shared_ptr<HyperbolicStageHook2D>>& hooks() const noexcept {
    return hooks_;
  }

 private:
  std::vector<std::shared_ptr<HyperbolicStageHook2D>> hooks_;
};

class TVBMinmodLimiter2D final : public HyperbolicStageHook2D {
 public:
  explicit TVBMinmodLimiter2D(double tvbConstant);

  std::string name() const override { return "TVBMinmod"; }
  void apply(const DGSpatialOperator2D& spatial, Field2D& state) const override;
  void applyWithMPIInterfaceFaces(
      const DGSpatialOperator2D& spatial, Field2D& state,
      const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const override;
  void applyWithMPIInterfaceFaces(
      const DGSpatialOperator2D& spatial, Field2D& state,
      const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const override;

  double tvbConstant() const noexcept { return tvbConstant_; }

 private:
  double tvbConstant_ = 0.0;
};

class EulerPositivityPreservingHook2D final : public HyperbolicStageHook2D {
 public:
  EulerPositivityPreservingHook2D(double densityFloor = 1.0e-12,
                                  double pressureFloor = 1.0e-12);

  std::string name() const override { return "EulerPositivity"; }
  void apply(const DGSpatialOperator2D& spatial, Field2D& state) const override;

  double densityFloor() const noexcept { return densityFloor_; }
  double pressureFloor() const noexcept { return pressureFloor_; }

 private:
  double densityFloor_ = 0.0;
  double pressureFloor_ = 0.0;
};

}  // namespace dgsem
