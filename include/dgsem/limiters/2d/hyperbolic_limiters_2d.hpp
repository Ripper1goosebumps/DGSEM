#pragma once

#include "dgsem/core/2d/amr/cell_id_2d.hpp"

#include <Eigen/Dense>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "dgsem/time/2d/adaptive_time_integrator_2d.hpp"
#include "dgsem/time/2d/distributed_adaptive_stage_hook_2d.hpp"
#include "dgsem/time/2d/time_integrator_2d.hpp"

namespace dgsem {

class EulerEquation2D;

// Identifies the exact coarse-to-fine interpolation that is being evaluated.
// The text form is also used to enrich any exception raised while constructing
// or consuming an Euler mortar trace.
struct EulerMortarDiagnosticContext2D {
  int rank = 0;
  CellId2D coarseCell;
  int coarseFace = -1;
  int mortarHalf = -1;
  std::string stage = "external-rhs";
  double time = 0.0;
  std::size_t step = 0;
};

struct EulerMortarProjectionResult2D {
  Eigen::MatrixXd stateOnMortar;
  double theta = 1.0;
  bool limited = false;
};

std::string formatEulerMortarDiagnosticContext2D(
    const EulerMortarDiagnosticContext2D& context);

// Evaluate a coarse face polynomial on one fine-half mortar. If any
// interpolated Euler state violates the requested density/pressure floors,
// one common theta scales the complete coarse face polynomial toward the
// admissible physical cell average before it is evaluated again. A common
// theta preserves the polynomial character and makes local and MPI mortar
// paths use exactly the same operation.
EulerMortarProjectionResult2D projectAdmissibleEulerMortarState2D(
    const EulerEquation2D& equation, const Eigen::MatrixXd& forward,
    const Eigen::MatrixXd& coarseFaceState,
    const Eigen::Vector4d& coarseCellAverage,
    const EulerMortarDiagnosticContext2D& context,
    double densityFloor = 1.0e-12,
    double pressureFloor = 1.0e-12);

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

// Adaptive-leaf counterpart of EulerPositivityPreservingHook2D. RK stages and
// coarsened leaves use their physical Jacobian-weighted means. Following
// Trixi's AMR path, four refined children instead share one coefficient and
// the saved old-parent mean. Limiting runs before an AMR transaction publishes
// its staged snapshot.
class AdaptiveEulerPositivityPreservingHook2D final
    : public AdaptiveHyperbolicStageHook2D {
 public:
  AdaptiveEulerPositivityPreservingHook2D(
      double densityFloor = 1.0e-12,
      double pressureFloor = 1.0e-12);

  std::string name() const override { return "AdaptiveEulerPositivity"; }
  void apply(
      const AdaptiveDGSpatialOperator2D& spatial,
      AdaptiveField2D& state,
      const AdaptiveLeafGeometry2D& geometry,
      const QuadForestConnectivity2D& connectivity) const override;
  void applyAfterAMRTransfer(
      const AdaptiveDGSpatialOperator2D& spatial,
      const AdaptiveField2D& oldState,
      const AdaptiveLeafGeometry2D& oldGeometry,
      AdaptiveField2D& newState,
      const AdaptiveLeafGeometry2D& newGeometry,
      const QuadForestConnectivity2D& newConnectivity,
      const std::vector<CellId2D>& refinedParents,
      const std::vector<CellId2D>& coarsenedParents) const override;

  double densityFloor() const noexcept { return densityFloor_; }
  double pressureFloor() const noexcept { return pressureFloor_; }

 private:
  double densityFloor_ = 0.0;
  double pressureFloor_ = 0.0;
};

// Owner-local positivity limiter for DistributedAdaptiveDGSolver2D. Each
// element is limited about its physical Jacobian-weighted mean, so the
// operation is communication-free and preserves every local/global
// conservative integral. It is applied after every RK stage and after AMR
// transfer before the new distributed snapshot is published.
class DistributedAdaptiveEulerPositivityPreservingHook2D final
    : public DistributedAdaptiveHyperbolicStageHook2D {
 public:
  DistributedAdaptiveEulerPositivityPreservingHook2D(
      double densityFloor = 1.0e-12,
      double pressureFloor = 1.0e-12);

  std::string name() const override {
    return "DistributedAdaptiveEulerPositivity";
  }
  void apply(
      const AdaptiveDGSpatialOperator2D& spatial, Field2D& localState,
      const ElementGeometryCache2D& localGeometry,
      const DistributedLeafDirectory2D& directory) const override;
  void applyAfterAMRTransfer(
      const AdaptiveDGSpatialOperator2D& spatial,
      const Field2D& oldLocalState,
      const ElementGeometryCache2D& oldLocalGeometry,
      const DistributedLeafDirectory2D& oldDirectory,
      Field2D& newLocalState,
      const ElementGeometryCache2D& newLocalGeometry,
      const DistributedLeafDirectory2D& newDirectory,
      const std::vector<CellId2D>& refinedParents,
      const std::vector<CellId2D>& coarsenedParents) const override;

  double densityFloor() const noexcept { return densityFloor_; }
  double pressureFloor() const noexcept { return pressureFloor_; }

 private:
  double densityFloor_ = 0.0;
  double pressureFloor_ = 0.0;
};

}  // namespace dgsem
