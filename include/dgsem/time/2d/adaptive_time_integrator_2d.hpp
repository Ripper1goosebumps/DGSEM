#pragma once

#include "dgsem/core/2d/amr/adaptive_leaf_data_2d.hpp"
#include "dgsem/time/2d/time_integrator_2d.hpp"

#include <string>
#include <vector>

namespace dgsem {

class AdaptiveDGSpatialOperator2D;
class AdaptiveLeafGeometry2D;
struct QuadForestConnectivity2D;

// Stage hooks may modify nodal values, for example with an adaptive limiter,
// but cannot access AdaptiveAMRState2D or AMRTransaction2D. Consequently the
// leaf layout is fixed for the entire accepted Runge--Kutta step.
class AdaptiveHyperbolicStageHook2D {
 public:
  virtual ~AdaptiveHyperbolicStageHook2D() = default;

  virtual std::string name() const = 0;
  virtual void apply(
      const AdaptiveDGSpatialOperator2D& spatial,
      AdaptiveField2D& state,
      const AdaptiveLeafGeometry2D& geometry,
      const QuadForestConnectivity2D& connectivity) const = 0;

  // AMR-aware overload executed inside AMRTransaction2D before publication.
  // The default applies the ordinary hook to the complete transferred field.
  // Specialized limiters may instead use old parent data for refined families.
  virtual void applyAfterAMRTransfer(
      const AdaptiveDGSpatialOperator2D& spatial,
      const AdaptiveField2D& oldState,
      const AdaptiveLeafGeometry2D& oldGeometry,
      AdaptiveField2D& newState,
      const AdaptiveLeafGeometry2D& newGeometry,
      const QuadForestConnectivity2D& newConnectivity,
      const std::vector<CellId2D>& refinedParents,
      const std::vector<CellId2D>& coarsenedParents) const;
};

class NoOpAdaptiveHyperbolicStageHook2D final
    : public AdaptiveHyperbolicStageHook2D {
 public:
  std::string name() const override { return "NoOpAdaptive"; }
  void apply(
      const AdaptiveDGSpatialOperator2D& spatial,
      AdaptiveField2D& state,
      const AdaptiveLeafGeometry2D& geometry,
      const QuadForestConnectivity2D& connectivity) const override;
};

class AdaptiveHyperbolicTimeIntegrator2D : public TimeIntegrator2D {
 public:
  void stepHyperbolic(
      const AdaptiveDGSpatialOperator2D& spatial,
      AdaptiveField2D& state,
      const AdaptiveLeafGeometry2D& geometry,
      const QuadForestConnectivity2D& connectivity,
      double time, double dt) const;

  virtual void stepHyperbolic(
      const AdaptiveDGSpatialOperator2D& spatial,
      AdaptiveField2D& state,
      const AdaptiveLeafGeometry2D& geometry,
      const QuadForestConnectivity2D& connectivity,
      double time, double dt,
      const AdaptiveHyperbolicStageHook2D& stageHook) const = 0;
};

class AdaptiveRK1Integrator2D final
    : public AdaptiveHyperbolicTimeIntegrator2D {
 public:
  using AdaptiveHyperbolicTimeIntegrator2D::stepHyperbolic;
  std::string name() const override { return "AdaptiveRK1"; }
  void stepHyperbolic(
      const AdaptiveDGSpatialOperator2D& spatial,
      AdaptiveField2D& state,
      const AdaptiveLeafGeometry2D& geometry,
      const QuadForestConnectivity2D& connectivity,
      double time, double dt,
      const AdaptiveHyperbolicStageHook2D& stageHook) const override;
};

class AdaptiveRK4Integrator2D final
    : public AdaptiveHyperbolicTimeIntegrator2D {
 public:
  using AdaptiveHyperbolicTimeIntegrator2D::stepHyperbolic;
  std::string name() const override { return "AdaptiveRK4"; }
  void stepHyperbolic(
      const AdaptiveDGSpatialOperator2D& spatial,
      AdaptiveField2D& state,
      const AdaptiveLeafGeometry2D& geometry,
      const QuadForestConnectivity2D& connectivity,
      double time, double dt,
      const AdaptiveHyperbolicStageHook2D& stageHook) const override;
};

class AdaptiveSSPRK3Integrator2D final
    : public AdaptiveHyperbolicTimeIntegrator2D {
 public:
  using AdaptiveHyperbolicTimeIntegrator2D::stepHyperbolic;
  std::string name() const override { return "AdaptiveSSPRK3"; }
  void stepHyperbolic(
      const AdaptiveDGSpatialOperator2D& spatial,
      AdaptiveField2D& state,
      const AdaptiveLeafGeometry2D& geometry,
      const QuadForestConnectivity2D& connectivity,
      double time, double dt,
      const AdaptiveHyperbolicStageHook2D& stageHook) const override;
};

class AdaptiveSSPRK54Integrator2D final
    : public AdaptiveHyperbolicTimeIntegrator2D {
 public:
  using AdaptiveHyperbolicTimeIntegrator2D::stepHyperbolic;
  std::string name() const override { return "AdaptiveSSPRK54"; }
  void stepHyperbolic(
      const AdaptiveDGSpatialOperator2D& spatial,
      AdaptiveField2D& state,
      const AdaptiveLeafGeometry2D& geometry,
      const QuadForestConnectivity2D& connectivity,
      double time, double dt,
      const AdaptiveHyperbolicStageHook2D& stageHook) const override;
};

// Same Carpenter--Kennedy Solution 3 coefficients and 2N update ordering as
// the static integrator and Trixi.jl's CarpenterKennedy2N54 implementation.
class AdaptiveCarpenterKennedy2N54Integrator2D final
    : public AdaptiveHyperbolicTimeIntegrator2D {
 public:
  using AdaptiveHyperbolicTimeIntegrator2D::stepHyperbolic;
  std::string name() const override {
    return "AdaptiveCarpenterKennedy2N54";
  }
  void stepHyperbolic(
      const AdaptiveDGSpatialOperator2D& spatial,
      AdaptiveField2D& state,
      const AdaptiveLeafGeometry2D& geometry,
      const QuadForestConnectivity2D& connectivity,
      double time, double dt,
      const AdaptiveHyperbolicStageHook2D& stageHook) const override;
};

}  // namespace dgsem
