#pragma once
#include "dgsem/indicators/3d/shock_bubble_amr_indicator_3d.hpp"
#include "dgsem/operators/3d/distributed_adaptive_runtime_3d.hpp"
#include <functional>

namespace dgsem {
struct CartesianCellBounds3D {
  Eigen::Vector3d low, high;
  double volume() const { return (high - low).prod(); }
};
CartesianCellBounds3D
adaptiveCartesianCellBounds3D(const DistributedAdaptiveDGSpatialOperator3D&,
                              int ownedElement);

struct ShockBubbleInitialGeometry3D {
  Eigen::Vector3d bubbleCenter = Eigen::Vector3d::Zero(),
                  shockCenter = Eigen::Vector3d::Zero();
  Eigen::Vector3d shockNormal = Eigen::Vector3d::UnitX();
  double bubbleRadiusMinimum = 1, bubbleRadiusMaximum = 1,
         interfaceHalfWidth = 0;
  double shockPosition = 0, shockRadius = 2, shockHalfWidth = 0;
  int interfaceLevel = 2, shockLevel = 2;
  bool sphericalShock = false;
  void validate() const;
  // AABB/shell intersection, not a test only at element centers or LGL nodes.
  // Perturbed interfaces use conservative minimum/maximum radius bounds.
  int targetLevel(const CartesianCellBounds3D&) const;
};
using ShockBubblePointInitializer3D = std::function<Eigen::VectorXd(
    const Eigen::Vector3d&, const CartesianCellBounds3D&)>;
using ShockBubbleMeanInitializer3D =
    std::function<Eigen::VectorXd(const CartesianCellBounds3D&)>;
struct ShockBubbleInitialSamplingAudit3D {
  Eigen::VectorXd targetIntegral;
  double relativeMeanResidual = 0, minimumScaling = 1;
  std::uint64_t limitedElements = 0;
};
// Nodal sampling fitted to an independently integrated conservative cell mean.
// All seven entries use one fluctuation scaling; never reconstruct theta from
// Y. The fit preserves positivity and initial nodal/target-mean p/T bounds.
AdaptiveField3D
sampleShockBubbleInitial3D(const DistributedAdaptiveDGSpatialOperator3D&,
                           const ShockBubblePointInitializer3D&,
                           const ShockBubbleMeanInitializer3D&,
                           ShockBubbleInitialSamplingAudit3D* audit = nullptr);

struct ShockBubbleInitialAMRConfig3D {
  ThreeLevelAMRControllerConfig3D controller{0, 1, 2, .25, 1, .125, .5};
  ShockBubbleAMRIndicatorConfig3D indicator;
  DistributedAMROptions3D adaptation;
  int geometryBufferLayers = 1, maximumPasses = 24;
  // Optional case-specific t=0 conservative nodal fit, e.g. bounded Pullin
  // mole fractions. Must be provided on all ranks and include empty ranks.
  std::function<AdaptiveField3D(const DistributedAdaptiveDGSpatialOperator3D&,
                               ShockBubbleInitialSamplingAudit3D*)> sampler;
};
struct ShockBubbleInitialAMRPass3D {
  int pass = 0;
  std::uint64_t revision = 0;
  DistributedAMRStatistics3D adaptation;
  Eigen::VectorXd transferredIntegralChange, resampledIntegralChange;
  ShockBubbleInitialSamplingAudit3D sampling;
};
struct ShockBubbleInitialAMRResult3D {
  int passes = 0;
  Eigen::VectorXd baselineIntegral;
};
using ShockBubbleInitialAMRObserver3D =
    std::function<void(const ShockBubbleInitialAMRPass3D&)>;
// INITIALIZATION ONLY: refine repeatedly, resample t=0 after each changed mesh,
// then establish the conservation baseline on the settled mesh. No coarsening
// during startup. runtime must already contain t=0 data from the same sampler.
// Runtime adaptation must use conservative transfer instead.
ShockBubbleInitialAMRResult3D initializeShockBubbleAMR3D(
    DistributedAdaptiveRuntime3D&, const Mesh3D& roots,
    const ShockBubbleInitialGeometry3D&, const ShockBubblePointInitializer3D&,
    const ShockBubbleMeanInitializer3D&, ShockBubbleInitialAMRConfig3D = {},
    const ShockBubbleInitialAMRObserver3D& observer = {});
} // namespace dgsem
