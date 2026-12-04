#pragma once
#include "dgsem/operators/3d/distributed_adaptive_spatial_operator_3d.hpp"

namespace dgsem {
// Dimensionless refinement signals, independent of the HG DG/FV blending
// coefficient. A normalized value above one requests the finest level.
struct ShockBubbleAMRIndicatorConfig3D {
  double materialScale = .1, pressureScale = .1, densityScale = .2;
  double compressionScale = .1, vorticityScale = .1, hgScale = .25;
  bool material = true, pressure = true, density = false;
  bool compression = true, vorticity = true, hg = true;
  int bufferLayers = 1;
  double bufferDecay = .5;
  void validate() const;
};
struct ShockBubbleAMRIndicators3D {
  Eigen::VectorXd material, pressure, density, compression, vorticity, hg;
  Eigen::VectorXd combined, buffered;
};
// Only owned data plus face-neighbor messages. Includes mean jumps on both
// conforming and four-fine-face interfaces, so face-aligned contacts/shocks
// cannot hide from a purely intraleaf sensor. Rebuilds its small exchange plan
// per call; call at adaptation events, not at every RK stage.
ShockBubbleAMRIndicators3D computeShockBubbleAMRIndicators3D(
    const DistributedAdaptiveDGSpatialOperator3D&, const MeshTopology3D& roots,
    const AdaptiveField3D&, ShockBubbleAMRIndicatorConfig3D = {});

// Synchronous graph dilation through face neighbors, including MPI/mortars.
// Each hop multiplies the donor value by decay. Scalars need not be <= 1.
Eigen::VectorXd
bufferAdaptiveCellValues3D(const DistributedAdaptiveDGSpatialOperator3D&,
                           const MeshTopology3D&, const Eigen::VectorXd& owned,
                           int layers, double decay = 1);
} // namespace dgsem
