#pragma once

#include "dgsem3d.hpp"

#include <cmath>
#include <memory>
#include <stdexcept>

namespace dgsem::examples {

// Pan and Xu, J. Sci. Comput. 88:8 (2021), Section 4.4.
// Energy is deposited into ONE cell of the positive octant, not into a sphere.
inline constexpr double kPanXuSedovGamma3D = 1.4;
inline constexpr double kPanXuSedovDomainMaximum3D = 1.2;
inline constexpr double kPanXuSedovDensity3D = 1.0;
inline constexpr double kPanXuSedovAmbientPressure3D = 1.0e-6;
inline constexpr double kPanXuSedovOctantEnergy3D = 0.106384;

inline double panXuSedovHotCellVolume3D(int nx, int ny, int nz) {
  if (nx < 1 || ny < 1 || nz < 1) {
    throw std::invalid_argument("Pan-Xu Sedov element counts must be positive.");
  }
  return (kPanXuSedovDomainMaximum3D / nx) *
         (kPanXuSedovDomainMaximum3D / ny) *
         (kPanXuSedovDomainMaximum3D / nz);
}

inline double panXuSedovHotCellPressure3D(double gamma, double volume) {
  if (!std::isfinite(gamma) || !(gamma > 1.0) ||
      !std::isfinite(volume) || !(volume > 0.0)) {
    throw std::invalid_argument("Invalid Pan-Xu Sedov gamma/cell volume.");
  }
  // This REPLACES the ambient pressure in the hot cell, exactly as in §4.4.
  return (gamma - 1.0) * kPanXuSedovOctantEnergy3D / volume;
}

inline Field3D panXuSedovInitialField3D(
    const EulerEquation3D& equation, const Mesh3D& mesh,
    const StaticElementPartition3D& partition, double hotCellVolume) {
  if (partition.localNumElements() != mesh.numElements()) {
    throw std::invalid_argument("Pan-Xu Sedov mesh/partition mismatch.");
  }
  const double hotPressure = panXuSedovHotCellPressure3D(
      equation.gamma(), hotCellVolume);
  Field3D state(5, static_cast<int>(mesh.x().rows()), mesh.numElements());
  for (int element = 0; element < state.numElements(); ++element) {
    // Cartesian numbering is i + nx*(j + ny*k): element 0 contains the origin.
    // Classify ELEMENTS, not coordinates: DG traces at a shared LGL face must
    // retain distinct hot/cold values, even though their coordinates coincide.
    const bool hot = partition.globalElement(element) == 0;
    const auto conservative = equation.primitiveToConservative(
        kPanXuSedovDensity3D, 0.0, 0.0, 0.0,
        hot ? hotPressure : kPanXuSedovAmbientPressure3D);
    for (int variable = 0; variable < 5; ++variable) {
      state.var(variable).col(element).setConstant(conservative(variable));
    }
  }
  return state;
}

inline HyperbolicBoundaryRegistry3D makePanXuSedovBoundaries3D() {
  HyperbolicBoundaryRegistry3D boundaries;
  auto symmetry = std::make_shared<SlipWallEulerBoundary3D>();
  auto farfield = std::make_shared<CharacteristicFarfieldEulerBoundary3D>(
      EulerPrimitiveState3D{kPanXuSedovDensity3D, 0.0, 0.0, 0.0,
                            kPanXuSedovAmbientPressure3D});
  boundaries.registerBoundary("left", symmetry);    // x = 0
  boundaries.registerBoundary("bottom", symmetry);  // y = 0
  boundaries.registerBoundary("back", symmetry);    // z = 0
  boundaries.registerBoundary("right", farfield);   // x = 1.2
  boundaries.registerBoundary("top", farfield);     // y = 1.2
  boundaries.registerBoundary("front", farfield);   // z = 1.2
  return boundaries;
}

inline double panXuSedovCfl3D(long long acceptedSteps, int startupSteps,
                             double startupCfl, double normalCfl) {
  if (acceptedSteps < 0 || startupSteps < 0 ||
      !std::isfinite(startupCfl) || !(startupCfl > 0.0) ||
      !std::isfinite(normalCfl) || !(normalCfl > 0.0)) {
    throw std::invalid_argument("Invalid Pan-Xu Sedov CFL schedule.");
  }
  // Count successful steps, not rejected attempts or RK stages.
  return acceptedSteps < startupSteps ? startupCfl : normalCfl;
}

inline double panXuSedovSimilarityRadius3D(double time) {
  if (!std::isfinite(time) || time < 0.0) {
    throw std::invalid_argument("Sedov similarity time must be nonnegative.");
  }
  // Paper normalization: R(1)=1. This is the ideal cold point-blast reference,
  // not an exact solution of the finite hot-cell/finite ambient-pressure data.
  return std::pow(time, 0.4);
}

inline double panXuSedovRadialVelocity3D(const Eigen::Vector3d& position,
                                       const Eigen::Vector3d& velocity) {
  const double radius = position.norm();
  return radius > 0.0 ? velocity.dot(position / radius) : 0.0;
}

inline double panXuSedovTangentialSpeed3D(const Eigen::Vector3d& position,
                                        const Eigen::Vector3d& velocity) {
  const double radius = position.norm();
  if (radius == 0.0) return velocity.norm();
  const Eigen::Vector3d direction = position / radius;
  return (velocity - velocity.dot(direction) * direction).norm();
}

}  // namespace dgsem::examples
