#pragma once

#include "dgsem3d.hpp"

#include <cmath>
#include <memory>
#include <stdexcept>

namespace dgsem::examples {

// Pan and Xu, J. Sci. Comput. 88:8 (2021), Section 4.3.
// The computational box is the positive octant of the full spherical problem.
inline EulerState3D sphericalRiemannInitialState3D(
    const EulerEquation3D& equation, double x, double y, double z,
    double sphereRadius = 0.5, double innerDensity = 1.0,
    double innerPressure = 1.0, double outerDensity = 0.125,
    double outerPressure = 0.1) {
  if (!(sphereRadius > 0.0) || !std::isfinite(sphereRadius)) {
    throw std::invalid_argument("Sphere radius must be finite and positive.");
  }
  const bool inside = x * x + y * y + z * z <= sphereRadius * sphereRadius;
  return equation.primitiveToConservative(
      inside ? innerDensity : outerDensity, 0.0, 0.0, 0.0,
      inside ? innerPressure : outerPressure);
}

inline HyperbolicBoundaryRegistry3D makeSphericalRiemannBoundaries3D(
    double outerDensity = 0.125, double outerPressure = 0.1) {
  HyperbolicBoundaryRegistry3D boundaries;
  auto symmetry = std::make_shared<SlipWallEulerBoundary3D>();
  auto farfield = std::make_shared<CharacteristicFarfieldEulerBoundary3D>(
      EulerPrimitiveState3D{outerDensity, 0.0, 0.0, 0.0, outerPressure});
  boundaries.registerBoundary("left", symmetry);    // x = 0
  boundaries.registerBoundary("bottom", symmetry);  // y = 0
  boundaries.registerBoundary("back", symmetry);    // z = 0
  boundaries.registerBoundary("right", farfield);   // x = 1
  boundaries.registerBoundary("top", farfield);     // y = 1
  boundaries.registerBoundary("front", farfield);   // z = 1
  return boundaries;
}

inline double sphericalRadialVelocity3D(const Eigen::Vector3d& position,
                                       const Eigen::Vector3d& velocity) {
  const double radius = position.norm();
  return radius > 0.0 ? velocity.dot(position / radius) : 0.0;
}

inline double sphericalTangentialSpeed3D(const Eigen::Vector3d& position,
                                       const Eigen::Vector3d& velocity) {
  const double radius = position.norm();
  if (radius == 0.0) {
    return velocity.norm();
  }
  const Eigen::Vector3d direction = position / radius;
  return (velocity - velocity.dot(direction) * direction).norm();
}

}  // namespace dgsem::examples
