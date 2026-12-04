#pragma once

#include "dgsem3d.hpp"

#include <cmath>
#include <memory>
#include <stdexcept>

namespace dgsem::examples {

// Du, Yuan and Wang, Commun. Comput. Phys. 26 (2019), Section 3.2.2.
// Quarter of an axisymmetric flow between the physical walls z=0 and z=1.
inline constexpr double kParallelWallBlastMaximumX3D = 1.5;
inline constexpr double kParallelWallBlastMaximumY3D = 1.5;
inline constexpr double kParallelWallBlastMaximumZ3D = 1.0;
inline constexpr double kParallelWallBlastCenterZ3D = 0.4;

inline EulerState3D parallelWallBlastInitialState3D(
    const EulerEquation3D& equation, double x, double y, double z,
    double sphereRadius = 0.2, double innerDensity = 1.0,
    double innerPressure = 5.0, double outerDensity = 1.0,
    double outerPressure = 1.0) {
  if (!(sphereRadius > 0.0) || !std::isfinite(sphereRadius)) {
    throw std::invalid_argument("Blast sphere radius must be finite and positive.");
  }
  const double dz = z - kParallelWallBlastCenterZ3D;
  const bool inside = x * x + y * y + dz * dz <= sphereRadius * sphereRadius;
  return equation.primitiveToConservative(
      inside ? innerDensity : outerDensity, 0.0, 0.0, 0.0,
      inside ? innerPressure : outerPressure);
}

inline HyperbolicBoundaryRegistry3D makeParallelWallBlastBoundaries3D() {
  HyperbolicBoundaryRegistry3D boundaries;
  auto symmetry = std::make_shared<SlipWallEulerBoundary3D>();
  auto wall = std::make_shared<ReflectingWallEulerBoundary3D>();
  // This existing implementation copies the interior state. Use it as
  // zero-gradient/transmissive outflow; do not assume the flow is supersonic.
  auto outflow = std::make_shared<SupersonicOutflowEulerBoundary3D>();
  boundaries.registerBoundary("left", symmetry);   // x=0
  boundaries.registerBoundary("bottom", symmetry); // y=0
  boundaries.registerBoundary("back", wall);       // z=0
  boundaries.registerBoundary("front", wall);      // z=1
  boundaries.registerBoundary("right", outflow);   // x=1.5
  boundaries.registerBoundary("top", outflow);     // y=1.5
  return boundaries;
}

struct ParallelWallBlastCylindricalVelocity3D {
  double radial = 0.0;
  double azimuthal = 0.0;
  double axial = 0.0;
};

inline ParallelWallBlastCylindricalVelocity3D parallelWallBlastVelocity3D(
    const Eigen::Vector3d& position, const Eigen::Vector3d& velocity) {
  const double radius = std::hypot(position.x(), position.y());
  // The azimuthal basis is undefined on the axis; report zero there.
  if (radius == 0.0) {
    return {0.0, 0.0, velocity.z()};
  }
  return {(position.x() * velocity.x() + position.y() * velocity.y()) / radius,
          (-position.y() * velocity.x() + position.x() * velocity.y()) / radius,
          velocity.z()};
}

}  // namespace dgsem::examples
