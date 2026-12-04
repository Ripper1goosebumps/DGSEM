#pragma once

#include "dgsem3d.hpp"

#include <cmath>
#include <stdexcept>

namespace dgsem::examples {

inline constexpr double kTaylorGreenPi3D = 3.141592653589793238462643383279502884;
inline constexpr double kTaylorGreenLength3D = 2.0 * kTaylorGreenPi3D;
inline constexpr double kTaylorGreenGamma3D = 1.4;
inline constexpr double kTaylorGreenPressure03D = 100.0;

// Shu et al., JSC 24 (2005), Eqs. (13)-(17). The "-2" pressure offset
// is intentional; many other TGV benchmarks use a different pressure mean.
inline EulerState3D taylorGreenInitialState3D(
    const EulerEquation3D& equation, double x, double y, double z) {
  const double u = std::sin(x) * std::cos(y) * std::cos(z);
  const double v = -std::cos(x) * std::sin(y) * std::cos(z);
  const double p = kTaylorGreenPressure03D +
      ((std::cos(2.0 * z) + 2.0) * (std::cos(2.0 * x) + std::cos(2.0 * y)) - 2.0) / 16.0;
  return equation.primitiveToConservative(1.0, u, v, 0.0, p);
}

inline Eigen::Vector3d taylorGreenInitialVorticity3D(
    double x, double y, double z) {
  return {-std::cos(x) * std::sin(y) * std::sin(z),
          -std::sin(x) * std::cos(y) * std::sin(z),
          2.0 * std::sin(x) * std::sin(y) * std::cos(z)};
}

// Element-local derivatives of the nodal velocity interpolant. No jump/lifting
// terms or cross-rank averaging: these are BROKEN DG derivatives, not a global
// Fourier derivative or a finite-volume circulation reconstruction.
// Variables: omega_x, omega_y, omega_z, div(u).
inline Field3D taylorGreenVelocityDerivatives3D(
    const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
    const EulerEquation3D& equation, const Field3D& state) {
  if (state.numVars() != 5 || state.numNodesPerElement() != reference.numNodes() ||
      mesh.numNodesPerElement() != reference.numNodes() ||
      state.numElements() != mesh.numElements()) {
    throw std::invalid_argument("TGV derivative mesh/reference/field mismatch.");
  }
  Field3D result(4, state.numNodesPerElement(), state.numElements());
  const int n = reference.numNodes1D();
  const auto& derivative = reference.differentiationMatrix1D();
  Eigen::MatrixXd velocity(3, reference.numNodes());
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < reference.numNodes(); ++node) {
      EulerState3D conservative;
      for (int variable = 0; variable < 5; ++variable)
        conservative(variable) = state.var(variable)(node, element);
      velocity.col(node) = equation.velocity(conservative);
    }
    for (int k = 0; k < n; ++k) {
      for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
          const int node = reference.volumeNodeIndex(i, j, k);
          Eigen::Vector3d dr = Eigen::Vector3d::Zero();
          Eigen::Vector3d ds = Eigen::Vector3d::Zero();
          Eigen::Vector3d dt = Eigen::Vector3d::Zero();
          for (int q = 0; q < n; ++q) {
            dr += derivative(i, q) * velocity.col(reference.volumeNodeIndex(q, j, k));
            ds += derivative(j, q) * velocity.col(reference.volumeNodeIndex(i, q, k));
            dt += derivative(k, q) * velocity.col(reference.volumeNodeIndex(i, j, q));
          }
          const Eigen::Vector3d dx = mesh.rx()(node, element) * dr +
              mesh.sx()(node, element) * ds + mesh.tx()(node, element) * dt;
          const Eigen::Vector3d dy = mesh.ry()(node, element) * dr +
              mesh.sy()(node, element) * ds + mesh.ty()(node, element) * dt;
          const Eigen::Vector3d dz = mesh.rz()(node, element) * dr +
              mesh.sz()(node, element) * ds + mesh.tz()(node, element) * dt;
          result.var(0)(node, element) = dy(2) - dz(1);
          result.var(1)(node, element) = dz(0) - dx(2);
          result.var(2)(node, element) = dx(1) - dy(0);
          result.var(3)(node, element) = dx(0) + dy(1) + dz(2);
        }
      }
    }
  }
  return result;
}

}  // namespace dgsem::examples
