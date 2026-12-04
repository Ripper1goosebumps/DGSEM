#pragma once

#include <Eigen/Dense>

namespace dgsem {

// Optional companion to HyperbolicEquation3D for Q_t + div(F) + B(Q) grad(Q)=0.
// These are nonconservative products, NOT extra conservative numerical fluxes.
class NonconservativeEquation3D {
 public:
  virtual ~NonconservativeEquation3D() = default;

  // Physical Cartesian derivatives of the complete state. Returns +B grad(Q)
  // on the LEFT of the PDE; an RHS assembly must subtract this product.
  virtual Eigen::VectorXd nonconservativeVolumeProduct(
      const Eigen::VectorXd& state, const Eigen::VectorXd& derivativeX,
      const Eigen::VectorXd& derivativeY,
      const Eigen::VectorXd& derivativeZ) const = 0;

  // Belongs to the minus state. The normal points outward from minus and may
  // include a positive metric scale. The two sides need not be antisymmetric.
  // A paired strong-form surface assembly subtracts/lifts this fluctuation.
  virtual Eigen::VectorXd nonconservativeInterfaceFluctuation(
      const Eigen::VectorXd& minusState, const Eigen::VectorXd& plusState,
      const Eigen::Vector3d& minusOutwardNormal) const = 0;
};

}  // namespace dgsem
