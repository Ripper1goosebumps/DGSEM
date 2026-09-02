#pragma once

#include <Eigen/Dense>

namespace dgsem {

// Optional interface for hyperbolic systems containing nonconservative
// products. The returned fluctuation belongs to the state on the minus side
// and is expressed with the supplied outward unit normal. It is lifted in the
// same way as a strong-form surface-flux correction, but it need not be equal
// and opposite to the fluctuation seen by the plus state.
class NonconservativeEquation2D {
 public:
  virtual ~NonconservativeEquation2D() = default;

  virtual Eigen::VectorXd nonconservativeInterfaceFluctuation(
      const Eigen::VectorXd& minusState,
      const Eigen::VectorXd& plusState,
      const Eigen::Vector2d& minusOutwardNormal) const = 0;
};

}  // namespace dgsem
