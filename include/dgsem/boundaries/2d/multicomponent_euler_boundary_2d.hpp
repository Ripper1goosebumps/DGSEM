#pragma once

#include "dgsem/boundaries/2d/hyperbolic_boundary_2d.hpp"

namespace dgsem {

// Characteristic farfield boundary for a calorically-perfect multicomponent
// Euler mixture. For locally subsonic flow, the outgoing acoustic invariant is
// taken from the interior and the incoming acoustic invariant from the
// reference state. Entropy, tangential velocity, and composition are
// extrapolated at outflow and prescribed by the reference state at backflow.
// Locally supersonic outflow is extrapolated, while locally supersonic inflow
// receives the complete reference state.
class MulticomponentCharacteristicFarfieldBoundary2D final
    : public HyperbolicBoundaryCondition2D {
 public:
  using HyperbolicBoundaryCondition2D::exteriorState;

  explicit MulticomponentCharacteristicFarfieldBoundary2D(
      Eigen::VectorXd referenceState);

  std::string name() const override {
    return "MulticomponentCharacteristicFarfield2D";
  }
  void validateForEquation(
      const HyperbolicEquation2D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation2D& equation,
      const HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;

  const Eigen::VectorXd& referenceState() const noexcept {
    return referenceState_;
  }

 private:
  Eigen::VectorXd referenceState_;
};

}  // namespace dgsem
