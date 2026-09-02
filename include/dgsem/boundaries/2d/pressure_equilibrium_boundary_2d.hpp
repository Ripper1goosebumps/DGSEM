#pragma once

#include "dgsem/boundaries/2d/hyperbolic_boundary_2d.hpp"

namespace dgsem {

class PressureEquilibriumFixedStateBoundary2D final
    : public HyperbolicBoundaryCondition2D {
 public:
  explicit PressureEquilibriumFixedStateBoundary2D(
      Eigen::VectorXd state);

  std::string name() const override {
    return "PressureEquilibriumFixedState2D";
  }
  void validateForEquation(
      const HyperbolicEquation2D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation2D& equation,
      const HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState,
      double time) const override;

 private:
  Eigen::VectorXd state_;
};

class PressureEquilibriumSlipWallBoundary2D final
    : public HyperbolicBoundaryCondition2D {
 public:
  std::string name() const override {
    return "PressureEquilibriumSlipWall2D";
  }
  void validateForEquation(
      const HyperbolicEquation2D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation2D& equation,
      const HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState,
      double time) const override;
};

class PressureEquilibriumCharacteristicFarfieldBoundary2D final
    : public HyperbolicBoundaryCondition2D {
 public:
  explicit PressureEquilibriumCharacteristicFarfieldBoundary2D(
      Eigen::VectorXd referenceState);

  std::string name() const override {
    return "PressureEquilibriumCharacteristicFarfield2D";
  }
  void validateForEquation(
      const HyperbolicEquation2D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation2D& equation,
      const HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState,
      double time) const override;

 private:
  Eigen::VectorXd referenceState_;
};

}  // namespace dgsem
