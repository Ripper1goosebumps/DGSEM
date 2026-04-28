#pragma once

#include "dgsem/boundaries/1d/hyperbolic_boundary_1d.hpp"

namespace dgsem {

struct EulerPrimitiveState1D {
  double density = 1.0;
  double velocity = 0.0;
  double pressure = 1.0;
};

class SupersonicInflowEulerBoundary1D final : public HyperbolicBoundaryCondition1D {
 public:
  SupersonicInflowEulerBoundary1D(EulerPrimitiveState1D leftState,
                                  EulerPrimitiveState1D rightState);

  std::string name() const override { return "EulerSupersonicInflow"; }
  void validateForEquation(const HyperbolicEquation1D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation1D& equation, const HyperbolicFaceGeometry1D& faceGeometry,
      const Eigen::VectorXd& interiorState) const override;

  const EulerPrimitiveState1D& leftState() const noexcept { return leftState_; }
  const EulerPrimitiveState1D& rightState() const noexcept { return rightState_; }

 private:
  EulerPrimitiveState1D leftState_;
  EulerPrimitiveState1D rightState_;
};

class SupersonicOutflowEulerBoundary1D final : public HyperbolicBoundaryCondition1D {
 public:
  std::string name() const override { return "EulerSupersonicOutflow"; }
  void validateForEquation(const HyperbolicEquation1D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation1D& equation, const HyperbolicFaceGeometry1D& faceGeometry,
      const Eigen::VectorXd& interiorState) const override;
};

class SubsonicInflowEulerBoundary1D final : public HyperbolicBoundaryCondition1D {
 public:
  SubsonicInflowEulerBoundary1D(double leftDensity, double leftVelocity,
                                double rightDensity, double rightVelocity);

  std::string name() const override { return "EulerSubsonicInflow"; }
  void validateForEquation(const HyperbolicEquation1D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation1D& equation, const HyperbolicFaceGeometry1D& faceGeometry,
      const Eigen::VectorXd& interiorState) const override;

  double leftDensity() const noexcept { return leftDensity_; }
  double leftVelocity() const noexcept { return leftVelocity_; }
  double rightDensity() const noexcept { return rightDensity_; }
  double rightVelocity() const noexcept { return rightVelocity_; }

 private:
  double leftDensity_ = 0.0;
  double leftVelocity_ = 0.0;
  double rightDensity_ = 0.0;
  double rightVelocity_ = 0.0;
};

class SubsonicOutflowEulerBoundary1D final : public HyperbolicBoundaryCondition1D {
 public:
  SubsonicOutflowEulerBoundary1D(double leftPressure, double rightPressure);

  std::string name() const override { return "EulerSubsonicOutflow"; }
  void validateForEquation(const HyperbolicEquation1D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation1D& equation, const HyperbolicFaceGeometry1D& faceGeometry,
      const Eigen::VectorXd& interiorState) const override;

  double leftPressure() const noexcept { return leftPressure_; }
  double rightPressure() const noexcept { return rightPressure_; }

 private:
  double leftPressure_ = 0.0;
  double rightPressure_ = 0.0;
};

class ReflectingWallEulerBoundary1D final : public HyperbolicBoundaryCondition1D {
 public:
  std::string name() const override { return "EulerReflectingWall"; }
  void validateForEquation(const HyperbolicEquation1D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation1D& equation, const HyperbolicFaceGeometry1D& faceGeometry,
      const Eigen::VectorXd& interiorState) const override;
};

}  // namespace dgsem
