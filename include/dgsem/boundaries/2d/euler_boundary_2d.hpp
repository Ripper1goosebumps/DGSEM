#pragma once

#include "dgsem/boundaries/2d/hyperbolic_boundary_2d.hpp"

namespace dgsem {

class EulerEquation2D;

struct EulerPrimitiveState2D {
  double density = 1.0;
  double velocityX = 0.0;
  double velocityY = 0.0;
  double pressure = 1.0;
};

class SupersonicInflowEulerBoundary2D final : public HyperbolicBoundaryCondition2D {
 public:
  using HyperbolicBoundaryCondition2D::exteriorState;

  SupersonicInflowEulerBoundary2D(EulerPrimitiveState2D leftState,
                                  EulerPrimitiveState2D rightState,
                                  EulerPrimitiveState2D bottomState,
                                  EulerPrimitiveState2D topState);

  std::string name() const override { return "EulerSupersonicInflow2D"; }
  void validateForEquation(const HyperbolicEquation2D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;

 private:
  EulerPrimitiveState2D leftState_;
  EulerPrimitiveState2D rightState_;
  EulerPrimitiveState2D bottomState_;
  EulerPrimitiveState2D topState_;
};

class SupersonicOutflowEulerBoundary2D final : public HyperbolicBoundaryCondition2D {
 public:
  using HyperbolicBoundaryCondition2D::exteriorState;

  std::string name() const override { return "EulerSupersonicOutflow2D"; }
  void validateForEquation(const HyperbolicEquation2D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;
};

class SubsonicInflowEulerBoundary2D final : public HyperbolicBoundaryCondition2D {
 public:
  using HyperbolicBoundaryCondition2D::exteriorState;

  SubsonicInflowEulerBoundary2D(EulerPrimitiveState2D leftState,
                                EulerPrimitiveState2D rightState,
                                EulerPrimitiveState2D bottomState,
                                EulerPrimitiveState2D topState);

  std::string name() const override { return "EulerSubsonicInflow2D"; }
  void validateForEquation(const HyperbolicEquation2D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;

 private:
  EulerPrimitiveState2D leftState_;
  EulerPrimitiveState2D rightState_;
  EulerPrimitiveState2D bottomState_;
  EulerPrimitiveState2D topState_;
};

class SubsonicOutflowEulerBoundary2D final : public HyperbolicBoundaryCondition2D {
 public:
  using HyperbolicBoundaryCondition2D::exteriorState;

  SubsonicOutflowEulerBoundary2D(double leftPressure, double rightPressure,
                                 double bottomPressure, double topPressure);

  std::string name() const override { return "EulerSubsonicOutflow2D"; }
  void validateForEquation(const HyperbolicEquation2D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;

 private:
  double leftPressure_ = 0.0;
  double rightPressure_ = 0.0;
  double bottomPressure_ = 0.0;
  double topPressure_ = 0.0;
};

class SlipWallEulerBoundary2D final : public HyperbolicBoundaryCondition2D {
 public:
  using HyperbolicBoundaryCondition2D::exteriorState;

  std::string name() const override { return "EulerSlipWall2D"; }
  void validateForEquation(const HyperbolicEquation2D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;
};

class ReflectingWallEulerBoundary2D final : public HyperbolicBoundaryCondition2D {
 public:
  using HyperbolicBoundaryCondition2D::exteriorState;

  std::string name() const override { return "EulerReflectingWall2D"; }
  void validateForEquation(const HyperbolicEquation2D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;
};

class DoubleMachReflectionBoundary2D final : public HyperbolicBoundaryCondition2D {
 public:
  using HyperbolicBoundaryCondition2D::exteriorState;

  DoubleMachReflectionBoundary2D(
      EulerPrimitiveState2D preShockState, EulerPrimitiveState2D postShockState,
      double initialShockFootX, double shockAngleRadians, double shockMachNumber,
      std::shared_ptr<HyperbolicBoundaryCondition2D> rightBoundary =
          std::make_shared<SupersonicOutflowEulerBoundary2D>(),
      std::shared_ptr<HyperbolicBoundaryCondition2D> wallBoundary =
          std::make_shared<ReflectingWallEulerBoundary2D>());

  std::string name() const override { return "DoubleMachReflection2D"; }
  void validateForEquation(const HyperbolicEquation2D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;

  const EulerPrimitiveState2D& preShockState() const noexcept { return preShockState_; }
  const EulerPrimitiveState2D& postShockState() const noexcept { return postShockState_; }
  double initialShockFootX() const noexcept { return initialShockFootX_; }
  double shockAngleRadians() const noexcept { return shockAngleRadians_; }
  double shockMachNumber() const noexcept { return shockMachNumber_; }

 private:
  double preShockSoundSpeed(const EulerEquation2D& equation) const;
  double shockPositionX(double y, const EulerEquation2D& equation, double time) const;
  bool isPostShockRegion(double x, double y, const EulerEquation2D& equation,
                         double time) const;
  bool isBottomInflowRegion(double x) const;

  EulerPrimitiveState2D preShockState_;
  EulerPrimitiveState2D postShockState_;
  double initialShockFootX_ = 0.0;
  double shockAngleRadians_ = 0.0;
  double shockMachNumber_ = 0.0;
  std::shared_ptr<HyperbolicBoundaryCondition2D> rightBoundary_;
  std::shared_ptr<HyperbolicBoundaryCondition2D> wallBoundary_;
};

}  // namespace dgsem
