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

  explicit SupersonicInflowEulerBoundary2D(EulerPrimitiveState2D state);

  std::string name() const override { return "EulerSupersonicInflow2D"; }
  void validateForEquation(const HyperbolicEquation2D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;

 private:
  EulerPrimitiveState2D state_;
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

// Farfield condition for a body-fitted boundary whose outward normal changes
// along the boundary (for example, an O-grid).  Locally supersonic inflow
// receives the complete prescribed state, locally supersonic outflow uses the
// interior state, and locally subsonic portions couple the incoming freestream
// and outgoing interior acoustic characteristics.  This distinction matters
// near the top and bottom of a circular farfield even when the total
// freestream Mach number is greater than one.
class SupersonicFreestreamEulerBoundary2D final
    : public HyperbolicBoundaryCondition2D {
 public:
  using HyperbolicBoundaryCondition2D::exteriorState;

  explicit SupersonicFreestreamEulerBoundary2D(
      EulerPrimitiveState2D freestream);

  std::string name() const override {
    return "EulerSupersonicFreestream2D";
  }
  void validateForEquation(
      const HyperbolicEquation2D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation2D& equation,
      const HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;

  const EulerPrimitiveState2D& freestream() const noexcept {
    return freestream_;
  }

 private:
  EulerPrimitiveState2D freestream_;
};

class SubsonicInflowEulerBoundary2D final : public HyperbolicBoundaryCondition2D {
 public:
  using HyperbolicBoundaryCondition2D::exteriorState;

  explicit SubsonicInflowEulerBoundary2D(EulerPrimitiveState2D state);

  std::string name() const override { return "EulerSubsonicInflow2D"; }
  void validateForEquation(const HyperbolicEquation2D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;

 private:
  EulerPrimitiveState2D state_;
};

class SubsonicOutflowEulerBoundary2D final : public HyperbolicBoundaryCondition2D {
 public:
  using HyperbolicBoundaryCondition2D::exteriorState;

  explicit SubsonicOutflowEulerBoundary2D(double pressure);

  std::string name() const override { return "EulerSubsonicOutflow2D"; }
  void validateForEquation(const HyperbolicEquation2D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;

 private:
  double pressure_ = 0.0;
};

class SubsonicCharacteristicFarfieldEulerBoundary2D final
    : public HyperbolicBoundaryCondition2D {
 public:
  using HyperbolicBoundaryCondition2D::exteriorState;

  explicit SubsonicCharacteristicFarfieldEulerBoundary2D(
      EulerPrimitiveState2D freestream);

  std::string name() const override {
    return "EulerSubsonicCharacteristicFarfield2D";
  }
  void validateForEquation(const HyperbolicEquation2D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation2D& equation,
      const HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;

 private:
  EulerPrimitiveState2D freestream_;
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
