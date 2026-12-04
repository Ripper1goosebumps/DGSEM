#pragma once

#include "dgsem/boundaries/3d/hyperbolic_boundary_3d.hpp"

namespace dgsem {

struct EulerPrimitiveState3D {
  double density = 1.0;
  double velocityX = 0.0;
  double velocityY = 0.0;
  double velocityZ = 0.0;
  double pressure = 1.0;
};

class SupersonicInflowEulerBoundary3D final
    : public HyperbolicBoundaryCondition3D {
 public:
  using HyperbolicBoundaryCondition3D::exteriorState;

  explicit SupersonicInflowEulerBoundary3D(EulerPrimitiveState3D state);

  std::string name() const override { return "EulerSupersonicInflow3D"; }
  void validateForEquation(const HyperbolicEquation3D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation3D& equation,
      const HyperbolicFaceGeometry3D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;

  const EulerPrimitiveState3D& state() const noexcept { return state_; }

 private:
  EulerPrimitiveState3D state_;
};

class SupersonicOutflowEulerBoundary3D final
    : public HyperbolicBoundaryCondition3D {
 public:
  using HyperbolicBoundaryCondition3D::exteriorState;

  std::string name() const override { return "EulerSupersonicOutflow3D"; }
  void validateForEquation(const HyperbolicEquation3D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation3D& equation,
      const HyperbolicFaceGeometry3D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;
};

class SubsonicInflowEulerBoundary3D final
    : public HyperbolicBoundaryCondition3D {
 public:
  using HyperbolicBoundaryCondition3D::exteriorState;

  explicit SubsonicInflowEulerBoundary3D(EulerPrimitiveState3D state);

  std::string name() const override { return "EulerSubsonicInflow3D"; }
  void validateForEquation(const HyperbolicEquation3D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation3D& equation,
      const HyperbolicFaceGeometry3D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;

 private:
  EulerPrimitiveState3D state_;
};

class SubsonicOutflowEulerBoundary3D final
    : public HyperbolicBoundaryCondition3D {
 public:
  using HyperbolicBoundaryCondition3D::exteriorState;

  explicit SubsonicOutflowEulerBoundary3D(double staticPressure);

  std::string name() const override { return "EulerSubsonicOutflow3D"; }
  void validateForEquation(const HyperbolicEquation3D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation3D& equation,
      const HyperbolicFaceGeometry3D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;

  double staticPressure() const noexcept { return staticPressure_; }

 private:
  double staticPressure_ = 0.0;
};

// Locally selects supersonic inflow/outflow or a subsonic characteristic
// coupling. At subsonic faces, the outgoing acoustic characteristic comes
// from the interior and the incoming characteristic comes from the reference
// farfield state; entropy and both tangential velocity components are upwinded.
class CharacteristicFarfieldEulerBoundary3D final
    : public HyperbolicBoundaryCondition3D {
 public:
  using HyperbolicBoundaryCondition3D::exteriorState;

  explicit CharacteristicFarfieldEulerBoundary3D(
      EulerPrimitiveState3D farfield);

  std::string name() const override {
    return "EulerCharacteristicFarfield3D";
  }
  void validateForEquation(const HyperbolicEquation3D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation3D& equation,
      const HyperbolicFaceGeometry3D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;

  const EulerPrimitiveState3D& farfield() const noexcept { return farfield_; }

 private:
  EulerPrimitiveState3D farfield_;
};

// Subsonic inlet with prescribed stagnation pressure, stagnation temperature,
// and velocity direction. The outgoing acoustic characteristic determines the
// speed magnitude; a calorically perfect gas with the supplied gas constant
// is assumed.
class TotalConditionInflowEulerBoundary3D final
    : public HyperbolicBoundaryCondition3D {
 public:
  using HyperbolicBoundaryCondition3D::exteriorState;

  TotalConditionInflowEulerBoundary3D(
      double totalPressure, double totalTemperature,
      Eigen::Vector3d velocityDirection, double gasConstant = 1.0);

  std::string name() const override {
    return "EulerTotalConditionInflow3D";
  }
  void validateForEquation(const HyperbolicEquation3D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation3D& equation,
      const HyperbolicFaceGeometry3D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;

 private:
  double totalPressure_ = 0.0;
  double totalTemperature_ = 0.0;
  Eigen::Vector3d velocityDirection_ = Eigen::Vector3d::Zero();
  double gasConstant_ = 1.0;
};

using StaticPressureOutflowEulerBoundary3D =
    SubsonicOutflowEulerBoundary3D;
using SubsonicCharacteristicFarfieldEulerBoundary3D =
    CharacteristicFarfieldEulerBoundary3D;
using CharacteristicNonreflectingEulerBoundary3D =
    CharacteristicFarfieldEulerBoundary3D;

class SlipWallEulerBoundary3D final
    : public HyperbolicBoundaryCondition3D {
 public:
  using HyperbolicBoundaryCondition3D::exteriorState;

  std::string name() const override { return "EulerSlipWall3D"; }
  void validateForEquation(const HyperbolicEquation3D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation3D& equation,
      const HyperbolicFaceGeometry3D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;
};

class ReflectingWallEulerBoundary3D final
    : public HyperbolicBoundaryCondition3D {
 public:
  using HyperbolicBoundaryCondition3D::exteriorState;

  std::string name() const override { return "EulerReflectingWall3D"; }
  void validateForEquation(const HyperbolicEquation3D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation3D& equation,
      const HyperbolicFaceGeometry3D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;
};

}  // namespace dgsem
