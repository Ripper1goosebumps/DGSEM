#pragma once

#include "dgsem/boundaries/3d/hyperbolic_boundary_3d.hpp"
#include <functional>

namespace dgsem {
using PressureEquilibriumStateFunction3D=std::function<Eigen::VectorXd(const Eigen::Vector3d&,double)>;

class PressureEquilibriumFixedStateBoundary3D final : public HyperbolicBoundaryCondition3D {
 public:
  explicit PressureEquilibriumFixedStateBoundary3D(Eigen::VectorXd state);
  std::string name() const override { return "PressureEquilibriumFixedState3D"; }
  void validateForEquation(const HyperbolicEquation3D&) const override;
  Eigen::VectorXd exteriorState(const HyperbolicEquation3D&,const HyperbolicFaceGeometry3D&,
      const Eigen::VectorXd&,double) const override;
 private: Eigen::VectorXd state_;
};
class PressureEquilibriumAnalyticBoundary3D final : public HyperbolicBoundaryCondition3D {
 public:
  explicit PressureEquilibriumAnalyticBoundary3D(PressureEquilibriumStateFunction3D function);
  std::string name() const override { return "PressureEquilibriumAnalytic3D"; }
  void validateForEquation(const HyperbolicEquation3D&) const override;
  Eigen::VectorXd exteriorState(const HyperbolicEquation3D&,const HyperbolicFaceGeometry3D&,
      const Eigen::VectorXd&,double) const override;
 private: PressureEquilibriumStateFunction3D function_;
};
class PressureEquilibriumExtrapolateBoundary3D final : public HyperbolicBoundaryCondition3D {
 public:
  std::string name() const override { return "PressureEquilibriumExtrapolate3D"; }
  void validateForEquation(const HyperbolicEquation3D&) const override;
  Eigen::VectorXd exteriorState(const HyperbolicEquation3D&,const HyperbolicFaceGeometry3D&,
      const Eigen::VectorXd&,double) const override;
};
class PressureEquilibriumSlipWallBoundary3D final : public HyperbolicBoundaryCondition3D {
 public:
  std::string name() const override { return "PressureEquilibriumSlipWall3D"; }
  void validateForEquation(const HyperbolicEquation3D&) const override;
  Eigen::VectorXd exteriorState(const HyperbolicEquation3D&,const HyperbolicFaceGeometry3D&,
      const Eigen::VectorXd&,double) const override;
};
}  // namespace dgsem
