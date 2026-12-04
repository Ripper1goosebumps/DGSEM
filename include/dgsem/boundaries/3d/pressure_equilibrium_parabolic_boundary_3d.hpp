#pragma once
#include "dgsem/boundaries/3d/parabolic_boundary_3d.hpp"
#include "dgsem/boundaries/3d/pressure_equilibrium_boundary_3d.hpp"

namespace dgsem {
// Actual Dirichlet BR1 trace from a full conservative state callback; the
// divergence retains the interior constitutive flux, matching existing NS.
class PressureEquilibriumDirichletParabolicBoundary3D final:public ParabolicBoundaryCondition3D {
 public:
  explicit PressureEquilibriumDirichletParabolicBoundary3D(PressureEquilibriumStateFunction3D state);
  std::string name() const override {return "PressureEquilibriumDirichletParabolic3D";}
  void validateForDiffusion(const CompressibleViscousDiffusionModel3D&) const override;
  Eigen::VectorXd boundaryGradientVariables(const CompressibleViscousDiffusionModel3D&,const ParabolicFaceGeometry3D&,const Eigen::VectorXd&,double) const override;
  Eigen::VectorXd normalViscousFlux(const CompressibleViscousDiffusionModel3D&,const ParabolicFaceGeometry3D&,const Eigen::VectorXd&,const Eigen::VectorXd&,const Eigen::VectorXd&,const Eigen::VectorXd&,double) const override;
 private:PressureEquilibriumStateFunction3D state_;
};
enum class PressureEquilibriumWallThermalCondition3D {kAdiabatic,kIsothermal};
// Planar mirror symmetry. The normal velocity is odd; tangential velocity,
// temperature and composition are even. Normal viscous traction is retained.
class PressureEquilibriumSymmetryParabolicBoundary3D final
    : public ParabolicBoundaryCondition3D {
 public:
  std::string name() const override {return "PressureEquilibriumSymmetry3D";}
  void validateForDiffusion(const CompressibleViscousDiffusionModel3D&) const override;
  Eigen::VectorXd boundaryGradientVariables(const CompressibleViscousDiffusionModel3D&,
      const ParabolicFaceGeometry3D&,const Eigen::VectorXd&,double) const override;
  Eigen::VectorXd normalViscousFlux(const CompressibleViscousDiffusionModel3D&,
      const ParabolicFaceGeometry3D&,const Eigen::VectorXd&,const Eigen::VectorXd&,
      const Eigen::VectorXd&,const Eigen::VectorXd&,double) const override;
};
// Impermeable, noncatalytic wall: zero flux of every species, no theta flux.
// Mesh is fixed; prescribed wall motion must be tangential.
class PressureEquilibriumNoSlipWallBoundary3D final:public ParabolicBoundaryCondition3D {
 public:
  PressureEquilibriumNoSlipWallBoundary3D(PressureEquilibriumWallThermalCondition3D thermal,
      Eigen::Vector3d velocity=Eigen::Vector3d::Zero(),double temperature=1);
  PressureEquilibriumNoSlipWallBoundary3D(PressureEquilibriumWallThermalCondition3D thermal,
      WallVelocityFunction3D velocity,WallTemperatureFunction3D temperature);
  std::string name() const override {return "PressureEquilibriumNoSlipWall3D";}
  void validateForDiffusion(const CompressibleViscousDiffusionModel3D&) const override;
  Eigen::VectorXd boundaryGradientVariables(const CompressibleViscousDiffusionModel3D&,const ParabolicFaceGeometry3D&,const Eigen::VectorXd&,double) const override;
  Eigen::VectorXd normalViscousFlux(const CompressibleViscousDiffusionModel3D&,const ParabolicFaceGeometry3D&,const Eigen::VectorXd&,const Eigen::VectorXd&,const Eigen::VectorXd&,const Eigen::VectorXd&,double) const override;
 private:
  PressureEquilibriumWallThermalCondition3D thermal_;
  WallVelocityFunction3D velocity_;
  WallTemperatureFunction3D temperature_;
};
}  // namespace dgsem
