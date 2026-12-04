#pragma once

#include "dgsem/equations/3d/compressible_viscous_diffusion_model_3d.hpp"

#include <initializer_list>
#include <functional>
#include <map>
#include <memory>

namespace dgsem {

struct ParabolicFaceGeometry3D {
  std::string boundaryName;
  int element = -1;
  int localFace = -1;
  int localNode = -1;
  Eigen::Vector3d coordinate = Eigen::Vector3d::Zero();
  Eigen::Vector3d outwardNormal = Eigen::Vector3d::Zero();
  double surfaceJacobian = 0.0;
};

// These callbacks return actual numerical traces, NOT ghost/exterior states.
// Gradient trace W* and outward unit-normal viscous flux Fv* . n are separate
// operations. A physical NS wall also needs an impermeable Euler boundary.
class ParabolicBoundaryCondition3D {
 public:
  virtual ~ParabolicBoundaryCondition3D() = default;
  virtual std::string name() const = 0;
  virtual void validateForDiffusion(const CompressibleViscousDiffusionModel3D&) const {}
  virtual Eigen::VectorXd boundaryGradientVariables(
      const CompressibleViscousDiffusionModel3D& diffusion,
      const ParabolicFaceGeometry3D& face, const Eigen::VectorXd& interior,
      double time = 0.0) const = 0;
  virtual Eigen::VectorXd normalViscousFlux(
      const CompressibleViscousDiffusionModel3D& diffusion,
      const ParabolicFaceGeometry3D& face, const Eigen::VectorXd& w,
      const Eigen::VectorXd& wx, const Eigen::VectorXd& wy,
      const Eigen::VectorXd& wz, double time = 0.0) const = 0;
  // W need not determine Q (e.g. independently transported theta). BR1 passes
  // the actual RK-stage Q at physical faces. Existing boundaries retain their
  // original behavior through these default adapters.
  virtual Eigen::VectorXd boundaryGradientVariablesWithState(
      const CompressibleViscousDiffusionModel3D& diffusion,
      const ParabolicFaceGeometry3D& face, const Eigen::VectorXd& state,
      const Eigen::VectorXd& w, double time = 0.0) const {
    return boundaryGradientVariables(diffusion, face, w, time);
  }
  virtual Eigen::VectorXd normalViscousFluxWithState(
      const CompressibleViscousDiffusionModel3D& diffusion,
      const ParabolicFaceGeometry3D& face, const Eigen::VectorXd& state,
      const Eigen::VectorXd& w, const Eigen::VectorXd& wx,
      const Eigen::VectorXd& wy, const Eigen::VectorXd& wz,
      double time = 0.0) const {
    return normalViscousFlux(diffusion, face, w, wx, wy, wz, time);
  }
};

class ParabolicBoundaryRegistry3D final : public ParabolicBoundaryCondition3D {
 public:
  struct Entry {
    std::string boundaryName;
    std::shared_ptr<ParabolicBoundaryCondition3D> boundary;
  };
  ParabolicBoundaryRegistry3D() = default;
  ParabolicBoundaryRegistry3D(std::initializer_list<Entry> entries);
  ParabolicBoundaryRegistry3D& registerBoundary(
      std::string boundaryName, std::shared_ptr<ParabolicBoundaryCondition3D> boundary);
  bool hasBoundaryName(const std::string& name) const;
  Eigen::VectorXd boundaryGradientVariablesWithState(
      const CompressibleViscousDiffusionModel3D&, const ParabolicFaceGeometry3D&,
      const Eigen::VectorXd& state, const Eigen::VectorXd& w, double time = 0.0) const override;
  Eigen::VectorXd normalViscousFluxWithState(
      const CompressibleViscousDiffusionModel3D&, const ParabolicFaceGeometry3D&,
      const Eigen::VectorXd& state, const Eigen::VectorXd& w,
      const Eigen::VectorXd& wx, const Eigen::VectorXd& wy,
      const Eigen::VectorXd& wz, double time = 0.0) const override;
  const ParabolicBoundaryCondition3D& boundaryForName(const std::string& name) const;
  std::string name() const override { return "ParabolicBoundaryRegistry3D"; }
  void validateForDiffusion(const CompressibleViscousDiffusionModel3D& diffusion) const override;
  Eigen::VectorXd boundaryGradientVariables(
      const CompressibleViscousDiffusionModel3D& diffusion,
      const ParabolicFaceGeometry3D& face, const Eigen::VectorXd& interior,
      double time = 0.0) const override;
  Eigen::VectorXd normalViscousFlux(
      const CompressibleViscousDiffusionModel3D& diffusion,
      const ParabolicFaceGeometry3D& face, const Eigen::VectorXd& w,
      const Eigen::VectorXd& wx, const Eigen::VectorXd& wy,
      const Eigen::VectorXd& wz, double time = 0.0) const override;

 private:
  std::map<std::string, std::shared_ptr<ParabolicBoundaryCondition3D>> entries_;
};

// Explicit opt-in natural/extrapolation traces. This is NOT an impermeable,
// no-slip, adiabatic or isothermal wall condition.
class ExtrapolateParabolicBoundary3D final : public ParabolicBoundaryCondition3D {
 public:
  std::string name() const override { return "ExtrapolateParabolicBoundary3D"; }
  Eigen::VectorXd boundaryGradientVariables(
      const CompressibleViscousDiffusionModel3D&, const ParabolicFaceGeometry3D&,
      const Eigen::VectorXd& interior, double time = 0.0) const override;
  Eigen::VectorXd normalViscousFlux(
      const CompressibleViscousDiffusionModel3D& diffusion,
      const ParabolicFaceGeometry3D& face, const Eigen::VectorXd& w,
      const Eigen::VectorXd& wx, const Eigen::VectorXd& wy,
      const Eigen::VectorXd& wz, double time = 0.0) const override;
};

using WallVelocityFunction3D =
    std::function<Eigen::Vector3d(const Eigen::Vector3d& coordinate, double time)>;
using WallTemperatureFunction3D =
    std::function<double(const Eigen::Vector3d& coordinate, double time)>;

// Fixed geometry, single-component primitive-variable NS only. Wall motion
// must be tangential: a normal wall velocity requires moving-grid/ALE terms.
// Density is extrapolated; velocity is imposed as the actual BR1 trace, not
// as a reflected ghost state. Inputs are evaluated at every RK stage.
class NoSlipAdiabaticWallNavierStokesBoundary3D final
    : public ParabolicBoundaryCondition3D {
 public:
  explicit NoSlipAdiabaticWallNavierStokesBoundary3D(
      Eigen::Vector3d wallVelocity = Eigen::Vector3d::Zero());
  explicit NoSlipAdiabaticWallNavierStokesBoundary3D(
      WallVelocityFunction3D wallVelocity);
  std::string name() const override { return "NoSlipAdiabaticWallNavierStokesBoundary3D"; }
  void validateForDiffusion(const CompressibleViscousDiffusionModel3D& diffusion) const override;
  Eigen::Vector3d wallVelocity(const Eigen::Vector3d& coordinate, double time = 0.0) const;
  Eigen::VectorXd boundaryGradientVariables(
      const CompressibleViscousDiffusionModel3D& diffusion,
      const ParabolicFaceGeometry3D& face, const Eigen::VectorXd& interior,
      double time = 0.0) const override;
  Eigen::VectorXd normalViscousFlux(
      const CompressibleViscousDiffusionModel3D& diffusion,
      const ParabolicFaceGeometry3D& face, const Eigen::VectorXd& w,
      const Eigen::VectorXd& wx, const Eigen::VectorXd& wy,
      const Eigen::VectorXd& wz, double time = 0.0) const override;
 private:
  WallVelocityFunction3D wallVelocity_;
};

// T=p/rho for R=1, not wall pressure. Normal energy flux is
// u_wall . (tau n) + kappa grad(T).n; isothermal does NOT mean zero heat flux.
class NoSlipIsothermalWallNavierStokesBoundary3D final
    : public ParabolicBoundaryCondition3D {
 public:
  NoSlipIsothermalWallNavierStokesBoundary3D(Eigen::Vector3d wallVelocity,
                                           double wallTemperature);
  explicit NoSlipIsothermalWallNavierStokesBoundary3D(double wallTemperature);
  NoSlipIsothermalWallNavierStokesBoundary3D(WallVelocityFunction3D wallVelocity,
                                           WallTemperatureFunction3D wallTemperature);
  std::string name() const override { return "NoSlipIsothermalWallNavierStokesBoundary3D"; }
  void validateForDiffusion(const CompressibleViscousDiffusionModel3D& diffusion) const override;
  Eigen::Vector3d wallVelocity(const Eigen::Vector3d& coordinate, double time = 0.0) const;
  double wallTemperature(const Eigen::Vector3d& coordinate, double time = 0.0) const;
  Eigen::VectorXd boundaryGradientVariables(
      const CompressibleViscousDiffusionModel3D& diffusion,
      const ParabolicFaceGeometry3D& face, const Eigen::VectorXd& interior,
      double time = 0.0) const override;
  Eigen::VectorXd normalViscousFlux(
      const CompressibleViscousDiffusionModel3D& diffusion,
      const ParabolicFaceGeometry3D& face, const Eigen::VectorXd& w,
      const Eigen::VectorXd& wx, const Eigen::VectorXd& wy,
      const Eigen::VectorXd& wz, double time = 0.0) const override;
 private:
  WallVelocityFunction3D wallVelocity_;
  WallTemperatureFunction3D wallTemperature_;
};

}  // namespace dgsem
