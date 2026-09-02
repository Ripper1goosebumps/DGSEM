#pragma once

#include <Eigen/Dense>

#include <initializer_list>
#include <map>
#include <memory>
#include <string>

namespace dgsem {

class CompressibleViscousDiffusionModel2D;

struct ParabolicFaceGeometry2D {
  std::string boundaryName;
  int element = -1;
  int localFace = -1;
  int localNode = -1;
  Eigen::Vector2d coordinate = Eigen::Vector2d::Zero();
  Eigen::Vector2d outwardNormal = Eigen::Vector2d::Zero();
  double surfaceJacobian = 0.0;
};

class ParabolicBoundaryCondition2D {
 public:
  virtual ~ParabolicBoundaryCondition2D() = default;

  virtual std::string name() const = 0;
  virtual void validateForDiffusion(
      const CompressibleViscousDiffusionModel2D& diffusion) const = 0;

  Eigen::VectorXd boundaryGradientVariables(
      const CompressibleViscousDiffusionModel2D& diffusion,
      const ParabolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorGradientVariables) const {
    return boundaryGradientVariables(diffusion, faceGeometry,
                                     interiorGradientVariables, 0.0);
  }
  virtual Eigen::VectorXd boundaryGradientVariables(
      const CompressibleViscousDiffusionModel2D& diffusion,
      const ParabolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorGradientVariables, double time) const = 0;

  Eigen::VectorXd normalViscousFlux(
      const CompressibleViscousDiffusionModel2D& diffusion,
      const ParabolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorGradientVariables,
      const Eigen::VectorXd& interiorGradientVariablesX,
      const Eigen::VectorXd& interiorGradientVariablesY) const {
    return normalViscousFlux(diffusion, faceGeometry, interiorGradientVariables,
                             interiorGradientVariablesX,
                             interiorGradientVariablesY, 0.0);
  }
  virtual Eigen::VectorXd normalViscousFlux(
      const CompressibleViscousDiffusionModel2D& diffusion,
      const ParabolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorGradientVariables,
      const Eigen::VectorXd& interiorGradientVariablesX,
      const Eigen::VectorXd& interiorGradientVariablesY, double time) const = 0;
};

class ParabolicBoundaryRegistry2D final : public ParabolicBoundaryCondition2D {
 public:
  struct Entry {
    std::string boundaryName;
    std::shared_ptr<ParabolicBoundaryCondition2D> boundary;
  };

  using ParabolicBoundaryCondition2D::boundaryGradientVariables;
  using ParabolicBoundaryCondition2D::normalViscousFlux;

  ParabolicBoundaryRegistry2D() = default;
  ParabolicBoundaryRegistry2D(std::initializer_list<Entry> entries);

  ParabolicBoundaryRegistry2D& registerBoundary(
      std::string boundaryName,
      std::shared_ptr<ParabolicBoundaryCondition2D> boundary);

  bool hasBoundaryName(const std::string& boundaryName) const;
  const ParabolicBoundaryCondition2D& boundaryForName(
      const std::string& boundaryName) const;

  std::string name() const override { return "ParabolicBoundaryRegistry2D"; }
  void validateForDiffusion(
      const CompressibleViscousDiffusionModel2D& diffusion) const override;
  Eigen::VectorXd boundaryGradientVariables(
      const CompressibleViscousDiffusionModel2D& diffusion,
      const ParabolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorGradientVariables,
      double time) const override;
  Eigen::VectorXd normalViscousFlux(
      const CompressibleViscousDiffusionModel2D& diffusion,
      const ParabolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorGradientVariables,
      const Eigen::VectorXd& interiorGradientVariablesX,
      const Eigen::VectorXd& interiorGradientVariablesY,
      double time) const override;

 private:
  std::map<std::string, std::shared_ptr<ParabolicBoundaryCondition2D>>
      entriesByName_;
};

class ExtrapolateParabolicBoundary2D final : public ParabolicBoundaryCondition2D {
 public:
  using ParabolicBoundaryCondition2D::boundaryGradientVariables;
  using ParabolicBoundaryCondition2D::normalViscousFlux;

  std::string name() const override { return "ExtrapolateParabolicBoundary2D"; }
  void validateForDiffusion(
      const CompressibleViscousDiffusionModel2D& diffusion) const override;
  Eigen::VectorXd boundaryGradientVariables(
      const CompressibleViscousDiffusionModel2D& diffusion,
      const ParabolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorGradientVariables,
      double time) const override;
  Eigen::VectorXd normalViscousFlux(
      const CompressibleViscousDiffusionModel2D& diffusion,
      const ParabolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorGradientVariables,
      const Eigen::VectorXd& interiorGradientVariablesX,
      const Eigen::VectorXd& interiorGradientVariablesY,
      double time) const override;
};

// Symmetry/free-slip and adiabatic wall for compressible viscous models.
// The boundary trace removes normal velocity and the prescribed normal
// viscous flux is zero, including heat and any future species diffusion.
class FreeSlipAdiabaticWallNavierStokesBoundary2D final
    : public ParabolicBoundaryCondition2D {
 public:
  using ParabolicBoundaryCondition2D::boundaryGradientVariables;
  using ParabolicBoundaryCondition2D::normalViscousFlux;

  std::string name() const override {
    return "FreeSlipAdiabaticWallNavierStokesBoundary2D";
  }
  void validateForDiffusion(
      const CompressibleViscousDiffusionModel2D& diffusion) const override;
  Eigen::VectorXd boundaryGradientVariables(
      const CompressibleViscousDiffusionModel2D& diffusion,
      const ParabolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorGradientVariables,
      double time) const override;
  Eigen::VectorXd normalViscousFlux(
      const CompressibleViscousDiffusionModel2D& diffusion,
      const ParabolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorGradientVariables,
      const Eigen::VectorXd& interiorGradientVariablesX,
      const Eigen::VectorXd& interiorGradientVariablesY,
      double time) const override;
};

class DirichletParabolicBoundary2D final : public ParabolicBoundaryCondition2D {
 public:
  using ParabolicBoundaryCondition2D::boundaryGradientVariables;
  using ParabolicBoundaryCondition2D::normalViscousFlux;

  explicit DirichletParabolicBoundary2D(Eigen::VectorXd gradientVariables);

  std::string name() const override { return "DirichletParabolicBoundary2D"; }
  void validateForDiffusion(
      const CompressibleViscousDiffusionModel2D& diffusion) const override;
  Eigen::VectorXd boundaryGradientVariables(
      const CompressibleViscousDiffusionModel2D& diffusion,
      const ParabolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorGradientVariables,
      double time) const override;
  Eigen::VectorXd normalViscousFlux(
      const CompressibleViscousDiffusionModel2D& diffusion,
      const ParabolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorGradientVariables,
      const Eigen::VectorXd& interiorGradientVariablesX,
      const Eigen::VectorXd& interiorGradientVariablesY,
      double time) const override;

 private:
  Eigen::VectorXd gradientVariables_;
};

class VelocityDirichletAdiabaticFarfieldNavierStokesBoundary2D final
    : public ParabolicBoundaryCondition2D {
 public:
  using ParabolicBoundaryCondition2D::boundaryGradientVariables;
  using ParabolicBoundaryCondition2D::normalViscousFlux;

  explicit VelocityDirichletAdiabaticFarfieldNavierStokesBoundary2D(
      Eigen::Vector2d farfieldVelocity);

  std::string name() const override {
    return "VelocityDirichletAdiabaticFarfieldNavierStokesBoundary2D";
  }
  void validateForDiffusion(
      const CompressibleViscousDiffusionModel2D& diffusion) const override;
  Eigen::VectorXd boundaryGradientVariables(
      const CompressibleViscousDiffusionModel2D& diffusion,
      const ParabolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorGradientVariables,
      double time) const override;
  Eigen::VectorXd normalViscousFlux(
      const CompressibleViscousDiffusionModel2D& diffusion,
      const ParabolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorGradientVariables,
      const Eigen::VectorXd& interiorGradientVariablesX,
      const Eigen::VectorXd& interiorGradientVariablesY,
      double time) const override;

  const Eigen::Vector2d& farfieldVelocity() const noexcept {
    return farfieldVelocity_;
  }

 private:
  Eigen::Vector2d farfieldVelocity_ = Eigen::Vector2d::Zero();
};

class NoSlipAdiabaticWallNavierStokesBoundary2D final
    : public ParabolicBoundaryCondition2D {
 public:
  using ParabolicBoundaryCondition2D::boundaryGradientVariables;
  using ParabolicBoundaryCondition2D::normalViscousFlux;

  explicit NoSlipAdiabaticWallNavierStokesBoundary2D(
      Eigen::Vector2d wallVelocity = Eigen::Vector2d::Zero());

  std::string name() const override {
    return "NoSlipAdiabaticWallNavierStokesBoundary2D";
  }
  void validateForDiffusion(
      const CompressibleViscousDiffusionModel2D& diffusion) const override;
  Eigen::VectorXd boundaryGradientVariables(
      const CompressibleViscousDiffusionModel2D& diffusion,
      const ParabolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorGradientVariables,
      double time) const override;
  Eigen::VectorXd normalViscousFlux(
      const CompressibleViscousDiffusionModel2D& diffusion,
      const ParabolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorGradientVariables,
      const Eigen::VectorXd& interiorGradientVariablesX,
      const Eigen::VectorXd& interiorGradientVariablesY,
      double time) const override;

  const Eigen::Vector2d& wallVelocity() const noexcept { return wallVelocity_; }

 private:
  Eigen::Vector2d wallVelocity_ = Eigen::Vector2d::Zero();
};

class NoSlipIsothermalWallNavierStokesBoundary2D final
    : public ParabolicBoundaryCondition2D {
 public:
  using ParabolicBoundaryCondition2D::boundaryGradientVariables;
  using ParabolicBoundaryCondition2D::normalViscousFlux;

  NoSlipIsothermalWallNavierStokesBoundary2D(Eigen::Vector2d wallVelocity,
                                             double wallTemperature);

  std::string name() const override {
    return "NoSlipIsothermalWallNavierStokesBoundary2D";
  }
  void validateForDiffusion(
      const CompressibleViscousDiffusionModel2D& diffusion) const override;
  Eigen::VectorXd boundaryGradientVariables(
      const CompressibleViscousDiffusionModel2D& diffusion,
      const ParabolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorGradientVariables,
      double time) const override;
  Eigen::VectorXd normalViscousFlux(
      const CompressibleViscousDiffusionModel2D& diffusion,
      const ParabolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorGradientVariables,
      const Eigen::VectorXd& interiorGradientVariablesX,
      const Eigen::VectorXd& interiorGradientVariablesY,
      double time) const override;

  const Eigen::Vector2d& wallVelocity() const noexcept { return wallVelocity_; }
  double wallTemperature() const noexcept { return wallTemperature_; }

 private:
  Eigen::Vector2d wallVelocity_ = Eigen::Vector2d::Zero();
  double wallTemperature_ = 0.0;
};

}  // namespace dgsem
