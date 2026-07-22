#include "dgsem/boundaries/2d/parabolic_boundary_2d.hpp"

#include "dgsem/equations/2d/navier_stokes_2d.hpp"

#include <cmath>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace dgsem {
namespace {

void validateNonNullBoundary(
    const std::shared_ptr<ParabolicBoundaryCondition2D>& boundary,
    const char* context) {
  if (!boundary) {
    throw std::invalid_argument(std::string(context) +
                                ": boundary pointer must be non-null.");
  }
}

void validateGradientVectorSize(
    const Eigen::VectorXd& values,
    const CompressibleNavierStokesDiffusion2D& diffusion,
    const char* context) {
  if (values.size() != diffusion.numGradientVars()) {
    throw std::invalid_argument(std::string(context) +
                                ": gradient-variable vector size mismatch.");
  }
}

void validateFiniteVelocity(const Eigen::Vector2d& velocity,
                            const char* context,
                            const char* velocityName = "wall velocity") {
  if (!std::isfinite(velocity(0)) || !std::isfinite(velocity(1))) {
    throw std::invalid_argument(std::string(context) + ": " + velocityName +
                                " must be finite.");
  }
}

Eigen::Vector2d unitNormal(const ParabolicFaceGeometry2D& faceGeometry,
                           const char* context) {
  const double norm = faceGeometry.outwardNormal.norm();
  if (norm <= 0.0) {
    throw std::invalid_argument(std::string(context) +
                                ": outward normal must be non-zero.");
  }
  return faceGeometry.outwardNormal / norm;
}

Eigen::Vector4d velocityDirichletGradientVariables(
    const CompressibleNavierStokesDiffusion2D& diffusion,
    const Eigen::VectorXd& interiorGradientVariables,
    const Eigen::Vector2d& velocity, const char* context) {
  validateGradientVectorSize(interiorGradientVariables, diffusion,
                             context);
  Eigen::Vector4d values = interiorGradientVariables;
  values(CompressibleNavierStokesDiffusion2D::kVelocityXIndex) =
      velocity(0);
  values(CompressibleNavierStokesDiffusion2D::kVelocityYIndex) =
      velocity(1);
  return values;
}

Eigen::Vector4d wallGradientVariables(
    const CompressibleNavierStokesDiffusion2D& diffusion,
    const Eigen::VectorXd& interiorGradientVariables,
    const Eigen::Vector2d& wallVelocity) {
  return velocityDirichletGradientVariables(
      diffusion, interiorGradientVariables, wallVelocity,
      "wallGradientVariables");
}

void removeNormalTemperatureGradient(
    const CompressibleNavierStokesDiffusion2D& diffusion,
    const ParabolicFaceGeometry2D& faceGeometry, const char* context,
    Eigen::Vector4d& gradientX, Eigen::Vector4d& gradientY) {
  const Eigen::Vector2d normal = unitNormal(faceGeometry, context);
  const int temperatureIndex =
      CompressibleNavierStokesDiffusion2D::kTemperatureIndex;
  const double normalTemperatureGradient =
      gradientX(temperatureIndex) * normal(0) +
      gradientY(temperatureIndex) * normal(1);
  gradientX(temperatureIndex) -= normalTemperatureGradient * normal(0);
  gradientY(temperatureIndex) -= normalTemperatureGradient * normal(1);
  validateGradientVectorSize(gradientX, diffusion, context);
  validateGradientVectorSize(gradientY, diffusion, context);
}

}  // namespace

ParabolicBoundaryRegistry2D::ParabolicBoundaryRegistry2D(
    std::initializer_list<Entry> entries) {
  for (const Entry& entry : entries) {
    registerBoundary(entry.boundaryName, entry.boundary);
  }
}

ParabolicBoundaryRegistry2D& ParabolicBoundaryRegistry2D::registerBoundary(
    std::string boundaryName,
    std::shared_ptr<ParabolicBoundaryCondition2D> boundary) {
  if (boundaryName.empty()) {
    throw std::invalid_argument(
        "ParabolicBoundaryRegistry2D requires a non-empty boundary name.");
  }
  validateNonNullBoundary(boundary, "ParabolicBoundaryRegistry2D");
  if (hasBoundaryName(boundaryName)) {
    throw std::invalid_argument(
        "Duplicate boundary name in ParabolicBoundaryRegistry2D.");
  }
  entriesByName_.emplace(std::move(boundaryName), std::move(boundary));
  return *this;
}

bool ParabolicBoundaryRegistry2D::hasBoundaryName(
    const std::string& boundaryName) const {
  return entriesByName_.find(boundaryName) != entriesByName_.end();
}

const ParabolicBoundaryCondition2D&
ParabolicBoundaryRegistry2D::boundaryForName(
    const std::string& boundaryName) const {
  const auto it = entriesByName_.find(boundaryName);
  if (it == entriesByName_.end()) {
    throw std::invalid_argument("No parabolic boundary registered for name '" +
                                boundaryName + "'.");
  }
  return *it->second;
}

void ParabolicBoundaryRegistry2D::validateForDiffusion(
    const CompressibleNavierStokesDiffusion2D& diffusion) const {
  std::set<const ParabolicBoundaryCondition2D*> validated;
  for (const auto& namedEntry : entriesByName_) {
    const auto* boundary = namedEntry.second.get();
    if (validated.insert(boundary).second) {
      boundary->validateForDiffusion(diffusion);
    }
  }
}

Eigen::VectorXd ParabolicBoundaryRegistry2D::boundaryGradientVariables(
    const CompressibleNavierStokesDiffusion2D& diffusion,
    const ParabolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorGradientVariables, double time) const {
  if (faceGeometry.boundaryName.empty()) {
    throw std::invalid_argument("Parabolic boundary face has no boundary name.");
  }
  return boundaryForName(faceGeometry.boundaryName)
      .boundaryGradientVariables(diffusion, faceGeometry,
                                 interiorGradientVariables, time);
}

Eigen::VectorXd ParabolicBoundaryRegistry2D::normalViscousFlux(
    const CompressibleNavierStokesDiffusion2D& diffusion,
    const ParabolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorGradientVariables,
    const Eigen::VectorXd& interiorGradientVariablesX,
    const Eigen::VectorXd& interiorGradientVariablesY, double time) const {
  if (faceGeometry.boundaryName.empty()) {
    throw std::invalid_argument("Parabolic boundary face has no boundary name.");
  }
  return boundaryForName(faceGeometry.boundaryName)
      .normalViscousFlux(diffusion, faceGeometry, interiorGradientVariables,
                         interiorGradientVariablesX,
                         interiorGradientVariablesY, time);
}

void ExtrapolateParabolicBoundary2D::validateForDiffusion(
    const CompressibleNavierStokesDiffusion2D& diffusion) const {
  (void)diffusion;
}

Eigen::VectorXd ExtrapolateParabolicBoundary2D::boundaryGradientVariables(
    const CompressibleNavierStokesDiffusion2D& diffusion,
    const ParabolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorGradientVariables, double time) const {
  (void)faceGeometry;
  (void)time;
  validateGradientVectorSize(interiorGradientVariables, diffusion,
                             "ExtrapolateParabolicBoundary2D");
  return interiorGradientVariables;
}

Eigen::VectorXd ExtrapolateParabolicBoundary2D::normalViscousFlux(
    const CompressibleNavierStokesDiffusion2D& diffusion,
    const ParabolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorGradientVariables,
    const Eigen::VectorXd& interiorGradientVariablesX,
    const Eigen::VectorXd& interiorGradientVariablesY, double time) const {
  (void)time;
  validateGradientVectorSize(interiorGradientVariables, diffusion,
                             "ExtrapolateParabolicBoundary2D");
  validateGradientVectorSize(interiorGradientVariablesX, diffusion,
                             "ExtrapolateParabolicBoundary2D");
  validateGradientVectorSize(interiorGradientVariablesY, diffusion,
                             "ExtrapolateParabolicBoundary2D");
  return diffusion.normalViscousFlux(
      interiorGradientVariables, interiorGradientVariablesX,
      interiorGradientVariablesY, faceGeometry.outwardNormal);
}

DirichletParabolicBoundary2D::DirichletParabolicBoundary2D(
    Eigen::Vector4d gradientVariables)
    : gradientVariables_(std::move(gradientVariables)) {
  if (gradientVariables_(CompressibleNavierStokesDiffusion2D::kDensityIndex) <=
      0.0) {
    throw std::invalid_argument(
        "DirichletParabolicBoundary2D requires density > 0.");
  }
  if (gradientVariables_(
          CompressibleNavierStokesDiffusion2D::kTemperatureIndex) <= 0.0) {
    throw std::invalid_argument(
        "DirichletParabolicBoundary2D requires temperature > 0.");
  }
}

void DirichletParabolicBoundary2D::validateForDiffusion(
    const CompressibleNavierStokesDiffusion2D& diffusion) const {
  if (gradientVariables_.size() != diffusion.numGradientVars()) {
    throw std::invalid_argument(
        "DirichletParabolicBoundary2D state size mismatch.");
  }
}

Eigen::VectorXd DirichletParabolicBoundary2D::boundaryGradientVariables(
    const CompressibleNavierStokesDiffusion2D& diffusion,
    const ParabolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorGradientVariables, double time) const {
  (void)faceGeometry;
  (void)time;
  validateGradientVectorSize(interiorGradientVariables, diffusion,
                             "DirichletParabolicBoundary2D");
  return gradientVariables_;
}

Eigen::VectorXd DirichletParabolicBoundary2D::normalViscousFlux(
    const CompressibleNavierStokesDiffusion2D& diffusion,
    const ParabolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorGradientVariables,
    const Eigen::VectorXd& interiorGradientVariablesX,
    const Eigen::VectorXd& interiorGradientVariablesY, double time) const {
  (void)time;
  validateGradientVectorSize(interiorGradientVariables, diffusion,
                             "DirichletParabolicBoundary2D");
  validateGradientVectorSize(interiorGradientVariablesX, diffusion,
                             "DirichletParabolicBoundary2D");
  validateGradientVectorSize(interiorGradientVariablesY, diffusion,
                             "DirichletParabolicBoundary2D");
  return diffusion.normalViscousFlux(
      gradientVariables_, interiorGradientVariablesX,
      interiorGradientVariablesY, faceGeometry.outwardNormal);
}

VelocityDirichletAdiabaticFarfieldNavierStokesBoundary2D::
    VelocityDirichletAdiabaticFarfieldNavierStokesBoundary2D(
        Eigen::Vector2d farfieldVelocity)
    : farfieldVelocity_(std::move(farfieldVelocity)) {
  validateFiniteVelocity(
      farfieldVelocity_,
      "VelocityDirichletAdiabaticFarfieldNavierStokesBoundary2D",
      "farfield velocity");
}

void VelocityDirichletAdiabaticFarfieldNavierStokesBoundary2D::
    validateForDiffusion(
        const CompressibleNavierStokesDiffusion2D& diffusion) const {
  (void)diffusion;
}

Eigen::VectorXd
VelocityDirichletAdiabaticFarfieldNavierStokesBoundary2D::
    boundaryGradientVariables(
        const CompressibleNavierStokesDiffusion2D& diffusion,
        const ParabolicFaceGeometry2D& faceGeometry,
        const Eigen::VectorXd& interiorGradientVariables, double time) const {
  (void)faceGeometry;
  (void)time;
  return velocityDirichletGradientVariables(
      diffusion, interiorGradientVariables, farfieldVelocity_,
      "VelocityDirichletAdiabaticFarfieldNavierStokesBoundary2D");
}

Eigen::VectorXd
VelocityDirichletAdiabaticFarfieldNavierStokesBoundary2D::normalViscousFlux(
    const CompressibleNavierStokesDiffusion2D& diffusion,
    const ParabolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorGradientVariables,
    const Eigen::VectorXd& interiorGradientVariablesX,
    const Eigen::VectorXd& interiorGradientVariablesY, double time) const {
  (void)time;
  Eigen::Vector4d boundaryVariables = velocityDirichletGradientVariables(
      diffusion, interiorGradientVariables, farfieldVelocity_,
      "VelocityDirichletAdiabaticFarfieldNavierStokesBoundary2D");
  Eigen::Vector4d gradientX = interiorGradientVariablesX;
  Eigen::Vector4d gradientY = interiorGradientVariablesY;
  validateGradientVectorSize(
      gradientX, diffusion,
      "VelocityDirichletAdiabaticFarfieldNavierStokesBoundary2D");
  validateGradientVectorSize(
      gradientY, diffusion,
      "VelocityDirichletAdiabaticFarfieldNavierStokesBoundary2D");
  removeNormalTemperatureGradient(
      diffusion, faceGeometry,
      "VelocityDirichletAdiabaticFarfieldNavierStokesBoundary2D", gradientX,
      gradientY);
  return diffusion.normalViscousFlux(boundaryVariables, gradientX, gradientY,
                                     faceGeometry.outwardNormal);
}

NoSlipAdiabaticWallNavierStokesBoundary2D::
    NoSlipAdiabaticWallNavierStokesBoundary2D(Eigen::Vector2d wallVelocity)
    : wallVelocity_(std::move(wallVelocity)) {
  validateFiniteVelocity(wallVelocity_,
                         "NoSlipAdiabaticWallNavierStokesBoundary2D");
}

void NoSlipAdiabaticWallNavierStokesBoundary2D::validateForDiffusion(
    const CompressibleNavierStokesDiffusion2D& diffusion) const {
  (void)diffusion;
}

Eigen::VectorXd
NoSlipAdiabaticWallNavierStokesBoundary2D::boundaryGradientVariables(
    const CompressibleNavierStokesDiffusion2D& diffusion,
    const ParabolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorGradientVariables, double time) const {
  (void)faceGeometry;
  (void)time;
  return wallGradientVariables(diffusion, interiorGradientVariables,
                               wallVelocity_);
}

Eigen::VectorXd NoSlipAdiabaticWallNavierStokesBoundary2D::normalViscousFlux(
    const CompressibleNavierStokesDiffusion2D& diffusion,
    const ParabolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorGradientVariables,
    const Eigen::VectorXd& interiorGradientVariablesX,
    const Eigen::VectorXd& interiorGradientVariablesY, double time) const {
  (void)time;
  Eigen::Vector4d boundaryVariables =
      wallGradientVariables(diffusion, interiorGradientVariables, wallVelocity_);
  Eigen::Vector4d gradientX = interiorGradientVariablesX;
  Eigen::Vector4d gradientY = interiorGradientVariablesY;
  validateGradientVectorSize(gradientX, diffusion,
                             "NoSlipAdiabaticWallNavierStokesBoundary2D");
  validateGradientVectorSize(gradientY, diffusion,
                             "NoSlipAdiabaticWallNavierStokesBoundary2D");

  const Eigen::Vector2d normal =
      unitNormal(faceGeometry, "NoSlipAdiabaticWallNavierStokesBoundary2D");
  const int temperatureIndex =
      CompressibleNavierStokesDiffusion2D::kTemperatureIndex;
  const double normalTemperatureGradient =
      gradientX(temperatureIndex) * normal(0) +
      gradientY(temperatureIndex) * normal(1);
  gradientX(temperatureIndex) -= normalTemperatureGradient * normal(0);
  gradientY(temperatureIndex) -= normalTemperatureGradient * normal(1);

  return diffusion.normalViscousFlux(boundaryVariables, gradientX, gradientY,
                                     faceGeometry.outwardNormal);
}

NoSlipIsothermalWallNavierStokesBoundary2D::
    NoSlipIsothermalWallNavierStokesBoundary2D(Eigen::Vector2d wallVelocity,
                                               double wallTemperature)
    : wallVelocity_(std::move(wallVelocity)),
      wallTemperature_(wallTemperature) {
  validateFiniteVelocity(wallVelocity_,
                         "NoSlipIsothermalWallNavierStokesBoundary2D");
  if (wallTemperature_ <= 0.0 || !std::isfinite(wallTemperature_)) {
    throw std::invalid_argument(
        "NoSlipIsothermalWallNavierStokesBoundary2D requires wall "
        "temperature > 0.");
  }
}

void NoSlipIsothermalWallNavierStokesBoundary2D::validateForDiffusion(
    const CompressibleNavierStokesDiffusion2D& diffusion) const {
  (void)diffusion;
}

Eigen::VectorXd
NoSlipIsothermalWallNavierStokesBoundary2D::boundaryGradientVariables(
    const CompressibleNavierStokesDiffusion2D& diffusion,
    const ParabolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorGradientVariables, double time) const {
  (void)faceGeometry;
  (void)time;
  Eigen::Vector4d values =
      wallGradientVariables(diffusion, interiorGradientVariables, wallVelocity_);
  values(CompressibleNavierStokesDiffusion2D::kTemperatureIndex) =
      wallTemperature_;
  return values;
}

Eigen::VectorXd NoSlipIsothermalWallNavierStokesBoundary2D::normalViscousFlux(
    const CompressibleNavierStokesDiffusion2D& diffusion,
    const ParabolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorGradientVariables,
    const Eigen::VectorXd& interiorGradientVariablesX,
    const Eigen::VectorXd& interiorGradientVariablesY, double time) const {
  (void)time;
  Eigen::Vector4d boundaryVariables =
      wallGradientVariables(diffusion, interiorGradientVariables, wallVelocity_);
  boundaryVariables(CompressibleNavierStokesDiffusion2D::kTemperatureIndex) =
      wallTemperature_;
  validateGradientVectorSize(interiorGradientVariablesX, diffusion,
                             "NoSlipIsothermalWallNavierStokesBoundary2D");
  validateGradientVectorSize(interiorGradientVariablesY, diffusion,
                             "NoSlipIsothermalWallNavierStokesBoundary2D");
  return diffusion.normalViscousFlux(
      boundaryVariables, interiorGradientVariablesX,
      interiorGradientVariablesY, faceGeometry.outwardNormal);
}

}  // namespace dgsem
