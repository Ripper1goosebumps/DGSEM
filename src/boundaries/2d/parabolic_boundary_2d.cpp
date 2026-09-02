#include "dgsem/boundaries/2d/parabolic_boundary_2d.hpp"

#include "dgsem/equations/2d/compressible_viscous_diffusion_model_2d.hpp"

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
    const CompressibleViscousDiffusionModel2D& diffusion,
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

Eigen::VectorXd velocityDirichletGradientVariables(
    const CompressibleViscousDiffusionModel2D& diffusion,
    const Eigen::VectorXd& interiorGradientVariables,
    const Eigen::Vector2d& velocity, const char* context) {
  validateGradientVectorSize(interiorGradientVariables, diffusion,
                             context);
  Eigen::VectorXd values = interiorGradientVariables;
  values(diffusion.velocityXGradientIndex()) = velocity(0);
  values(diffusion.velocityYGradientIndex()) = velocity(1);
  return values;
}

Eigen::VectorXd wallGradientVariables(
    const CompressibleViscousDiffusionModel2D& diffusion,
    const Eigen::VectorXd& interiorGradientVariables,
    const Eigen::Vector2d& wallVelocity) {
  return velocityDirichletGradientVariables(
      diffusion, interiorGradientVariables, wallVelocity,
      "wallGradientVariables");
}

void removeNormalTemperatureGradient(
    const CompressibleViscousDiffusionModel2D& diffusion,
    const ParabolicFaceGeometry2D& faceGeometry, const char* context,
    Eigen::VectorXd& gradientX, Eigen::VectorXd& gradientY) {
  const Eigen::Vector2d normal = unitNormal(faceGeometry, context);
  const int temperatureIndex = diffusion.temperatureGradientIndex();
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
    const CompressibleViscousDiffusionModel2D& diffusion) const {
  std::set<const ParabolicBoundaryCondition2D*> validated;
  for (const auto& namedEntry : entriesByName_) {
    const auto* boundary = namedEntry.second.get();
    if (validated.insert(boundary).second) {
      boundary->validateForDiffusion(diffusion);
    }
  }
}

Eigen::VectorXd ParabolicBoundaryRegistry2D::boundaryGradientVariables(
    const CompressibleViscousDiffusionModel2D& diffusion,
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
    const CompressibleViscousDiffusionModel2D& diffusion,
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
    const CompressibleViscousDiffusionModel2D& diffusion) const {
  (void)diffusion;
}

Eigen::VectorXd ExtrapolateParabolicBoundary2D::boundaryGradientVariables(
    const CompressibleViscousDiffusionModel2D& diffusion,
    const ParabolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorGradientVariables, double time) const {
  (void)faceGeometry;
  (void)time;
  validateGradientVectorSize(interiorGradientVariables, diffusion,
                             "ExtrapolateParabolicBoundary2D");
  return interiorGradientVariables;
}

Eigen::VectorXd ExtrapolateParabolicBoundary2D::normalViscousFlux(
    const CompressibleViscousDiffusionModel2D& diffusion,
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

void FreeSlipAdiabaticWallNavierStokesBoundary2D::validateForDiffusion(
    const CompressibleViscousDiffusionModel2D& diffusion) const {
  if (diffusion.velocityXGradientIndex() < 0 ||
      diffusion.velocityYGradientIndex() < 0 ||
      diffusion.temperatureGradientIndex() < 0) {
    throw std::invalid_argument(
        "Free-slip wall requires velocity and temperature gradient indices.");
  }
}

Eigen::VectorXd
FreeSlipAdiabaticWallNavierStokesBoundary2D::boundaryGradientVariables(
    const CompressibleViscousDiffusionModel2D& diffusion,
    const ParabolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorGradientVariables, double time) const {
  (void)time;
  validateGradientVectorSize(
      interiorGradientVariables, diffusion,
      "FreeSlipAdiabaticWallNavierStokesBoundary2D");
  const Eigen::Vector2d normal = unitNormal(
      faceGeometry, "FreeSlipAdiabaticWallNavierStokesBoundary2D");
  Eigen::VectorXd values = interiorGradientVariables;
  const int velocityXIndex = diffusion.velocityXGradientIndex();
  const int velocityYIndex = diffusion.velocityYGradientIndex();
  Eigen::Vector2d velocity(values(velocityXIndex), values(velocityYIndex));
  velocity -= velocity.dot(normal) * normal;
  values(velocityXIndex) = velocity(0);
  values(velocityYIndex) = velocity(1);
  return values;
}

Eigen::VectorXd
FreeSlipAdiabaticWallNavierStokesBoundary2D::normalViscousFlux(
    const CompressibleViscousDiffusionModel2D& diffusion,
    const ParabolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorGradientVariables,
    const Eigen::VectorXd& interiorGradientVariablesX,
    const Eigen::VectorXd& interiorGradientVariablesY, double time) const {
  (void)faceGeometry;
  (void)time;
  validateGradientVectorSize(
      interiorGradientVariables, diffusion,
      "FreeSlipAdiabaticWallNavierStokesBoundary2D");
  validateGradientVectorSize(
      interiorGradientVariablesX, diffusion,
      "FreeSlipAdiabaticWallNavierStokesBoundary2D");
  validateGradientVectorSize(
      interiorGradientVariablesY, diffusion,
      "FreeSlipAdiabaticWallNavierStokesBoundary2D");
  return Eigen::VectorXd::Zero(diffusion.numVars());
}

DirichletParabolicBoundary2D::DirichletParabolicBoundary2D(
    Eigen::VectorXd gradientVariables)
    : gradientVariables_(std::move(gradientVariables)) {
  if (gradientVariables_.size() < 1 || !gradientVariables_.allFinite()) {
    throw std::invalid_argument(
        "DirichletParabolicBoundary2D requires finite gradient variables.");
  }
}

void DirichletParabolicBoundary2D::validateForDiffusion(
    const CompressibleViscousDiffusionModel2D& diffusion) const {
  if (gradientVariables_.size() != diffusion.numGradientVars()) {
    throw std::invalid_argument(
        "DirichletParabolicBoundary2D state size mismatch.");
  }
  const int densityIndex = diffusion.densityGradientIndex();
  if (densityIndex >= 0 && gradientVariables_(densityIndex) <= 0.0) {
    throw std::invalid_argument(
        "DirichletParabolicBoundary2D requires density > 0.");
  }
  if (gradientVariables_(diffusion.temperatureGradientIndex()) <= 0.0) {
    throw std::invalid_argument(
        "DirichletParabolicBoundary2D requires temperature > 0.");
  }
}

Eigen::VectorXd DirichletParabolicBoundary2D::boundaryGradientVariables(
    const CompressibleViscousDiffusionModel2D& diffusion,
    const ParabolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorGradientVariables, double time) const {
  (void)faceGeometry;
  (void)time;
  validateGradientVectorSize(interiorGradientVariables, diffusion,
                             "DirichletParabolicBoundary2D");
  return gradientVariables_;
}

Eigen::VectorXd DirichletParabolicBoundary2D::normalViscousFlux(
    const CompressibleViscousDiffusionModel2D& diffusion,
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
        const CompressibleViscousDiffusionModel2D& diffusion) const {
  (void)diffusion;
}

Eigen::VectorXd
VelocityDirichletAdiabaticFarfieldNavierStokesBoundary2D::
    boundaryGradientVariables(
        const CompressibleViscousDiffusionModel2D& diffusion,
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
    const CompressibleViscousDiffusionModel2D& diffusion,
    const ParabolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorGradientVariables,
    const Eigen::VectorXd& interiorGradientVariablesX,
    const Eigen::VectorXd& interiorGradientVariablesY, double time) const {
  (void)time;
  Eigen::VectorXd boundaryVariables = velocityDirichletGradientVariables(
      diffusion, interiorGradientVariables, farfieldVelocity_,
      "VelocityDirichletAdiabaticFarfieldNavierStokesBoundary2D");
  Eigen::VectorXd gradientX = interiorGradientVariablesX;
  Eigen::VectorXd gradientY = interiorGradientVariablesY;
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
    const CompressibleViscousDiffusionModel2D& diffusion) const {
  (void)diffusion;
}

Eigen::VectorXd
NoSlipAdiabaticWallNavierStokesBoundary2D::boundaryGradientVariables(
    const CompressibleViscousDiffusionModel2D& diffusion,
    const ParabolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorGradientVariables, double time) const {
  (void)faceGeometry;
  (void)time;
  return wallGradientVariables(diffusion, interiorGradientVariables,
                               wallVelocity_);
}

Eigen::VectorXd NoSlipAdiabaticWallNavierStokesBoundary2D::normalViscousFlux(
    const CompressibleViscousDiffusionModel2D& diffusion,
    const ParabolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorGradientVariables,
    const Eigen::VectorXd& interiorGradientVariablesX,
    const Eigen::VectorXd& interiorGradientVariablesY, double time) const {
  (void)time;
  Eigen::VectorXd boundaryVariables =
      wallGradientVariables(diffusion, interiorGradientVariables, wallVelocity_);
  Eigen::VectorXd gradientX = interiorGradientVariablesX;
  Eigen::VectorXd gradientY = interiorGradientVariablesY;
  validateGradientVectorSize(gradientX, diffusion,
                             "NoSlipAdiabaticWallNavierStokesBoundary2D");
  validateGradientVectorSize(gradientY, diffusion,
                             "NoSlipAdiabaticWallNavierStokesBoundary2D");

  const Eigen::Vector2d normal =
      unitNormal(faceGeometry, "NoSlipAdiabaticWallNavierStokesBoundary2D");
  const int temperatureIndex = diffusion.temperatureGradientIndex();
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
    const CompressibleViscousDiffusionModel2D& diffusion) const {
  (void)diffusion;
}

Eigen::VectorXd
NoSlipIsothermalWallNavierStokesBoundary2D::boundaryGradientVariables(
    const CompressibleViscousDiffusionModel2D& diffusion,
    const ParabolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorGradientVariables, double time) const {
  (void)faceGeometry;
  (void)time;
  Eigen::VectorXd values =
      wallGradientVariables(diffusion, interiorGradientVariables, wallVelocity_);
  values(diffusion.temperatureGradientIndex()) = wallTemperature_;
  return values;
}

Eigen::VectorXd NoSlipIsothermalWallNavierStokesBoundary2D::normalViscousFlux(
    const CompressibleViscousDiffusionModel2D& diffusion,
    const ParabolicFaceGeometry2D& faceGeometry,
    const Eigen::VectorXd& interiorGradientVariables,
    const Eigen::VectorXd& interiorGradientVariablesX,
    const Eigen::VectorXd& interiorGradientVariablesY, double time) const {
  (void)time;
  Eigen::VectorXd boundaryVariables =
      wallGradientVariables(diffusion, interiorGradientVariables, wallVelocity_);
  boundaryVariables(diffusion.temperatureGradientIndex()) = wallTemperature_;
  validateGradientVectorSize(interiorGradientVariablesX, diffusion,
                             "NoSlipIsothermalWallNavierStokesBoundary2D");
  validateGradientVectorSize(interiorGradientVariablesY, diffusion,
                             "NoSlipIsothermalWallNavierStokesBoundary2D");
  return diffusion.normalViscousFlux(
      boundaryVariables, interiorGradientVariablesX,
      interiorGradientVariablesY, faceGeometry.outwardNormal);
}

}  // namespace dgsem
