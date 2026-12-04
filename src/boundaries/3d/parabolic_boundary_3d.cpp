#include "dgsem/boundaries/3d/parabolic_boundary_3d.hpp"
#include "dgsem/equations/3d/navier_stokes_3d.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace dgsem {
namespace {

void validateWallModel(const CompressibleViscousDiffusionModel3D& diffusion) {
  // Do not silently apply primitive-variable wall traces to a future entropy
  // gradient, multicomponent, or scalar diffusion model.
  if (!dynamic_cast<const CompressibleNavierStokesDiffusion3D*>(&diffusion))
    throw std::invalid_argument("NS3D wall: requires the single-component primitive-variable NS model.");
}
void validatePointTime(const Eigen::Vector3d& coordinate, double time) {
  if (!coordinate.allFinite() || !std::isfinite(time))
    throw std::invalid_argument("NS3D wall: coordinate and time must be finite.");
}
void validateVelocity(const Eigen::Vector3d& velocity) {
  if (!velocity.allFinite() || !std::isfinite(velocity.stableNorm()))
    throw std::invalid_argument("NS3D wall: wall velocity must be finite.");
}
void validateTemperature(double temperature) {
  if (!std::isfinite(temperature) || temperature<=0)
    throw std::invalid_argument("NS3D wall: wall temperature must be finite and positive.");
}
Eigen::Vector3d wallNormal(const ParabolicFaceGeometry3D& face) {
  const double norm=face.outwardNormal.stableNorm();
  if (!face.outwardNormal.allFinite() || !std::isfinite(norm) || norm<=0)
    throw std::invalid_argument("NS3D wall: require a finite, nonzero outward normal.");
  return face.outwardNormal/norm;
}
void validateVariables(const Eigen::VectorXd& w) {
  if (w.size()!=5 || !w.allFinite() || w(0)<=0 || w(4)<=0)
    throw std::invalid_argument("NS3D wall: require finite W=(rho,u,v,w,T), rho>0, T>0.");
}
void validateDerivatives(const Eigen::VectorXd& x,const Eigen::VectorXd& y,
                         const Eigen::VectorXd& z) {
  if (x.size()!=5 || y.size()!=5 || z.size()!=5 ||
      !x.allFinite() || !y.allFinite() || !z.allFinite())
    throw std::invalid_argument("NS3D wall: invalid primitive derivatives.");
}
Eigen::VectorXd wallTrace(const CompressibleViscousDiffusionModel3D& diffusion,
    const ParabolicFaceGeometry3D& face,const Eigen::VectorXd& interior,
    const Eigen::Vector3d& velocity) {
  validateWallModel(diffusion);
  validateVariables(interior);
  const auto normal=wallNormal(face);
  const double vn=velocity.dot(normal);
  if (!std::isfinite(vn) || std::abs(vn)>1e-11*std::max(1.0,velocity.stableNorm()))
    throw std::invalid_argument("NS3D wall: normal wall motion is not supported on a fixed mesh (ALE required).");
  Eigen::VectorXd trace=interior;
  trace.segment<3>(1)=velocity;
  return trace;
}
WallVelocityFunction3D constantVelocity(Eigen::Vector3d velocity) {
  validateVelocity(velocity);
  return [velocity](const Eigen::Vector3d&,double) { return velocity; };
}
WallTemperatureFunction3D constantTemperature(double temperature) {
  validateTemperature(temperature);
  return [temperature](const Eigen::Vector3d&,double) { return temperature; };
}

}  // namespace

ParabolicBoundaryRegistry3D::ParabolicBoundaryRegistry3D(std::initializer_list<Entry> entries) {
  for (const auto& entry : entries) registerBoundary(entry.boundaryName, entry.boundary);
}
ParabolicBoundaryRegistry3D& ParabolicBoundaryRegistry3D::registerBoundary(
    std::string name, std::shared_ptr<ParabolicBoundaryCondition3D> boundary) {
  if (name.empty() || !boundary || boundary.get() == this) {
    throw std::invalid_argument("ParabolicBoundaryRegistry3D: invalid entry.");
  }
  entries_[std::move(name)] = std::move(boundary);
  return *this;
}
bool ParabolicBoundaryRegistry3D::hasBoundaryName(const std::string& name) const {
  return entries_.find(name) != entries_.end();
}
const ParabolicBoundaryCondition3D& ParabolicBoundaryRegistry3D::boundaryForName(
    const std::string& name) const {
  const auto it = entries_.find(name);
  if (it == entries_.end()) {
    throw std::invalid_argument("ParabolicBoundaryRegistry3D: missing boundary '" + name + "'.");
  }
  return *it->second;
}
void ParabolicBoundaryRegistry3D::validateForDiffusion(
    const CompressibleViscousDiffusionModel3D& diffusion) const {
  for (const auto& entry : entries_) entry.second->validateForDiffusion(diffusion);
}
Eigen::VectorXd ParabolicBoundaryRegistry3D::boundaryGradientVariables(
    const CompressibleViscousDiffusionModel3D& diffusion,
    const ParabolicFaceGeometry3D& face, const Eigen::VectorXd& interior, double time) const {
  return boundaryForName(face.boundaryName).boundaryGradientVariables(diffusion, face, interior, time);
}
Eigen::VectorXd ParabolicBoundaryRegistry3D::boundaryGradientVariablesWithState(
    const CompressibleViscousDiffusionModel3D& d, const ParabolicFaceGeometry3D& f,
    const Eigen::VectorXd& q, const Eigen::VectorXd& w, double t) const {
  return boundaryForName(f.boundaryName).boundaryGradientVariablesWithState(d,f,q,w,t);
}
Eigen::VectorXd ParabolicBoundaryRegistry3D::normalViscousFluxWithState(
    const CompressibleViscousDiffusionModel3D& d, const ParabolicFaceGeometry3D& f,
    const Eigen::VectorXd& q, const Eigen::VectorXd& w, const Eigen::VectorXd& x,
    const Eigen::VectorXd& y, const Eigen::VectorXd& z, double t) const {
  return boundaryForName(f.boundaryName).normalViscousFluxWithState(d,f,q,w,x,y,z,t);
}
Eigen::VectorXd ParabolicBoundaryRegistry3D::normalViscousFlux(
    const CompressibleViscousDiffusionModel3D& diffusion, const ParabolicFaceGeometry3D& face,
    const Eigen::VectorXd& w, const Eigen::VectorXd& wx, const Eigen::VectorXd& wy,
    const Eigen::VectorXd& wz, double time) const {
  return boundaryForName(face.boundaryName).normalViscousFlux(diffusion, face, w, wx, wy, wz, time);
}
Eigen::VectorXd ExtrapolateParabolicBoundary3D::boundaryGradientVariables(
    const CompressibleViscousDiffusionModel3D&, const ParabolicFaceGeometry3D&,
    const Eigen::VectorXd& interior, double) const {
  return interior;
}
Eigen::VectorXd ExtrapolateParabolicBoundary3D::normalViscousFlux(
    const CompressibleViscousDiffusionModel3D& diffusion, const ParabolicFaceGeometry3D& face,
    const Eigen::VectorXd& w, const Eigen::VectorXd& wx, const Eigen::VectorXd& wy,
    const Eigen::VectorXd& wz, double) const {
  return diffusion.normalViscousFlux(w, wx, wy, wz, face.outwardNormal);
}

NoSlipAdiabaticWallNavierStokesBoundary3D::NoSlipAdiabaticWallNavierStokesBoundary3D(
    Eigen::Vector3d velocity)
    : NoSlipAdiabaticWallNavierStokesBoundary3D(constantVelocity(std::move(velocity))) {}
NoSlipAdiabaticWallNavierStokesBoundary3D::NoSlipAdiabaticWallNavierStokesBoundary3D(
    WallVelocityFunction3D velocity) : wallVelocity_(std::move(velocity)) {
  if (!wallVelocity_) throw std::invalid_argument("NS3D wall: empty velocity callback.");
}
void NoSlipAdiabaticWallNavierStokesBoundary3D::validateForDiffusion(
    const CompressibleViscousDiffusionModel3D& diffusion) const { validateWallModel(diffusion); }
Eigen::Vector3d NoSlipAdiabaticWallNavierStokesBoundary3D::wallVelocity(
    const Eigen::Vector3d& coordinate,double time) const {
  validatePointTime(coordinate,time);
  const Eigen::Vector3d velocity=wallVelocity_(coordinate,time);
  validateVelocity(velocity);
  return velocity;
}
Eigen::VectorXd NoSlipAdiabaticWallNavierStokesBoundary3D::boundaryGradientVariables(
    const CompressibleViscousDiffusionModel3D& diffusion,const ParabolicFaceGeometry3D& face,
    const Eigen::VectorXd& interior,double time) const {
  return wallTrace(diffusion,face,interior,wallVelocity(face.coordinate,time));
}
Eigen::VectorXd NoSlipAdiabaticWallNavierStokesBoundary3D::normalViscousFlux(
    const CompressibleViscousDiffusionModel3D& diffusion,const ParabolicFaceGeometry3D& face,
    const Eigen::VectorXd& w,const Eigen::VectorXd& wx,const Eigen::VectorXd& wy,
    const Eigen::VectorXd& wz,double time) const {
  const auto trace=boundaryGradientVariables(diffusion,face,w,time);
  validateDerivatives(wx,wy,wz);
  const auto normal=wallNormal(face);
  Eigen::VectorXd x=wx,y=wy,z=wz;
  const Eigen::Vector3d temperatureGradient(wx(4),wy(4),wz(4));
  const double normalDerivative=temperatureGradient.dot(normal);
  x(4)-=normal.x()*normalDerivative;
  y(4)-=normal.y()*normalDerivative;
  z(4)-=normal.z()*normalDerivative;
  Eigen::VectorXd flux=diffusion.normalViscousFlux(trace,x,y,z,normal);
  // Adiabatic means zero HEAT flux, not zero stress/total energy flux.
  // Enforce exactly, avoiding residual heat flux from the projection roundoff.
  flux(4)=trace.segment<3>(1).dot(flux.segment<3>(1));
  if (!flux.allFinite()) throw std::overflow_error("NS3D wall: non-finite viscous wall work.");
  return flux;
}

NoSlipIsothermalWallNavierStokesBoundary3D::NoSlipIsothermalWallNavierStokesBoundary3D(
    Eigen::Vector3d velocity,double temperature)
    : NoSlipIsothermalWallNavierStokesBoundary3D(constantVelocity(std::move(velocity)),
                                               constantTemperature(temperature)) {}
NoSlipIsothermalWallNavierStokesBoundary3D::NoSlipIsothermalWallNavierStokesBoundary3D(
    double temperature) : NoSlipIsothermalWallNavierStokesBoundary3D(Eigen::Vector3d::Zero(),temperature) {}
NoSlipIsothermalWallNavierStokesBoundary3D::NoSlipIsothermalWallNavierStokesBoundary3D(
    WallVelocityFunction3D velocity,WallTemperatureFunction3D temperature)
    : wallVelocity_(std::move(velocity)),wallTemperature_(std::move(temperature)) {
  if (!wallVelocity_ || !wallTemperature_) throw std::invalid_argument("NS3D wall: empty wall callback.");
}
void NoSlipIsothermalWallNavierStokesBoundary3D::validateForDiffusion(
    const CompressibleViscousDiffusionModel3D& diffusion) const { validateWallModel(diffusion); }
Eigen::Vector3d NoSlipIsothermalWallNavierStokesBoundary3D::wallVelocity(
    const Eigen::Vector3d& coordinate,double time) const {
  validatePointTime(coordinate,time);
  const Eigen::Vector3d velocity=wallVelocity_(coordinate,time);
  validateVelocity(velocity);
  return velocity;
}
double NoSlipIsothermalWallNavierStokesBoundary3D::wallTemperature(
    const Eigen::Vector3d& coordinate,double time) const {
  validatePointTime(coordinate,time);
  const double temperature=wallTemperature_(coordinate,time);
  validateTemperature(temperature);
  return temperature;
}
Eigen::VectorXd NoSlipIsothermalWallNavierStokesBoundary3D::boundaryGradientVariables(
    const CompressibleViscousDiffusionModel3D& diffusion,const ParabolicFaceGeometry3D& face,
    const Eigen::VectorXd& interior,double time) const {
  auto trace=wallTrace(diffusion,face,interior,wallVelocity(face.coordinate,time));
  trace(4)=wallTemperature(face.coordinate,time);
  return trace;
}
Eigen::VectorXd NoSlipIsothermalWallNavierStokesBoundary3D::normalViscousFlux(
    const CompressibleViscousDiffusionModel3D& diffusion,const ParabolicFaceGeometry3D& face,
    const Eigen::VectorXd& w,const Eigen::VectorXd& wx,const Eigen::VectorXd& wy,
    const Eigen::VectorXd& wz,double time) const {
  const auto trace=boundaryGradientVariables(diffusion,face,w,time);
  validateDerivatives(wx,wy,wz);
  // Follow this repository's 2D wall convention: evaluate work at wall
  // velocity, keeping the BR1-computed temperature gradient for heat flux.
  return diffusion.normalViscousFlux(trace,wx,wy,wz,wallNormal(face));
}

}  // namespace dgsem
