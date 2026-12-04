#include "dgsem/boundaries/3d/pressure_equilibrium_parabolic_boundary_3d.hpp"
#include "dgsem/equations/3d/pressure_equilibrium_multicomponent_navier_stokes_3d.hpp"
#include <cmath>
#include <stdexcept>
#include <utility>

namespace dgsem {
namespace {
using Model=PressureEquilibriumMulticomponentNavierStokesDiffusion3D;
const Model& model(const CompressibleViscousDiffusionModel3D& diffusion) {
  const auto* p=dynamic_cast<const Model*>(&diffusion);
  if(!p)throw std::invalid_argument("PE NS3D boundary requires its pressure-equilibrium diffusion model.");return *p;
}
void geometry(const ParabolicFaceGeometry3D& f,double t) {
  if(!std::isfinite(t) || !f.coordinate.allFinite() || !f.outwardNormal.allFinite() || std::abs(f.outwardNormal.norm()-1)>2e-11)
    throw std::invalid_argument("PE NS3D boundary requires finite time/coordinates and unit normal.");
}
}
PressureEquilibriumDirichletParabolicBoundary3D::PressureEquilibriumDirichletParabolicBoundary3D(PressureEquilibriumStateFunction3D state):state_(std::move(state)) {
  if(!state_)throw std::invalid_argument("Empty PE NS3D Dirichlet state callback.");
}
void PressureEquilibriumDirichletParabolicBoundary3D::validateForDiffusion(const CompressibleViscousDiffusionModel3D& d) const {model(d);}
Eigen::VectorXd PressureEquilibriumDirichletParabolicBoundary3D::boundaryGradientVariables(const CompressibleViscousDiffusionModel3D& d,
    const ParabolicFaceGeometry3D& f,const Eigen::VectorXd&,double t) const {
  geometry(f,t);return model(d).gradientVariables(state_(f.coordinate,t));
}
Eigen::VectorXd PressureEquilibriumDirichletParabolicBoundary3D::normalViscousFlux(const CompressibleViscousDiffusionModel3D& d,
    const ParabolicFaceGeometry3D& f,const Eigen::VectorXd& w,const Eigen::VectorXd& x,const Eigen::VectorXd& y,const Eigen::VectorXd& z,double t) const {
  geometry(f,t);return model(d).normalViscousFlux(w,x,y,z,f.outwardNormal);
}
void PressureEquilibriumSymmetryParabolicBoundary3D::validateForDiffusion(
    const CompressibleViscousDiffusionModel3D& d) const {model(d);}
Eigen::VectorXd PressureEquilibriumSymmetryParabolicBoundary3D::boundaryGradientVariables(
    const CompressibleViscousDiffusionModel3D& d,const ParabolicFaceGeometry3D& f,
    const Eigen::VectorXd& interior,double t) const {
  geometry(f,t);model(d).transportProperties(interior);
  Eigen::VectorXd w=interior;
  w.segment<3>(1)-=f.outwardNormal*w.segment<3>(1).dot(f.outwardNormal);
  return w;
}
Eigen::VectorXd PressureEquilibriumSymmetryParabolicBoundary3D::normalViscousFlux(
    const CompressibleViscousDiffusionModel3D& d,const ParabolicFaceGeometry3D& f,
    const Eigen::VectorXd& interior,const Eigen::VectorXd& x,const Eigen::VectorXd& y,
    const Eigen::VectorXd& z,double t) const {
  const auto w=boundaryGradientVariables(d,f,interior,t);const auto& m=model(d);
  if(x.size()!=w.size() || y.size()!=w.size() || z.size()!=w.size() ||
      !x.allFinite() || !y.allFinite() || !z.allFinite())
    throw std::invalid_argument("PE symmetry requires finite compatible gradients.");
  const Eigen::Vector3d n=f.outwardNormal;
  const Eigen::Matrix3d nn=n*n.transpose(),p=Eigen::Matrix3d::Identity()-nn;
  Eigen::MatrixXd g(w.size(),3);g.col(0)=x;g.col(1)=y;g.col(2)=z;
  const Eigen::Matrix3d velocityGradient=g.block<3,3>(1,0);
  // Mirror parity eliminates scalar normal derivatives, tangential derivatives
  // of u_n, and normal derivatives of u_t; du_n/dn remains physical.
  g=(g*p).eval();
  g.block<3,3>(1,0)=p*velocityGradient*p+nn*velocityGradient*nn;
  Eigen::VectorXd result=m.normalViscousFlux(w,g.col(0),g.col(1),g.col(2),n);
  result.head<3>()=n*result.head<3>().dot(n);
  result(3)=0.;
  result.tail(result.size()-4).setZero();
  return result;
}
PressureEquilibriumNoSlipWallBoundary3D::PressureEquilibriumNoSlipWallBoundary3D(PressureEquilibriumWallThermalCondition3D thermal,
    Eigen::Vector3d velocity,double temperature):PressureEquilibriumNoSlipWallBoundary3D(thermal,
      [velocity](const Eigen::Vector3d&,double){return velocity;},[temperature](const Eigen::Vector3d&,double){return temperature;}) {
  if(!velocity.allFinite() || !std::isfinite(temperature) || temperature<=0)throw std::invalid_argument("Invalid PE NS3D constant wall data.");
}
PressureEquilibriumNoSlipWallBoundary3D::PressureEquilibriumNoSlipWallBoundary3D(PressureEquilibriumWallThermalCondition3D thermal,
    WallVelocityFunction3D velocity,WallTemperatureFunction3D temperature):thermal_(thermal),velocity_(std::move(velocity)),temperature_(std::move(temperature)) {
  if((thermal_!=PressureEquilibriumWallThermalCondition3D::kAdiabatic && thermal_!=PressureEquilibriumWallThermalCondition3D::kIsothermal) ||
      !velocity_ || !temperature_)throw std::invalid_argument("Invalid PE NS3D wall type/callbacks.");
}
void PressureEquilibriumNoSlipWallBoundary3D::validateForDiffusion(const CompressibleViscousDiffusionModel3D& d) const {model(d);}
Eigen::VectorXd PressureEquilibriumNoSlipWallBoundary3D::boundaryGradientVariables(const CompressibleViscousDiffusionModel3D& d,
    const ParabolicFaceGeometry3D& f,const Eigen::VectorXd& interior,double t) const {
  geometry(f,t);const auto& m=model(d);m.transportProperties(interior);
  const auto u=velocity_(f.coordinate,t);
  if(!u.allFinite() || std::abs(u.dot(f.outwardNormal))>2e-12*std::max(1.,u.norm()))
    throw std::invalid_argument("Fixed PE NS3D wall velocity must be finite and tangential.");
  Eigen::VectorXd w=interior;w.segment<3>(1)=u;
  if(thermal_==PressureEquilibriumWallThermalCondition3D::kIsothermal) {
    w(4)=temperature_(f.coordinate,t);
    if(!std::isfinite(w(4)) || w(4)<=0)throw std::invalid_argument("PE NS3D wall temperature must be positive finite.");
  }
  return w;
}
Eigen::VectorXd PressureEquilibriumNoSlipWallBoundary3D::normalViscousFlux(const CompressibleViscousDiffusionModel3D& d,
    const ParabolicFaceGeometry3D& f,const Eigen::VectorXd& interior,const Eigen::VectorXd& x,const Eigen::VectorXd& y,const Eigen::VectorXd& z,double t) const {
  const auto w=boundaryGradientVariables(d,f,interior,t);const auto& m=model(d);
  Eigen::VectorXd result=m.normalViscousFlux(w,x,y,z,f.outwardNormal);
  const double heat=thermal_==PressureEquilibriumWallThermalCondition3D::kAdiabatic ? 0.:
      m.transportProperties(w).thermalConductivity*(f.outwardNormal(0)*x(4)+f.outwardNormal(1)*y(4)+f.outwardNormal(2)*z(4));
  // Replace the normal energy flux as a pair: dropping species flux also
  // removes its diffusion enthalpy. Mechanical work uses wall velocity.
  result(3)=w.segment<3>(1).dot(result.head<3>())+heat;
  result.segment(4,m.eulerEquation().numComponents()).setZero();result(m.eulerEquation().thetaIndex())=0;
  return result;
}
}  // namespace dgsem
