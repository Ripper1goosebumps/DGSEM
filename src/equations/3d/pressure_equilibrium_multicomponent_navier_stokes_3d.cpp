#include "dgsem/equations/3d/pressure_equilibrium_multicomponent_navier_stokes_3d.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace dgsem {
PressureEquilibriumMulticomponentNavierStokesDiffusion3D::PressureEquilibriumMulticomponentNavierStokesDiffusion3D(
    PressureEquilibriumMulticomponentEulerEquation3D equation,std::shared_ptr<MulticomponentTransportClosure3D> transport)
    :equation_(std::move(equation)),transport_(std::move(transport)) {
  if(!transport_ || transport_->numComponents()!=equation_.numComponents())
    throw std::invalid_argument("PE NS3D requires matching nonnull transport closure.");
}
int PressureEquilibriumMulticomponentNavierStokesDiffusion3D::independentMassFractionGradientIndex(int component) const {
  if(component<=0 || component>=equation_.numComponents())throw std::out_of_range("Independent PE mass fraction must be component 1..N-1.");
  return 4+component;
}
void PressureEquilibriumMulticomponentNavierStokesDiffusion3D::validateVector(const Eigen::VectorXd& w) const {
  if(w.size()!=numGradientVars() || !w.allFinite())throw std::invalid_argument("PE NS3D gradient-variable shape/finite mismatch.");
}
Eigen::VectorXd PressureEquilibriumMulticomponentNavierStokesDiffusion3D::massFractionsFromGradientVariables(const Eigen::VectorXd& w) const {
  validateVector(w);Eigen::VectorXd y=Eigen::VectorXd::Zero(equation_.numComponents());y(0)=1;
  for(int c=1;c<y.size();++c) {y(c)=w(independentMassFractionGradientIndex(c));y(0)-=y(c);}
  if((y.array()<-1e-12).any() || (y.array()>1+1e-12).any())throw std::invalid_argument("PE NS3D mass fractions outside [0,1].");
  return y; // No composition clipping/reset in the conservative state.
}
MulticomponentTransportProperties3D PressureEquilibriumMulticomponentNavierStokesDiffusion3D::transportProperties(const Eigen::VectorXd& w) const {
  const auto y=massFractionsFromGradientVariables(w);
  if(!(w(0)>0) || !(w(4)>0) || (pressureGradientIndex()>=0 && !(w(pressureGradientIndex())>0)))
    throw std::invalid_argument("PE NS3D requires positive actual rho, T and constitutive p.");
  auto properties=transport_->evaluate(w(4),pressureGradientIndex()>=0?w(pressureGradientIndex()):1.,y,equation_.heatCapacitiesCp());
  if(!std::isfinite(properties.dynamicViscosity) || properties.dynamicViscosity<0 ||
      !std::isfinite(properties.thermalConductivity) || properties.thermalConductivity<0 ||
      properties.speciesDiffusivities.size()!=equation_.numComponents() || !properties.speciesDiffusivities.allFinite() ||
      (properties.speciesDiffusivities.array()<0).any() || (!transport_->includesSpeciesDiffusion() && !properties.speciesDiffusivities.isZero(0)))
    throw std::runtime_error("PE NS3D invalid transport coefficients or diffusion capability mismatch.");
  return properties;
}
Eigen::VectorXd PressureEquilibriumMulticomponentNavierStokesDiffusion3D::gradientVariables(const Eigen::VectorXd& state) const {
  Eigen::VectorXd w=Eigen::VectorXd::Zero(numGradientVars());w(0)=equation_.density(state);
  w.segment<3>(1)=equation_.velocity(state);w(4)=equation_.temperature(state);
  const auto y=equation_.massFractions(state);
  for(int c=1;c<y.size();++c)w(independentMassFractionGradientIndex(c))=y(c);
  if(pressureGradientIndex()>=0)w(pressureGradientIndex())=equation_.pressure(state);
  // Force theta/pressure validation even for pressure-independent transport.
  equation_.pressure(state);return w;
}
Eigen::MatrixXd PressureEquilibriumMulticomponentNavierStokesDiffusion3D::fluxes(const Eigen::VectorXd& w,
    const Eigen::VectorXd& wx,const Eigen::VectorXd& wy,const Eigen::VectorXd& wz) const {
  validateVector(wx);validateVector(wy);validateVector(wz);const auto properties=transportProperties(w);
  Eigen::Matrix3d g;g<<wx.segment<3>(1),wy.segment<3>(1),wz.segment<3>(1);
  const Eigen::Matrix3d stress=properties.dynamicViscosity*(g+g.transpose()-(2./3)*g.trace()*Eigen::Matrix3d::Identity());
  Eigen::MatrixXd result=Eigen::MatrixXd::Zero(numVars(),3);result.topRows(3)=stress;
  const auto y=massFractionsFromGradientVariables(w);const Eigen::VectorXd* derivatives[]={&wx,&wy,&wz};
  for(int d=0;d<3;++d) {
    Eigen::VectorXd dy=Eigen::VectorXd::Zero(y.size());
    for(int c=1;c<dy.size();++c) {dy(c)=(*derivatives[d])(independentMassFractionGradientIndex(c));dy(0)-=dy(c);}
    Eigen::VectorXd j=w(0)*properties.speciesDiffusivities.cwiseProduct(dy);
    j-=y*j.sum();
    // Dependent species carries the balancing flux, exactly opposite for a
    // binary mixture. This is the +div(Fv) convention, opposite to physical j.
    j(0)=-j.tail(j.size()-1).sum();
    result.block(4,d,y.size(),1)=j;
    result(3,d)=w.segment<3>(1).dot(stress.col(d))+properties.thermalConductivity*(*derivatives[d])(4)+
        w(4)*equation_.heatCapacitiesCp().dot(j);
  }
  if(!result.allFinite())throw std::overflow_error("PE NS3D nonfinite viscous flux.");
  return result; // theta row remains bit-exactly zero.
}
Eigen::VectorXd PressureEquilibriumMulticomponentNavierStokesDiffusion3D::viscousFluxX(const Eigen::VectorXd& w,const Eigen::VectorXd& x,const Eigen::VectorXd& y,const Eigen::VectorXd& z) const {return fluxes(w,x,y,z).col(0);}
Eigen::VectorXd PressureEquilibriumMulticomponentNavierStokesDiffusion3D::viscousFluxY(const Eigen::VectorXd& w,const Eigen::VectorXd& x,const Eigen::VectorXd& y,const Eigen::VectorXd& z) const {return fluxes(w,x,y,z).col(1);}
Eigen::VectorXd PressureEquilibriumMulticomponentNavierStokesDiffusion3D::viscousFluxZ(const Eigen::VectorXd& w,const Eigen::VectorXd& x,const Eigen::VectorXd& y,const Eigen::VectorXd& z) const {return fluxes(w,x,y,z).col(2);}
Eigen::VectorXd PressureEquilibriumMulticomponentNavierStokesDiffusion3D::normalViscousFlux(const Eigen::VectorXd& w,
    const Eigen::VectorXd& x,const Eigen::VectorXd& y,const Eigen::VectorXd& z,const Eigen::Vector3d& n) const {
  if(!n.allFinite())throw std::invalid_argument("PE NS3D nonfinite normal.");
  Eigen::VectorXd f=fluxes(w,x,y,z)*n;
  if(!f.allFinite())throw std::overflow_error("PE NS3D normal flux overflow.");return f;
}
double PressureEquilibriumMulticomponentNavierStokesDiffusion3D::maxDiffusivity(const Eigen::VectorXd& state) const {
  const auto w=gradientVariables(state);const auto p=transportProperties(w);const auto y=massFractionsFromGradientVariables(w);
  const double cv=y.dot(equation_.heatCapacitiesCv());
  // cv (not cp) is required for conservative internal-energy diffusion.
  // Twice max(D_i) bounds the corrected multi-species map; binary equal-D
  // mixtures have exactly D and preserve the scalar diffusion reduction.
  double species=p.speciesDiffusivities.maxCoeff();
  if(equation_.numComponents()>1 && p.speciesDiffusivities.minCoeff()!=species)species*=2;
  const double value=std::max({4*p.dynamicViscosity/(3*w(0)),p.thermalConductivity/(w(0)*cv),species});
  if(!std::isfinite(value) || value<0)throw std::overflow_error("PE NS3D diffusivity overflow.");return value;
}
void PressureEquilibriumMulticomponentNavierStokesDiffusion3D::validateForEquation(const HyperbolicEquation3D& generic) const {
  const auto* eq=dynamic_cast<const PressureEquilibriumMulticomponentEulerEquation3D*>(&generic);
  if(!eq || eq->numComponents()!=equation_.numComponents() || !eq->gammas().isApprox(equation_.gammas(),1e-14) ||
      !eq->gasConstants().isApprox(equation_.gasConstants(),1e-14))throw std::invalid_argument("PE NS3D requires matching pressure-equilibrium Euler thermodynamics.");
}
}  // namespace dgsem
