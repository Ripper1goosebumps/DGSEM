#include "dgsem/fluxes/3d/pressure_equilibrium_numerical_flux_3d.hpp"
#include "dgsem/equations/3d/pressure_equilibrium_multicomponent_euler_3d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace dgsem {
namespace {
using Equation=PressureEquilibriumMulticomponentEulerEquation3D;
const Equation& requireEquation(const HyperbolicEquation3D& generic) {
  const auto* eq=dynamic_cast<const Equation*>(&generic);
  if(!eq) throw std::invalid_argument("Pressure-equilibrium flux requires PressureEquilibriumMulticomponentEulerEquation3D.");
  return *eq;
}
void validate(const Equation& eq,const Eigen::VectorXd& left,const Eigen::VectorXd& right,
    const Eigen::Vector3d& normal) {
  if(!normal.allFinite() || !std::isfinite(normal.stableNorm()) ||
      !eq.isAdmissible(left,0,std::numeric_limits<double>::min(),std::numeric_limits<double>::min()) ||
      !eq.isAdmissible(right,0,std::numeric_limits<double>::min(),std::numeric_limits<double>::min()))
    throw std::invalid_argument("Pressure-equilibrium flux received an inadmissible state or normal.");
}
bool star(const Equation& eq,const Eigen::VectorXd& state,const Eigen::Vector3d& normal,
    double wave,double contact,Eigen::VectorXd& result) {
  const double rho=eq.density(state),un=eq.normalVelocity(state,normal),denominator=wave-contact;
  const double scale=std::max({std::abs(wave),std::abs(contact),eq.soundSpeed(state)});
  if(!std::isfinite(denominator) || std::abs(denominator)<=64*std::numeric_limits<double>::epsilon()*scale) return false;
  const double factor=(wave-un)/denominator,p=eq.pressure(state);
  const double ps=p+rho*(wave-un)*(contact-un);
  const Eigen::Vector3d velocity=eq.velocity(state)+(contact-un)*normal;
  result=Eigen::VectorXd::Zero(eq.numVars());
  result.head<3>()=(rho*factor)*velocity;
  result(Equation::kEnergyIndex)=((wave-un)*eq.totalEnergy(state)-p*un+ps*contact)/denominator;
  result.segment(Equation::kFirstPartialDensityIndex,eq.numComponents())=factor*eq.partialDensities(state);
  result(eq.thetaIndex())=eq.theta(state);
  return std::isfinite(ps) && ps>0 && eq.isAdmissible(result,0,
      std::numeric_limits<double>::min(),std::numeric_limits<double>::min());
}
// Both blocks must make exactly the same HLLC/fallback decision, including
// finite-result checks, so conservative and theta dissipation stay paired.
bool tryHLLC(const Equation& eq,const Eigen::VectorXd& left,const Eigen::VectorXd& right,
    const Eigen::Vector3d& normal,Eigen::VectorXd& flux) {
  const double length=normal.stableNorm();
  if(length==0) { flux=Eigen::VectorXd::Zero(eq.numVars());return true; }
  const Eigen::Vector3d unit=normal/length;
  const auto fl=eq.normalFlux(left,unit),fr=eq.normalFlux(right,unit);
  const auto speeds=eq.waveSpeedBounds(left,right,unit);
  if(speeds.first>=0) flux=fl;
  else if(speeds.second<=0) flux=fr;
  else {
    double contact=0;Eigen::VectorXd qs;
    if(!eq.tryHLLCContactWaveSpeed(left,right,unit,contact)) return false;
    if(contact>=0) {
      if(!star(eq,left,unit,speeds.first,contact,qs))return false;
      flux=fl+speeds.first*(qs-left);
    } else {
      if(!star(eq,right,unit,speeds.second,contact,qs))return false;
      flux=fr+speeds.second*(qs-right);
    }
  }
  flux(eq.thetaIndex())=0;flux*=length;return flux.allFinite();
}
}  // namespace

bool PressureEquilibriumRusanovFlux3D::supportsNonconservativeEquation(const HyperbolicEquation3D& eq) const {
  return dynamic_cast<const Equation*>(&eq)!=nullptr;
}
bool PressureEquilibriumHLLCFlux3D::supportsNonconservativeEquation(const HyperbolicEquation3D& eq) const {
  return dynamic_cast<const Equation*>(&eq)!=nullptr;
}
Eigen::VectorXd PressureEquilibriumRusanovFlux3D::nonconservativeFluctuation(const HyperbolicEquation3D& generic,
    const Eigen::VectorXd& left,const Eigen::VectorXd& right,const Eigen::Vector3d& normal) const {
  const auto& eq=requireEquation(generic);validate(eq,left,right,normal);
  const double velocity=(.5*eq.velocity(left)+.5*eq.velocity(right)).dot(normal);
  const double lambda=eq.maxWaveSpeed(left,right,normal);
  Eigen::VectorXd result=Eigen::VectorXd::Zero(eq.numVars());
  result(eq.thetaIndex())=.5*(velocity-lambda)*(eq.theta(right)-eq.theta(left));
  if(!result.allFinite()) throw std::overflow_error("Pressure-equilibrium Rusanov theta fluctuation overflow.");
  return result;
}
Eigen::VectorXd PressureEquilibriumHLLCFlux3D::nonconservativeFluctuation(const HyperbolicEquation3D& generic,
    const Eigen::VectorXd& left,const Eigen::VectorXd& right,const Eigen::Vector3d& normal) const {
  const auto& eq=requireEquation(generic);validate(eq,left,right,normal);
  Eigen::VectorXd flux;
  if(!tryHLLC(eq,left,right,normal,flux))
    return PressureEquilibriumRusanovFlux3D().nonconservativeFluctuation(eq,left,right,normal);
  return eq.nonconservativeInterfaceFluctuation(left,right,normal);
}
Eigen::VectorXd PressureEquilibriumRusanovFlux3D::evaluate(const HyperbolicEquation3D& generic,
    const Eigen::VectorXd& left,const Eigen::VectorXd& right,const Eigen::Vector3d& normal) const {
  const auto& eq=requireEquation(generic);validate(eq,left,right,normal);
  const double speed=eq.maxWaveSpeed(left,right,normal);
  Eigen::VectorXd flux=.5*(eq.normalFlux(left,normal)+eq.normalFlux(right,normal))-.5*speed*(right-left);
  flux(eq.thetaIndex())=0;
  if(!flux.allFinite()) throw std::overflow_error("Pressure-equilibrium Rusanov flux overflow.");
  return flux;
}
Eigen::VectorXd PressureEquilibriumHLLCFlux3D::evaluate(const HyperbolicEquation3D& generic,
    const Eigen::VectorXd& left,const Eigen::VectorXd& right,const Eigen::Vector3d& normal) const {
  const auto& eq=requireEquation(generic);validate(eq,left,right,normal);
  Eigen::VectorXd flux;
  if(!tryHLLC(eq,left,right,normal,flux)) return fallback(eq,left,right,normal);
  return flux;
}
Eigen::VectorXd PressureEquilibriumHLLCFlux3D::fallback(const HyperbolicEquation3D& eq,
    const Eigen::VectorXd& left,const Eigen::VectorXd& right,const Eigen::Vector3d& normal) const {
  fallbackCount_.fetch_add(1,std::memory_order_relaxed);
  return PressureEquilibriumRusanovFlux3D().evaluate(eq,left,right,normal);
}

}  // namespace dgsem
