#include "dgsem/equations/3d/pressure_equilibrium_multicomponent_euler_3d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace dgsem {
namespace {
double positiveFinite(double value,const char* context) {
  if(!std::isfinite(value) || !(value>0))
    throw std::invalid_argument(std::string("PressureEquilibriumEuler3D ")+context+": require finite positive value.");
  return value;
}
double normalLength(const Eigen::Vector3d& normal) {
  if(!normal.allFinite()) throw std::invalid_argument("PressureEquilibriumEuler3D: nonfinite normal.");
  const double length=normal.stableNorm();
  if(!std::isfinite(length)) throw std::invalid_argument("PressureEquilibriumEuler3D: normal norm overflow.");
  return length;
}
void finiteResult(const Eigen::VectorXd& value,const char* context) {
  if(!value.allFinite()) throw std::overflow_error(std::string("PressureEquilibriumEuler3D ")+context+": nonfinite result.");
}
}  // namespace

PressureEquilibriumMulticomponentEulerEquation3D::PressureEquilibriumMulticomponentEulerEquation3D(
    Eigen::VectorXd gammas,Eigen::VectorXd gasConstants,
    PressureEquilibriumThetaInterfaceSpeed3D thetaInterfaceSpeed)
    : gammas_(std::move(gammas)),gasConstants_(std::move(gasConstants)),thetaInterfaceSpeed_(thetaInterfaceSpeed) {
  if(gammas_.size()<1 || gammas_.size()!=gasConstants_.size() || !gammas_.allFinite() ||
      !gasConstants_.allFinite() || (gammas_.array()<=1).any() || (gasConstants_.array()<=0).any())
    throw std::invalid_argument("PressureEquilibriumEuler3D: equally-sized nonempty arrays, gamma_i>1, R_i>0 required.");
  if(thetaInterfaceSpeed_!=PressureEquilibriumThetaInterfaceSpeed3D::kArithmeticMean &&
      thetaInterfaceSpeed_!=PressureEquilibriumThetaInterfaceSpeed3D::kHLLCContact)
    throw std::invalid_argument("PressureEquilibriumEuler3D: invalid theta interface-speed selector.");
  cv_=gasConstants_.array()/(gammas_.array()-1);
  cp_=cv_+gasConstants_;
  if(!cv_.allFinite() || !cp_.allFinite() || (cv_.array()<=0).any() || (cp_.array()<=0).any())
    throw std::invalid_argument("PressureEquilibriumEuler3D: invalid/overflowed heat capacities.");
}

void PressureEquilibriumMulticomponentEulerEquation3D::validateStateSize(
    const Eigen::VectorXd& state,const char* context) const {
  if(state.size()!=numVars() || !state.allFinite())
    throw std::invalid_argument(std::string("PressureEquilibriumEuler3D ")+context+": wrong state size or nonfinite state.");
}
void PressureEquilibriumMulticomponentEulerEquation3D::validatePartialDensities(
    const Eigen::VectorXd& values,const char* context) const {
  if(values.size()!=numComponents() || !values.allFinite() || (values.array()<0).any() ||
      !(values.sum()>0) || !std::isfinite(values.sum()))
    throw std::invalid_argument(std::string("PressureEquilibriumEuler3D ")+context+
        ": partial densities must be finite, nonnegative and have finite positive sum.");
}
int PressureEquilibriumMulticomponentEulerEquation3D::partialDensityIndex(int component) const {
  if(component<0 || component>=numComponents()) throw std::out_of_range("PressureEquilibriumEuler3D: component index out of range.");
  return kFirstPartialDensityIndex+component;
}
double PressureEquilibriumMulticomponentEulerEquation3D::thermodynamicTheta(
    const Eigen::VectorXd& partial) const {
  validatePartialDensities(partial,"thermodynamicTheta");
  const Eigen::VectorXd fractions=partial/partial.sum();
  return positiveFinite(fractions.dot(cv_)/fractions.dot(gasConstants_),"thermodynamicTheta");
}
Eigen::VectorXd PressureEquilibriumMulticomponentEulerEquation3D::primitiveToConservative(
    double u,double v,double w,double p,const Eigen::VectorXd& partial) const {
  return primitiveToConservativeWithTheta(u,v,w,p,partial,thermodynamicTheta(partial));
}
Eigen::VectorXd PressureEquilibriumMulticomponentEulerEquation3D::primitiveToConservativeWithTheta(
    double u,double v,double w,double p,const Eigen::VectorXd& partial,double thetaValue) const {
  validatePartialDensities(partial,"primitiveToConservativeWithTheta");
  positiveFinite(p,"primitive pressure");positiveFinite(thetaValue,"primitive theta");
  const Eigen::Vector3d speed(u,v,w);
  if(!speed.allFinite()) throw std::invalid_argument("PressureEquilibriumEuler3D: nonfinite primitive velocity.");
  Eigen::VectorXd state=Eigen::VectorXd::Zero(numVars());
  state.head<3>()=partial.sum()*speed;
  state(kEnergyIndex)=p*thetaValue+.5*state.head<3>().dot(speed);
  state.segment(kFirstPartialDensityIndex,numComponents())=partial;
  state(thetaIndex())=thetaValue;
  finiteResult(state,"primitive conversion");
  // Reject unresolved internal energy rather than silently returning p=0.
  internalEnergyDensity(state);
  return state;
}
Eigen::VectorXd PressureEquilibriumMulticomponentEulerEquation3D::conservativeToPrimitive(
    const Eigen::VectorXd& state) const {
  Eigen::VectorXd primitive(numVars());
  primitive.head<3>()=velocity(state);
  primitive(kEnergyIndex)=pressure(state);
  primitive.segment(kFirstPartialDensityIndex,numComponents())=partialDensities(state);
  primitive(thetaIndex())=theta(state);
  return primitive;
}
Eigen::VectorXd PressureEquilibriumMulticomponentEulerEquation3D::partialDensities(
    const Eigen::VectorXd& state) const {
  validateStateSize(state,"partialDensities");
  return state.segment(kFirstPartialDensityIndex,numComponents());
}
double PressureEquilibriumMulticomponentEulerEquation3D::partialDensity(
    const Eigen::VectorXd& state,int component) const {
  validateStateSize(state,"partialDensity");return state(partialDensityIndex(component));
}
double PressureEquilibriumMulticomponentEulerEquation3D::density(const Eigen::VectorXd& state) const {
  const auto partial=partialDensities(state);
  validatePartialDensities(partial,"density");return partial.sum();
}
Eigen::VectorXd PressureEquilibriumMulticomponentEulerEquation3D::massFractions(const Eigen::VectorXd& state) const {
  return partialDensities(state)/density(state);
}
double PressureEquilibriumMulticomponentEulerEquation3D::momentumX(const Eigen::VectorXd& state) const {
  validateStateSize(state,"momentumX");return state(kMomentumXIndex);
}
double PressureEquilibriumMulticomponentEulerEquation3D::momentumY(const Eigen::VectorXd& state) const {
  validateStateSize(state,"momentumY");return state(kMomentumYIndex);
}
double PressureEquilibriumMulticomponentEulerEquation3D::momentumZ(const Eigen::VectorXd& state) const {
  validateStateSize(state,"momentumZ");return state(kMomentumZIndex);
}
double PressureEquilibriumMulticomponentEulerEquation3D::totalEnergy(const Eigen::VectorXd& state) const {
  validateStateSize(state,"totalEnergy");return state(kEnergyIndex);
}
double PressureEquilibriumMulticomponentEulerEquation3D::theta(const Eigen::VectorXd& state) const {
  validateStateSize(state,"theta");return positiveFinite(state(thetaIndex()),"theta");
}
Eigen::Vector3d PressureEquilibriumMulticomponentEulerEquation3D::velocity(const Eigen::VectorXd& state) const {
  const double rho=density(state);
  const Eigen::Vector3d result=state.head<3>()/rho;
  if(!result.allFinite()) throw std::overflow_error("PressureEquilibriumEuler3D: nonfinite velocity.");
  return result;
}
double PressureEquilibriumMulticomponentEulerEquation3D::velocityX(const Eigen::VectorXd& state) const { return velocity(state)(0); }
double PressureEquilibriumMulticomponentEulerEquation3D::velocityY(const Eigen::VectorXd& state) const { return velocity(state)(1); }
double PressureEquilibriumMulticomponentEulerEquation3D::velocityZ(const Eigen::VectorXd& state) const { return velocity(state)(2); }
double PressureEquilibriumMulticomponentEulerEquation3D::internalEnergyDensity(const Eigen::VectorXd& state) const {
  const Eigen::Vector3d speed=velocity(state);
  return positiveFinite(state(kEnergyIndex)-.5*state.head<3>().dot(speed),"internal energy density");
}
double PressureEquilibriumMulticomponentEulerEquation3D::pressure(const Eigen::VectorXd& state) const {
  return positiveFinite(internalEnergyDensity(state)/theta(state),"pressure");
}
double PressureEquilibriumMulticomponentEulerEquation3D::mixtureGasConstant(const Eigen::VectorXd& state) const {
  return positiveFinite(massFractions(state).dot(gasConstants_),"mixture gas constant");
}
double PressureEquilibriumMulticomponentEulerEquation3D::mixtureHeatCapacityCv(const Eigen::VectorXd& state) const {
  return positiveFinite(massFractions(state).dot(cv_),"mixture cv");
}
double PressureEquilibriumMulticomponentEulerEquation3D::mixtureHeatCapacityCp(const Eigen::VectorXd& state) const {
  return positiveFinite(massFractions(state).dot(cp_),"mixture cp");
}
double PressureEquilibriumMulticomponentEulerEquation3D::temperature(const Eigen::VectorXd& state) const {
  return positiveFinite((internalEnergyDensity(state)/density(state))/mixtureHeatCapacityCv(state),"temperature");
}
double PressureEquilibriumMulticomponentEulerEquation3D::equationOfStatePressure(const Eigen::VectorXd& state) const {
  return positiveFinite(temperature(state)*density(state)*mixtureGasConstant(state),"EOS pressure");
}
double PressureEquilibriumMulticomponentEulerEquation3D::pressureClosureMismatch(const Eigen::VectorXd& state) const {
  return equationOfStatePressure(state)-pressure(state);
}
double PressureEquilibriumMulticomponentEulerEquation3D::mixtureGamma(const Eigen::VectorXd& state) const {
  const double value=mixtureHeatCapacityCp(state)/mixtureHeatCapacityCv(state);
  if(!std::isfinite(value) || !(value>1)) throw std::invalid_argument("PressureEquilibriumEuler3D: invalid mixture gamma.");
  return value;
}
double PressureEquilibriumMulticomponentEulerEquation3D::soundSpeed(const Eigen::VectorXd& state) const {
  return positiveFinite(std::sqrt(mixtureGamma(state)*(pressure(state)/density(state))),"sound speed");
}
double PressureEquilibriumMulticomponentEulerEquation3D::totalEnthalpy(const Eigen::VectorXd& state) const {
  return positiveFinite((totalEnergy(state)+pressure(state))/density(state),"total enthalpy");
}
double PressureEquilibriumMulticomponentEulerEquation3D::normalVelocity(
    const Eigen::VectorXd& state,const Eigen::Vector3d& normal) const {
  normalLength(normal);const double value=velocity(state).dot(normal);
  if(!std::isfinite(value)) throw std::overflow_error("PressureEquilibriumEuler3D: normal velocity overflow.");
  return value;
}
Eigen::VectorXd PressureEquilibriumMulticomponentEulerEquation3D::normalFlux(
    const Eigen::VectorXd& state,const Eigen::Vector3d& normal) const {
  normalLength(normal);const double p=pressure(state),un=normalVelocity(state,normal);
  Eigen::VectorXd flux=un*state;
  flux.head<3>()+=p*normal;
  flux(kEnergyIndex)+=p*un;
  flux(thetaIndex())=0;
  finiteResult(flux,"normal flux");return flux;
}
Eigen::VectorXd PressureEquilibriumMulticomponentEulerEquation3D::fluxX(const Eigen::VectorXd& state) const { return normalFlux(state,Eigen::Vector3d::UnitX()); }
Eigen::VectorXd PressureEquilibriumMulticomponentEulerEquation3D::fluxY(const Eigen::VectorXd& state) const { return normalFlux(state,Eigen::Vector3d::UnitY()); }
Eigen::VectorXd PressureEquilibriumMulticomponentEulerEquation3D::fluxZ(const Eigen::VectorXd& state) const { return normalFlux(state,Eigen::Vector3d::UnitZ()); }
std::pair<double,double> PressureEquilibriumMulticomponentEulerEquation3D::waveSpeedBounds(
    const Eigen::VectorXd& left,const Eigen::VectorXd& right,const Eigen::Vector3d& normal) const {
  validateStateSize(left,"waveSpeedBounds left");validateStateSize(right,"waveSpeedBounds right");
  const double length=normalLength(normal);
  if(length==0) return {0,0};
  const double ul=normalVelocity(left,normal),ur=normalVelocity(right,normal);
  const double al=length*soundSpeed(left),ar=length*soundSpeed(right);
  const std::pair<double,double> speeds{std::min(ul-al,ur-ar),std::max(ul+al,ur+ar)};
  if(!std::isfinite(speeds.first) || !std::isfinite(speeds.second))
    throw std::overflow_error("PressureEquilibriumEuler3D: wave-speed bounds overflow.");
  return speeds;
}
double PressureEquilibriumMulticomponentEulerEquation3D::maxWaveSpeed(
    const Eigen::VectorXd& left,const Eigen::VectorXd& right,const Eigen::Vector3d& normal) const {
  const auto bounds=waveSpeedBounds(left,right,normal);
  return std::max(std::abs(bounds.first),std::abs(bounds.second));
}
Eigen::VectorXd PressureEquilibriumMulticomponentEulerEquation3D::nonconservativeVolumeProduct(
    const Eigen::VectorXd& state,const Eigen::VectorXd& dx,const Eigen::VectorXd& dy,
    const Eigen::VectorXd& dz) const {
  validateStateSize(state,"volume product state");theta(state);
  validateStateSize(dx,"volume derivative X");validateStateSize(dy,"volume derivative Y");
  validateStateSize(dz,"volume derivative Z");
  const Eigen::Vector3d gradTheta(dx(thetaIndex()),dy(thetaIndex()),dz(thetaIndex()));
  Eigen::VectorXd product=Eigen::VectorXd::Zero(numVars());
  product(thetaIndex())=velocity(state).dot(gradTheta);
  finiteResult(product,"nonconservative volume product");return product;
}
bool PressureEquilibriumMulticomponentEulerEquation3D::tryHLLCContactWaveSpeed(
    const Eigen::VectorXd& left,const Eigen::VectorXd& right,const Eigen::Vector3d& normal,
    double& contactSpeed) const {
  validateStateSize(left,"HLLC left");validateStateSize(right,"HLLC right");contactSpeed=0;
  const double length=normalLength(normal);
  if(length==0) return false;
  const Eigen::Vector3d unit=normal/length;
  const auto speeds=waveSpeedBounds(left,right,unit);
  const double ul=normalVelocity(left,unit),ur=normalVelocity(right,unit);
  const double massLeft=density(left)*(speeds.first-ul),massRight=density(right)*(speeds.second-ur);
  const double denominator=massLeft-massRight;
  const double scale=std::max(std::abs(massLeft),std::abs(massRight));
  if(!std::isfinite(denominator) || !(scale>0) ||
      std::abs(denominator)<=64*std::numeric_limits<double>::epsilon()*scale) return false;
  const double value=(pressure(right)-pressure(left)+massLeft*ul-massRight*ur)/denominator;
  if(!std::isfinite(value)) return false;
  contactSpeed=value;return true;
}
Eigen::VectorXd PressureEquilibriumMulticomponentEulerEquation3D::nonconservativeInterfaceFluctuation(
    const Eigen::VectorXd& left,const Eigen::VectorXd& right,const Eigen::Vector3d& normal) const {
  const double thetaLeft=theta(left),thetaRight=theta(right),length=normalLength(normal);
  const Eigen::Vector3d ul=velocity(left),ur=velocity(right);
  Eigen::VectorXd fluctuation=Eigen::VectorXd::Zero(numVars());
  if(length==0 || thetaLeft==thetaRight) return fluctuation;
  const Eigen::Vector3d unit=normal/length;
  double speed=(.5*ul+.5*ur).dot(unit);
  if(thetaInterfaceSpeed_==PressureEquilibriumThetaInterfaceSpeed3D::kHLLCContact) {
    double contact=0;
    if(tryHLLCContactWaveSpeed(left,right,unit,contact)) speed=contact;
  }
  const double upwind=speed<0 ? thetaRight:thetaLeft;
  fluctuation(thetaIndex())=length*speed*(upwind-thetaLeft);
  finiteResult(fluctuation,"interface fluctuation");return fluctuation;
}
bool PressureEquilibriumMulticomponentEulerEquation3D::isAdmissible(const Eigen::VectorXd& state,
    double partialFloor,double pressureFloor,double thetaFloor,double densityFloor) const noexcept {
  if(!std::isfinite(partialFloor) || !std::isfinite(pressureFloor) || !std::isfinite(thetaFloor) ||
      !std::isfinite(densityFloor) || partialFloor<0 || pressureFloor<=0 || thetaFloor<=0 ||
      densityFloor<0 || state.size()!=numVars() || !state.allFinite()) return false;
  if((state.segment(kFirstPartialDensityIndex,numComponents()).array()<partialFloor).any() ||
      state(thetaIndex())<thetaFloor) return false;
  try { return density(state)>=densityFloor && pressure(state)>=pressureFloor && temperature(state)>0; }
  catch(...) { return false; }
}

}  // namespace dgsem
