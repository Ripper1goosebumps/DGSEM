#pragma once

#include "dgsem3d.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace dgsem::examples::ns3d {

inline constexpr double viscousTGVPi3D=3.141592653589793238462643383279502884;

// Classical compressible viscous TGV used by Trixi's 3D NS examples.
// Reference length L0=1, domain [-pi,pi]^3. No analytic evolving solution.
// In particular, do NOT reuse the Shu/Euler p0=100 and -2/16 offset.
class ViscousTaylorGreen3D {
 public:
  ViscousTaylorGreen3D(double gamma=1.4,double reynolds=1600,double pr=.72,
                       double mach=.1,double rho=1,double speed=1)
      : equation_(gamma),diffusion_(equation_,viscosity(rho,speed,reynolds),pr),
        reynolds_(reynolds),mach_(mach),rho_(rho),speed_(speed) {
    if (!std::isfinite(mach) || mach<=0) throw std::invalid_argument("Viscous TGV: Mach parameter must be finite positive.");
    pressure_=rho*std::pow(speed/mach,2)/gamma;
    for (double value : {pressure_,rho*speed*speed,rho*speed*speed*speed,
                         diffusion_.thermalConductivity(),pressure_/rho})
      if (!std::isfinite(value) || value<=0) throw std::invalid_argument("Viscous TGV: invalid reference scale.");
    if (!(pressure_-.375*rho*speed*speed>0) || !std::isfinite(initialEnergyMean()))
      throw std::invalid_argument("Viscous TGV: initial pressure must be positive everywhere.");
  }
  const EulerEquation3D& equation() const noexcept { return equation_; }
  const CompressibleNavierStokesDiffusion3D& diffusion() const noexcept { return diffusion_; }
  double reynolds() const noexcept { return reynolds_; }
  double machParameter() const noexcept { return mach_; }
  double referenceDensity() const noexcept { return rho_; }
  double referenceSpeed() const noexcept { return speed_; }
  double referencePressure() const noexcept { return pressure_; }
  double energyScale() const { return rho_*speed_*speed_; }
  double rateScale() const { return rho_*speed_*speed_*speed_; }
  double initialKineticMean() const { return energyScale()/8; }
  double initialInternalMean() const { return pressure_/(equation_.gamma()-1); }
  double initialEnergyMean() const { return initialInternalMean()+initialKineticMean(); }
  double initialEnstrophyMean() const { return .375*energyScale(); } // density weighted
  double initialDissipationMean() const { return .75*diffusion_.dynamicViscosity()*speed_*speed_; }
  EulerState3D initialPrimitive(const Eigen::Vector3d& x) const {
    if (!x.allFinite()) throw std::invalid_argument("Viscous TGV: non-finite coordinate.");
    const double u=speed_*std::sin(x(0))*std::cos(x(1))*std::cos(x(2));
    const double v=-speed_*std::cos(x(0))*std::sin(x(1))*std::cos(x(2));
    const double p=pressure_+energyScale()/16*(std::cos(2*x(0))+std::cos(2*x(1)))*(std::cos(2*x(2))+2);
    return {rho_,u,v,0,p};
  }
  EulerState3D initialState(const Eigen::Vector3d& x) const {
    const auto p=initialPrimitive(x);
    return equation_.primitiveToConservative(p(0),p(1),p(2),p(3),p(4));
  }
  // Analytic gradient of W=(rho,u,v,w,T), ONLY at t=0. For reference tests,
  // never substitute these derivatives for evolved numerical gradients.
  Eigen::Matrix<double,5,3> initialGradient(const Eigen::Vector3d& x) const {
    if (!x.allFinite()) throw std::invalid_argument("Viscous TGV: non-finite coordinate.");
    const double sx=std::sin(x(0)),sy=std::sin(x(1)),sz=std::sin(x(2));
    const double cx=std::cos(x(0)),cy=std::cos(x(1)),cz=std::cos(x(2));
    Eigen::Matrix<double,5,3> g=Eigen::Matrix<double,5,3>::Zero();
    g(1,0)=speed_*cx*cy*cz; g(1,1)=-speed_*sx*sy*cz; g(1,2)=-speed_*sx*cy*sz;
    g(2,0)=speed_*sx*sy*cz; g(2,1)=-g(1,0); g(2,2)=speed_*cx*sy*sz;
    g(4,0)=-speed_*speed_/8*std::sin(2*x(0))*(std::cos(2*x(2))+2);
    g(4,1)=-speed_*speed_/8*std::sin(2*x(1))*(std::cos(2*x(2))+2);
    g(4,2)=-speed_*speed_/8*(std::cos(2*x(0))+std::cos(2*x(1)))*std::sin(2*x(2));
    return g;
  }
 private:
  static double viscosity(double rho,double speed,double reynolds) {
    for (double value : {rho,speed,reynolds})
      if (!std::isfinite(value) || value<=0) throw std::invalid_argument("Viscous TGV: rho0, U0 and Re must be finite positive.");
    const double mu=rho*speed/reynolds;
    if (!std::isfinite(mu) || mu<=0) throw std::invalid_argument("Viscous TGV: invalid derived viscosity.");
    return mu;
  }
  EulerEquation3D equation_;
  CompressibleNavierStokesDiffusion3D diffusion_;
  double reynolds_,mach_,rho_,speed_,pressure_=0;
};

inline Eigen::VectorXd viscousTGVNode3D(const Field3D& field,int q,int e) {
  Eigen::VectorXd result(field.numVars());
  for (int v=0; v<field.numVars(); ++v) result(v)=field.var(v)(q,e);
  return result;
}

struct ViscousTGVPoint3D {
  Eigen::Vector3d velocity=Eigen::Vector3d::Zero(),vorticity=Eigen::Vector3d::Zero();
  double rho=0,pressure=0,temperature=0,mach=0,kinetic=0,internal=0;
  double divergence=0,dissipation=0,pressureDilatation=0,heatFluxMagnitude=0,qCriterion=0;
};
inline ViscousTGVPoint3D viscousTGVPoint3D(const CompressibleNavierStokesDiffusion3D& model,
    const Eigen::VectorXd& u,const Eigen::VectorXd& wx,const Eigen::VectorXd& wy,const Eigen::VectorXd& wz) {
  const auto primitive=model.equation().conservativeToPrimitive(u);
  const auto w=model.gradientVariables(u);
  const auto fx=model.viscousFluxX(w,wx,wy,wz),fy=model.viscousFluxY(w,wx,wy,wz),fz=model.viscousFluxZ(w,wx,wy,wz);
  ViscousTGVPoint3D d;
  d.rho=primitive(0); d.pressure=primitive(4); d.temperature=w(4); d.velocity=primitive.segment<3>(1);
  d.mach=d.velocity.norm()/model.equation().soundSpeed(u);
  d.kinetic=.5*d.rho*d.velocity.squaredNorm(); d.internal=d.pressure/(model.equation().gamma()-1);
  Eigen::Matrix3d g;
  g.col(0)=wx.segment<3>(1); g.col(1)=wy.segment<3>(1); g.col(2)=wz.segment<3>(1);
  d.vorticity={g(2,1)-g(1,2),g(0,2)-g(2,0),g(1,0)-g(0,1)};
  d.divergence=g.trace(); d.pressureDilatation=d.pressure*d.divergence;
  d.dissipation=g.col(0).dot(fx.segment<3>(1))+g.col(1).dot(fy.segment<3>(1))+g.col(2).dot(fz.segment<3>(1));
  d.heatFluxMagnitude=model.thermalConductivity()*Eigen::Vector3d(wx(4),wy(4),wz(4)).norm();
  const Eigen::Matrix3d symmetric=.5*(g+g.transpose()),antisymmetric=.5*(g-g.transpose());
  d.qCriterion=.5*(antisymmetric.squaredNorm()-symmetric.squaredNorm());
  if (!d.vorticity.allFinite() || !std::isfinite(d.mach) || !std::isfinite(d.dissipation) ||
      !std::isfinite(d.pressureDilatation) || !std::isfinite(d.heatFluxMagnitude) || !std::isfinite(d.qCriterion))
    throw std::runtime_error("Non-finite viscous TGV point diagnostics.");
  return d;
}

struct ViscousTGVDiagnostics3D {
  std::array<double,5> totals{};
  double volume=0,kineticMean=0,internalMean=0,enstrophyMean=0,unweightedEnstrophyMean=0;
  double dissipationMean=0,pressureDilatationMean=0,kineticRateMean=0,totalEnergyRateMean=0;
  double divergenceRms=0,heatFluxRms=0,vorticityMax=0,speedMax=0,machMax=0;
  double rhoMin=std::numeric_limits<double>::infinity(),rhoMax=0,pMin=std::numeric_limits<double>::infinity(),pMax=0;
  double temperatureMin=std::numeric_limits<double>::infinity(),temperatureMax=0;
  double numericalDissipationEstimateMean() const { return pressureDilatationMean-dissipationMean-kineticRateMean; }
};

// All energies/rates use the DG LGL mass quadrature, not an independent
// overintegrated norm. BR1 gradients INCLUDE central face lifts and MPI traces.
// K_t is the nodal functional derivative applied to the COMPLETE NS RHS.
inline ViscousTGVDiagnostics3D analyzeViscousTGV3D(
    const DGHyperbolicParabolicOperator3D& spatial,const BR1ParabolicOperator3D& br1,
    const Field3D& state,double time,const StaticLocalMesh3D& local,const MPIInterfaceExchangeCache3D& exchange,
    ParabolicGradient3D* savedGradient=nullptr) {
  const auto comm=exchange.communicator();
  const auto& ref=spatial.reference();
  const auto& mesh=spatial.mesh();
  mpiCollectiveTry(comm,"viscous TGV analysis validation",[&] {
    validateAffineParabolicMesh3D(ref,mesh);
    if (spatial.hyperbolicOperator().hasSourceTerm()) throw std::invalid_argument("Viscous TGV must not have a source term.");
    for (const auto& face : br1.meshCache().boundaryFaces)
      if (face.boundaryName.rfind("mpi_",0)!=0) throw std::invalid_argument("Viscous TGV must be fully periodic.");
  });
  auto gradient=br1.computeGradientWithMPIInterfaceFaces(state,time,local,exchange);
  const auto rhs=spatial.computeRHSWithMPIInterfaceFaces(state,time,local,exchange);
  ViscousTGVDiagnostics3D d;
  mpiCollectiveTry(comm,"viscous TGV local diagnostics",[&] {
    for (int v=0; v<5; ++v) if (!rhs.var(v).allFinite()) throw std::runtime_error("Non-finite viscous TGV RHS.");
    const auto* model=dynamic_cast<const CompressibleNavierStokesDiffusion3D*>(&br1.diffusion());
    if (!model) throw std::invalid_argument("Viscous TGV requires the primitive-variable NS model.");
    for (int e=0; e<mesh.numElements(); ++e) {
      d.volume+=ref.weights().sum()*mesh.jacobians()(0,e);
      for (int q=0; q<ref.numNodes(); ++q) {
        const auto u=viscousTGVNode3D(state,q,e);
        const auto p=viscousTGVPoint3D(*model,u,viscousTGVNode3D(gradient.dWdx(),q,e),
            viscousTGVNode3D(gradient.dWdy(),q,e),viscousTGVNode3D(gradient.dWdz(),q,e));
        const double weight=ref.weights()(q)*mesh.jacobians()(q,e),omegaSquared=p.vorticity.squaredNorm();
        for (int v=0; v<5; ++v) d.totals[v]+=weight*u(v);
        d.kineticMean+=weight*p.kinetic; d.internalMean+=weight*p.internal;
        d.enstrophyMean+=weight*.5*p.rho*omegaSquared; d.unweightedEnstrophyMean+=weight*.5*omegaSquared;
        d.dissipationMean+=weight*p.dissipation; d.pressureDilatationMean+=weight*p.pressureDilatation;
        d.divergenceRms+=weight*p.divergence*p.divergence; d.heatFluxRms+=weight*p.heatFluxMagnitude*p.heatFluxMagnitude;
        const Eigen::Vector3d momentumRhs(rhs.var(1)(q,e),rhs.var(2)(q,e),rhs.var(3)(q,e));
        d.kineticRateMean+=weight*(p.velocity.dot(momentumRhs)-.5*p.velocity.squaredNorm()*rhs.var(0)(q,e));
        d.totalEnergyRateMean+=weight*rhs.var(4)(q,e);
        d.rhoMin=std::min(d.rhoMin,p.rho); d.rhoMax=std::max(d.rhoMax,p.rho);
        d.pMin=std::min(d.pMin,p.pressure); d.pMax=std::max(d.pMax,p.pressure);
        d.temperatureMin=std::min(d.temperatureMin,p.temperature); d.temperatureMax=std::max(d.temperatureMax,p.temperature);
        d.vorticityMax=std::max(d.vorticityMax,std::sqrt(omegaSquared));
        d.speedMax=std::max(d.speedMax,p.velocity.norm()); d.machMax=std::max(d.machMax,p.mach);
      }
    }
  });
  for (double& value : d.totals) value=mpiAllReduceSum(value,comm);
  d.volume=mpiAllReduceSum(d.volume,comm);
  if (!std::isfinite(d.volume) || d.volume<=0) throw std::runtime_error("Invalid viscous TGV volume.");
  for (double* value : {&d.kineticMean,&d.internalMean,&d.enstrophyMean,&d.unweightedEnstrophyMean,
      &d.dissipationMean,&d.pressureDilatationMean,&d.kineticRateMean,&d.totalEnergyRateMean,&d.divergenceRms,&d.heatFluxRms}) {
    *value=mpiAllReduceSum(*value,comm)/d.volume;
    if (!std::isfinite(*value)) throw std::runtime_error("Non-finite global viscous TGV diagnostic.");
  }
  d.divergenceRms=std::sqrt(d.divergenceRms); d.heatFluxRms=std::sqrt(d.heatFluxRms);
  for (double* value : {&d.rhoMax,&d.pMax,&d.temperatureMax,&d.vorticityMax,&d.speedMax,&d.machMax}) *value=mpiAllReduceMax(*value,comm);
  for (double* value : {&d.rhoMin,&d.pMin,&d.temperatureMin}) *value=mpiAllReduceMin(*value,comm);
  if (savedGradient) *savedGradient=std::move(gradient);
  return d;
}

}  // namespace dgsem::examples::ns3d
