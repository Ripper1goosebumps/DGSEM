#pragma once

#include "dgsem3d.hpp"
#include "tensor_analysis_3d.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace dgsem::examples::ns3d {

// Unforced full compressible NS equilibrium on [0,1]^3, R=1. The lower
// wall is stationary and the upper wall moves in x. Both are isothermal.
// Viscous heating is essential: constant T is not an unforced Couette state.
class CouetteFlow3D {
 public:
  CouetteFlow3D(double gamma=1.4, double mu=.01, double pr=.72,
                double pressure=1, double bottom=1, double top=1, double speed=1)
      : equation_(gamma), diffusion_(equation_,mu,pr), pressure_(pressure),
        bottom_(bottom), top_(top), speed_(speed) {
    for (double value : {pressure,bottom,top,mu})
      if (!std::isfinite(value) || value<=0)
        throw std::invalid_argument("Couette: pressure, wall temperatures and mu must be finite positive.");
    if (!std::isfinite(speed) || !std::isfinite(speed*speed))
      throw std::invalid_argument("Couette: invalid wall speed.");
    heating_=.5*(mu/diffusion_.thermalConductivity())*speed*speed;
    if (!std::isfinite(heating_) || !std::isfinite(temperature(.5)) ||
        !std::isfinite(shearStress()) || !std::isfinite(wallPower()) ||
        !std::isfinite(heatFluxY(0)) || !std::isfinite(heatFluxY(1)))
      throw std::invalid_argument("Couette: non-finite derived reference state.");
    for (double y : {0.,.5,1.}) {
      if (!(density(y)>0) || !std::isfinite(density(y)) || !conservative(y).allFinite())
        throw std::invalid_argument("Couette: invalid derived conservative state.");
    }
  }
  const EulerEquation3D& equation() const noexcept { return equation_; }
  const CompressibleNavierStokesDiffusion3D& diffusion() const noexcept { return diffusion_; }
  double pressure() const noexcept { return pressure_; }
  double bottomTemperature() const noexcept { return bottom_; }
  double topTemperature() const noexcept { return top_; }
  double wallSpeed() const noexcept { return speed_; }
  double heatingCoefficient() const noexcept { return heating_; }
  double temperature(double y) const { return (1-y)*bottom_+y*top_+heating_*y*(1-y); }
  double temperatureDerivative(double y) const { return top_-bottom_+heating_*(1-2*y); }
  double density(double y) const { return pressure_/temperature(y); }
  double velocityX(double y) const { return speed_*y; }
  double shearStress() const { return diffusion_.dynamicViscosity()*speed_; }
  double heatFluxY(double y) const { return -diffusion_.thermalConductivity()*temperatureDerivative(y); }
  double wallPower() const { return shearStress()*speed_; } // input, unit top-wall area
  double bottomHeatOut() const { return -heatFluxY(0); }
  double topHeatOut() const { return heatFluxY(1); }
  EulerState3D conservative(double y) const {
    return equation_.primitiveToConservative(density(y),velocityX(y),0,0,pressure_);
  }
 private:
  EulerEquation3D equation_;
  CompressibleNavierStokesDiffusion3D diffusion_;
  double pressure_,bottom_,top_,speed_,heating_=0;
};

inline Eigen::VectorXd couetteNode3D(const Field3D& field,int q,int e) {
  Eigen::VectorXd result(field.numVars());
  for (int v=0; v<field.numVars(); ++v) result(v)=field.var(v)(q,e);
  return result;
}

// tau:grad(u), using the full three-dimensional constitutive tensor, not
// merely mu*(du/dy)^2. Useful even when the numerical state is not steady.
inline double couetteDissipation3D(const CompressibleNavierStokesDiffusion3D& model,
    const Eigen::VectorXd& w,const Eigen::VectorXd& wx,const Eigen::VectorXd& wy,
    const Eigen::VectorXd& wz) {
  return wx.segment<3>(1).dot(model.viscousFluxX(w,wx,wy,wz).segment<3>(1))+
         wy.segment<3>(1).dot(model.viscousFluxY(w,wx,wy,wz).segment<3>(1))+
         wz.segment<3>(1).dot(model.viscousFluxZ(w,wx,wy,wz).segment<3>(1));
}

struct CouetteDiagnostics3D {
  double velocityL2=0,velocityLinf=0,temperatureL2=0,temperatureLinf=0,densityL2=0,densityLinf=0;
  double mass=0,momentumX=0,energy=0,volume=0,dissipation=0;
  double rhoMin=std::numeric_limits<double>::infinity(),rhoMax=0;
  double temperatureMin=std::numeric_limits<double>::infinity(),temperatureMax=0;
  double pressureMin=std::numeric_limits<double>::infinity(),pressureMax=0,pressureError=0;
  double transverseSpeed=0,stateDrift=0,rhsLinf=0;
  // Tractions are viscous forces ON the fluid, heat is positive OUTWARD,
  // mechanical wall power is positive INTO the fluid. All are integrated.
  double bottomTractionX=0,topTractionX=0,bottomHeatOut=0,topHeatOut=0;
  double bottomPowerIn=0,topPowerIn=0,bottomArea=0,topArea=0;
  double momentumXRate=0,energyRate=0;
};

inline CouetteDiagnostics3D couetteDiagnostics3D(
    const DGHyperbolicParabolicOperator3D& spatial,const BR1ParabolicOperator3D& br1,
    const Field3D& state,const Field3D& initial,const CouetteFlow3D& exact,double time,
    const StaticLocalMesh3D& local,const MPIInterfaceExchangeCache3D& exchange,
    ParabolicGradient3D* savedGradient=nullptr) {
  const auto comm=exchange.communicator();
  const auto& ref=spatial.reference();
  const auto& mesh=spatial.mesh();
  CouetteDiagnostics3D d;
  Field3D w;
  mpiCollectiveTry(comm,"Couette local state analysis",[&] {
    validateAffineParabolicMesh3D(ref,mesh); // this independent benchmark is Cartesian
    state.assertCompatible(initial,"Couette initial-state comparison");
    w=br1.computeGradientVariables(state);
    const OrthonormalLegendre3D analysis(2*ref.degree()+3);
    const auto& line=ref.lineReference();
    const Eigen::MatrixXd inverse=line.vandermonde().colPivHouseholderQr().solve(
        Eigen::MatrixXd::Identity(line.numNodes(),line.numNodes()));
    Eigen::MatrixXd p(analysis.numNodes1D(),ref.numNodes1D());
    for (int q=0; q<p.rows(); ++q) p.row(q)=line.evalBasis(analysis.nodes1D()(q)).transpose()*inverse;
    for (int v=0; v<5; ++v) d.stateDrift=std::max(d.stateDrift,(state.var(v)-initial.var(v)).cwiseAbs().maxCoeff());
    for (int e=0; e<mesh.numElements(); ++e) {
      const auto y=interpolate(mesh.y().col(e),p);
      std::array<Eigen::VectorXd,5> values;
      for (int v=0; v<5; ++v) values[v]=interpolate(w.var(v).col(e),p);
      d.volume+=analysis.weights().sum()*mesh.jacobians()(0,e);
      for (int q=0; q<analysis.numNodes(); ++q) {
        const double weight=analysis.weights()(q)*mesh.jacobians()(0,e);
        const double du=values[1](q)-exact.velocityX(y(q));
        const double velocitySquared=du*du+values[2](q)*values[2](q)+values[3](q)*values[3](q);
        const double tError=values[4](q)-exact.temperature(y(q)),rError=values[0](q)-exact.density(y(q));
        if (!std::isfinite(velocitySquared) || !std::isfinite(tError) || !std::isfinite(rError))
          throw std::runtime_error("Non-finite Couette error.");
        d.velocityL2+=weight*velocitySquared; d.velocityLinf=std::max(d.velocityLinf,std::sqrt(velocitySquared));
        d.temperatureL2+=weight*tError*tError; d.temperatureLinf=std::max(d.temperatureLinf,std::abs(tError));
        d.densityL2+=weight*rError*rError; d.densityLinf=std::max(d.densityLinf,std::abs(rError));
      }
      for (int q=0; q<ref.numNodes(); ++q) {
        const auto u=couetteNode3D(state,q,e);
        const auto primitive=exact.equation().conservativeToPrimitive(u);
        const double weight=ref.weights()(q)*mesh.jacobians()(q,e),t=w.var(4)(q,e);
        d.mass+=weight*u(0); d.momentumX+=weight*u(1); d.energy+=weight*u(4);
        d.rhoMin=std::min(d.rhoMin,primitive(0)); d.rhoMax=std::max(d.rhoMax,primitive(0));
        d.pressureMin=std::min(d.pressureMin,primitive(4)); d.pressureMax=std::max(d.pressureMax,primitive(4));
        d.pressureError=std::max(d.pressureError,std::abs(primitive(4)-exact.pressure()));
        d.temperatureMin=std::min(d.temperatureMin,t); d.temperatureMax=std::max(d.temperatureMax,t);
        d.transverseSpeed=std::max(d.transverseSpeed,primitive.segment<2>(2).norm());
      }
    }
  });
  auto gradient=br1.computeGradientWithMPIInterfaceFaces(state,time,local,exchange);
  const auto rhs=spatial.computeRHSWithMPIInterfaceFaces(state,time,local,exchange);
  mpiCollectiveTry(comm,"Couette wall work/heat analysis",[&] {
    for (int v=0; v<5; ++v) {
      if (!rhs.var(v).allFinite()) throw std::runtime_error("Non-finite Couette RHS.");
      d.rhsLinf=std::max(d.rhsLinf,rhs.var(v).cwiseAbs().maxCoeff());
    }
    for (int e=0; e<mesh.numElements(); ++e) for (int q=0; q<ref.numNodes(); ++q) {
      const double weight=ref.weights()(q)*mesh.jacobians()(q,e);
      d.energyRate+=weight*rhs.var(4)(q,e); d.momentumXRate+=weight*rhs.var(1)(q,e);
      d.dissipation+=weight*couetteDissipation3D(exact.diffusion(),couetteNode3D(w,q,e),
          couetteNode3D(gradient.dWdx(),q,e),couetteNode3D(gradient.dWdy(),q,e),couetteNode3D(gradient.dWdz(),q,e));
    }
    for (const auto& face : br1.meshCache().boundaryFaces) {
      if (face.boundaryName.rfind("mpi_",0)==0) continue;
      const bool bottom=face.boundaryName=="bottom";
      if (!bottom && face.boundaryName!="top") throw std::invalid_argument("Unexpected Couette physical face.");
      for (int a=0; a<ref.numFaceNodes(); ++a) {
        const int q=ref.faceNodeIndices()(face.localFace,a),row=face.localFace*ref.numFaceNodes()+a,e=face.element;
        ParabolicFaceGeometry3D g;
        g.boundaryName=face.boundaryName; g.element=e; g.localFace=face.localFace; g.localNode=a;
        g.coordinate={mesh.faceNodeX()(row,e),mesh.faceNodeY()(row,e),mesh.faceNodeZ()(row,e)};
        g.outwardNormal={mesh.faceNormalsX()(row,e),mesh.faceNormalsY()(row,e),mesh.faceNormalsZ()(row,e)};
        g.surfaceJacobian=mesh.faceJacobians()(row,e);
        const auto flux=br1.parabolicBoundary().normalViscousFlux(br1.diffusion(),g,couetteNode3D(w,q,e),
            couetteNode3D(gradient.dWdx(),q,e),couetteNode3D(gradient.dWdy(),q,e),
            couetteNode3D(gradient.dWdz(),q,e),time);
        const double area=ref.faceWeights()(a)*g.surfaceJacobian;
        const double power=(bottom ? 0 : exact.wallSpeed())*flux(1);
        // Fv_E.n = u_wall.(tau n) - q_out. Do NOT call -Fv_E.n
        // the heat flux on a moving wall: it includes mechanical work.
        if (bottom) {
          d.bottomArea+=area; d.bottomTractionX+=area*flux(1);
          d.bottomPowerIn+=area*power; d.bottomHeatOut+=area*(power-flux(4));
        } else {
          d.topArea+=area; d.topTractionX+=area*flux(1);
          d.topPowerIn+=area*power; d.topHeatOut+=area*(power-flux(4));
        }
      }
    }
  });
  for (double* value : {&d.volume,&d.velocityL2,&d.temperatureL2,&d.densityL2,&d.mass,&d.momentumX,&d.energy,
      &d.dissipation,&d.bottomTractionX,&d.topTractionX,&d.bottomHeatOut,&d.topHeatOut,
      &d.bottomPowerIn,&d.topPowerIn,&d.bottomArea,&d.topArea,&d.energyRate,&d.momentumXRate})
    *value=mpiAllReduceSum(*value,comm);
  for (double* value : {&d.velocityLinf,&d.temperatureLinf,&d.densityLinf,&d.rhoMax,&d.temperatureMax,
      &d.pressureMax,&d.pressureError,&d.transverseSpeed,&d.stateDrift,&d.rhsLinf}) *value=mpiAllReduceMax(*value,comm);
  for (double* value : {&d.rhoMin,&d.temperatureMin,&d.pressureMin}) *value=mpiAllReduceMin(*value,comm);
  if (!std::isfinite(d.volume) || d.volume<=0 || !(d.bottomArea>0) || !(d.topArea>0))
    throw std::runtime_error("Invalid Couette analysis volume/wall area.");
  d.velocityL2=std::sqrt(d.velocityL2/d.volume); d.temperatureL2=std::sqrt(d.temperatureL2/d.volume);
  d.densityL2=std::sqrt(d.densityL2/d.volume);
  if (savedGradient) *savedGradient=std::move(gradient);
  return d;
}

}  // namespace dgsem::examples::ns3d
