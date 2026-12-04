#pragma once

#include "manufactured_solution_3d.hpp"
#include "curvilinear_mms_mesh_3d.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"

namespace dgsem::examples::ns3d {

// An analytic verification field constructed here, not a published flow case.
// Physical domain [0,1]^3; x,z periodic, y=0/1 stationary no-slip walls.
class WallManufacturedSolution3D {
 public:
  explicit WallManufacturedSolution3D(std::string thermal="isothermal",
      double gamma=1.4,double mu=.01,double pr=.72)
      : thermal_(std::move(thermal)),diffusion_(EulerEquation3D(gamma),mu,pr) {
    if (thermal_!="isothermal" && thermal_!="adiabatic")
      throw std::invalid_argument("Wall MMS thermal condition: isothermal or adiabatic.");
  }
  const EulerEquation3D& equation() const noexcept { return diffusion_.equation(); }
  const CompressibleNavierStokesDiffusion3D& diffusion() const noexcept { return diffusion_; }
  const std::string& thermal() const noexcept { return thermal_; }
  std::array<ScalarJet,5> jets(const Eigen::Vector3d& x,double time) const {
    const auto envelope=wave(0,1,{0,.5,0},0,x,time); // sin(pi*y)
    const auto modulation=wave(1,.25,{1,0,-1},.8,x,time,.4);
    const auto temperature=ScalarJet{1.0}+(thermal_=="isothermal" ? .08*envelope*modulation :
        .06*wave(0,1,{0,1,0},0,x,time,kPi/2)*modulation);
    return {{wave(2,.1,{1,.5,1},.5,x,time,.1),
        envelope*wave(.3,.06,{1,0,1},.7,x,time,.2),
        .08*envelope*wave(0,1,{1,0,-1},.9,x,time,.6),
        envelope*wave(-.1,.05,{-1,0,1},1.1,x,time,.3),temperature}};
  }
  EulerState3D primitive(const Eigen::Vector3d& x,double time) const {
    const auto w=jets(x,time);
    return {w[0].value,w[1].value,w[2].value,w[3].value,w[0].value*w[4].value};
  }
  EulerState3D conservative(const Eigen::Vector3d& x,double time) const {
    const auto p=primitive(x,time);
    return equation().primitiveToConservative(p(0),p(1),p(2),p(3),p(4));
  }
  Eigen::Matrix<double,5,3> gradient(const Eigen::Vector3d& x,double time) const {
    const auto w=jets(x,time); Eigen::Matrix<double,5,3> result;
    for (int v=0;v<5;++v) result.row(v)=w[v].gradient.transpose();
    return result;
  }
  Eigen::Matrix3d stress(const Eigen::Vector3d& x,double time) const {
    const Eigen::Matrix3d g=gradient(x,time).block<3,3>(1,0);
    return diffusion_.dynamicViscosity()*(g+g.transpose()-(2./3)*g.trace()*Eigen::Matrix3d::Identity());
  }
  double heatOut(const Eigen::Vector3d& x,const Eigen::Vector3d& normal,double time) const {
    return -diffusion_.thermalConductivity()*gradient(x,time).row(4).dot(normal);
  }
  EulerState3D source(const Eigen::Vector3d& x,double time) const {
    return navierStokesManufacturedSource3D(jets(x,time),diffusion_);
  }
  void boundaries(HyperbolicBoundaryRegistry3D& h,ParabolicBoundaryRegistry3D& p) const {
    for (const char* name:{"bottom","top"}) {
      h.registerBoundary(name,std::make_shared<SlipWallEulerBoundary3D>());
      if (thermal_=="isothermal") p.registerBoundary(name,
          std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(1.0));
      else p.registerBoundary(name,std::make_shared<NoSlipAdiabaticWallNavierStokesBoundary3D>());
    }
  }
 private:
  std::string thermal_;
  CompressibleNavierStokesDiffusion3D diffusion_;
};

inline Eigen::VectorXd wallMmsNode3D(const Field3D& state,int q,int e) {
  Eigen::VectorXd result(state.numVars());
  for (int v=0;v<state.numVars();++v) result(v)=state.var(v)(q,e);
  return result;
}
struct WallMmsDiagnostics3D {
  PrimitiveErrors error;
  std::array<double,5> total{},source{},rate{},netOut{},balance{};
  std::array<double,2> area{},heatOut{},exactHeatOut{};
  std::array<Eigen::Vector3d,2> traction{{Eigen::Vector3d::Zero(),Eigen::Vector3d::Zero()}};
  std::array<Eigen::Vector3d,2> exactTraction=traction;
  double heatRms=0,heatLinf=0,tractionRms=0,tractionLinf=0;
  double interiorWallSpeed=0,wallMassFlux=0,wallTemperatureError=0;
  double rhoMin=std::numeric_limits<double>::infinity(),rhoMax=0;
  double pMin=std::numeric_limits<double>::infinity(),pMax=0;
  double tMin=std::numeric_limits<double>::infinity(),tMax=0;
  double metricResidual=0,jacobianMin=0,jacobianMax=0;
};
inline WallMmsDiagnostics3D wallMmsDiagnostics3D(const DGHyperbolicParabolicOperator3D& spatial,
    const BR1ParabolicOperator3D& br1,const Field3D& state,const WallManufacturedSolution3D& exact,
    double time,const StaticLocalMesh3D& local,const MPIInterfaceExchangeCache3D& exchange) {
  const auto comm=exchange.communicator();
  const auto& ref=spatial.reference();const auto& mesh=spatial.mesh();
  const auto& h=spatial.hyperbolicOperator();
  const auto gradient=br1.computeGradientWithMPIInterfaceFaces(state,time,local,exchange);
  const auto rhs=spatial.computeRHSWithMPIInterfaceFaces(state,time,local,exchange);
  WallMmsDiagnostics3D d;
  mpiCollectiveTry(comm,"wall MMS error and wall analysis",[&] {
    d.error=errors(spatial,state,exact,time);
    const auto w=br1.computeGradientVariables(state);
    const auto source=h.evaluateSourceTerm(state,time);
    for (int e=0;e<state.numElements();++e) for (int q=0;q<ref.numNodes();++q) {
      const auto u=wallMmsNode3D(state,q,e); const auto p=exact.equation().conservativeToPrimitive(u);
      const double weight=ref.weights()(q)*mesh.jacobians()(q,e);
      for (int v=0;v<5;++v) {
        d.total[v]+=weight*u(v); d.source[v]+=weight*source.var(v)(q,e);d.rate[v]+=weight*rhs.var(v)(q,e);
      }
      d.rhoMin=std::min(d.rhoMin,p(0));d.rhoMax=std::max(d.rhoMax,p(0));
      d.pMin=std::min(d.pMin,p(4));d.pMax=std::max(d.pMax,p(4));
      d.tMin=std::min(d.tMin,p(4)/p(0));d.tMax=std::max(d.tMax,p(4)/p(0));
    }
    for (const auto& face:br1.meshCache().boundaryFaces) {
      if (face.boundaryName.rfind("mpi_",0)==0) continue;
      if (face.boundaryName!="bottom" && face.boundaryName!="top")
        throw std::runtime_error("Wall MMS expected only y walls and x/z periodic boundaries.");
      const int side=face.boundaryName=="bottom" ? 0:1;
      for (int a=0;a<ref.numFaceNodes();++a) {
        const int e=face.element,q=ref.faceNodeIndices()(face.localFace,a),row=face.localFace*ref.numFaceNodes()+a;
        ParabolicFaceGeometry3D pf;pf.boundaryName=face.boundaryName;pf.element=e;pf.localFace=face.localFace;pf.localNode=a;
        pf.coordinate={mesh.faceNodeX()(row,e),mesh.faceNodeY()(row,e),mesh.faceNodeZ()(row,e)};
        pf.outwardNormal={mesh.faceNormalsX()(row,e),mesh.faceNormalsY()(row,e),mesh.faceNormalsZ()(row,e)};
        pf.surfaceJacobian=mesh.faceJacobians()(row,e);
        HyperbolicFaceGeometry3D hf;hf.boundaryName=pf.boundaryName;hf.element=e;hf.localFace=pf.localFace;hf.localNode=a;
        hf.coordinate=pf.coordinate;hf.outwardNormal=pf.outwardNormal;hf.surfaceJacobian=pf.surfaceJacobian;
        const auto inside=wallMmsNode3D(w,q,e);
        const Eigen::VectorXd flux=br1.parabolicBoundary().normalViscousFlux(br1.diffusion(),pf,inside,
            wallMmsNode3D(gradient.dWdx(),q,e),wallMmsNode3D(gradient.dWdy(),q,e),wallMmsNode3D(gradient.dWdz(),q,e),time);
        const Eigen::VectorXd adv=h.hyperbolicBoundary().numericalFlux(h.equation(),h.numericalFlux(),hf,wallMmsNode3D(state,q,e),time);
        const double weight=ref.faceWeights()(a)*pf.surfaceJacobian,heat=-flux(4);
        const double exactHeat=exact.heatOut(pf.coordinate,pf.outwardNormal,time);
        const Eigen::Vector3d traction=flux.segment<3>(1),expected=exact.stress(pf.coordinate,time)*pf.outwardNormal;
        const double heatError=heat-exactHeat,tractionError=(traction-expected).norm();
        d.area[side]+=weight;d.heatOut[side]+=weight*heat;d.exactHeatOut[side]+=weight*exactHeat;
        d.traction[side]+=weight*traction;d.exactTraction[side]+=weight*expected;
        d.heatRms+=weight*heatError*heatError;d.heatLinf=std::max(d.heatLinf,std::abs(heatError));
        d.tractionRms+=weight*tractionError*tractionError;d.tractionLinf=std::max(d.tractionLinf,tractionError);
        d.interiorWallSpeed=std::max(d.interiorWallSpeed,inside.segment<3>(1).norm());
        d.wallTemperatureError=std::max(d.wallTemperatureError,std::abs(inside(4)-exact.jets(pf.coordinate,time)[4].value));
        d.wallMassFlux=std::max(d.wallMassFlux,std::abs(adv(0)));
        for (int v=0;v<5;++v) d.netOut[v]+=weight*(adv(v)-flux(v));
      }
    }
    d.metricResidual=maxDiscreteMetricIdentityResidual3D(ref,mesh);
    d.jacobianMin=mesh.jacobians().minCoeff();d.jacobianMax=mesh.jacobians().maxCoeff();
  });
  const double volume=d.error.volume;
  d.error.volume=mpiAllReduceSum(volume,comm);
  for (int v=0;v<5;++v) {
    d.error.rmsL2(v)=std::sqrt(mpiAllReduceSum(volume*d.error.rmsL2(v)*d.error.rmsL2(v),comm)/d.error.volume);
    d.error.linf(v)=mpiAllReduceMax(d.error.linf(v),comm);
    d.total[v]=mpiAllReduceSum(d.total[v],comm);d.source[v]=mpiAllReduceSum(d.source[v],comm);
    d.rate[v]=mpiAllReduceSum(d.rate[v],comm);d.netOut[v]=mpiAllReduceSum(d.netOut[v],comm);
    d.balance[v]=d.rate[v]+d.netOut[v]-d.source[v];
    if (!std::isfinite(d.error.rmsL2(v)) || !std::isfinite(d.balance[v])) throw std::runtime_error("Nonfinite wall MMS diagnostics.");
  }
  d.error.temperatureRmsL2=std::sqrt(mpiAllReduceSum(volume*d.error.temperatureRmsL2*d.error.temperatureRmsL2,comm)/d.error.volume);
  d.error.temperatureLinf=mpiAllReduceMax(d.error.temperatureLinf,comm);
  d.error.combinedRmsL2=std::sqrt(d.error.rmsL2.squaredNorm()/5.);
  for (int side=0;side<2;++side) {
    for (double* value:{&d.area[side],&d.heatOut[side],&d.exactHeatOut[side]})*value=mpiAllReduceSum(*value,comm);
    for (int v=0;v<3;++v) {
      d.traction[side](v)=mpiAllReduceSum(d.traction[side](v),comm);
      d.exactTraction[side](v)=mpiAllReduceSum(d.exactTraction[side](v),comm);
    }
  }
  const double area=d.area[0]+d.area[1];
  if (!(area>0) || !std::isfinite(area))throw std::runtime_error("Invalid wall MMS boundary area.");
  d.heatRms=std::sqrt(mpiAllReduceSum(d.heatRms,comm)/area);
  d.tractionRms=std::sqrt(mpiAllReduceSum(d.tractionRms,comm)/area);
  for (double* value:{&d.heatLinf,&d.tractionLinf,&d.interiorWallSpeed,&d.wallMassFlux,&d.wallTemperatureError,
      &d.rhoMax,&d.pMax,&d.tMax,&d.metricResidual,&d.jacobianMax})*value=mpiAllReduceMax(*value,comm);
  for (double* value:{&d.rhoMin,&d.pMin,&d.tMin,&d.jacobianMin})*value=mpiAllReduceMin(*value,comm);
  return d;
}
} // namespace dgsem::examples::ns3d
