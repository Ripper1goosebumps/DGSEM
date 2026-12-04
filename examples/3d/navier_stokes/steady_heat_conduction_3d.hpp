#pragma once

#include "dgsem3d.hpp"
#include "tensor_analysis_3d.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"

#include <array>
#include <algorithm>
#include <cmath>
#include <limits>

namespace dgsem::examples::ns3d {

// Exact, unforced, full compressible NS equilibrium on [0,1]^3, R=1.
// Walls y=0/1 are stationary isothermal; x,z are periodic. No manufactured
// source and no assumption of constant density at nonconstant temperature.
class SteadyHeatConduction3D {
 public:
  SteadyHeatConduction3D(double gamma=1.4,double mu=.01,double pr=.72,
                        double pressure=1,double bottom=1,double top=2)
      : equation_(gamma),diffusion_(equation_,mu,pr),pressure_(pressure),bottom_(bottom),top_(top) {
    for (double value : {pressure,bottom,top})
      if (!std::isfinite(value) || value<=0)
        throw std::invalid_argument("Steady conduction: pressure and wall temperatures must be finite positive.");
    if (!std::isfinite(mass()) || !(mass()>0) || !std::isfinite(energy()) ||
        !std::isfinite(heatFluxY()) || !std::isfinite(density(0)) || !std::isfinite(density(1)))
      throw std::invalid_argument("Steady conduction: non-finite derived reference state.");
  }
  const EulerEquation3D& equation() const noexcept { return equation_; }
  const CompressibleNavierStokesDiffusion3D& diffusion() const noexcept { return diffusion_; }
  double temperature(double y) const { return (1-y)*bottom_+y*top_; }
  double density(double y) const { return pressure_/temperature(y); }
  double pressure() const noexcept { return pressure_; }
  double bottomTemperature() const noexcept { return bottom_; }
  double topTemperature() const noexcept { return top_; }
  double heatFluxY() const { return -diffusion_.thermalConductivity()*(top_-bottom_); }
  double mass() const {
    const double delta=top_-bottom_;
    if (delta==0) return pressure_/bottom_;
    const double logarithm=std::abs(delta/bottom_)<.1 ? std::log1p(delta/bottom_) : std::log(top_)-std::log(bottom_);
    return pressure_*(logarithm/delta);
  }
  double energy() const { return pressure_/(equation_.gamma()-1); }
  EulerState3D conservative(double y) const {
    return equation_.primitiveToConservative(density(y),0,0,0,pressure_);
  }
 private:
  EulerEquation3D equation_;
  CompressibleNavierStokesDiffusion3D diffusion_;
  double pressure_,bottom_,top_;
};

struct ConductionDiagnostics3D {
  double temperatureL2=0,temperatureLinf=0,densityL2=0,densityLinf=0;
  double mass=0,energy=0,rhoMin=std::numeric_limits<double>::infinity(),rhoMax=0;
  double temperatureMin=std::numeric_limits<double>::infinity(),temperatureMax=0;
  double pressureMin=std::numeric_limits<double>::infinity(),pressureMax=0;
  double maxSpeed=0,stateDrift=0,rhsLinf=0,volume=0;
  // Physical heat flowing OUT of the domain, surface-integrated; walls have area 1.
  double bottomHeatOut=0,topHeatOut=0,bottomArea=0,topArea=0,energyRate=0;
};

inline Eigen::VectorXd conductionNode3D(const Field3D& state,int q,int e) {
  Eigen::VectorXd u(state.numVars());
  for (int v=0; v<state.numVars(); ++v) u(v)=state.var(v)(q,e);
  return u;
}

// Nodal primitive polynomial analysis, deliberately NOT interpolate U then
// convert. T is the native BR1 gradient variable: linear equilibrium T must
// not acquire a spurious error from re-interpolating rational density.
// Density L2 includes its initial interpolation error, not just evolution error.
inline ConductionDiagnostics3D conductionDiagnostics3D(
    const DGHyperbolicParabolicOperator3D& spatial,const BR1ParabolicOperator3D& br1,
    const Field3D& state,const Field3D& initial,const SteadyHeatConduction3D& exact,double time,
    const StaticLocalMesh3D& local,const MPIInterfaceExchangeCache3D& exchange,
    ParabolicGradient3D* savedGradient=nullptr) {
  const auto comm=exchange.communicator();
  const auto& ref=spatial.reference();
  const auto& mesh=spatial.mesh();
  ConductionDiagnostics3D d;
  Field3D w;
  mpiCollectiveTry(comm,"conduction local state analysis",[&] {
    validateAffineParabolicMesh3D(ref,mesh); // this benchmark intentionally uses Cartesian cells
    state.assertCompatible(initial,"conduction initial-state comparison");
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
      const auto temperature=interpolate(w.var(4).col(e),p),rho=interpolate(w.var(0).col(e),p);
      // Sum the quadrature volume per element, avoiding a long accumulation
      // of O(K^3*(2N+4)^3) tiny weights in the normalization.
      d.volume+=analysis.weights().sum()*mesh.jacobians()(0,e);
      for (int q=0; q<analysis.numNodes(); ++q) {
        const double weight=analysis.weights()(q)*mesh.jacobians()(0,e);
        const double tError=temperature(q)-exact.temperature(y(q)),rError=rho(q)-exact.density(y(q));
        if (!std::isfinite(tError) || !std::isfinite(rError)) throw std::runtime_error("Non-finite conduction error.");
        d.temperatureL2+=weight*tError*tError; d.densityL2+=weight*rError*rError;
        d.temperatureLinf=std::max(d.temperatureLinf,std::abs(tError)); d.densityLinf=std::max(d.densityLinf,std::abs(rError));
      }
      for (int q=0; q<ref.numNodes(); ++q) {
        const auto u=conductionNode3D(state,q,e);
        const auto primitive=exact.equation().conservativeToPrimitive(u);
        const double weight=ref.weights()(q)*mesh.jacobians()(q,e),t=w.var(4)(q,e);
        d.mass+=weight*primitive(0); d.energy+=weight*u(4);
        d.rhoMin=std::min(d.rhoMin,primitive(0)); d.rhoMax=std::max(d.rhoMax,primitive(0));
        d.pressureMin=std::min(d.pressureMin,primitive(4)); d.pressureMax=std::max(d.pressureMax,primitive(4));
        d.temperatureMin=std::min(d.temperatureMin,t); d.temperatureMax=std::max(d.temperatureMax,t);
        d.maxSpeed=std::max(d.maxSpeed,primitive.segment<3>(1).norm());
      }
    }
  });
  auto gradient=br1.computeGradientWithMPIInterfaceFaces(state,time,local,exchange);
  const auto rhs=spatial.computeRHSWithMPIInterfaceFaces(state,time,local,exchange);
  mpiCollectiveTry(comm,"conduction local wall heat analysis",[&] {
    for (int v=0; v<5; ++v) {
      if (!rhs.var(v).allFinite()) throw std::runtime_error("Non-finite conduction RHS.");
      d.rhsLinf=std::max(d.rhsLinf,rhs.var(v).cwiseAbs().maxCoeff());
    }
    for (int e=0; e<mesh.numElements(); ++e)
      d.energyRate+=(ref.weights().array()*mesh.jacobians().col(e).array()*rhs.var(4).col(e).array()).sum();
    for (const auto& face : br1.meshCache().boundaryFaces) {
      if (face.boundaryName.rfind("mpi_",0)==0) continue;
      if (face.boundaryName!="bottom" && face.boundaryName!="top")
        throw std::invalid_argument("Unexpected physical face in periodic conduction channel.");
      for (int a=0; a<ref.numFaceNodes(); ++a) {
        const int q=ref.faceNodeIndices()(face.localFace,a),row=face.localFace*ref.numFaceNodes()+a,e=face.element;
        ParabolicFaceGeometry3D g;
        g.boundaryName=face.boundaryName; g.element=e; g.localFace=face.localFace; g.localNode=a;
        g.coordinate={mesh.faceNodeX()(row,e),mesh.faceNodeY()(row,e),mesh.faceNodeZ()(row,e)};
        g.outwardNormal={mesh.faceNormalsX()(row,e),mesh.faceNormalsY()(row,e),mesh.faceNormalsZ()(row,e)};
        g.surfaceJacobian=mesh.faceJacobians()(row,e);
        const auto flux=br1.parabolicBoundary().normalViscousFlux(br1.diffusion(),g,conductionNode3D(w,q,e),
            conductionNode3D(gradient.dWdx(),q,e),conductionNode3D(gradient.dWdy(),q,e),
            conductionNode3D(gradient.dWdz(),q,e),time);
        const double area=ref.faceWeights()(a)*g.surfaceJacobian;
        // Static wall: mechanical work is zero, so q_out=-Fv_energy.n.
        if (g.boundaryName=="bottom") { d.bottomHeatOut-=area*flux(4); d.bottomArea+=area; }
        else { d.topHeatOut-=area*flux(4); d.topArea+=area; }
      }
    }
  });
  for (double* value : {&d.volume,&d.temperatureL2,&d.densityL2,&d.mass,&d.energy,&d.bottomHeatOut,
                       &d.topHeatOut,&d.bottomArea,&d.topArea,&d.energyRate}) *value=mpiAllReduceSum(*value,comm);
  for (double* value : {&d.temperatureLinf,&d.densityLinf,&d.rhoMax,&d.temperatureMax,&d.pressureMax,
                       &d.maxSpeed,&d.stateDrift,&d.rhsLinf}) *value=mpiAllReduceMax(*value,comm);
  for (double* value : {&d.rhoMin,&d.temperatureMin,&d.pressureMin}) *value=mpiAllReduceMin(*value,comm);
  if (!std::isfinite(d.volume) || d.volume<=0 || !(d.bottomArea>0) || !(d.topArea>0))
    throw std::runtime_error("Invalid conduction integration volume/wall area.");
  d.temperatureL2=std::sqrt(d.temperatureL2/d.volume); d.densityL2=std::sqrt(d.densityL2/d.volume);
  if (savedGradient) *savedGradient=std::move(gradient);
  return d;
}

}  // namespace dgsem::examples::ns3d
