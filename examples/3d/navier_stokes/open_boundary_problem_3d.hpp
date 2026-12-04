#pragma once
#include "manufactured_solution_3d.hpp"
#include "poiseuille_flow_3d.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"

namespace dgsem::examples::ns3d {

inline EulerPrimitiveState3D primitiveData3D(const EulerState3D& p) { return {p(0),p(1),p(2),p(3),p(4)}; }
inline Eigen::VectorXd openNode3D(const Field3D& u,int q,int e) {
  Eigen::VectorXd v(u.numVars()); for (int n=0;n<u.numVars();++n) v(n)=u.var(n)(q,e); return v;
}
struct OpenBoundaryProblem3D {
  std::string kind="channel",outlet="farfield";
  double gamma=1.4,mu=.01,pr=.72,force=.02,amplitude=1e-5;
  EulerEquation3D equation() const { return EulerEquation3D(gamma); }
  CompressibleNavierStokesDiffusion3D diffusion() const { return {equation(),mu,pr}; }
  PoiseuilleFlow3D channel() const { return {gamma,mu,pr,1,1,1,force}; }
  ManufacturedSolution3D mms() const { return {gamma,mu,pr}; }
  EulerPrimitiveState3D background() const { return kind=="pulse" ? EulerPrimitiveState3D{1,.3,0,0,1} : EulerPrimitiveState3D{1,.3,.1,-.05,1}; }
  CartesianPeriodicFaces3D periodicity() const {
    if (kind=="channel") return {false,false,true};
    if (kind=="pulse") return {false,true,true};
    return {};
  }
  bool hasExact() const { return kind!="pulse"; }
  double pulseExitTime() const { return (1-.25+3*.05)/(.3+std::sqrt(gamma)); }
  EulerState3D exactPrimitive(const Eigen::Vector3d& x,double t) const {
    if (kind=="mms") return mms().primitive(x,t);
    if (kind=="channel") return equation().conservativeToPrimitive(channel().conservative(x(1)));
    const auto p=background(); return {p.density,p.velocityX,p.velocityY,p.velocityZ,p.pressure};
  }
  EulerState3D initial(const Eigen::Vector3d& x) const {
    auto p=exactPrimitive(x,0);
    if (kind=="pulse") {
      const double dp=amplitude*std::exp(-std::pow((x(0)-.25)/.05,2)),c=std::sqrt(gamma);
      p(0)+=dp/(c*c); p(1)+=dp/c; p(4)+=dp;
    }
    return equation().primitiveToConservative(p(0),p(1),p(2),p(3),p(4));
  }
  SourceTermFunction3D source() const {
    if (kind=="channel") return [*this](const HyperbolicEquation3D&,const Eigen::VectorXd& u,const Eigen::Vector3d&,double) { return channel().source(u); };
    if (kind=="mms") return [*this](const HyperbolicEquation3D&,const Eigen::VectorXd&,const Eigen::Vector3d& x,double t) { return mms().source(x,t); };
    return {};
  }
  void boundaries(HyperbolicBoundaryRegistry3D& h,ParabolicBoundaryRegistry3D& p,
      ViscousOpenBoundaryTreatment3D treatment=ViscousOpenBoundaryTreatment3D::kExtrapolate) const {
    if (kind=="channel") {
      makeSubsonicInflowNavierStokesBoundary3D([*this](const Eigen::Vector3d& x,double t) { return primitiveData3D(exactPrimitive(x,t)); }).registerBoundary("left",h,p);
      makePressureOutflowNavierStokesBoundary3D(1,[*this](const Eigen::Vector3d& x,double t) {
        auto p=primitiveData3D(exactPrimitive(x,t)); p.velocityX=-std::abs(p.velocityX); return p;
      },treatment).registerBoundary("right",h,p);
      for (const char* name : {"bottom","top"}) {
        h.registerBoundary(name,std::make_shared<SlipWallEulerBoundary3D>());
        p.registerBoundary(name,std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(1));
      }
    } else if (kind=="pulse") {
      makeCharacteristicFarfieldNavierStokesBoundary3D(background(),treatment).registerBoundary("left",h,p);
      const auto right=outlet=="farfield" ? makeCharacteristicFarfieldNavierStokesBoundary3D(background(),treatment) : makePressureOutflowNavierStokesBoundary3D(1,{},treatment);
      right.registerBoundary("right",h,p);
    } else for (const char* name : {"left","right","bottom","top","back","front"}) {
      const auto pair=kind=="mms" ? makeDirichletNavierStokesBoundary3D([*this](const Eigen::Vector3d& x,double t) { return primitiveData3D(exactPrimitive(x,t)); }) :
          makeCharacteristicFarfieldNavierStokesBoundary3D(background(),treatment);
      pair.registerBoundary(name,h,p);
    }
  }
};

struct OpenBoundaryDiagnostics3D {
  EulerState3D l2=EulerState3D::Zero(),linf=EulerState3D::Zero(); // rho,u,v,w,T; volume normalized
  std::array<double,5> total{},source{},netOut{},rate{},balance{};
  double volume=0,analysisVolume=0,combined=0,pressureError=0,stateDrift=0,rhsMax=0;
  double rhoMin=std::numeric_limits<double>::infinity(),rhoMax=0,pMin=std::numeric_limits<double>::infinity(),pMax=0;
  double temperatureMin=std::numeric_limits<double>::infinity(),temperatureMax=0;
  double pressurePerturbationRms=0,incomingAcousticMax=0,outgoingAcousticMax=0;
};
inline OpenBoundaryDiagnostics3D analyzeOpenBoundary3D(const DGHyperbolicParabolicOperator3D& spatial,
    const BR1ParabolicOperator3D& br1,const Field3D& state,const Field3D& initial,const OpenBoundaryProblem3D& problem,
    double time,const StaticLocalMesh3D& local,const MPIInterfaceExchangeCache3D& exchange) {
  const auto comm=exchange.communicator(); const auto& ref=spatial.reference(); const auto& mesh=spatial.mesh();
  const auto& h=spatial.hyperbolicOperator();
  const auto gradient=br1.computeGradientWithMPIInterfaceFaces(state,time,local,exchange);
  const auto rhs=spatial.computeRHSWithMPIInterfaceFaces(state,time,local,exchange);
  OpenBoundaryDiagnostics3D d;
  mpiCollectiveTry(comm,"NS3D open boundary analysis",[&] {
    state.assertCompatible(initial,"open initial state");
    const auto w=br1.computeGradientVariables(state);
    const auto source=h.hasSourceTerm() ? h.evaluateSourceTerm(state,time) : Field3D::zerosLike(state);
    for (int v=0;v<5;++v) {
      if (!rhs.var(v).allFinite()) throw std::runtime_error("Nonfinite open-boundary RHS.");
      d.rhsMax=std::max(d.rhsMax,rhs.var(v).cwiseAbs().maxCoeff());
      d.stateDrift=std::max(d.stateDrift,(state.var(v)-initial.var(v)).cwiseAbs().maxCoeff());
    }
    const OrthonormalLegendre3D analysis(2*ref.degree()+3);
    const auto& line=ref.lineReference();
    const Eigen::MatrixXd inv=line.vandermonde().colPivHouseholderQr().solve(Eigen::MatrixXd::Identity(line.numNodes(),line.numNodes()));
    Eigen::MatrixXd p(analysis.numNodes1D(),ref.numNodes1D());
    for (int q=0;q<p.rows();++q) p.row(q)=line.evalBasis(analysis.nodes1D()(q)).transpose()*inv;
    for (int e=0;e<state.numElements();++e) {
      // LGL integral for the actual semidiscrete balance, valid on curved cells.
      for (int q=0;q<ref.numNodes();++q) {
        const auto u=openNode3D(state,q,e);
        const auto prim=problem.equation().conservativeToPrimitive(u);
        const double weight=ref.weights()(q)*mesh.jacobians()(q,e),temp=w.var(4)(q,e),dp=prim(4)-1;
        d.volume+=weight;
        for (int v=0;v<5;++v) { d.total[v]+=weight*u(v); d.source[v]+=weight*source.var(v)(q,e); d.rate[v]+=weight*rhs.var(v)(q,e); }
        d.rhoMin=std::min(d.rhoMin,prim(0)); d.rhoMax=std::max(d.rhoMax,prim(0));
        d.pMin=std::min(d.pMin,prim(4)); d.pMax=std::max(d.pMax,prim(4));
        d.temperatureMin=std::min(d.temperatureMin,temp); d.temperatureMax=std::max(d.temperatureMax,temp);
        d.pressurePerturbationRms+=weight*dp*dp;
        if (problem.kind=="pulse") {
          const double du=prim(1)-.3,c=std::sqrt(problem.gamma);
          d.incomingAcousticMax=std::max(d.incomingAcousticMax,.5*std::abs(dp-c*du));
          d.outgoingAcousticMax=std::max(d.outgoingAcousticMax,.5*std::abs(dp+c*du));
        }
        if (problem.hasExact()) d.pressureError=std::max(d.pressureError,std::abs(prim(4)-problem.exactPrimitive({mesh.x()(q,e),mesh.y()(q,e),mesh.z()(q,e)},time)(4)));
      }
      if (problem.hasExact()) {
        const auto x=interpolate(mesh.x().col(e),p),y=interpolate(mesh.y().col(e),p),z=interpolate(mesh.z().col(e),p);
        std::array<Eigen::VectorXd,5> values;
        for (int v=0;v<5;++v) values[v]=interpolate(w.var(v).col(e),p);
        const Eigen::MatrixXd* derivatives[]={&mesh.xr(),&mesh.xs(),&mesh.xt(),&mesh.yr(),&mesh.ys(),&mesh.yt(),&mesh.zr(),&mesh.zs(),&mesh.zt()};
        std::array<Eigen::VectorXd,9> g;
        for (int a=0;a<9;++a) g[a]=interpolate(derivatives[a]->col(e),p);
        for (int q=0;q<analysis.numNodes();++q) {
          Eigen::Matrix3d derivative; derivative<<g[0](q),g[1](q),g[2](q),g[3](q),g[4](q),g[5](q),g[6](q),g[7](q),g[8](q);
          const double jacobian=derivative.determinant();
          if (!(jacobian>0) || !std::isfinite(jacobian)) throw std::runtime_error("Invalid open-boundary analysis geometry.");
          d.analysisVolume+=analysis.weights()(q)*jacobian;
          auto exact=problem.exactPrimitive({x(q),y(q),z(q)},time); exact(4)/=exact(0);
          for (int v=0;v<5;++v) {
            const double error=values[v](q)-exact(v);
            d.l2(v)+=analysis.weights()(q)*jacobian*error*error; d.linf(v)=std::max(d.linf(v),std::abs(error));
          }
        }
      }
    }
    for (const auto& face : br1.meshCache().boundaryFaces) {
      if (face.boundaryName.rfind("mpi_",0)==0) continue;
      for (int a=0;a<ref.numFaceNodes();++a) {
        const int e=face.element,q=ref.faceNodeIndices()(face.localFace,a),row=face.localFace*ref.numFaceNodes()+a;
        HyperbolicFaceGeometry3D hf; hf.boundaryName=face.boundaryName; hf.element=e; hf.localFace=face.localFace; hf.localNode=a;
        hf.coordinate={mesh.faceNodeX()(row,e),mesh.faceNodeY()(row,e),mesh.faceNodeZ()(row,e)};
        hf.outwardNormal={mesh.faceNormalsX()(row,e),mesh.faceNormalsY()(row,e),mesh.faceNormalsZ()(row,e)};
        hf.surfaceJacobian=mesh.faceJacobians()(row,e);
        ParabolicFaceGeometry3D pf; pf.boundaryName=hf.boundaryName; pf.element=e; pf.localFace=hf.localFace; pf.localNode=a;
        pf.coordinate=hf.coordinate; pf.outwardNormal=hf.outwardNormal; pf.surfaceJacobian=hf.surfaceJacobian;
        const Eigen::VectorXd adv=h.hyperbolicBoundary().numericalFlux(h.equation(),h.numericalFlux(),hf,openNode3D(state,q,e),time);
        const Eigen::VectorXd visc=br1.parabolicBoundary().normalViscousFlux(br1.diffusion(),pf,openNode3D(w,q,e),
            openNode3D(gradient.dWdx(),q,e),openNode3D(gradient.dWdy(),q,e),openNode3D(gradient.dWdz(),q,e),time);
        for (int v=0;v<5;++v) d.netOut[v]+=ref.faceWeights()(a)*hf.surfaceJacobian*(adv(v)-visc(v));
      }
    }
  });
  d.volume=mpiAllReduceSum(d.volume,comm);
  if (!(d.volume>0) || !std::isfinite(d.volume)) throw std::runtime_error("Invalid open-boundary volume.");
  d.analysisVolume=mpiAllReduceSum(d.analysisVolume,comm);
  if (problem.hasExact() && (!(d.analysisVolume>0) || !std::isfinite(d.analysisVolume))) throw std::runtime_error("Invalid open-boundary error-analysis volume.");
  for (int v=0;v<5;++v) {
    d.l2(v)=std::sqrt(mpiAllReduceSum(d.l2(v),comm)/(problem.hasExact() ? d.analysisVolume:d.volume)); d.linf(v)=mpiAllReduceMax(d.linf(v),comm);
    d.total[v]=mpiAllReduceSum(d.total[v],comm); d.source[v]=mpiAllReduceSum(d.source[v],comm);
    d.netOut[v]=mpiAllReduceSum(d.netOut[v],comm); d.rate[v]=mpiAllReduceSum(d.rate[v],comm);
    d.balance[v]=d.rate[v]+d.netOut[v]-d.source[v];
    if (!std::isfinite(d.total[v]) || !std::isfinite(d.balance[v]) || !std::isfinite(d.l2(v))) throw std::runtime_error("Nonfinite open-boundary diagnostics.");
  }
  d.combined=std::sqrt(d.l2.squaredNorm()/5);
  d.pressurePerturbationRms=std::sqrt(mpiAllReduceSum(d.pressurePerturbationRms,comm)/d.volume);
  for (double* x : {&d.rhoMin,&d.pMin,&d.temperatureMin}) *x=mpiAllReduceMin(*x,comm);
  for (double* x : {&d.rhoMax,&d.pMax,&d.temperatureMax,&d.pressureError,&d.stateDrift,&d.rhsMax,&d.incomingAcousticMax,&d.outgoingAcousticMax}) *x=mpiAllReduceMax(*x,comm);
  if (!problem.hasExact()) { d.combined=std::numeric_limits<double>::quiet_NaN(); d.l2.setConstant(d.combined); d.linf.setConstant(d.combined); d.pressureError=d.combined; }
  return d;
}
}  // namespace dgsem::examples::ns3d
