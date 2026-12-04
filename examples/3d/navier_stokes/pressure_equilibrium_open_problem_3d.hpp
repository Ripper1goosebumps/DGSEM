#pragma once

#include "pressure_equilibrium_ns_verification_3d.hpp"
#include "dgsem/pressure_equilibrium_open_boundary_3d.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"

namespace dgsem::examples::pe_open3d {
using Equation=PressureEquilibriumMulticomponentEulerEquation3D;
using Model=PressureEquilibriumMulticomponentNavierStokesDiffusion3D;
using Budget=Eigen::Matrix<double,6,1>;
inline Eigen::VectorXd node(const Field3D& u,int q,int e) {
  Eigen::VectorXd v(u.numVars());for(int c=0;c<u.numVars();++c)v(c)=u.var(c)(q,e);return v;
}

struct Problem {
  std::string kind,outlet;
  int axis;
  double helium,thetaFactor,amplitude;
  pe_ns3d::VerificationSolution3D base;
  Problem(std::string problem="uniform",std::string out="farfield",int direction=0,
      double mu=.001,double kappa=.002,double diffusivity=.0005,
      std::string transport="constant",double y=.25,double theta=1,double pulseAmplitude=1e-4)
      :kind(std::move(problem)),outlet(std::move(out)),axis(direction),helium(y),
       thetaFactor(theta),amplitude(pulseAmplitude),
       base(kind=="mms"?"mms":"uniform",mu,kappa,diffusivity,std::move(transport)) {
    if(kind!="uniform" && kind!="mms" && kind!="pulse" && kind!="contact")throw std::invalid_argument("PE open problem: uniform, mms, pulse or contact.");
    if(outlet!="farfield" && outlet!="pressure" && outlet!="extrapolate")throw std::invalid_argument("PE open outlet: farfield, pressure or extrapolate.");
    if(axis<0 || axis>2 || !std::isfinite(helium) || helium<0 || helium>1 || !std::isfinite(thetaFactor) || thetaFactor<=0 || !std::isfinite(amplitude) || amplitude<=0 || amplitude>.01)
      throw std::invalid_argument("Invalid PE open direction/composition/theta/pulse amplitude.");
    if(kind=="mms" && (thetaFactor!=1 || helium!=.25))throw std::invalid_argument("MMS uses its prescribed composition and theta field.");
    if(kind!="uniform" && base.transportName()=="chapman-enskog")throw std::invalid_argument("This verification driver uses Chapman-Enskog only for uniform preservation; the boundary itself supports it generally.");
    if(kind=="contact" && (base.diffusivity()!=0 || helium>.8))throw std::invalid_argument("Exact contact exit needs D=0 and background Y_He<=0.8.");
  }
  const Equation& equation() const {return base.equation();}
  std::shared_ptr<Model> diffusion() const {return base.diffusion();}
  bool hasExact() const {return kind!="pulse";}
  bool tube() const {return kind=="pulse" || kind=="contact";}
  CartesianPeriodicFaces3D periodicity() const {
    if(!tube())return {};
    return {axis!=0,axis!=1,axis!=2};
  }
  Eigen::VectorXd background() const {
    const auto& eq=equation();Eigen::Vector3d velocity(.3,-.2,.1);
    if(tube())velocity=.5*Eigen::Vector3d::Unit(axis);
    const Eigen::Vector2d partial=1.2*Eigen::Vector2d(1-helium,helium);
    const double theta=thetaFactor*eq.thermodynamicTheta(partial);
    const double temp=base.transportName()=="chapman-enskog"?300.:1.;
    return eq.primitiveToConservativeWithTheta(velocity(0),velocity(1),velocity(2),
        partial.dot(eq.heatCapacitiesCv())*temp/theta,partial,theta);
  }
  Eigen::VectorXd conservative(const Eigen::Vector3d& x,double t) const {
    if(kind=="mms")return base.conservative(x,t);
    auto q=background();const auto& eq=equation();
    if(kind=="contact") {
      const double s=(x(axis)-.25-.5*t)/.12;
      const double bump=std::abs(s)<1?std::exp(1-1/(1-s*s)):0.;
      const double y=helium+.15*bump,p=eq.pressure(q),temp=eq.temperature(q);
      const double theta=thetaFactor*eq.thermodynamicTheta(Eigen::Vector2d(1-y,y));
      const double rho=p*theta/(temp*Eigen::Vector2d(1-y,y).dot(eq.heatCapacitiesCv()));
      const Eigen::Vector3d u=.5*Eigen::Vector3d::Unit(axis);
      return eq.primitiveToConservativeWithTheta(u(0),u(1),u(2),p,rho*Eigen::Vector2d(1-y,y),theta);
    }
    if(kind=="pulse") {
      // Finite-amplitude right-running isentropic simple wave at t=0.
      // No exact evolving NS solution is claimed for this mode.
      const double g=1+1/eq.theta(q),a=pressureEquilibriumBoundaryAcousticSpeed3D(eq,q);
      const double ratio=1+amplitude*std::exp(-std::pow((x(axis)-.25)/.05,2));
      const double un=.5+2*a/(g-1)*std::expm1((g-1)/(2*g)*std::log(ratio));
      const Eigen::Vector3d velocity=un*Eigen::Vector3d::Unit(axis);
      return eq.primitiveToConservativeWithTheta(velocity(0),velocity(1),velocity(2),eq.pressure(q)*ratio,
          (eq.partialDensities(q)*std::pow(ratio,1/g)).eval(),eq.theta(q));
    }
    return q;
  }
  Eigen::VectorXd observable(const Eigen::VectorXd& q) const {return base.observable(q);}
  SourceTermFunction3D source() const {
    if(kind!="mms")return {};
    return [*this](const HyperbolicEquation3D&,const Eigen::VectorXd&,const Eigen::Vector3d& x,double t){return base.source(x,t);};
  }
  double pulseExitTime() const {return (1-.25+4*.05)/(.5+pressureEquilibriumBoundaryAcousticSpeed3D(equation(),background()));}
  void boundaries(HyperbolicBoundaryRegistry3D& h,ParabolicBoundaryRegistry3D& p,
      ViscousOpenBoundaryTreatment3D treatment=ViscousOpenBoundaryTreatment3D::kExtrapolate) const {
    const char* faces[]={"left","right","bottom","top","front","back"};
    if(!tube()) {
      for(const auto* name:faces) {
        const auto pair=kind=="mms" ? makeDirichletPressureEquilibriumNSBoundary3D(
            PressureEquilibriumStateFunction3D([*this](const Eigen::Vector3d& x,double t){return conservative(x,t);})) :
            makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(background(),treatment);
        pair.registerBoundary(name,h,p);
      }
    } else {
      makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(background(),treatment).registerBoundary(faces[2*axis],h,p);
      if(outlet=="extrapolate") {
        h.registerBoundary(faces[2*axis+1],std::make_shared<PressureEquilibriumExtrapolateBoundary3D>());
        p.registerBoundary(faces[2*axis+1],std::make_shared<ExtrapolateParabolicBoundary3D>());
      } else {
        const auto pair=outlet=="farfield" ? makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(background(),treatment) :
            makePressureOutflowPressureEquilibriumNSBoundary3D(equation().pressure(background()),{},treatment);
        pair.registerBoundary(faces[2*axis+1],h,p);
      }
    }
  }
};

inline std::shared_ptr<VolumeIntegral3D> volume(const std::string& form,const std::string& mode,
    const std::shared_ptr<HyperbolicNumericalFlux3D>& f) {
  std::shared_ptr<VolumeIntegral3D> v=std::make_shared<StandardVolumeIntegral3D>();
  if(form=="split")v=std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<PressureEquilibriumSplitVolumeFlux3D>());
  if(mode!="dg")v=std::make_shared<VolumeIntegralShockCapturingHG3D>(HennemannGassnerShockIndicator3D(),v,f,nullptr,
      SubcellFiniteVolumeReconstruction3D::kFirstOrder,mode=="full-fv"?HybridVolumeMode3D::kFullFiniteVolume:HybridVolumeMode3D::kIndicatorBlend);
  return std::make_shared<PressureEquilibriumVolumeIntegral3D>(v,form=="split"?PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit:PressureEquilibriumThetaVolumeForm3D::kStandardAdvective);
}

struct Diagnostics {
  pe_ns3d::Errors errors;
  Budget total=Budget::Zero(),rate=Budget::Zero(),source=Budget::Zero(),netOut=Budget::Zero(),balance=Budget::Zero();
  double rhoMin=1e300,rhoMax=0,pMin=1e300,pMax=0,tMin=1e300,tMax=0,yMin=1e300,yMax=-1e300,thetaMin=1e300;
  double closure=0,closureRelative=0,rhsMax=0,incoming=0,outgoing=0,pressureRms=0,volume=0;
  long long backflowNodes=0;
};
inline Diagnostics analyze(const Problem& problem,const DGHyperbolicParabolicOperator3D& op,
    const BR1ParabolicOperator3D& br1,const Field3D& u,double t,
    const StaticLocalMesh3D& local,const MPIInterfaceExchangeCache3D& exchange) {
  const auto comm=exchange.communicator();const auto& ref=op.reference();const auto& mesh=local.mesh();
  const auto& eq=problem.equation();const auto& h=op.hyperbolicOperator();
  const auto gradient=br1.computeGradientWithMPIInterfaceFaces(u,t,local,exchange);
  const auto rhs=op.computeRHSWithMPIInterfaceFaces(u,t,local,exchange);
  const auto bg=problem.background();const double p0=eq.pressure(bg),z0=eq.density(bg)*pressureEquilibriumBoundaryAcousticSpeed3D(eq,bg);
  Diagnostics d;
  mpiCollectiveTry(comm,"PE NS open boundary analysis",[&] {
    const auto source=h.hasSourceTerm()?h.evaluateSourceTerm(u,t):Field3D::zerosLike(u);
    if(problem.hasExact())d.errors=pe_ns3d::localErrors(ref,mesh,u,problem,t);
    for(int v=0;v<7;++v)d.rhsMax=std::max(d.rhsMax,rhs.var(v).cwiseAbs().maxCoeff());
    for(int e=0;e<u.numElements();++e)for(int q=0;q<ref.numNodes();++q) {
      const auto state=node(u,q,e);const double weight=ref.weights()(q)*mesh.jacobians()(q,e);
      const double rho=eq.density(state),p=eq.pressure(state),temp=eq.temperature(state),y=eq.massFractions(state)(1);
      d.volume+=weight;d.total+=weight*state.head<6>();d.rate+=weight*node(rhs,q,e).head<6>();d.source+=weight*node(source,q,e).head<6>();
      d.rhoMin=std::min(d.rhoMin,rho);d.rhoMax=std::max(d.rhoMax,rho);d.pMin=std::min(d.pMin,p);d.pMax=std::max(d.pMax,p);
      d.tMin=std::min(d.tMin,temp);d.tMax=std::max(d.tMax,temp);d.yMin=std::min(d.yMin,y);d.yMax=std::max(d.yMax,y);d.thetaMin=std::min(d.thetaMin,eq.theta(state));
      d.closure=std::max(d.closure,std::abs(eq.pressureClosureMismatch(state)));
      d.closureRelative=std::max(d.closureRelative,std::abs(eq.pressureClosureMismatch(state))/p);
      const double dp=p-p0,du=eq.velocity(state)(problem.axis)-eq.velocity(bg)(problem.axis);
      d.pressureRms+=weight*dp*dp;
      d.incoming=std::max(d.incoming,.5*std::abs(dp-z0*du));d.outgoing=std::max(d.outgoing,.5*std::abs(dp+z0*du));
    }
    for(const auto& face:br1.meshCache().boundaryFaces) {
      if(face.boundaryName.rfind("mpi_",0)==0)continue;
      for(int a=0;a<ref.numFaceNodes();++a) {
        const int e=face.element,q=ref.faceNodeIndices()(face.localFace,a),row=face.localFace*ref.numFaceNodes()+a;
        HyperbolicFaceGeometry3D hf;hf.boundaryName=face.boundaryName;hf.element=e;hf.localFace=face.localFace;hf.localNode=a;
        hf.coordinate={mesh.faceNodeX()(row,e),mesh.faceNodeY()(row,e),mesh.faceNodeZ()(row,e)};
        hf.outwardNormal={mesh.faceNormalsX()(row,e),mesh.faceNormalsY()(row,e),mesh.faceNormalsZ()(row,e)};hf.surfaceJacobian=mesh.faceJacobians()(row,e);
        ParabolicFaceGeometry3D pf;pf.boundaryName=hf.boundaryName;pf.element=e;pf.localFace=hf.localFace;pf.localNode=a;pf.coordinate=hf.coordinate;pf.outwardNormal=hf.outwardNormal;pf.surfaceJacobian=hf.surfaceJacobian;
        const auto state=node(u,q,e),w=br1.diffusion().gradientVariables(state);
        const auto adv=h.hyperbolicBoundary().numericalFlux(eq,h.numericalFlux(),hf,state,t);
        const auto visc=br1.parabolicBoundary().normalViscousFluxWithState(br1.diffusion(),pf,state,w,
            node(gradient.dWdx(),q,e),node(gradient.dWdy(),q,e),node(gradient.dWdz(),q,e),t);
        d.netOut+=ref.faceWeights()(a)*hf.surfaceJacobian*(adv-visc).head<6>();
        const auto exterior=h.hyperbolicBoundary().exteriorState(eq,hf,state,t);
        const double tolerance=1e-12*std::max(1.,pressureEquilibriumBoundaryAcousticSpeed3D(eq,exterior));
        if(eq.normalVelocity(bg,hf.outwardNormal)>=-tolerance && eq.normalVelocity(exterior,hf.outwardNormal)<-tolerance)++d.backflowNodes;
      }
    }
  });
  d.volume=mpiAllReduceSum(d.volume,comm);
  const double analysisVolume=mpiAllReduceSum(d.errors.volume,comm);
  for(int v=0;v<10;++v) {
    d.errors.l2(v)=problem.hasExact()?std::sqrt(mpiAllReduceSum(d.errors.l2(v),comm)/analysisVolume):std::numeric_limits<double>::quiet_NaN();
    d.errors.linf(v)=problem.hasExact()?mpiAllReduceMax(d.errors.linf(v),comm):std::numeric_limits<double>::quiet_NaN();
  }
  d.errors.combined=std::sqrt(d.errors.l2.head(5).squaredNorm()/5);
  for(int v=0;v<6;++v) {d.total(v)=mpiAllReduceSum(d.total(v),comm);d.rate(v)=mpiAllReduceSum(d.rate(v),comm);d.source(v)=mpiAllReduceSum(d.source(v),comm);d.netOut(v)=mpiAllReduceSum(d.netOut(v),comm);}
  d.balance=d.rate+d.netOut-d.source;
  for(auto* x:{&d.rhoMin,&d.pMin,&d.tMin,&d.yMin,&d.thetaMin})*x=mpiAllReduceMin(*x,comm);
  for(auto* x:{&d.rhoMax,&d.pMax,&d.tMax,&d.yMax,&d.closure,&d.closureRelative,&d.rhsMax,&d.incoming,&d.outgoing})*x=mpiAllReduceMax(*x,comm);
  d.pressureRms=std::sqrt(mpiAllReduceSum(d.pressureRms,comm)/d.volume);
  d.backflowNodes=static_cast<long long>(mpiAllReduceSum(double(d.backflowNodes),comm));return d;
}
}  // namespace dgsem::examples::pe_open3d
