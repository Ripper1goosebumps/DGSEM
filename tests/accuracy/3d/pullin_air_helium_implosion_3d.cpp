#include "examples/3d/navier_stokes/pullin_air_helium_implosion_output_3d.hpp"
#include "tests/common/test_utils_3d.hpp"
#include <iostream>

namespace {
using namespace dgsem;
using dgsem::test::require;
namespace p=dgsem::examples::pullin_implosion;
void analyticProfile() {
  for(const auto& entry:std::array<std::pair<double,double>,3>{{{1.2,3.11838},{1.4,2.53558},{5./3,2.20895}}}) {
    const p::ChisnellProfile profile(entry.first,64,4096);const double n=profile.exponent();
    require(std::abs(n/(1-n)-entry.second)<5e-6,"Similarity exponent disagrees with Chisnell Table 1 (spherical).");
    require(std::abs(profile.matchingResidual())<1e-11,"Sonic/shock matching condition is not satisfied.");
    require((profile.evaluate(1)-Eigen::Vector3d::Ones()).norm()<1e-14,"Shock normalization is incorrect.");
    for(double xi:{1.000001,1.03,1.3,2.,3.7,7.,31.,64.}) {
      const auto exact=profile.evaluateExact(xi),fast=profile.evaluate(xi);
      require(exact.allFinite() && exact.minCoeff()>0,"Inadmissible analytic similarity shape.");
      require(((fast-exact).array().abs()/exact.array()).maxCoeff()<2e-10,"Analytic acceleration table is inaccurate.");
    }
  }
}
void initialPhysics() {
  p::Parameters legacy;legacy.background="chisnell";
  const p::Problem problem(legacy);const auto& eq=problem.equation();const auto& c=problem.parameters();
  require(std::abs(problem.nominalImpactTime()-6.1747149e-6)<1e-10 &&
      std::abs(problem.focusTime()-4.9617334e-5)<1e-10,"Background clock is not normalized at nominal impact.");
  require(std::abs(problem.backgroundMach(problem.nominalImpactTime())-c.impactMach)<1e-13,
      "Background Mach normalization at R0 is incorrect.");
  const auto upstream=problem.mixture(0),post=problem.background({c.radius*c.shockRatio,0,0},0);
  const auto f0=eq.normalFlux(upstream,Eigen::Vector3d::UnitX()),f1=eq.normalFlux(post,Eigen::Vector3d::UnitX());
  const Eigen::VectorXd jump=f1-f0-problem.backgroundSpeed(0)*(post-upstream);
  for(int v=0;v<6;++v)require(std::abs(jump(v))/std::max({1.,std::abs(f0(v)),std::abs(f1(v))})<2e-12,
      "Finite-Mach shock does not satisfy Rankine-Hugoniot conditions.");
  for(double y:{0.,.01,.5,.99,1.}) {
    const auto q=problem.mixture(y);
    require(std::abs(eq.pressure(q)/c.pressure-1)<1e-14 && std::abs(eq.temperature(q)/c.temperature-1)<1e-14,
        "Unshocked mass-fraction initialization violates common pressure/temperature.");
    require(std::abs(eq.massFractions(q)(1)-y)<1e-14,"Mass fraction was interpreted as mole/volume fraction.");
  }
  const auto average=p::averageInitial(problem,{.024,-.0002,-.0002},{.0255,.0002,.0002},1);
  require(std::abs(eq.pressure(average)/c.pressure-1)<2e-14 && std::abs(eq.temperature(average)/c.temperature-1)<2e-14,
      "Convex contact projection changes pressure or temperature.");
  const auto corner=problem.background(Eigen::Vector3d::Constant(c.halfWidth),c.endTime);
  require(eq.isAdmissible(corner,0,1e-12,1e-12,1e-12),"Final-time cube-corner boundary state is inadmissible.");
  bool rejected=false;try{auto bad=c;bad.endTime=.00005;p::Problem invalid(bad);}catch(const std::invalid_argument&){rejected=true;}
  require(rejected,"Post-focus background extrapolation was accepted.");
}
void finiteStrength() {
  p::Parameters c;c.perturbation=false;
  const p::Problem problem(c);const auto& bg=problem.finiteBackground();const auto& eq=problem.equation();
  require(std::abs(problem.backgroundRadius(problem.nominalImpactTime())/c.radius-1)<1e-13 &&
      std::abs(problem.backgroundMach(problem.nominalImpactTime())-c.impactMach)<1e-11,"Finite-strength R0/M normalization failed.");
  p::PonchautBackground restored;restored.unpack(bg.pack());
  double minimumT=1e9,minimumS=1e9,maximumJump=0,maximumKinematic=0;
  for(double time:{0.,1.017e-5,2.017e-5,3.017e-5,c.endTime}) {
    const double rs=problem.backgroundRadius(time),m=problem.backgroundMach(time);
    const auto upstream=problem.mixture(0),post=problem.background({rs,0,0},time);
    const auto f0=eq.normalFlux(upstream,Eigen::Vector3d::UnitX()),f1=eq.normalFlux(post,Eigen::Vector3d::UnitX());
    const Eigen::VectorXd jump=f1-f0-problem.backgroundSpeed(time)*(post-upstream);
    for(int v=0;v<6;++v)maximumJump=std::max(maximumJump,std::abs(jump(v))/std::max({1.,std::abs(f0(v)),std::abs(f1(v))}));
    if(time>0 && time<c.endTime) {
      const double h=1e-11,derivative=(bg.radius(time+h)-bg.radius(time-h))/(2*h);
      maximumKinematic=std::max(maximumKinematic,std::abs(derivative/bg.speed(time)-1));
    }
    for(int j=0;j<=256;++j) {
      const double r=rs+(std::sqrt(3.)*c.halfWidth-rs)*j/256;const auto q=problem.background({r,0,0},time);
      const auto raw=bg.radial(r,time),copy=restored.radial(r,time);
      for(int v=0;v<3;++v)require(raw[v]==copy[v],"MPI payload changes finite background.");
      minimumT=std::min(minimumT,eq.temperature(q));
      minimumS=std::min(minimumS,eq.pressure(q)/c.pressure*std::pow(eq.density(upstream)/eq.density(q),c.gammaAir));
      require(eq.isAdmissible(q,0,1e-12,1e-12,1e-12),"Invalid finite-strength thermodynamic state.");
    }
  }
  require(maximumJump<3e-12 && maximumKinematic<2e-7,"Exact finite-strength jump or tracked velocity is inconsistent.");
  require(minimumT>=c.temperature && minimumS>=1-1e-12,"Finite-strength background lost upstream thermal/entropy bounds.");
  // Evaluate the physical spherical Euler PDE away from the shock. The stored
  // profile is numerical; derivatives also expose interpolation error.
  double maximumResidual=0;
  const double a=std::sqrt(c.gammaAir*c.gasAir()*c.temperature);
  for(double time:{1.017e-5,2.017e-5,3.017e-5})for(double xi:{1.1,1.5,2.,3.}) {
    const double r=bg.radius(time)*xi,h=1e-6,dt=1e-9;
    const auto q=bg.radial(r,time),l=bg.radial(r-h,time),right=bg.radial(r+h,time),old=bg.radial(r,time-dt),next=bg.radial(r,time+dt);
    const double rt=(next[0]-old[0])/(2*dt),rx=(right[0]-l[0])/(2*h),ut=(next[1]-old[1])/(2*dt),ux=(right[1]-l[1])/(2*h);
    const double pt=(next[2]-old[2])/(2*dt),px=(right[2]-l[2])/(2*h);
    for(double residual:{(rt+q[1]*rx+q[0]*ux+2*q[0]*q[1]/r)*r/(q[0]*a),
        (ut+q[1]*ux+px/q[0])*r/(a*a),(pt+q[1]*px+c.gammaAir*q[2]*(ux+2*q[1]/r))*r/(q[2]*a)})
      maximumResidual=std::max(maximumResidual,std::abs(residual));
  }
  require(maximumResidual<.002,"Stored finite-strength background has excessive spherical Euler residual.");
  // Independent changes of preparation grid, weak start, and compact output table.
  double gridDifference=0,launchDifference=0,tableDifference=0;
  const auto compare=[&](const p::PonchautBackground& other) {
    double difference=0;
    for(double t:{0.,1e-5,2e-5,4e-5}) {
      difference=std::max(difference,std::abs(other.radius(t)/bg.radius(t)-1));
      for(double xi:{1.1,1.5,2.,3.}) {
        const double r=bg.radius(t)*xi;const auto x=bg.radial(r,t),y=other.radial(r,t);
        for(int v=0;v<3;++v)difference=std::max(difference,std::abs(y[v]/x[v]-1));
      }
    }
    return difference;
  };
  auto varied=c;varied.backgroundOptions.intervals=4096;gridDifference=compare(*p::Problem::prepareBackground(varied));
  varied=c;varied.backgroundOptions.launchMach=1.01;launchDifference=compare(*p::Problem::prepareBackground(varied));
  varied=c;varied.backgroundOptions.tableIntervals=1024;varied.backgroundOptions.timeIntervals=256;tableDifference=compare(*p::Problem::prepareBackground(varied));
  require(gridDifference<.001 && launchDifference<.005 && tableDifference<.002,"Finite-strength preparation/table refinement is not stable.");
  std::cout<<"Finite background: initial_M="<<bg.initialMach()<<", nominal_contact="<<p::decimal(bg.nominalImpactTime())
      <<", T_min="<<minimumT<<", entropy_min="<<minimumS<<", RH_residual="<<maximumJump
      <<", Euler_residual="<<maximumResidual<<", grid_relative_difference="<<gridDifference
      <<", weak_launch_relative_difference="<<launchDifference<<", table_relative_difference="<<tableDifference
      <<", tau_w/tau="<<bg.weakTimeRatio()<<" (paper Table 1: 2.727; not a pass/fail target)\n";
}
void perturbation() {
  const p::PullinInterface interface(.0254,true,40,.03,42),repeat(.0254,true,40,.03,42),other(.0254,true,40,.03,43),off(.0254,false,40,.03,42);
  require(interface.lowDegree()==32 && interface.highDegree()==48,"Six-sigma paper spectrum truncation differs.");
  require(interface.coefficients()==repeat.coefficients() && interface.coefficients()!=other.coefficients(),"Seed reproducibility failed.");
  double mean=0,variance=0,volume=0;const auto nodes=p::angularGrid(64,128);
  for(const auto& node:nodes) {
    const double f=interface.field(node.direction),r=interface.radius(node.direction);
    mean+=node.weight*f;variance+=node.weight*f*f;volume+=node.weight*r*r*r;
    require(r<=.0254 && r>=interface.minimumRadiusBound(),"abs perturbation is not bounded inward.");
    require(off.radius(node.direction)==.0254,"Disabled perturbation changes the nominal sphere.");
  }
  require(std::abs(mean)<1e-13 && std::abs(variance-interface.fieldVariance())<1e-13,
      "Real harmonics or paper coefficient power normalization are incorrect.");
  // Independent paper requirement: planar sin(kx) sin(ky) has variance 1/4.
  require(std::abs(variance-.25)<1e-9,"Pullin unit-power normalization does not reproduce the paper variance 1/4.");
  const p::PullinInterface legacy(.0254,true,40,.03,42,false);
  for(const auto& direction:std::array<Eigen::Vector3d,3>{{{1,0,0},{1,2,3},{-.7,.4,1}}})
    require(std::abs(interface.field(direction)-std::sqrt(4*p::pi)*legacy.field(direction))<1e-13,
        "Unit-power conversion or legacy seed compatibility failed.");
  require(volume<std::pow(.0254,3),"Unexpected volume renormalization of the paper abs perturbation.");
}
void nodalProjection() {
  p::Parameters parameters;parameters.background="chisnell";parameters.endTime=0;
  parameters.perturbation=false;parameters.thicknessRatio=.01;parameters.projectionDepth=2;
  const p::Problem problem(parameters);const OrthonormalLegendre3D ref(3);
  const auto local=buildStaticLocalCartesianMesh3D(.020,.026,-.003,.003,-.003,.003,2,2,2,
      ref,StaticElementPartition3D(2,2,2,0,1));
  p::InitializationAudit audit;const auto u=p::sampleInitial(problem,ref,local.mesh(),&audit);
  require(audit.contactElements==8 && audit.maximumMeanResidual<4e-14,"Contact conservative nodal fit lost a cell mean.");
  require(audit.maximumFractionCorrection>1e-6,"Projection test did not exercise the mean constraint.");
  const auto& eq=problem.equation();
  for(int e=0;e<u.numElements();++e)for(int q=0;q<ref.numNodes();++q) {
    const auto state=p::stateAt(u,q,e);
    require(eq.isAdmissible(state,0,1e-12,1e-12,1e-12),"Nodal fit creates an inadmissible state.");
    require(std::abs(eq.pressure(state)/parameters.pressure-1)<2e-14 &&
        std::abs(eq.temperature(state)/parameters.temperature-1)<2e-14,"Nodal correction destroys contact p/T equilibrium.");
  }
  Field3D polynomial(7,ref.numNodes(),1);
  for(int k=0;k<4;++k)for(int j=0;j<4;++j)for(int i=0;i<4;++i) {
    const double x=ref.nodes1D()(i),y=ref.nodes1D()(j),z=ref.nodes1D()(k);
    for(int v=0;v<7;++v)polynomial.var(v)(i+4*(j+4*k),0)=(v+1)*(1+x*x+.3*y*z*z*z);
  }
  const Eigen::Vector3d point(.17,-.42,.63);const auto sample=p::interpolateDG(polynomial,ref,0,point);
  for(int v=0;v<7;++v)require(std::abs(sample(v)-(v+1)*(1+point.x()*point.x()+.3*point.y()*std::pow(point.z(),3)))<2e-14,
      "Contour sampler does not reproduce the tensor-product DG polynomial.");
  // Resolved smooth contact: compare the initializer itself against a known
  // physical Y=1/2 radius, rather than only checking the sampling machinery.
  parameters.thicknessRatio=.04;parameters.projectionDepth=3;
  const p::Problem resolved(parameters);
  const auto cell=buildStaticLocalCartesianMesh3D(.0244,.0264,-.0001,.0001,-.0001,.0001,1,1,1,
      ref,StaticElementPartition3D(1,1,1,0,1));
  const auto nodal=p::sampleInitial(resolved,ref,cell.mesh()),dual=p::sampleInitialLegacy(resolved,ref,cell.mesh());
  const auto root=[&](const Field3D& field) {
    double left=-1,right=1;
    for(int iteration=0;iteration<50;++iteration) {
      const double x=.5*(left+right);const auto q=p::interpolateDG(field,ref,0,{x,0,0});
      if(q(5)>q(4))left=x;else right=x;
    }
    return .0254+.001*.5*(left+right);
  };
  const double nodalError=std::abs(root(nodal)-parameters.radius),dualError=std::abs(root(dual)-parameters.radius);
  require(nodalError<3e-5 && nodalError<.5*dualError,"Conservative nodal fit no longer improves a resolved contact's radius.");
}
StaticLocalMesh3D localMesh(const OrthonormalLegendre3D& ref,int rank,int ranks) {
  const double L=.0508;return buildStaticLocalCartesianMesh3D(-L,L,-L,L,-L,L,4,4,4,ref,StaticElementPartition3D(4,4,4,rank,ranks));
}
void mpiAssembly(const MPIEnvironment& mpi) {
  p::Parameters parameters;parameters.projectionDepth=0;parameters.endTime=1e-8;
  parameters.backgroundOptions.intervals=512;parameters.backgroundOptions.launchMach=1.02;
  const auto prepared=p::prepareBackgroundWithMPI(parameters,mpi);
  const auto problem=std::make_shared<p::Problem>(parameters,prepared);const OrthonormalLegendre3D ref(2);
  const auto local=localMesh(ref,mpi.rank(),mpi.size()),serial=localMesh(ref,0,1);
  const MPIInterfaceExchangeCache3D exchange(local,ref,mpi.communicator());
  const auto parallelSystem=p::makeSystem(ref,local,problem),serialSystem=p::makeSystem(ref,serial,problem);
  auto parallel=p::sampleInitial(*problem,ref,local.mesh()),whole=p::sampleInitial(*problem,ref,serial.mesh());
  const auto rhs=parallelSystem.coupled->computeRHSWithMPIInterfaceFaces(parallel,0,local,exchange);
  const auto expected=serialSystem.coupled->computeRHS(whole,0);
  double difference=0;
  for(int v=0;v<7;++v)for(int e=0;e<parallel.numElements();++e)for(int q=0;q<ref.numNodes();++q) {
    const int global=local.globalElement(e);
    difference=std::max(difference,std::abs(rhs.var(v)(q,e)-expected.var(v)(q,global))/std::max(1.,expected.var(v).cwiseAbs().maxCoeff()));
  }
  require(mpiAllReduceMax(difference,mpi.communicator())<2e-11,"MPI NS operator differs from independent serial assembly.");
  auto hook=std::make_shared<PressureEquilibriumPositivityHook3D>(0,1e-12,1e-12,1e-12,1e-7);
  DGHyperbolicParabolicSolver3D solver(*parallelSystem.coupled,std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>(),hook);
  const auto result=solver.advanceOneStepWithMPIInterfaceFacesAndRetry(parallel,0,1e-11,local,exchange);
  require(result.acceptedTimeStep>0,"Tiny NS smoke step did not advance.");
  const auto alpha=p::blending(parallelSystem,parallel,local,exchange);
  const auto gradient=parallelSystem.br1->computeGradientWithMPIInterfaceFaces(parallel,result.acceptedTimeStep,local,exchange);
  const auto diagnostics=p::analyze(*problem,parallelSystem,parallel,result.acceptedTimeStep,gradient,alpha,local,exchange);
  require(diagnostics.minimum(0)>0 && diagnostics.minimum(4)>0 && diagnostics.minimum(5)>0,"NS smoke lost positive rho/p/T.");
  for(int v=0;v<6;++v)require(std::abs(diagnostics.rate(v)+diagnostics.outward(v))/
      std::max(1.,std::abs(diagnostics.rate(v))+std::abs(diagnostics.outward(v)))<5e-8,"Open-domain conservative flux budget does not balance.");
  const p::InterfaceRays rays(parameters.halfWidth,4,local,6,12);
  const auto radii=rays.radii(parallel,ref,mpi.communicator());const auto stats=p::interfaceStatistics(rays,radii);
  require(stats.valid==72 && stats.mean>0 && stats.mean<parameters.halfWidth,"Distributed interface contour is missing.");
  // A known quadratic level set, independent of the initializer and quadrature.
  Field3D sphere=parallel;const double radius=.021;
  for(int e=0;e<sphere.numElements();++e)for(int q=0;q<ref.numNodes();++q) {
    const auto& mesh=local.mesh();const double phi=(std::pow(mesh.x()(q,e),2)+std::pow(mesh.y()(q,e),2)+
        std::pow(mesh.z()(q,e),2)-radius*radius)/std::pow(parameters.halfWidth,2);
    sphere.var(4)(q,e)=1+.2*phi;sphere.var(5)(q,e)=1-.2*phi;
  }
  for(double r:rays.radii(sphere,ref,mpi.communicator()))
    require(std::abs(r-radius)<1e-12,"Distributed DG contour misses an exactly representable sphere.");
  Field3D filled=parallel;const auto he=problem->mixture(1);
  for(int v=0;v<7;++v)filled.var(v).setConstant(he(v));
  const auto censored=rays.radii(filled,ref,mpi.communicator());
  require(p::interfaceStatistics(rays,censored).valid==0,"A contour outside the diagnostic sphere was reported as radius=L.");
}
}
int main(int argc,char** argv) {
  const dgsem::MPIEnvironment mpi(argc,argv);
  try {
    analyticProfile();initialPhysics();
    mpiCollectiveTry(mpi.communicator(),"finite-strength background validation",[&]{if(mpi.isRoot())finiteStrength();});
    perturbation();nodalProjection();mpiAssembly(mpi);
    if(mpi.isRoot())std::cout<<"Independent Pullin profile, interface and MPI NS smoke checks passed.\n";
    return 0;
  } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
