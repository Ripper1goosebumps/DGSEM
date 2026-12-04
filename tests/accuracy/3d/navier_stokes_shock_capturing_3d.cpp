#include "tests/common/test_utils_3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

namespace {
using namespace dgsem;
using dgsem::test::require;

Eigen::Vector3d warp(double x,double y,double z) {
  const double b=std::sin(3.141592653589793*x)*std::sin(3.141592653589793*y)*std::sin(3.141592653589793*z);
  return {x+.08*b,y-.06*b,z+.05*b};
}
double distance(const Field3D& a,const Field3D& b) {
  a.assertCompatible(b,"NS HG comparison");
  double result=0;
  for(int v=0;v<a.numVars();++v) {
    require(a.var(v).allFinite() && b.var(v).allFinite(),"Nonfinite NS HG result.");
    result=std::max(result,(a.var(v)-b.var(v)).cwiseAbs().maxCoeff());
  }
  return result;
}
EulerState3D integral(const OrthonormalLegendre3D& ref,const Mesh3D& mesh,const Field3D& u) {
  EulerState3D total=EulerState3D::Zero();
  for(int e=0;e<u.numElements();++e) for(int v=0;v<5;++v)
    total(v)+=(ref.weights().array()*mesh.jacobians().col(e).array()*u.var(v).col(e).array()).sum();
  return total;
}
DGSpatialOperator3D hyper(const OrthonormalLegendre3D& ref,std::shared_ptr<Mesh3D> mesh,
    std::shared_ptr<VolumeIntegral3D> volume,std::shared_ptr<HyperbolicNumericalFlux3D> flux,
    SourceTermFunction3D source={}) {
  return {ref,mesh,std::make_shared<EulerEquation3D>(1.4),flux,
      std::make_shared<HyperbolicBoundaryRegistry3D>(),volume,source};
}
std::shared_ptr<CompressibleNavierStokesDiffusion3D> diffusion(double mu=.01) {
  return std::make_shared<CompressibleNavierStokesDiffusion3D>(EulerEquation3D(1.4),mu,.72);
}
template<class F> void failure(F&& f,MPI_Comm comm,bool positivity=false) {
  int type=0;
  try { f(); } catch(const EulerPositivityFailure3D&) { type=2; }
  catch(const std::exception&) { type=1; }
  require(mpiAllReduceMin(double(type),comm)>0,"Failure did not reach every rank.");
  if(positivity) require(mpiAllReduceMin(double(type),comm)==2,"MPI erased positivity failure type.");
}
class FailingFlux final : public HyperbolicNumericalFlux3D {
 public:
  explicit FailingFlux(bool fail):fail_(fail) {}
  std::string name() const override { return "TestFVFailure"; }
  Eigen::VectorXd evaluate(const HyperbolicEquation3D& e,const Eigen::VectorXd& a,
      const Eigen::VectorXd& b,const Eigen::Vector3d& n) const override {
    if(fail_) throw std::runtime_error("Intentional rank-local FV flux failure.");
    return RusanovFlux3D().evaluate(e,a,b,n);
  }
 private: bool fail_;
};
class GenericFailingHook final : public HyperbolicStageHook3D {
 public:
  explicit GenericFailingHook(bool fail):fail_(fail) {}
  std::string name() const override { return "TestNSGenericFailure"; }
  void apply(const DGSpatialOperator3D&,Field3D&) const override {
    ++calls;
    if(fail_) throw std::runtime_error("Do not retry programming failures.");
  }
  mutable int calls=0;
 private: bool fail_;
};
std::vector<std::shared_ptr<HyperbolicParabolicTimeIntegrator3D>> methods() {
  return {std::make_shared<RK4HyperbolicParabolicIntegrator3D>(),
      std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>(),
      std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>()};
}

void composition(const MPIEnvironment& mpi,bool curved) {
  const auto comm=mpi.communicator();
  const OrthonormalLegendre3D ref(3);
  const CartesianPeriodicFaces3D periodic{true,true,true};
  const StaticElementPartition3D partition(4,2,2,mpi.rank(),mpi.size());
  std::shared_ptr<Mesh3D> mesh;
  const auto local=curved ? buildStaticLocalCurvilinearHexMesh3D(4,2,2,ref,partition,warp,periodic)
      : buildStaticLocalCartesianMesh3D(-1,1,-1,1,-1,1,4,2,2,ref,partition,periodic);
  if(curved) {
    mesh=std::make_shared<CurvilinearHexMesh3D>(4,2,2,ref,warp,periodic);
  } else {
    mesh=std::make_shared<CartesianHexMesh3D>(-1,1,-1,1,-1,1,4,2,2,ref,periodic);
  }
  const MPIInterfaceExchangeCache3D exchange(local,ref,comm);
  Field3D global(5,ref.numNodes(),mesh->numElements());
  const EulerEquation3D equation(1.4);
  for(int e=0;e<global.numElements();++e) for(int q=0;q<ref.numNodes();++q) {
    const double mode=e==0 ? ref.lineReference().vandermonde()(q%ref.numNodes1D(),3):0;
    const double x=mesh->x()(q,e),y=mesh->y()(q,e),z=mesh->z()(q,e);
    const auto u=equation.primitiveToConservative(1+.15*mode,.2+.03*std::sin(x+y),
        -.08+.02*std::cos(z),.04+.02*std::sin(y),1+.1*mode);
    for(int v=0;v<5;++v) global.var(v)(q,e)=u(v);
  }
  const auto state=extractLocalField3D(global,local);
  auto dg=std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<EulerRanochaFlux3D>());
  auto localBR1=std::make_shared<BR1ParabolicOperator3D>(ref,local,diffusion());
  auto serialBR1=std::make_shared<BR1ParabolicOperator3D>(ref,mesh,diffusion());
  const auto viscous=localBR1->computeParabolicRHSWithMPIInterfaceFaces(state,.17,local,exchange);
  require(distance(viscous,Field3D::zerosLike(viscous))>1e-4,"Viscous preservation test is trivial.");
  const HennemannGassnerShockIndicator3D indicator(.5,.001,true);
  const auto alpha=indicator.computeAlphaWithMPIInterfaceFaces(ref,local.mesh(),equation,state,local,exchange);
  const auto expectedAlpha=indicator.computeAlpha(ref,*mesh,equation,global);
  for(int e=0;e<local.numLocalElements();++e)
    require(std::abs(alpha(e)-expectedAlpha(local.globalElement(e)))<1e-14,"MPI indicator smoothing differs from serial.");
  require(expectedAlpha(0)>.1,"Troubled-cell indicator not activated.");
  // A remote neighbor of the single troubled cell must be smoothed too.
  if(mpi.size()>1) {
    double remoteActive=0;
    for(int e=0;e<local.numLocalElements();++e)
      if(local.globalElement(e)!=0 && partition.ownerOf(0)!=mpi.rank()) remoteActive=std::max(remoteActive,alpha(e));
    require(mpiAllReduceMax(remoteActive,comm)>0,"MPI neighbor smoothing was not exercised.");
  }
  const SourceTermFunction3D source=[](const HyperbolicEquation3D&,const Eigen::VectorXd&,
      const Eigen::Vector3d& x,double t) { EulerState3D s; s<<.1+t,.2*x(0),-.1*x(1),.1*x(2),.3+t; return Eigen::VectorXd(s); };
  for(bool hllc : {false,true}) for(auto reconstruction : {
      SubcellFiniteVolumeReconstruction3D::kFirstOrder,
      SubcellFiniteVolumeReconstruction3D::kMUSCLMinmodPrimitiveInner,
      SubcellFiniteVolumeReconstruction3D::kMUSCLMonotonizedCentralPrimitiveInner})
    for(auto mode : {HybridVolumeMode3D::kIndicatorBlend,HybridVolumeMode3D::kFullFiniteVolume}) {
      std::shared_ptr<HyperbolicNumericalFlux3D> flux=std::make_shared<RusanovFlux3D>();
      if(hllc) flux=std::make_shared<HLLCFlux3D>();
      auto hg=std::make_shared<VolumeIntegralShockCapturingHG3D>(indicator,dg,flux,nullptr,reconstruction,mode);
      const auto h=hyper(ref,local.meshPtr(),hg,flux), serialH=hyper(ref,mesh,hg,flux);
      DGHyperbolicParabolicOperator3D ns(h,localBR1), serial(serialH,serialBR1);
      const auto rhs=ns.computeRHSWithMPIInterfaceFaces(state,.17,local,exchange);
      const auto euler=h.computeHyperbolicRHSWithMPIInterfaceFaces(state,.17,local,exchange);
      require(distance(rhs,euler+viscous)<1e-13,"HG changed/scaled the physical viscous RHS.");
      require(mpiAllReduceMax(distance(rhs,extractLocalField3D(serial.computeRHS(global,.17),local)),comm)<3e-10,
          "NS DG/FV MPI RHS differs from serial.");
      const auto totals=integral(ref,local.mesh(),rhs);
      for(int v=0;v<5;++v) require(std::abs(mpiAllReduceSum(totals(v),comm))<2e-10,"NS DG/FV is not conservative.");
      DGHyperbolicParabolicOperator3D zero(h,std::make_shared<BR1ParabolicOperator3D>(ref,local,diffusion(0)));
      require(distance(zero.computeRHSWithMPIInterfaceFaces(state,.17,local,exchange),euler)==0,"mu=0 did not exactly recover Euler DG/FV.");
      DGHyperbolicParabolicOperator3D forced(hyper(ref,local.meshPtr(),hg,flux,source),localBR1);
      const auto sourceField=forced.hyperbolicOperator().evaluateSourceTerm(state,.17);
      require(distance(forced.computeRHSWithMPIInterfaceFaces(state,.17,local,exchange),rhs+sourceField)<2e-12,"NS HG source omitted or counted twice.");
      if(!hllc && reconstruction==SubcellFiniteVolumeReconstruction3D::kFirstOrder && mode==HybridVolumeMode3D::kIndicatorBlend)
        for(auto method : methods()) {
          auto pos=std::make_shared<EulerPositivityPreservingHook3D>();
          auto actual=state,expected=global;
          DGHyperbolicParabolicSolver3D(ns,method,pos).advanceOneStepWithMPIInterfaceFaces(actual,.17,1e-4,local,exchange);
          DGHyperbolicParabolicSolver3D(serial,method,std::make_shared<EulerPositivityPreservingHook3D>()).advanceOneStep(expected,.17,1e-4);
          require(mpiAllReduceMax(distance(actual,extractLocalField3D(expected,local)),comm)<3e-12,"NS HG/BR1 RK stage MPI mismatch.");
          std::shared_ptr<HyperbolicTimeIntegrator3D> eulerMethod;
          if(method->order()==3) eulerMethod=std::make_shared<SSPRK3Integrator3D>();
          else if(method->name().find("2N54")!=std::string::npos) eulerMethod=std::make_shared<CarpenterKennedy2N54Integrator3D>();
          else eulerMethod=std::make_shared<RK4Integrator3D>();
          actual=state; expected=state;
          DGHyperbolicParabolicSolver3D(zero,method,std::make_shared<EulerPositivityPreservingHook3D>()).advanceOneStepWithMPIInterfaceFaces(actual,.17,1e-4,local,exchange);
          DGSolver3D(h,eulerMethod,std::make_shared<EulerPositivityPreservingHook3D>()).advanceOneStepHyperbolicWithMPIInterfaceFaces(expected,.17,1e-4,local,exchange);
          require(distance(actual,expected)==0,"mu=0 RK with limiter did not exactly recover Euler.");
        }
    }
  auto flux=std::make_shared<RusanovFlux3D>();
  auto noAlpha=std::make_shared<VolumeIntegralShockCapturingHG3D>(indicator,dg,flux);
  DGHyperbolicParabolicOperator3D disabled(hyper(ref,local.meshPtr(),noAlpha,flux),localBR1), plain(hyper(ref,local.meshPtr(),dg,flux),localBR1);
  const auto smooth=disabled.hyperbolicOperator().sample([&](double,double,double) {
    return equation.primitiveToConservative(1,.2,-.08,.04,1);
  });
  require(indicator.computeAlphaWithMPIInterfaceFaces(ref,local.mesh(),equation,smooth,local,exchange).isZero(0),"Uniform state did not switch HG off.");
  require(distance(disabled.computeRHSWithMPIInterfaceFaces(smooth,0,local,exchange),plain.computeRHSWithMPIInterfaceFaces(smooth,0,local,exchange))==0,"alpha=0 changed smooth NS discretization.");

  auto hg=std::make_shared<VolumeIntegralShockCapturingHG3D>(indicator,dg,flux);
  DGHyperbolicParabolicOperator3D ns(hyper(ref,local.meshPtr(),hg,flux),localBR1);
  auto bad=state;
  if(mpi.rank()==0) bad.var(0)(0,0)=-1;
  failure([&] { ns.computeRHSWithMPIInterfaceFaces(bad,0,local,exchange); },comm);
  for(auto mode : {HybridVolumeMode3D::kIndicatorBlend,HybridVolumeMode3D::kFullFiniteVolume}) {
    auto brokenHG=std::make_shared<VolumeIntegralShockCapturingHG3D>(indicator,dg,
        std::make_shared<FailingFlux>(mpi.rank()==0),nullptr,SubcellFiniteVolumeReconstruction3D::kFirstOrder,mode);
    DGHyperbolicParabolicOperator3D broken(hyper(ref,local.meshPtr(),brokenHG,flux),localBR1);
    failure([&] { broken.computeRHSWithMPIInterfaceFaces(state,0,local,exchange); },comm);
  }
  require(distance(ns.computeRHSWithMPIInterfaceFaces(state,0,local,exchange),
      extractLocalField3D(DGHyperbolicParabolicOperator3D(hyper(ref,mesh,hg,flux),serialBR1).computeRHS(global,0),local))<3e-10,
      "Exchange cache unusable after local HG failure.");

  // An actual positivity correction must preserve every conservative cell mean.
  auto undershoot=state;
  if(mpi.rank()==0) undershoot.var(4)(0,0)=-.1;
  const auto before=integral(ref,local.mesh(),undershoot);
  EulerPositivityPreservingHook3D limiter;
  limiter.applyWithMPI(ns.hyperbolicOperator(),undershoot,comm);
  require((integral(ref,local.mesh(),undershoot)-before).cwiseAbs().maxCoeff()<2e-13,"NS stage limiter changed conservative integrals.");
  require(limiter.globalCumulativeStatistics(comm).pressureLimitedElements>0,"Pressure scaling was not exercised.");
}

void walls(const MPIEnvironment& mpi) {
  const auto comm=mpi.communicator();const OrthonormalLegendre3D ref(3);
  auto mesh=std::make_shared<CartesianHexMesh3D>(0,1,0,1,0,1,4,2,2,ref);
  const auto local=buildStaticLocalCartesianMesh3D(0,1,0,1,0,1,4,2,2,ref,
      StaticElementPartition3D(4,2,2,mpi.rank(),mpi.size()));
  const MPIInterfaceExchangeCache3D exchange(local,ref,comm);
  auto hb=std::make_shared<HyperbolicBoundaryRegistry3D>();
  auto pb=std::make_shared<ParabolicBoundaryRegistry3D>();
  for(const char* name:{"left","right","bottom","top","back","front"}) {
    hb->registerBoundary(name,std::make_shared<SlipWallEulerBoundary3D>());
    pb->registerBoundary(name,std::make_shared<NoSlipAdiabaticWallNavierStokesBoundary3D>());
  }
  auto hg=std::make_shared<VolumeIntegralShockCapturingHG3D>();
  auto flux=std::make_shared<RusanovFlux3D>();auto equation=std::make_shared<EulerEquation3D>(1.4);
  DGSpatialOperator3D globalH(ref,mesh,equation,flux,hb,hg),localH(ref,local.meshPtr(),equation,flux,hb,hg);
  auto global=globalH.sample([&](double x,double y,double z) {
    return equation->primitiveToConservative(1,.1*x,-.03*y,.02*z,1);
  });
  for(int q=0;q<ref.numNodes();++q) {
    const double mode=ref.lineReference().vandermonde()(q%ref.numNodes1D(),3);
    global.var(0)(q,0)+=.15*mode;
    global.var(4)(q,0)+=.2*mode;
  }
  const auto state=extractLocalField3D(global,local);
  DGHyperbolicParabolicOperator3D serial(globalH,std::make_shared<BR1ParabolicOperator3D>(ref,mesh,diffusion(),pb)),
      distributed(localH,std::make_shared<BR1ParabolicOperator3D>(ref,local,diffusion(),pb));
  const auto alpha=hg->indicator().computeAlphaWithMPIInterfaceFaces(ref,local.mesh(),*equation,state,local,exchange);
  require(mpiAllReduceMax(alpha.maxCoeff(),comm)>.1,"Viscous wall test did not activate HG.");
  const auto rhs=distributed.computeRHSWithMPIInterfaceFaces(state,0,local,exchange);
  require(mpiAllReduceMax(distance(rhs,extractLocalField3D(serial.computeRHS(global),local)),comm)<3e-10,
      "NS HG with real adiabatic no-slip walls differs from serial.");
  const auto rate=integral(ref,local.mesh(),rhs);
  for(int v:{0,4}) require(std::abs(mpiAllReduceSum(rate(v),comm))<2e-11,
      "Closed stationary adiabatic walls do not conserve mass/energy with HG.");
  for(auto method:methods()) {
    auto actual=state,expected=global;
    DGHyperbolicParabolicSolver3D(distributed,method,std::make_shared<EulerPositivityPreservingHook3D>())
        .advanceOneStepWithMPIInterfaceFaces(actual,0,1e-5,local,exchange);
    DGHyperbolicParabolicSolver3D(serial,method,std::make_shared<EulerPositivityPreservingHook3D>())
        .advanceOneStep(expected,0,1e-5);
    require(mpiAllReduceMax(distance(actual,extractLocalField3D(expected,local)),comm)<3e-12,
        "NS HG wall RK stages differ from serial.");
  }
}

void retries(const MPIEnvironment& mpi) {
  const auto comm=mpi.communicator(); const OrthonormalLegendre3D ref(2);
  const auto local=buildStaticLocalCartesianMesh3D(0,1,0,1,0,1,4,2,2,ref,
      StaticElementPartition3D(4,2,2,mpi.rank(),mpi.size()),{true,true,true});
  const MPIInterfaceExchangeCache3D exchange(local,ref,comm);
  auto flux=std::make_shared<RusanovFlux3D>();
  auto hg=std::make_shared<VolumeIntegralShockCapturingHG3D>();
  const SourceTermFunction3D sink=[](const HyperbolicEquation3D&,const Eigen::VectorXd&,
      const Eigen::Vector3d&,double) { EulerState3D s=EulerState3D::Zero(); s(0)=-3; return Eigen::VectorXd(s); };
  const auto h=hyper(ref,local.meshPtr(),hg,flux,sink);
  DGHyperbolicParabolicOperator3D ns(h,std::make_shared<BR1ParabolicOperator3D>(ref,local,diffusion()));
  const auto initial=h.sample([](double,double,double) { return EulerEquation3D(1.4).primitiveToConservative(1,0,0,0,1); });
  for(auto method : methods()) {
    auto pos=std::make_shared<EulerPositivityPreservingHook3D>();
    DGHyperbolicParabolicSolver3D solver(ns,method,pos);
    auto state=initial;
    failure([&] { solver.advanceOneStepWithMPIInterfaceFaces(state,0,1,local,exchange); },comm,true);
    require(distance(state,initial)==0,"Failed NS stage did not roll back.");
    const auto accepted=solver.advanceOneStepWithMPIInterfaceFacesAndRetry(state,0,1,local,exchange);
    require(accepted.rejectedAttempts>0 && accepted.acceptedTimeStep<1,"NS positivity retry not exercised.");
    auto expected=initial;
    solver.advanceOneStepWithMPIInterfaceFaces(expected,0,accepted.acceptedTimeStep,local,exchange);
    require(distance(state,expected)==0,"Retry did not recompute the full NS step from its backup.");
    const double mass=mpiAllReduceSum(integral(ref,local.mesh(),state)(0),comm);
    require(std::abs(mass-(1-3*accepted.acceptedTimeStep))<2e-13,"Retry time/integrated source inconsistent.");
    state=initial;
    failure([&] { solver.advanceOneStepWithMPIInterfaceFacesAndRetry(state,0,1,local,exchange,{1,.5,1e-14}); },comm,true);
    require(distance(state,initial)==0,"Exhausted retry changed caller state.");
    failure([&] { solver.advanceOneStepWithMPIInterfaceFacesAndRetry(state,0,1,local,exchange,{8,.5,.9}); },comm,true);
    require(distance(state,initial)==0,"Minimum-dt rejection changed state.");
    if(mpi.size()==1) {
      const auto serial=buildStaticLocalCartesianMesh3D(0,1,0,1,0,1,4,2,2,ref,StaticElementPartition3D(4,2,2,0,1),{true,true,true});
      DGHyperbolicParabolicOperator3D serialNS(hyper(ref,serial.meshPtr(),hg,flux,sink),
          std::make_shared<BR1ParabolicOperator3D>(ref,serial,diffusion()));
      DGHyperbolicParabolicSolver3D serialSolver(serialNS,method,std::make_shared<EulerPositivityPreservingHook3D>());
      auto serialState=initial;
      const auto result=serialSolver.advanceOneStepWithRetry(serialState,0,1);
      require(result.acceptedTimeStep==accepted.acceptedTimeStep && distance(serialState,expected)<1e-14,"Serial/MPI NS retry differs.");
    }
    auto generic=std::make_shared<GenericFailingHook>(mpi.rank()==0);
    auto sequence=std::make_shared<SequentialHyperbolicStageHook3D>();
    sequence->append(generic);sequence->append(pos);
    DGHyperbolicParabolicSolver3D broken(ns,method,sequence);
    failure([&] { broken.advanceOneStepWithMPIInterfaceFacesAndRetry(state,0,.01,local,exchange); },comm);
    require(generic->calls==1 && distance(state,initial)==0,"Generic hook error was retried or changed state.");
    if(mpi.size()>1) failure([&] { solver.advanceOneStepWithMPIInterfaceFacesAndRetry(state,0,.01,local,exchange,
        {mpi.rank()==0 ? 3:4,.5,1e-14}); },comm);
  }
}
} // namespace

int main(int argc,char** argv) {
  const dgsem::MPIEnvironment mpi(argc,argv);
  try {
    require(mpi.size()==1 || mpi.size()==4,"NS shock-capturing regression needs one or four ranks.");
    composition(mpi,false);composition(mpi,true);walls(mpi);retries(mpi);
    if(mpi.isRoot()) std::cout<<"NS3D DG/FV + BR1 + positivity/retry regression passed.\n";
    return 0;
  } catch(const std::exception& error) { std::cerr<<error.what()<<'\n'; return 1; }
}
