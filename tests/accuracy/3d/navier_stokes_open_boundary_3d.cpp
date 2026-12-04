#include "tests/common/test_utils_3d.hpp"
#include "examples/3d/navier_stokes/open_boundary_problem_3d.hpp"
#include "examples/3d/navier_stokes/curvilinear_mms_mesh_3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"
#include <Eigen/Geometry>
#include <iostream>

namespace {
using namespace dgsem;
using dgsem::test::require;
namespace ns=dgsem::examples::ns3d;
const EulerEquation3D eq(1.4);
void near(double a,double b,double tol,const char* message) { require(std::isfinite(a) && std::abs(a-b)<tol,message); }
void vectorNear(const Eigen::VectorXd& a,const Eigen::VectorXd& b,double tol,const char* message) {
  require(a.size()==b.size() && a.allFinite() && b.allFinite() && (a-b).cwiseAbs().maxCoeff()<tol,message);
}
template<class F> void rejected(F&& f) { bool caught=false; try { f(); } catch (const std::exception&) { caught=true; } require(caught,"Invalid open boundary was accepted."); }
std::shared_ptr<HyperbolicParabolicTimeIntegrator3D> integrator(const std::string& s) {
  if (s=="ssprk3") return std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>();
  if (s=="ck2n54") return std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>();
  return std::make_shared<RK4HyperbolicParabolicIntegrator3D>();
}
void contracts() {
  const CompressibleNavierStokesDiffusion3D model(eq,.04,.72);
  HyperbolicFaceGeometry3D hf; hf.coordinate={.2,.3,.4}; hf.outwardNormal={-1,0,0};
  ParabolicFaceGeometry3D pf; pf.coordinate=hf.coordinate; pf.outwardNormal=hf.outwardNormal;
  const EulerPrimitiveState3D ref{1.2,.3,.1,-.05,1.1};
  const auto u=eq.primitiveToConservative(1,.2,-.1,.15,1);
  const auto w=model.gradientVariables(u);
  Eigen::Matrix<double,5,3> g;
  g<<.1,.2,.3,.3,-.4,.2,.7,.6,-.1,-.2,.8,-.3,-.4,.8,1.1;
  for (const auto& pair : {makeSubsonicInflowNavierStokesBoundary3D(ref),makeCharacteristicFarfieldNavierStokesBoundary3D(ref),
      makeDirichletNavierStokesBoundary3D(ref)}) {
    const auto exterior=pair.hyperbolic->exteriorState(eq,hf,u,.2);
    vectorNear(pair.parabolic->boundaryGradientVariables(model,pf,w,.2),model.gradientVariables(exterior),3e-14,
        "Euler and BR1 inlet traces disagree or were averaged twice.");
    vectorNear(pair.parabolic->normalViscousFlux(model,pf,w,g.col(0),g.col(1),g.col(2),.2),
        model.normalViscousFlux(w,g.col(0),g.col(1),g.col(2),pf.outwardNormal),2e-14,
        "Trixi Dirichlet Divergence must use inner flux, including inner velocity work.");
  }
  auto inlet=makeSubsonicInflowNavierStokesBoundary3D(ref);
  const auto selected=inlet.hyperbolic->exteriorState(eq,hf,u,0);
  vectorNear(selected,SubsonicInflowEulerBoundary3D(ref).exteriorState(eq,hf,u,0),2e-14,"Inlet changed the Euler characteristic construction.");
  require(std::abs(eq.pressure(selected)-ref.pressure)>1e-3,"Subsonic inlet incorrectly fixed every thermodynamic variable.");
  const auto sonicIn=makeSupersonicInflowNavierStokesBoundary3D(EulerPrimitiveState3D{1,2,.1,0,1});
  const auto sonicU=sonicIn.hyperbolic->exteriorState(eq,hf,u,0);
  near(eq.velocity(sonicU)(0),2,1e-14,"Supersonic inlet lost prescribed velocity.");
  hf.outwardNormal={1,0,0}; pf.outwardNormal=hf.outwardNormal;
  auto outlet=makePressureOutflowNavierStokesBoundary3D(.95);
  vectorNear(outlet.hyperbolic->exteriorState(eq,hf,u,0),SubsonicOutflowEulerBoundary3D(.95).exteriorState(eq,hf,u,0),2e-14,"Pressure outlet changed normal outflow.");
  vectorNear(outlet.parabolic->boundaryGradientVariables(model,pf,w),w,1e-14,"Outlet imposed Dirichlet W instead of extrapolation.");
  const auto fast=eq.primitiveToConservative(1,2,0,0,1);
  vectorNear(outlet.hyperbolic->exteriorState(eq,hf,fast,0),fast,1e-14,"Supersonic branch must ignore prescribed outlet pressure.");
  vectorNear(makeSupersonicOutflowNavierStokesBoundary3D().hyperbolic->exteriorState(eq,hf,fast,0),fast,1e-14,"Supersonic outlet changed state.");
  rejected([&] { makeSupersonicOutflowNavierStokesBoundary3D().hyperbolic->exteriorState(eq,hf,u,0); });
  const auto reverse=eq.primitiveToConservative(1,-.2,.13,0,1);
  rejected([&] { outlet.hyperbolic->exteriorState(eq,hf,reverse,0); });
  const auto stagnation=eq.primitiveToConservative(1,-1e-15,0,0,1);
  require(makePressureOutflowNavierStokesBoundary3D(1).hyperbolic->exteriorState(eq,hf,stagnation,0).allFinite(),
      "Roundoff-scale stagnation velocity was classified as finite backflow.");
  rejected([&] { makePressureOutflowNavierStokesBoundary3D(.95,[](const Eigen::Vector3d&,double) {
    return EulerPrimitiveState3D{1,.3,0,0,1}; }).hyperbolic->exteriorState(eq,hf,reverse,0); });
  auto backflow=[](const Eigen::Vector3d&,double) { return EulerPrimitiveState3D{.9,-.3,.1,0,.95}; };
  const auto paired=makePressureOutflowNavierStokesBoundary3D(.95,backflow);
  const auto exterior=paired.hyperbolic->exteriorState(eq,hf,reverse,.2);
  require(eq.normalVelocity(exterior,hf.outwardNormal)<0,"Backflow reference did not select incoming characteristics.");
  vectorNear(paired.parabolic->boundaryGradientVariables(model,pf,model.gradientVariables(reverse),.2),model.gradientVariables(exterior),2e-14,"Backflow omitted BR1 inflow trace.");
  // The nominal reference points outward but the reconstructed local flow is
  // inward: entropy/tangential velocity must come from the incoming reservoir.
  const auto reversal=makeCharacteristicFarfieldNavierStokesBoundary3D(EulerPrimitiveState3D{.5,.1,.37,-.21,1});
  const auto rb=reversal.hyperbolic->exteriorState(eq,hf,reverse,0);
  require(eq.normalVelocity(rb,hf.outwardNormal)<0,"Reversal test did not select inflow.");
  near(eq.velocity(rb)(1),.37,3e-14,"Farfield used outgoing tangential data during local reversal.");
  near(eq.pressure(rb)/std::pow(eq.density(rb),1.4),1/std::pow(.5,1.4),3e-14,"Farfield used outgoing entropy during reversal.");
  // Normal-gradient projection must KEEP tangential cross shear.
  const auto projected=makePressureOutflowNavierStokesBoundary3D(1,{},ViscousOpenBoundaryTreatment3D::kZeroNormalGradient);
  Eigen::Matrix<double,5,3> tangent=g; tangent.col(0).segment<4>(1).setZero();
  const auto flux=projected.parabolic->normalViscousFlux(model,pf,w,g.col(0),g.col(1),g.col(2));
  vectorNear(flux,model.normalViscousFlux(w,tangent.col(0),tangent.col(1),tangent.col(2),pf.outwardNormal),2e-14,"Normal derivative projection is incorrect.");
  require(std::abs(flux(2))>1e-4,"Zero normal derivative incorrectly removed tangential shear.");
  const auto rotation=Eigen::AngleAxisd(.47,Eigen::Vector3d(1,2,-1).normalized()).toRotationMatrix();
  auto rp=pf; rp.outwardNormal=7*rotation*pf.outwardNormal; rp.coordinate=rotation*pf.coordinate;
  Eigen::VectorXd rw=w; rw.segment<3>(1)=rotation*w.segment<3>(1);
  Eigen::Matrix<double,5,3> rg=g; rg.row(0)=g.row(0)*rotation.transpose(); rg.block<3,3>(1,0)=rotation*g.block<3,3>(1,0)*rotation.transpose(); rg.row(4)=g.row(4)*rotation.transpose();
  auto expected=flux; expected.segment<3>(1)=rotation*flux.segment<3>(1);
  vectorNear(projected.parabolic->normalViscousFlux(model,rp,rw,rg.col(0),rg.col(1),rg.col(2)),expected,4e-14,"Rotated/scaled normal outlet flux is inconsistent.");
  const auto zmodel=CompressibleNavierStokesDiffusion3D(eq,0,.72);
  vectorNear(outlet.parabolic->normalViscousFlux(zmodel,pf,w,g.col(0),g.col(1),g.col(2)),Eigen::VectorXd::Zero(5),1e-30,"Zero mu outlet flux is nonzero.");
  hf.outwardNormal={-1,0,0};
  const double mach=.2/std::sqrt(1.4),factor=1+.2*mach*mach;
  const auto total=makeTotalConditionInflowNavierStokesBoundary3D(std::pow(factor,3.5),factor,Eigen::Vector3d(1,0,0));
  const auto base=eq.primitiveToConservative(1,.2,0,0,1);
  vectorNear(total.hyperbolic->exteriorState(eq,hf,base,0),base,3e-12,"Total-condition inlet fails uniform state.");
  const auto timed=makeDirichletNavierStokesBoundary3D([](const Eigen::Vector3d& x,double t) { return EulerPrimitiveState3D{1,.2+x(1)*t,0,0,1+t}; });
  near(eq.pressure(timed.hyperbolic->exteriorState(eq,hf,u,.3)),1.3,2e-14,"Callback ignored time.");
  rejected([&] { makeTotalConditionInflowNavierStokesBoundary3D([](const Eigen::Vector3d&,double){return 1.;},
    [](const Eigen::Vector3d&,double){return 1.;},[](const Eigen::Vector3d&,double)->Eigen::Vector3d{return Eigen::Vector3d::Zero();})
    .hyperbolic->exteriorState(eq,hf,u,0); });
  rejected([] { makeDirichletNavierStokesBoundary3D(EulerPrimitiveBoundaryFunction3D{}); });
  rejected([] { makePressureOutflowNavierStokesBoundary3D(-1); });
  rejected([] { makeTotalConditionInflowNavierStokesBoundary3D(1,1,Eigen::Vector3d::Zero()); });
  rejected([&] { auto bad=pf; bad.outwardNormal.setZero(); outlet.parabolic->boundaryGradientVariables(model,bad,w); });
  rejected([&] { auto bad=w; bad(4)=-1; outlet.parabolic->boundaryGradientVariables(model,pf,bad); });
}
void namedUniformPaths(const MPIEnvironment& mpi) {
  const OrthonormalLegendre3D ref(2);
  const auto local=buildStaticLocalCartesianMesh3D(0,1,0,1,0,1,3,3,3,ref,StaticElementPartition3D(3,3,3,mpi.rank(),mpi.size()),{false,true,true});
  const MPIInterfaceExchangeCache3D exchange(local,ref,mpi.communicator());
  for (int path=0;path<3;++path) {
    const double speed=path==2 ? 2.:.2;
    const EulerPrimitiveState3D primitive{1,speed,0,0,1};
    const auto initial=eq.primitiveToConservative(1,speed,0,0,1);
    auto hb=std::make_shared<HyperbolicBoundaryRegistry3D>(); auto pb=std::make_shared<ParabolicBoundaryRegistry3D>();
    NavierStokesOpenBoundaryPair3D inlet,outlet;
    if (path==0) inlet=makeSubsonicInflowNavierStokesBoundary3D(primitive);
    else if (path==1) {
      const double factor=1+.2*speed*speed/1.4;
      inlet=makeTotalConditionInflowNavierStokesBoundary3D(std::pow(factor,3.5),factor,Eigen::Vector3d(1,0,0));
    } else inlet=makeSupersonicInflowNavierStokesBoundary3D(primitive);
    outlet=path==2 ? makeSupersonicOutflowNavierStokesBoundary3D():makePressureOutflowNavierStokesBoundary3D(1);
    inlet.registerBoundary("left",*hb,*pb);outlet.registerBoundary("right",*hb,*pb);
    DGSpatialOperator3D h(ref,local.meshPtr(),std::make_shared<EulerEquation3D>(eq),std::make_shared<RusanovFlux3D>(),hb);
    auto br1=std::make_shared<BR1ParabolicOperator3D>(ref,local,std::make_shared<CompressibleNavierStokesDiffusion3D>(eq,.01,.72),pb);
    DGHyperbolicParabolicSolver3D solver(DGHyperbolicParabolicOperator3D(h,br1),integrator("rk4"));
    auto state=h.sample([&](double,double,double) { return initial; });const auto first=state;
    for(int step=0;step<3;++step)solver.advanceOneStepWithMPIInterfaceFaces(state,.0001*step,.0001,local,exchange);
    for(int v=0;v<5;++v)require((state.var(v)-first.var(v)).cwiseAbs().maxCoeff()<3e-13,"Named inlet/outlet pair failed full NS uniform evolution.");
  }
}
ns::OpenBoundaryDiagnostics3D runCase(const ns::OpenBoundaryProblem3D& problem,int degree,int k,int rank,int ranks,MPI_Comm comm,
    const std::string& method="rk4",bool split=true,bool curved=false) {
  const OrthonormalLegendre3D ref(degree);
  const StaticElementPartition3D partition(k,k,k,rank,ranks);
  auto local=buildStaticLocalCartesianMesh3D(0,1,0,1,0,1,k,k,k,ref,partition,problem.periodicity());
  if (curved) {
    auto mapping=[](double r,double s,double t) -> Eigen::Vector3d {
      // Curved inlet/outlet normals, unit volume: triangular shear map.
      return {.5*(r+1)+.025*std::sin(ns::kPi*s/2)*std::cos(ns::kPi*t/2),.5*(s+1),.5*(t+1)};
    };
    local=buildStaticLocalCurvilinearHexMesh3D(k,k,k,ref,partition,mapping,problem.periodicity());
  }
  const MPIInterfaceExchangeCache3D exchange(local,ref,comm);
  auto hb=std::make_shared<HyperbolicBoundaryRegistry3D>(); auto pb=std::make_shared<ParabolicBoundaryRegistry3D>(); problem.boundaries(*hb,*pb);
  std::shared_ptr<VolumeIntegral3D> volume=std::make_shared<StandardVolumeIntegral3D>();
  if (split) volume=std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<EulerRanochaFlux3D>());
  DGSpatialOperator3D h(ref,local.meshPtr(),std::make_shared<EulerEquation3D>(problem.equation()),std::make_shared<RusanovFlux3D>(),hb,volume,problem.source());
  auto br1=std::make_shared<BR1ParabolicOperator3D>(ref,local,std::make_shared<CompressibleNavierStokesDiffusion3D>(problem.diffusion()),pb);
  DGHyperbolicParabolicOperator3D spatial(h,br1);
  const auto initial=h.sample([&](double x,double y,double z) { return problem.initial({x,y,z}); });
  auto state=initial; DGHyperbolicParabolicSolver3D solver(spatial,integrator(method));
  for (int step=0;step<3;++step) solver.advanceOneStepWithMPIInterfaceFaces(state,.0001*step,.0001,local,exchange);
  const auto d=ns::analyzeOpenBoundary3D(spatial,*br1,state,initial,problem,.0003,local,exchange);
  near(d.volume,1,3e-12,"Open geometry volume is incorrect.");
  for (double balance:d.balance) near(balance,0,3e-11,"Open NS instantaneous numerical boundary/source balance failed.");
  require(d.rhoMin>0 && d.pMin>0 && std::isfinite(d.combined),"Invalid short open NS evolution.");
  if (problem.kind=="uniform" || (problem.kind=="channel" && degree>=4)) {
    require(d.stateDrift<3e-12 && d.l2.segment<4>(1).maxCoeff()<3e-12,"Representable open equilibrium drifted.");
    require(d.rhsMax<2e-9,"Representable open equilibrium has a large residual.");
  }
  return d;
}
void callbackFailure(const MPIEnvironment& mpi) {
  const OrthonormalLegendre3D ref(2);
  const auto local=buildStaticLocalCartesianMesh3D(0,1,0,1,0,1,3,3,3,ref,StaticElementPartition3D(3,3,3,mpi.rank(),mpi.size()));
  const MPIInterfaceExchangeCache3D exchange(local,ref,mpi.communicator());
  auto hb=std::make_shared<HyperbolicBoundaryRegistry3D>(); auto pb=std::make_shared<ParabolicBoundaryRegistry3D>();
  auto fail=std::make_shared<bool>(true);
  const auto pair=makeDirichletNavierStokesBoundary3D([&](const Eigen::Vector3d&,double t) {
    if (mpi.rank()==0 && t>0 && *fail) throw std::runtime_error("injected open boundary callback failure");
    return EulerPrimitiveState3D{1,.2,0,0,1};
  });
  for (const char* name:{"left","right","bottom","top","back","front"}) pair.registerBoundary(name,*hb,*pb);
  DGSpatialOperator3D h(ref,local.meshPtr(),std::make_shared<EulerEquation3D>(eq),std::make_shared<RusanovFlux3D>(),hb);
  auto br1=std::make_shared<BR1ParabolicOperator3D>(ref,local,std::make_shared<CompressibleNavierStokesDiffusion3D>(eq,.01,.72),pb);
  DGHyperbolicParabolicSolver3D solver(DGHyperbolicParabolicOperator3D(h,br1),integrator("ck2n54"));
  auto state=h.sample([](double,double,double) { return eq.primitiveToConservative(1,.2,0,0,1); }); const auto initial=state;
  rejected([&] { solver.advanceOneStepWithMPIInterfaceFaces(state,0,.0001,local,exchange); });
  for (int v=0;v<5;++v) require((state.var(v)-initial.var(v)).cwiseAbs().maxCoeff()==0,"Failed open-boundary step changed caller state.");
  *fail=false;
  solver.advanceOneStepWithMPIInterfaceFaces(state,0,.0001,local,exchange);
  for (int v=0;v<5;++v) require((state.var(v)-initial.var(v)).cwiseAbs().maxCoeff()<1e-13,"Open callback failure left stale exchanges.");
}
}  // namespace
int main(int argc,char** argv) {
  const MPIEnvironment mpi(argc,argv);
  try {
    contracts();
    namedUniformPaths(mpi);
    ns::OpenBoundaryProblem3D uniform; uniform.kind="uniform";
    for (bool split:{false,true}) for (const std::string method:{"rk4","ssprk3","ck2n54"})
      (void)runCase(uniform,3,3,mpi.rank(),mpi.size(),mpi.communicator(),method,split);
    (void)runCase(uniform,3,3,mpi.rank(),mpi.size(),mpi.communicator(),"rk4",true,true);
    ns::OpenBoundaryProblem3D channel;
    (void)runCase(channel,4,3,mpi.rank(),mpi.size(),mpi.communicator());
    (void)runCase(channel,3,3,mpi.rank(),mpi.size(),mpi.communicator());
    ns::OpenBoundaryProblem3D mms; mms.kind="mms";
    const auto coarse=runCase(mms,3,2,mpi.rank(),mpi.size(),mpi.communicator());
    const auto fine=runCase(mms,3,4,mpi.rank(),mpi.size(),mpi.communicator());
    require(fine.combined<coarse.combined,"Open manufactured error did not improve.");
    (void)runCase(mms,3,3,mpi.rank(),mpi.size(),mpi.communicator(),"rk4",true,true);
    for(const std::string method:{"ssprk3","ck2n54"})(void)runCase(mms,3,3,mpi.rank(),mpi.size(),mpi.communicator(),method);
    callbackFailure(mpi);
#if DGSEM_USE_MPI
    for (const auto& p:{channel,mms}) {
      const auto distributed=runCase(p,3,3,mpi.rank(),mpi.size(),mpi.communicator());
      const auto serial=runCase(p,3,3,0,1,MPI_COMM_SELF);
      near(distributed.combined,serial.combined,5e-14,"Open error depends on rank count.");
      for (int v=0;v<5;++v) { near(distributed.total[v],serial.total[v],3e-13,"Open integral depends on ranks."); near(distributed.netOut[v],serial.netOut[v],3e-13,"Open boundary flux depends on ranks."); }
    }
#endif
    if (mpi.isRoot()) std::cout<<"NS3D open traces/characteristics/backflow/normal gradients/curved/RK/balances/MPI/rollback tests passed\n";
  } catch (const std::exception& error) {
    std::cerr<<"rank "<<mpi.rank()<<": "<<error.what()<<'\n';
#if DGSEM_USE_MPI
    MPI_Abort(mpi.communicator(),1);
#endif
    return 1;
  }
}
