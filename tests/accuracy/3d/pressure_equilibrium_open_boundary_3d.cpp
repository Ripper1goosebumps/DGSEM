#include "tests/common/test_utils_3d.hpp"
#include "examples/3d/navier_stokes/pressure_equilibrium_open_problem_3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"
#include <Eigen/Geometry>
#include <iostream>

namespace {
using namespace dgsem;
using dgsem::test::require;
namespace pe=dgsem::examples::pe_open3d;
using Equation=pe::Equation;using Model=pe::Model;
void near(double a,double b,double tolerance,const char* message) {
  require(std::isfinite(a) && std::isfinite(b) && std::abs(a-b)<=tolerance,message);
}
void near(const Eigen::VectorXd& a,const Eigen::VectorXd& b,double tolerance,const char* message) {
  require(a.size()==b.size() && a.allFinite() && b.allFinite() && (a-b).cwiseAbs().maxCoeff()<=tolerance,message);
}
template<class F>void rejected(F&& f) {
  bool caught=false;try{f();}catch(const std::exception&){caught=true;}require(caught,"Invalid PE open boundary accepted.");
}
double magnitude(const Field3D& a) {double m=0;for(int v=0;v<a.numVars();++v)m=std::max(m,a.var(v).cwiseAbs().maxCoeff());return m;}
double difference(const Field3D& a,const Field3D& b) {a.assertCompatible(b,"PE open test");double m=0;for(int v=0;v<a.numVars();++v)m=std::max(m,(a.var(v)-b.var(v)).cwiseAbs().maxCoeff());return m;}
std::shared_ptr<HyperbolicParabolicTimeIntegrator3D> method(int i) {
  if(i==1)return std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>();
  if(i==2)return std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>();
  return std::make_shared<RK4HyperbolicParabolicIntegrator3D>();
}
void contracts() {
  const Equation eq(Eigen::Vector2d(1.4,5./3),Eigen::Vector2d(1,7));
  const Model model(eq,std::make_shared<ConstantMulticomponentTransport3D>(.03,.04,Eigen::Vector2d::Constant(.02)));
  const auto inner=eq.primitiveToConservativeWithTheta(.2,.1,-.05,1.1,Eigen::Vector2d(.9,.3),2.1);
  const auto reference=eq.primitiveToConservativeWithTheta(.3,-.05,.08,1.2,Eigen::Vector2d(.4,.8),1.8);
  const auto w=model.gradientVariables(inner);
  Eigen::MatrixXd gradient(6,3);gradient<<.1,.2,.3,.3,-.4,.2,.7,.6,-.1,-.2,.8,-.3,-.4,.8,1.1,.02,-.03,.04;
  HyperbolicFaceGeometry3D hf;hf.coordinate={.2,.3,.4};hf.outwardNormal={-1,0,0};
  ParabolicFaceGeometry3D pf;pf.coordinate=hf.coordinate;pf.outwardNormal=hf.outwardNormal;
  for(const auto& pair:{makeSubsonicInflowPressureEquilibriumNSBoundary3D(reference),
      makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(reference),makeDirichletPressureEquilibriumNSBoundary3D(reference)}) {
    const auto exterior=pair.hyperbolic->exteriorState(eq,hf,inner,.2);
    near(pair.parabolic->boundaryGradientVariablesWithState(model,pf,inner,w,.2),model.gradientVariables(exterior),3e-14,"PE hyperbolic/BR1 inlet state mismatch.");
    near(pair.parabolic->normalViscousFluxWithState(model,pf,inner,w,gradient.col(0),gradient.col(1),gradient.col(2),.2),
        model.normalViscousFlux(w,gradient.col(0),gradient.col(1),gradient.col(2),pf.outwardNormal),3e-14,"PE Dirichlet divergence replaced inner work or diffusion enthalpy.");
    near(eq.theta(exterior),eq.theta(reference),1e-14,"Inflow reset independent theta.");
    near(eq.massFractions(exterior),eq.massFractions(reference),2e-14,"Inflow lost reference composition.");
  }
  auto far=makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(reference);
  auto changed=inner;changed(eq.thetaIndex())*=1.15;
  near(model.gradientVariables(changed),w,0,"Test requires noninvertible W with independent theta.");
  const auto w1=far.parabolic->boundaryGradientVariablesWithState(model,pf,inner,w,0);
  const auto w2=far.parabolic->boundaryGradientVariablesWithState(model,pf,changed,w,0);
  require((w1-w2).norm()>1e-3,"BR1 discarded actual theta by reconstructing Q from W.");
  rejected([&]{far.parabolic->boundaryGradientVariables(model,pf,w,0);});
  rejected([&]{auto bad=w;bad(0)+=.1;far.parabolic->boundaryGradientVariablesWithState(model,pf,inner,bad,0);});

  hf.outwardNormal={1,0,0};pf.outwardNormal=hf.outwardNormal;
  const auto outlet=makePressureOutflowPressureEquilibriumNSBoundary3D(1.05);
  const auto out=outlet.hyperbolic->exteriorState(eq,hf,inner,0);
  near(eq.pressure(out),1.05,3e-14,"Subsonic outlet missed static pressure.");
  near(eq.theta(out),eq.theta(inner),0,"Outlet overwrote independent theta.");
  near(eq.massFractions(out),eq.massFractions(inner),2e-14,"Outlet changed advected material labels.");
  near(outlet.parabolic->boundaryGradientVariablesWithState(model,pf,inner,w),w,0,"Outflow incorrectly imposed a BR1 state.");
  const auto fast=eq.primitiveToConservativeWithTheta(3,0,0,1,Eigen::Vector2d(1,0),2.5);
  auto unused=makePressureOutflowPressureEquilibriumNSBoundary3D([](const Eigen::Vector3d&,double)->double{throw std::runtime_error("unused pressure");});
  near(unused.hyperbolic->exteriorState(eq,hf,fast,0),fast,0,"Supersonic exit evaluated outlet pressure.");
  near(makeSupersonicOutflowPressureEquilibriumNSBoundary3D().hyperbolic->exteriorState(eq,hf,fast,0),fast,0,"Supersonic outlet changed Q.");
  rejected([&]{makeSupersonicOutflowPressureEquilibriumNSBoundary3D().hyperbolic->exteriorState(eq,hf,inner,0);});
  hf.outwardNormal={-1,0,0};
  near(makeSupersonicInflowPressureEquilibriumNSBoundary3D(fast).hyperbolic->exteriorState(eq,hf,inner,0),fast,0,"Supersonic inlet lost Q.");
  rejected([&]{makeSupersonicInflowPressureEquilibriumNSBoundary3D(reference).hyperbolic->exteriorState(eq,hf,inner,0);});

  hf.outwardNormal={1,0,0};pf.outwardNormal=hf.outwardNormal;
  const auto reverse=eq.primitiveToConservativeWithTheta(-.2,.1,0,1,Eigen::Vector2d(.8,.2),2.2);
  const auto back=eq.primitiveToConservativeWithTheta(-.3,-.2,.05,1.05,Eigen::Vector2d(.2,.8),1.7);
  rejected([&]{outlet.hyperbolic->exteriorState(eq,hf,reverse,0);});
  rejected([&]{makePressureOutflowPressureEquilibriumNSBoundary3D(1,[reference](const Eigen::Vector3d&,double){return reference;}).hyperbolic->exteriorState(eq,hf,reverse,0);});
  const auto backPair=makePressureOutflowPressureEquilibriumNSBoundary3D(1,[back](const Eigen::Vector3d&,double){return back;});
  const auto b=backPair.hyperbolic->exteriorState(eq,hf,reverse,0);
  const auto noOutletPressure=makePressureOutflowPressureEquilibriumNSBoundary3D(
      [](const Eigen::Vector3d&,double)->double{throw std::runtime_error("unused backflow pressure");},
      [back](const Eigen::Vector3d&,double){return back;});
  near(noOutletPressure.hyperbolic->exteriorState(eq,hf,reverse,0),b,0,"Backflow evaluated the outgoing pressure constraint.");
  near(eq.theta(b),eq.theta(back),0,"Backflow used inner theta.");
  near(eq.massFractions(b),eq.massFractions(back),2e-14,"Backflow used inner composition.");
  near(backPair.parabolic->boundaryGradientVariablesWithState(model,pf,reverse,model.gradientVariables(reverse)),model.gradientVariables(b),2e-14,"Backflow BR1 trace inconsistent.");
  const auto stagnation=eq.primitiveToConservative(0,0,0,1,Eigen::Vector2d(.8,.2));
  require(makePressureOutflowPressureEquilibriumNSBoundary3D(1).hyperbolic->exteriorState(eq,hf,stagnation,0).allFinite(),"Stagnation misclassified as backflow.");

  const auto projected=makePressureOutflowPressureEquilibriumNSBoundary3D(1.05,{},ViscousOpenBoundaryTreatment3D::kZeroNormalGradient);
  auto expected=gradient;expected.col(0).tail(5).setZero();
  const auto f=projected.parabolic->normalViscousFluxWithState(model,pf,inner,w,gradient.col(0),gradient.col(1),gradient.col(2));
  near(f,model.normalViscousFlux(w,expected.col(0),expected.col(1),expected.col(2),pf.outwardNormal),2e-14,"Normal derivative projection lost tangential shear or species consistency.");
  near(f(4)+f(5),0,0,"Outlet created net diffusive mass.");near(f(6),0,0,"Outlet created theta diffusion.");
  require(f.head<3>().norm()>1e-3,"Normal-gradient treatment erased tangential stress.");

  const Eigen::Matrix3d rotation=Eigen::AngleAxisd(.7,Eigen::Vector3d(2,1,-3).normalized()).toRotationMatrix();
  const auto rotate=[&](Eigen::VectorXd q){q.head<3>()=rotation*q.head<3>();return q;};
  const auto expectedQ=far.hyperbolic->exteriorState(eq,hf,inner,.2);
  hf.outwardNormal=7*rotation*Eigen::Vector3d::UnitX();
  near(makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(rotate(reference)).hyperbolic->exteriorState(eq,hf,rotate(inner),.2),rotate(expectedQ),4e-13,"Characteristic boundary depends on coordinate axis/normal length.");
  int calls=0;
  const auto timed=makeDirichletPressureEquilibriumNSBoundary3D(PressureEquilibriumStateFunction3D([&](const Eigen::Vector3d& x,double t){++calls;return eq.primitiveToConservativeWithTheta(t,x(1),0,1+t,Eigen::Vector2d(.8,.2),2+t);}));
  const auto qt=timed.hyperbolic->exteriorState(eq,hf,inner,.17);
  near(eq.theta(qt),2.17,1e-14,"Boundary ignored RK stage time.");require(calls==1,"Unexpected callback evaluations.");
  rejected([&]{auto bad=hf;bad.outwardNormal.setZero();far.hyperbolic->exteriorState(eq,bad,inner,0);});
  rejected([&]{far.hyperbolic->exteriorState(eq,hf,inner,std::numeric_limits<double>::quiet_NaN());});
  rejected([&]{far.hyperbolic->validateForEquation(EulerEquation3D(1.4));});
  rejected([&]{makeDirichletPressureEquilibriumNSBoundary3D(PressureEquilibriumStateFunction3D{});});
  rejected([&]{auto q=inner;q(4)=-1;makeDirichletPressureEquilibriumNSBoundary3D(q).hyperbolic->exteriorState(eq,hf,inner,0);});

  // Verify the actual theta-extended PDE's acoustic eigenvector independently
  // of its legacy gamma_mix numerical wave-speed estimate.
  const Eigen::Vector3d n=Eigen::Vector3d(1,2,-1).normalized();
  const double a=pressureEquilibriumBoundaryAcousticSpeed3D(eq,inner),rho=eq.density(inner);
  Eigen::VectorXd r=Eigen::VectorXd::Zero(7);r.head<3>()=eq.velocity(inner)+a*n;
  r(3)=eq.theta(inner)*a*a+.5*eq.velocity(inner).squaredNorm()+a*eq.velocity(inner).dot(n);
  r.segment<2>(4)=eq.massFractions(inner);
  const double eps=1e-6;
  const Eigen::VectorXd ar=(eq.normalFlux(inner+eps*r,n)-eq.normalFlux(inner-eps*r,n))/(2*eps);
  near(ar,(eq.normalVelocity(inner,n)+a)*r,3e-9,"Boundary acoustic speed is not the extended PDE eigenvalue.");
  require(std::abs(a-eq.soundSpeed(inner))>1e-3,"Independent-theta regression did not exercise closure mismatch.");
  (void)rho;
  // Exact absence, one-component degeneration, and more than two components.
  for(int components:{1,2,3}) {
    Equation e(Eigen::VectorXd::Constant(components,1.4),Eigen::VectorXd::Ones(components));
    Eigen::VectorXd partial=Eigen::VectorXd::Zero(components);partial(components-1)=1;
    const auto q=e.primitiveToConservative(.2,-.1,.05,1,partial);
    for(int d=0;d<3;++d)for(double sign:{-1.,1.}) {
      hf.outwardNormal=sign*Eigen::Vector3d::Unit(d);
      near(makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(q).hyperbolic->exteriorState(e,hf,q,0),q,2e-14,"Pure/uniform material not preserved.");
    }
  }
  // Pressure-dependent molecular transport carries p in W; the same full-Q
  // route must still preserve actual density, species flux and enthalpy.
  const Equation si(Eigen::Vector2d(1.4,5./3),Eigen::Vector2d(287,2077));
  auto transport=std::make_shared<BinaryChapmanEnskogTransport3D>(std::array<ChapmanEnskogSpeciesTransportData3D,2>{{{28.97,78.6,3.711,.71},{4.002602,10.2,2.551,2./3}}});
  const Model molecular(si,transport);
  const auto siq=si.primitiveToConservativeWithTheta(.2,0,0,101325,Eigen::Vector2d(.9,.3),2.1);
  hf.outwardNormal={-1,0,0};pf.outwardNormal=hf.outwardNormal;const auto siw=molecular.gradientVariables(siq);
  const auto molecularPair=makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(siq);
  near(molecularPair.parabolic->boundaryGradientVariablesWithState(molecular,pf,siq,siw),siw,3e-10,"Molecular boundary reconstructed thermodynamic density.");
  Eigen::MatrixXd mg=Eigen::MatrixXd::Zero(7,3);mg(5,0)=.1;mg(4,0)=2;
  near(molecularPair.parabolic->normalViscousFluxWithState(molecular,pf,siq,siw,mg.col(0),mg.col(1),mg.col(2)),molecular.normalViscousFlux(siw,mg.col(0),mg.col(1),mg.col(2),pf.outwardNormal),2e-13,"Molecular open flux lost enthalpy.");
}

void assembled(const MPIEnvironment& mpi,bool curved) {
  const auto comm=mpi.communicator();const OrthonormalLegendre3D ref(2);
  const pe::Problem problem("uniform","farfield",0,.001,.002,.0005,"constant",.25,1.03);
  auto eq=std::make_shared<Equation>(problem.equation());auto model=problem.diffusion();
  const StaticElementPartition3D partition(4,2,2,mpi.rank(),mpi.size());
  const auto map=examples::ns3d::periodicMmsMapping3D(.04);
  const auto local=curved?buildStaticLocalCurvilinearHexMesh3D(4,2,2,ref,partition,map):buildStaticLocalCartesianMesh3D(0,1,0,1,0,1,4,2,2,ref,partition);
  std::shared_ptr<Mesh3D> global=curved?std::shared_ptr<Mesh3D>(std::make_shared<CurvilinearHexMesh3D>(4,2,2,ref,map)):
      std::shared_ptr<Mesh3D>(std::make_shared<CartesianHexMesh3D>(0,1,0,1,0,1,4,2,2,ref));
  const MPIInterfaceExchangeCache3D exchange(local,ref,comm);
  auto hb=std::make_shared<HyperbolicBoundaryRegistry3D>();auto pb=std::make_shared<ParabolicBoundaryRegistry3D>();problem.boundaries(*hb,*pb);
  auto sp=std::make_shared<BR1ParabolicOperator3D>(ref,global,model,pb),lp=std::make_shared<BR1ParabolicOperator3D>(ref,local,model,pb);
  Field3D all(7,ref.numNodes(),global->numElements());
  for(int e=0;e<all.numElements();++e)for(int q=0;q<ref.numNodes();++q) {
    auto v=problem.background();v(3)*=1+.002*std::sin(global->x()(q,e)+2*global->y()(q,e)-global->z()(q,e));
    for(int c=0;c<7;++c)all.var(c)(q,e)=v(c);
  }
  const auto localU=extractLocalField3D(all,local);
  for(const auto* form:{"split","standard"})for(const auto* mode:{"dg","hybrid","full-fv"}) {
    auto flux=std::make_shared<PressureEquilibriumHLLCFlux3D>();
    const auto v=pe::volume(form,mode,flux);
    DGHyperbolicParabolicOperator3D serial(DGSpatialOperator3D(ref,global,eq,flux,hb,v),sp);
    DGHyperbolicParabolicOperator3D distributed(DGSpatialOperator3D(ref,local.meshPtr(),eq,flux,hb,v),lp);
    const auto expected=serial.computeRHS(all,.1),actual=distributed.computeRHSWithMPIInterfaceFaces(localU,.1,local,exchange);
    require(mpiAllReduceMax(difference(actual,extractLocalField3D(expected,local)),comm)<2e-11*(1+magnitude(expected)),"Open PE NS serial/MPI RHS mismatch.");
    const auto d=pe::analyze(problem,distributed,*lp,localU,.1,local,exchange);
    require(d.balance.cwiseAbs().maxCoeff()<2e-11,"Actual open numerical fluxes violate conservative balance.");
    if(std::string(form)=="split" && std::string(mode)=="dg") {
      for(int i=0;i<3;++i) {
        auto a=localU,b=all;const auto integrator=method(i);
        DGHyperbolicParabolicSolver3D solver(distributed,integrator,std::make_shared<PressureEquilibriumPositivityHook3D>());
        DGHyperbolicParabolicSolver3D reference(serial,integrator,std::make_shared<PressureEquilibriumPositivityHook3D>());
        solver.advanceOneStepWithMPIInterfaceFaces(a,.1,1e-5,local,exchange);reference.advanceOneStep(b,.1,1e-5);
        require(mpiAllReduceMax(difference(a,extractLocalField3D(b,local)),comm)<2e-12,"RK stage open-boundary MPI mismatch.");
      }
    }
  }
  // Uniform preservation, including independent theta, all six physical faces.
  for(int c=0;c<7;++c)all.var(c).setConstant(problem.background()(c));
  auto u=extractLocalField3D(all,local);auto flux=std::make_shared<PressureEquilibriumHLLCFlux3D>();
  const auto uniformGradient=lp->computeGradientWithMPIInterfaceFaces(u,0,local,exchange);
  require(magnitude(uniformGradient.dWdx())==0 && magnitude(uniformGradient.dWdy())==0 &&
      magnitude(uniformGradient.dWdz())==0,"BR1 must differentiate a constant W to exact zero.");
  DGHyperbolicParabolicOperator3D op(DGSpatialOperator3D(ref,local.meshPtr(),eq,flux,hb,pe::volume("split","dg",flux)),lp);
  require(mpiAllReduceMax(magnitude(op.computeRHSWithMPIInterfaceFaces(u,0,local,exchange)),comm)<3e-11,"Six-face PE farfield does not preserve uniform flow.");

  // A callback failure on one rank must propagate, leave caller Q unchanged,
  // and allow the same operator/exchange caches to be reused afterwards.
  bool fail=true;
  auto badH=std::make_shared<HyperbolicBoundaryRegistry3D>();auto badP=std::make_shared<ParabolicBoundaryRegistry3D>();
  const auto bc=makeDirichletPressureEquilibriumNSBoundary3D(PressureEquilibriumStateFunction3D([&](const Eigen::Vector3d&,double t){if(fail && mpi.rank()==0 && t>0)throw std::runtime_error("injected PE boundary callback failure");return problem.background();}));
  for(const auto* name:{"left","right","bottom","top","front","back"})bc.registerBoundary(name,*badH,*badP);
  DGHyperbolicParabolicOperator3D badOp(DGSpatialOperator3D(ref,local.meshPtr(),eq,flux,badH,pe::volume("split","dg",flux)),std::make_shared<BR1ParabolicOperator3D>(ref,local,model,badP));
  DGHyperbolicParabolicSolver3D badSolver(badOp,method(0),std::make_shared<PressureEquilibriumPositivityHook3D>());
  auto candidate=u;int caught=0;
  try{badSolver.advanceOneStepWithMPIInterfaceFacesAndRetry(candidate,0,1e-5,local,exchange);}catch(const std::exception&){caught=1;}
  require(mpiAllReduceMin(double(caught),comm)==1 && difference(candidate,u)==0,"Boundary failure did not roll back/synchronize every rank.");
  fail=false;badSolver.advanceOneStepWithMPIInterfaceFaces(candidate,0,1e-5,local,exchange);
  require(mpiAllReduceMax(difference(candidate,u),comm)<3e-12,"Open boundary cache unusable after callback failure.");
}
}  // namespace
int main(int argc,char** argv) {
  const dgsem::MPIEnvironment mpi(argc,argv);
  try {
    require(mpi.size()==1 || mpi.size()==2 || mpi.size()==4,"PE open regression needs 1/2/4 ranks.");
    contracts();assembled(mpi,false);assembled(mpi,true);
    if(mpi.isRoot())std::cout<<"PE NS open-boundary contracts, BR1, conservation, curved MPI, RK and failure recovery passed.\n";
    return 0;
  } catch(const std::exception& e) {std::cerr<<"Rank "<<mpi.rank()<<": "<<e.what()<<'\n';return 1;}
}
