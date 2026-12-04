#include "tests/common/test_utils_3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"
#include "examples/3d/navier_stokes/pressure_equilibrium_ns_verification_3d.hpp"
#include <Eigen/Geometry>
#include <iostream>

namespace {
using namespace dgsem;using dgsem::test::require;
using Equation=PressureEquilibriumMulticomponentEulerEquation3D;
using Model=PressureEquilibriumMulticomponentNavierStokesDiffusion3D;
const Eigen::Vector2d gammas(1.4,5./3),gas(287,2077);
constexpr double pi=3.14159265358979323846;
template<class F>void invalid(F&& f){bool caught=false;try{f();}catch(const std::exception&){caught=true;}require(caught,"Expected invalid PE NS input to fail.");}
double difference(const Field3D& a,const Field3D& b){a.assertCompatible(b,"PE NS test");double r=0;for(int v=0;v<a.numVars();++v)r=std::max(r,(a.var(v)-b.var(v)).cwiseAbs().maxCoeff());return r;}
double magnitude(const Field3D& a){double r=0;for(int v=0;v<a.numVars();++v)r=std::max(r,a.var(v).cwiseAbs().maxCoeff());return r;}
Eigen::VectorXd node(const Field3D& u,int q,int e){Eigen::VectorXd v(u.numVars());for(int k=0;k<u.numVars();++k)v(k)=u.var(k)(q,e);return v;}
Eigen::VectorXd integral(const OrthonormalLegendre3D& ref,const Mesh3D& mesh,const Field3D& u){Eigen::VectorXd r=Eigen::VectorXd::Zero(u.numVars());for(int e=0;e<u.numElements();++e)for(int v=0;v<u.numVars();++v)r(v)+=(ref.weights().array()*mesh.jacobians().col(e).array()*u.var(v).col(e).array()).sum();return r;}
std::shared_ptr<MulticomponentTransportClosure3D> molecular(){return std::make_shared<BinaryChapmanEnskogTransport3D>(std::array<ChapmanEnskogSpeciesTransportData3D,2>{{{28.97,78.6,3.711,.71},{4.002602,10.2,2.551,2./3}}});}
Eigen::VectorXd state(const Equation& eq,const Eigen::Vector3d& x){
  const double y=.3+.08*std::sin(pi*(x(0)+x(1)+x(2))),rho=1.2+.1*std::cos(pi*(x(0)-x(1)+x(2)));
  const auto partial=(rho*Eigen::Vector2d(1-y,y)).eval();const double t=300+12*std::cos(pi*(x(0)+x(1)-x(2)));
  const double theta=eq.thermodynamicTheta(partial)*(1+.03*std::sin(pi*x.sum()));
  return eq.primitiveToConservativeWithTheta(2+.2*std::sin(pi*x(1)),-1+.1*std::cos(pi*x(2)),.4+.08*std::cos(pi*x(0)),rho*Eigen::Vector2d(1-y,y).dot(eq.heatCapacitiesCv())*t/theta,partial,theta);
}
Eigen::MatrixXd flux(const Model& m,const Eigen::VectorXd& w,const Eigen::MatrixXd& gradient){
  Eigen::MatrixXd f(m.numVars(),3);f.col(0)=m.viscousFluxX(w,gradient.col(0),gradient.col(1),gradient.col(2));f.col(1)=m.viscousFluxY(w,gradient.col(0),gradient.col(1),gradient.col(2));f.col(2)=m.viscousFluxZ(w,gradient.col(0),gradient.col(1),gradient.col(2));return f;
}
void constitutive(){
  const Equation eq(gammas,gas);auto c=std::make_shared<ConstantMulticomponentTransport3D>(.02,.04,Eigen::Vector2d(.03,.03));const Model m(eq,c);
  const auto u=state(eq,{.2,.1,-.3});const auto w=m.gradientVariables(u);
  require(w.size()==6 && w(0)==eq.density(u),"PE NS must carry actual rho.");
  Eigen::MatrixXd g(6,3);g<<.1,-.2,.3, .2,.3,-.1, -.4,.6,.2, .3,-.2,-.5, 2,-3,4, .02,-.03,.04;
  const auto f=flux(m,w,g);const Eigen::Matrix3d grad=g.block<3,3>(1,0);
  const Eigen::Matrix3d stress=.02*(grad+grad.transpose()-(2./3)*grad.trace()*Eigen::Matrix3d::Identity());
  require(f.topRows(3).isApprox(stress,2e-14),"Three-dimensional PE stress tensor mismatch.");
  require(f.row(6).isZero(0) && (f.row(4)+f.row(5)).isZero(0),"Species total-mass/theta viscous flux is not exactly zero.");
  for(int d=0;d<3;++d){const double j=w(0)*.03*g(5,d);const double expected=w.segment<3>(1).dot(stress.col(d))+.04*g(4,d)+w(4)*(eq.heatCapacitiesCp()(1)-eq.heatCapacitiesCp()(0))*j;
    require(std::abs(f(5,d)-j)<1e-14 && std::abs(f(3,d)-expected)<2e-11,"Species diffusion sign or diffusion enthalpy mismatch.");}
  const Eigen::Matrix3d rotation=Eigen::AngleAxisd(.6,Eigen::Vector3d(2,1,-3).normalized()).toRotationMatrix();
  auto wr=w;wr.segment<3>(1)=rotation*w.segment<3>(1);Eigen::MatrixXd gr=g*rotation.transpose();gr.block<3,3>(1,0)=rotation*grad*rotation.transpose();
  auto expected=(f*rotation.transpose()).eval();expected.topRows(3)=rotation*stress*rotation.transpose();
  require(flux(m,wr,gr).isApprox(expected,3e-13),"PE viscous tensor rotation mismatch.");
  const Eigen::Vector3d normal(.4,-.2,.3);
  require(m.normalViscousFlux(w,g.col(0),g.col(1),g.col(2),normal).isApprox(f*normal,1e-14),"PE scaled normal flux mismatch.");
  auto ignored=g;ignored.row(0).setConstant(1e8);require(flux(m,w,ignored).isApprox(f,0),"Constitutive rho gradient should not enter Fv.");
  for(double y:{0.,1.}){auto pure=w;pure(5)=y;require(flux(m,pure,g).allFinite(),"PE viscous flux rejected exactly absent species.");}
  const Equation single(Eigen::VectorXd::Constant(1,1.4),Eigen::VectorXd::Ones(1));
  const Model one(single,std::make_shared<ConstantMuPrNoSpeciesDiffusion3D>(1,.03,.72));const CompressibleNavierStokesDiffusion3D old(EulerEquation3D(1.4),.03,.72);
  const auto q=single.primitiveToConservative(.2,-.3,.4,2,Eigen::VectorXd::Constant(1,1.2));const auto ow=one.gradientVariables(q);
  const auto of=flux(one,ow,g.topRows(5));const auto scalar=old.normalViscousFlux(ow,g.col(0).head(5),g.col(1).head(5),g.col(2).head(5),normal);
  const auto on=of*normal;require(on.head(3).isApprox(scalar.segment<3>(1),2e-14) && std::abs(on(3)-scalar(4))<2e-14 && on.tail(2).isZero(0),"Single-component PE NS did not reduce to existing NS.");
  const auto oldQ=EulerEquation3D(1.4).primitiveToConservative(1.2,.2,-.3,.4,2);
  require(std::abs(one.maxDiffusivity(q)-old.maxDiffusivity(oldQ))<1e-14,"PE thermal CFL must use cv and match existing NS.");
  auto ce=std::dynamic_pointer_cast<BinaryChapmanEnskogTransport3D>(molecular());
  require(std::abs(ce->pureSpeciesViscosities(300)(0)-1.8451815226874545e-5)<1e-16 && std::abs(ce->binaryDiffusivity(300,101325)-7.140510865603165e-5)<1e-15,"Molecular coefficient/units regression mismatch.");
  const Model molecularModel(eq,ce);auto mq=molecularModel.gradientVariables(u);Eigen::MatrixXd mg=Eigen::MatrixXd::Zero(7,3);mg(5,0)=.2;
  auto changed=u;changed(6)*=2;const auto changedW=molecularModel.gradientVariables(changed);
  require(changedW.head(6).isApprox(mq.head(6),0) && std::abs(changedW(6)-.5*mq(6))<1e-8,"Independent theta changed actual rho or caloric T.");
  require(std::abs(flux(molecularModel,changedW,mg)(5,0)-2*flux(molecularModel,mq,mg)(5,0))<1e-15,"Diffusion used EOS-reconstructed density instead of actual rho.");
  mg.row(6).setConstant(1e8);auto zero=mg;zero.row(6).setZero();require(flux(molecularModel,mq,mg).isApprox(flux(molecularModel,mq,zero),0),"Constitutive p gradient entered Fv.");
  invalid([&]{Model bad(eq,nullptr);});invalid([&]{Model bad(eq,std::make_shared<ConstantMuPrNoSpeciesDiffusion3D>(1,.1,.72));});
  invalid([&]{m.validateForEquation(EulerEquation3D(1.4));});invalid([&]{auto bad=w;bad(0)=0;flux(m,bad,g);});invalid([&]{auto bad=w;bad(5)=-.1;flux(m,bad,g);});
  invalid([&]{ConstantMulticomponentTransport3D bad(-1,.1,Eigen::Vector2d::Zero());});
  ParabolicFaceGeometry3D face;face.coordinate={.2,.1,.3};face.outwardNormal=Eigen::Vector3d::UnitY();
  for(auto thermal:{PressureEquilibriumWallThermalCondition3D::kAdiabatic,PressureEquilibriumWallThermalCondition3D::kIsothermal}){
    PressureEquilibriumNoSlipWallBoundary3D wall(thermal,{.7,0,-.2},330);
    const auto trace=wall.boundaryGradientVariables(m,face,w,.2);const auto vf=wall.normalViscousFlux(m,face,w,g.col(0),g.col(1),g.col(2),.2);
    require(trace(0)==w(0) && trace(5)==w(5) && trace.segment<3>(1).isApprox(Eigen::Vector3d(.7,0,-.2),0),"PE wall changed rho/Y or failed no slip.");
    require(vf.tail(3).isZero(0),"Impermeable PE wall leaked a species/theta.");
    const double heat=thermal==PressureEquilibriumWallThermalCondition3D::kAdiabatic ? 0:.04*g(4,1);
    require(std::abs(vf(3)-trace.segment<3>(1).dot(vf.head<3>())-heat)<1e-12,"PE wall heat/work or removed diffusion enthalpy mismatch.");
  }
}
void analyticSource(){
  namespace pe=dgsem::examples::pe_ns3d;
  for(const auto* problem:{"mms","diffusion"})for(const auto* closure:{"constant","mu-pr"}){
    const pe::VerificationSolution3D solution(problem,.01,.02,.005,closure);const auto& eq=solution.equation();const auto m=solution.diffusion();
    const Eigen::Vector3d x(.17,.29,.43);const double t=.13,h=2e-5;
    auto residual=((solution.conservative(x,t+h)-solution.conservative(x,t-h))/(2*h)).eval();
    const auto viscous=[&](const Eigen::Vector3d& p,int d){const auto j=solution.jets(p,t);Eigen::MatrixXd g=Eigen::MatrixXd::Zero(m->numGradientVars(),3);
      for(int v=0;v<6;++v)g.row(v)=j[v].gradient.transpose();return flux(*m,m->gradientVariables(solution.conservative(p,t)),g).col(d).eval();};
    for(int d=0;d<3;++d){auto a=x,b=x;a(d)+=h;b(d)-=h;const auto qa=solution.conservative(a,t),qb=solution.conservative(b,t);
      residual+=(eq.normalFlux(qa,Eigen::Vector3d::Unit(d))-eq.normalFlux(qb,Eigen::Vector3d::Unit(d))-viscous(a,d)+viscous(b,d))/(2*h);
      residual(6)+=eq.velocity(solution.conservative(x,t))(d)*(qa(6)-qb(6))/(2*h);
    }
    const auto source=solution.source(x,t);
    require((residual-source).norm()<2e-6*(1+source.norm()),"Independent PDE residual disagrees with analytic PE NS source.");
    if(solution.problem()=="mms")require(std::abs(source(6))>1e-4,"MMS did not exercise independent theta source.");
  }
}
void binaryDissipation(const MPIEnvironment& mpi){
  const auto comm=mpi.communicator();const OrthonormalLegendre3D ref(3);const StaticElementPartition3D partition(4,2,2,mpi.rank(),mpi.size());
  const auto local=buildStaticLocalCartesianMesh3D(-1,1,-1,1,-1,1,4,2,2,ref,partition,{true,true,true});const MPIInterfaceExchangeCache3D exchange(local,ref,comm);
  const Equation eq(Eigen::Vector2d(1.4,1.4),Eigen::Vector2d(1,1));auto m=std::make_shared<Model>(eq,std::make_shared<ConstantMulticomponentTransport3D>(0,0,Eigen::Vector2d::Constant(.02)));
  BR1ParabolicOperator3D op(ref,local,m);Field3D u(7,ref.numNodes(),local.mesh().numElements());
  for(int e=0;e<u.numElements();++e)for(int q=0;q<ref.numNodes();++q){const double y=.4+.1*std::sin(pi*(local.mesh().x()(q,e)+local.mesh().y()(q,e)+local.mesh().z()(q,e)));
    const auto v=eq.primitiveToConservative(0,0,0,1,Eigen::Vector2d(1-y,y));for(int c=0;c<7;++c)u.var(c)(q,e)=v(c);}
  const auto rhs=op.computeParabolicRHSWithMPIInterfaceFaces(u,0,local,exchange);const auto gradient=op.computeGradientWithMPIInterfaceFaces(u,0,local,exchange);
  double pairing=0,norm=0;for(int e=0;e<u.numElements();++e)for(int q=0;q<ref.numNodes();++q){const double w=ref.weights()(q)*local.mesh().jacobians()(q,e);
    pairing+=w*u.var(5)(q,e)*rhs.var(5)(q,e);norm+=w*(std::pow(gradient.dWdx().var(5)(q,e),2)+std::pow(gradient.dWdy().var(5)(q,e),2)+std::pow(gradient.dWdz().var(5)(q,e),2));}
  pairing=mpiAllReduceSum(pairing,comm);norm=mpiAllReduceSum(norm,comm);
  require(pairing<0 && std::abs(pairing+.02*norm)<3e-12,"Binary BR1 diffusion has incorrect sign or violates the SBP dissipation relation.");
}
std::shared_ptr<VolumeIntegral3D> volume(int mode,bool standard,std::shared_ptr<HyperbolicNumericalFlux3D> f){
  std::shared_ptr<VolumeIntegral3D> high=std::make_shared<StandardVolumeIntegral3D>();if(!standard)high=std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<PressureEquilibriumSplitVolumeFlux3D>());
  if(mode)high=std::make_shared<VolumeIntegralShockCapturingHG3D>(HennemannGassnerShockIndicator3D(.5,.001,true),high,f,nullptr,SubcellFiniteVolumeReconstruction3D::kFirstOrder,mode==2?HybridVolumeMode3D::kFullFiniteVolume:HybridVolumeMode3D::kIndicatorBlend);
  return std::make_shared<PressureEquilibriumVolumeIntegral3D>(high,standard?PressureEquilibriumThetaVolumeForm3D::kStandardAdvective:PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit);
}
Eigen::Vector3d warp(double x,double y,double z){const double a=.04*std::sin(pi*x)*std::sin(pi*y)*std::sin(pi*z);return {x+a,y-.7*a,z+.6*a};}
template<class F>void collectiveFailure(F&& f,MPI_Comm comm,bool positivity=false){int caught=0;try{f();}catch(const PressureEquilibriumPositivityFailure3D&){caught=2;}catch(const std::exception&){caught=1;}require(mpiAllReduceMin(double(caught),comm)>0,"PE NS failure did not reach every rank.");if(positivity)require(mpiAllReduceMin(double(caught),comm)==2,"PE NS positivity failure lost its type.");}
void assembled(const MPIEnvironment& mpi,bool curved){
  const auto comm=mpi.communicator();const OrthonormalLegendre3D ref(3);auto eq=std::make_shared<Equation>(gammas,gas);
  const StaticElementPartition3D partition(4,2,2,mpi.rank(),mpi.size());std::shared_ptr<Mesh3D> global;
  if(curved)global=std::make_shared<CurvilinearHexMesh3D>(4,2,2,ref,warp,CartesianPeriodicFaces3D{true,true,true});
  else global=std::make_shared<CartesianHexMesh3D>(-1,1,-1,1,-1,1,4,2,2,ref,CartesianPeriodicFaces3D{true,true,true});
  const auto local=curved?buildStaticLocalCurvilinearHexMesh3D(4,2,2,ref,partition,warp,{true,true,true}):buildStaticLocalCartesianMesh3D(-1,1,-1,1,-1,1,4,2,2,ref,partition,{true,true,true});
  const MPIInterfaceExchangeCache3D exchange(local,ref,comm);Field3D all(7,ref.numNodes(),global->numElements());
  for(int e=0;e<all.numElements();++e)for(int q=0;q<ref.numNodes();++q){const auto v=state(*eq,{global->x()(q,e),global->y()(q,e),global->z()(q,e)});for(int c=0;c<7;++c)all.var(c)(q,e)=v(c);}
  const auto u=extractLocalField3D(all,local);
  std::vector<std::shared_ptr<MulticomponentTransportClosure3D>> closures{std::make_shared<ConstantMulticomponentTransport3D>(.01,.04,Eigen::Vector2d(.002,.002)),molecular(),std::make_shared<ConstantMuPrNoSpeciesDiffusion3D>(2,.01,.72),std::make_shared<ConstantMulticomponentTransport3D>(0,0,Eigen::Vector2d::Zero())};
  for(const auto& closure:closures){
    auto m=std::make_shared<Model>(*eq,closure);auto gp=std::make_shared<BR1ParabolicOperator3D>(ref,global,m);auto lp=std::make_shared<BR1ParabolicOperator3D>(ref,local,m);
    const auto gr=gp->computeParabolicRHS(all,.1),lr=lp->computeParabolicRHSWithMPIInterfaceFaces(u,.1,local,exchange);
    require(mpiAllReduceMax(difference(lr,extractLocalField3D(gr,local)),comm)<3e-11*(1+magnitude(gr)),"PE BR1 MPI RHS differs from serial.");
    require(lr.var(6).isZero(0) && (lr.var(4)+lr.var(5)).isZero(0),"BR1 did not preserve zero total species/theta diffusion.");
    const auto totals=integral(ref,local.mesh(),lr);for(int c=0;c<6;++c)require(std::abs(mpiAllReduceSum(totals(c),comm))<3e-11*(1+magnitude(gr)),"Periodic PE viscous flux is not conservative.");
    const auto gg=gp->computeGradient(all,.1),lg=lp->computeGradientWithMPIInterfaceFaces(u,.1,local,exchange);
    const Field3D* actualGradient[]={&lg.dWdx(),&lg.dWdy(),&lg.dWdz()};
    const Field3D* expectedGradient[]={&gg.dWdx(),&gg.dWdy(),&gg.dWdz()};
    for(int d=0;d<3;++d){const auto expected=extractLocalField3D(*expectedGradient[d],local);
      for(int v=0;v<expected.numVars();++v)require((actualGradient[d]->var(v)-expected.var(v)).cwiseAbs().maxCoeff()<
          2e-12*(1+expectedGradient[d]->var(v).cwiseAbs().maxCoeff()),"Six/seven-field BR1 gradient MPI mismatch.");}
    for(bool standard:{false,true})for(int mode:{0,1,2}){
      auto f=std::make_shared<PressureEquilibriumHLLCFlux3D>();const auto vol=volume(mode,standard,f);
      DGSpatialOperator3D hs(ref,global,eq,f,std::make_shared<HyperbolicBoundaryRegistry3D>(),vol),hl(ref,local.meshPtr(),eq,f,std::make_shared<HyperbolicBoundaryRegistry3D>(),vol);
      const DGHyperbolicParabolicOperator3D serial(hs,gp),distributed(hl,lp);const auto a=distributed.computeRHSWithMPIInterfaceFaces(u,.1,local,exchange),b=serial.computeRHS(all,.1);
      require(mpiAllReduceMax(difference(a,extractLocalField3D(b,local)),comm)<3e-11*(1+magnitude(b)),"Full PE NS HG MPI RHS differs from serial.");
      const auto hyper=hl.computeHyperbolicRHSWithMPIInterfaceFaces(u,.1,local,exchange);
      require(a.var(6).isApprox(hyper.var(6),0),"Physical transport changed the theta RHS.");
      if(closure->name()=="ConstantMulticomponentTransport" && closure->evaluate(300,1,Eigen::Vector2d(.5,.5),eq->heatCapacitiesCp()).dynamicViscosity==0)
        require(difference(a,hyper)==0,"Zero transport did not reduce exactly to PE Euler.");
      if(mode==1 && !standard){
        std::vector<std::shared_ptr<HyperbolicParabolicTimeIntegrator3D>> methods{std::make_shared<RK4HyperbolicParabolicIntegrator3D>(),std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>(),std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>()};
        for(const auto& method:methods){auto actual=u,expected=all;DGHyperbolicParabolicSolver3D solver(distributed,method,std::make_shared<PressureEquilibriumPositivityHook3D>()),reference(serial,method,std::make_shared<PressureEquilibriumPositivityHook3D>());
          solver.advanceOneStepWithMPIInterfaceFaces(actual,.1,1e-7,local,exchange);reference.advanceOneStep(expected,.1,1e-7);
          require(mpiAllReduceMax(difference(actual,extractLocalField3D(expected,local)),comm)<3e-12*(1+magnitude(expected)),"PE NS RK MPI differs from serial.");
          require(std::isfinite(solver.estimateGlobalHyperbolicParabolicDt(actual,.15,.15,comm)),"Invalid PE NS combined CFL.");}
      }
    }
    auto bad=u;if(mpi.rank()==0)bad.var(4)(0,0)=-1;
    collectiveFailure([&]{lp->computeParabolicRHSWithMPIInterfaceFaces(bad,0,local,exchange);},comm);
    collectiveFailure([&]{mpiCollectiveTry(comm,"PE diffusivity failure",[&]{lp->estimateParabolicDt(bad,.15);});},comm);
    require(mpiAllReduceMax(difference(lr,lp->computeParabolicRHSWithMPIInterfaceFaces(u,.1,local,exchange)),comm)==0,"PE BR1 cache not reusable after failure.");
  }
}
void retry(const MPIEnvironment& mpi){
  const auto comm=mpi.communicator();const OrthonormalLegendre3D ref(2);auto eq=std::make_shared<Equation>(gammas,Eigen::Vector2d(1,2077./287));
  const StaticElementPartition3D partition(4,2,2,mpi.rank(),mpi.size());const auto local=buildStaticLocalCartesianMesh3D(-1,1,-1,1,-1,1,4,2,2,ref,partition,{true,true,true});const MPIInterfaceExchangeCache3D exchange(local,ref,comm);
  auto f=std::make_shared<PressureEquilibriumHLLCFlux3D>();auto m=std::make_shared<Model>(*eq,std::make_shared<ConstantMulticomponentTransport3D>(.01,.01,Eigen::Vector2d::Constant(.01)));
  const SourceTermFunction3D sink=[](const HyperbolicEquation3D&,const Eigen::VectorXd&,const Eigen::Vector3d&,double){auto r=Eigen::VectorXd::Zero(7).eval();r(4)=-3;return r;};
  DGSpatialOperator3D h(ref,local.meshPtr(),eq,f,std::make_shared<HyperbolicBoundaryRegistry3D>(),volume(1,false,f),sink);
  DGHyperbolicParabolicOperator3D op(h,std::make_shared<BR1ParabolicOperator3D>(ref,local,m));
  Field3D initial(7,ref.numNodes(),local.mesh().numElements());const auto q=eq->primitiveToConservative(0,0,0,1,Eigen::Vector2d(1,0));for(int v=0;v<7;++v)initial.var(v).setConstant(q(v));
  for(auto method:std::vector<std::shared_ptr<HyperbolicParabolicTimeIntegrator3D>>{std::make_shared<RK4HyperbolicParabolicIntegrator3D>(),std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>(),std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>()}){
    DGHyperbolicParabolicSolver3D solver(op,method,std::make_shared<PressureEquilibriumPositivityHook3D>());auto u=initial;
    const auto result=solver.advanceOneStepWithMPIInterfaceFacesAndRetry(u,0,1,local,exchange);
    require(result.rejectedAttempts>0 && result.acceptedTimeStep<=.25 && (u.var(4).array()-(1-3*result.acceptedTimeStep)).abs().maxCoeff()<2e-11,"PE NS retry did not restore and recompute the whole step.");
    u=initial;HyperbolicParabolicStepRetryOptions3D options;options.maximumAttempts=1;
    collectiveFailure([&]{solver.advanceOneStepWithMPIInterfaceFacesAndRetry(u,0,1,local,exchange,options);},comm,true);
    require(difference(u,initial)==0,"Exhausted PE NS retry changed caller state.");
  }
}
}
int main(int argc,char** argv){const dgsem::MPIEnvironment mpi(argc,argv);try{
  require(mpi.size()==1 || mpi.size()==4,"PE NS regression needs one or four ranks.");constitutive();analyticSource();binaryDissipation(mpi);assembled(mpi,false);assembled(mpi,true);retry(mpi);
  if(mpi.isRoot())std::cout<<"PE NS3D transport, BR1, HG, MPI, RK and retry regression passed.\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
