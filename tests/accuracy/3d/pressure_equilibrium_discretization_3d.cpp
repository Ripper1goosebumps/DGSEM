#include "tests/common/test_utils_3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"

#include <Eigen/Geometry>
#include <iostream>
#include <limits>

namespace {
using namespace dgsem;using dgsem::test::require;
using Equation=PressureEquilibriumMulticomponentEulerEquation3D;
const Eigen::Vector3d velocity(.4,-.3,.2);
const Eigen::Vector2d gammas(1.4,5./3),constants(1,2077./287);
Eigen::VectorXd value(const Equation& eq,double phi,Eigen::Vector3d speed=velocity) {
  return eq.primitiveToConservative(speed(0),speed(1),speed(2),1,Eigen::Vector2d(1-phi,phi/constants(1)));
}
Eigen::VectorXd node(const Field3D& u,int q,int e) { Eigen::VectorXd v(u.numVars());for(int k=0;k<u.numVars();++k)v(k)=u.var(k)(q,e);return v; }
double difference(const Field3D& a,const Field3D& b) {
  a.assertCompatible(b,"PE3D test comparison");double result=0;
  for(int v=0;v<a.numVars();++v) { require(a.var(v).allFinite() && b.var(v).allFinite(),"Nonfinite test result.");result=std::max(result,(a.var(v)-b.var(v)).cwiseAbs().maxCoeff()); }
  return result;
}
Eigen::VectorXd integral(const OrthonormalLegendre3D& ref,const Mesh3D& mesh,const Field3D& u) {
  Eigen::VectorXd result=Eigen::VectorXd::Zero(u.numVars());
  for(int e=0;e<u.numElements();++e)for(int v=0;v<u.numVars();++v)
    result(v)+=(ref.weights().array()*mesh.jacobians().col(e).array()*u.var(v).col(e).array()).sum();
  return result;
}
template<class F> void failure(F&& function,MPI_Comm comm,bool positivity=false) {
  int caught=0;try { function(); }catch(const PressureEquilibriumPositivityFailure3D&){caught=2;}catch(const std::exception&){caught=1;}
  require(mpiAllReduceMin(double(caught),comm)>0,"Failure did not reach every rank.");
  if(positivity) require(mpiAllReduceMin(double(caught),comm)==2,"PE positivity failure lost its type.");
}
std::shared_ptr<VolumeIntegral3D> volume(bool split,int mode,std::shared_ptr<HyperbolicNumericalFlux3D> flux) {
  std::shared_ptr<VolumeIntegral3D> high=std::make_shared<StandardVolumeIntegral3D>();
  if(split) high=std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<PressureEquilibriumSplitVolumeFlux3D>());
  std::shared_ptr<VolumeIntegral3D> conservative=high;
  if(mode) conservative=std::make_shared<VolumeIntegralShockCapturingHG3D>(HennemannGassnerShockIndicator3D(.5,.001,true),high,flux,nullptr,
      SubcellFiniteVolumeReconstruction3D::kFirstOrder,mode==2 ? HybridVolumeMode3D::kFullFiniteVolume:HybridVolumeMode3D::kIndicatorBlend);
  return std::make_shared<PressureEquilibriumVolumeIntegral3D>(conservative,split ?
      PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit:PressureEquilibriumThetaVolumeForm3D::kStandardAdvective);
}
DGSpatialOperator3D spatial(const OrthonormalLegendre3D& ref,std::shared_ptr<Mesh3D> mesh,
    std::shared_ptr<HyperbolicNumericalFlux3D> flux,std::shared_ptr<VolumeIntegral3D> vol,
    std::shared_ptr<HyperbolicBoundaryRegistry3D> boundary=std::make_shared<HyperbolicBoundaryRegistry3D>(),SourceTermFunction3D source={}) {
  return {ref,mesh,std::make_shared<Equation>(gammas,constants),flux,boundary,vol,source};
}
std::vector<std::shared_ptr<HyperbolicTimeIntegrator3D>> methods() {
  return {std::make_shared<RK4Integrator3D>(),std::make_shared<SSPRK3Integrator3D>(),std::make_shared<CarpenterKennedy2N54Integrator3D>()};
}
void fluxTests() {
  Equation eq(gammas,constants);PressureEquilibriumHLLCFlux3D hllc;PressureEquilibriumRusanovFlux3D rusanov;
  const auto a=value(eq,0),b=value(eq,1);const Eigen::Vector3d normal(.7,-.3,.4);
  for(const auto* f:std::vector<const HyperbolicNumericalFlux3D*>{&hllc,&rusanov}) {
    const auto flux=f->evaluate(eq,a,b,normal),reverse=f->evaluate(eq,b,a,-normal);
    require((flux+reverse).norm()<2e-13,"Conservative material flux is not antisymmetric.");
    require(flux(6)==0 && f->evaluate(eq,a,a,normal).isApprox(eq.normalFlux(a,normal),2e-14),"Conservative theta flux/consistency mismatch.");
    require((f->evaluate(eq,a,b,3*normal)-3*flux).norm()<3e-13,"Flux scaling mismatch.");
    const auto phia=f->nonconservativeFluctuation(eq,a,b,normal),phib=f->nonconservativeFluctuation(eq,b,a,-normal);
    require(phia.head(6).isZero(0) && phib.head(6).isZero(0),"Nonconservative fluctuations modified conserved entries.");
    require(std::abs(phia(6)+phib(6)-velocity.dot(normal)*(eq.theta(b)-eq.theta(a)))<2e-13,"Nonconservative interface sum mismatch.");
    require(f->nonconservativeFluctuation(eq,a,value(eq,0,{-1,.2,.7}),normal).isZero(0),"Constant theta changed across a velocity jump.");
    const Eigen::Matrix3d r=Eigen::AngleAxisd(.7,Eigen::Vector3d(2,-1,3).normalized()).toRotationMatrix();
    auto ar=a,br=b,expected=flux;ar.head<3>()=r*a.head<3>();br.head<3>()=r*b.head<3>();expected.head<3>()=r*flux.head<3>();
    require((f->evaluate(eq,ar,br,r*normal)-expected).norm()<3e-13,"Pressure-equilibrium flux rotation mismatch.");
  }
  const auto stillA=value(eq,0,Eigen::Vector3d::Zero()),stillB=value(eq,1,Eigen::Vector3d::Zero());
  auto expected=Eigen::VectorXd::Zero(7).eval();expected.head<3>()=normal;
  require((hllc.evaluate(eq,stillA,stillB,normal)-expected).norm()<2e-13,"HLLC did not preserve a stationary pure material contact.");
  const auto left=value(eq,0,{-10,0,0}),right=value(eq,1,{10,0,0});
  const auto fallback=hllc.evaluate(eq,left,right,Eigen::Vector3d::UnitX());
  require(hllc.fallbackCount()>0 && fallback.isApprox(rusanov.evaluate(eq,left,right,Eigen::Vector3d::UnitX()),1e-14),"HLLC fallback not exercised.");
  require(hllc.nonconservativeFluctuation(eq,left,right,Eigen::Vector3d::UnitX()).isApprox(
      rusanov.nonconservativeFluctuation(eq,left,right,Eigen::Vector3d::UnitX()),1e-14),"HLLC fallback theta dissipation does not match Rusanov.");
  PressureEquilibriumSplitVolumeFlux3D vf;
  require(vf.fluxX(eq,a,b).isApprox(vf.fluxX(eq,b,a),1e-14) && vf.fluxZ(eq,a,a).isApprox(eq.fluxZ(a),1e-14),"Split flux symmetry/consistency mismatch.");
  require(vf.fluxX(eq,a,b)(6)==0 && vf.fluxY(eq,a,b).allFinite(),"Split flux rejected exact absent species.");
}
void invariants(const Field3D& rhs) {
  for(int e=0;e<rhs.numElements();++e) {
    const Eigen::VectorXd mass=rhs.var(4).col(e)+rhs.var(5).col(e);
    for(int d=0;d<3;++d) require((rhs.var(d).col(e)-velocity(d)*mass).cwiseAbs().maxCoeff()<5e-10,"Constant velocity is not preserved by the full RHS.");
    const auto internal=(rhs.var(3).col(e)-.5*velocity.squaredNorm()*mass).eval();
    require((internal-rhs.var(6).col(e)).cwiseAbs().maxCoeff()<5e-10,"Constant pressure is not preserved by the full RHS.");
    const Eigen::VectorXd cv=(2.5*rhs.var(4).col(e)+(constants(1)/(gammas(1)-1))*rhs.var(5).col(e));
    require((internal-cv).cwiseAbs().maxCoeff()<5e-10,"Constant temperature is not preserved by the full RHS.");
  }
}
Eigen::Vector3d warp(double x,double y,double z) {
  const double b=std::sin(3.141592653589793*x)*std::sin(3.141592653589793*y)*std::sin(3.141592653589793*z);
  return {x+.06*b,y-.04*b,z+.03*b};
}
void assembly(const MPIEnvironment& mpi,bool curved) {
  const auto comm=mpi.communicator();const OrthonormalLegendre3D ref(3);const Equation eq(gammas,constants);
  const CartesianPeriodicFaces3D periodic{true,true,true};const StaticElementPartition3D partition(4,2,2,mpi.rank(),mpi.size());
  std::shared_ptr<Mesh3D> global;
  if(curved) global=std::make_shared<CurvilinearHexMesh3D>(4,2,2,ref,warp,periodic);
  else global=std::make_shared<CartesianHexMesh3D>(-1,1,-1,1,-1,1,4,2,2,ref,periodic);
  const auto local=curved ? buildStaticLocalCurvilinearHexMesh3D(4,2,2,ref,partition,warp,periodic):
      buildStaticLocalCartesianMesh3D(-1,1,-1,1,-1,1,4,2,2,ref,partition,periodic);
  const MPIInterfaceExchangeCache3D exchange(local,ref,comm);
  Field3D all(7,ref.numNodes(),global->numElements());
  for(int e=0;e<all.numElements();++e) for(int q=0;q<ref.numNodes();++q) {
    double phi=.5+.18*std::sin(3.141592653589793*(global->x()(q,e)+global->y()(q,e)+global->z()(q,e)));
    if(e==0) phi+=.12*ref.lineReference().vandermonde()(q%ref.numNodes1D(),3);
    const auto v=value(eq,phi);for(int k=0;k<7;++k)all.var(k)(q,e)=v(k);
  }
  const auto state=extractLocalField3D(all,local);
  const HennemannGassnerShockIndicator3D indicator(.5,.001,true);
  const auto alpha=indicator.computeAlphaWithMPIInterfaceFaces(ref,local.mesh(),eq,state,local,exchange);
  require(mpiAllReduceMax(alpha.maxCoeff(),comm)>0,"Pressure-equilibrium HG was not activated.");
  for(bool split:{false,true})for(int mode:{0,1,2})for(bool useRusanov:{false,true}) {
    std::shared_ptr<HyperbolicNumericalFlux3D> f=std::make_shared<PressureEquilibriumHLLCFlux3D>();
    if(useRusanov)f=std::make_shared<PressureEquilibriumRusanovFlux3D>();
    const auto vol=volume(split,mode,f);
    const auto serial=spatial(ref,global,f,vol),distributed=spatial(ref,local.meshPtr(),f,vol);
    const auto rhs=distributed.computeHyperbolicRHSWithMPIInterfaceFaces(state,.17,local,exchange);
    require(mpiAllReduceMax(difference(rhs,extractLocalField3D(serial.computeHyperbolicRHS(all,.17),local)),comm)<5e-10,"PE full MPI RHS differs from serial.");
    try { invariants(rhs); } catch(const std::exception& error) {
      throw std::runtime_error(std::string(error.what())+" curved="+std::to_string(curved)+" split="+
          std::to_string(split)+" mode="+std::to_string(mode)+" rusanov="+std::to_string(useRusanov));
    }
    const auto totals=integral(ref,local.mesh(),rhs);
    for(int k=0;k<6;++k)require(std::abs(mpiAllReduceSum(totals(k),comm))<3e-10,"PE periodic conservative block is not conservative.");
    auto constantTheta=state;
    for(int e=0;e<constantTheta.numElements();++e)for(int q=0;q<ref.numNodes();++q) {
      const auto original=node(state,q,e);
      const auto varied=eq.primitiveToConservativeWithTheta(.2*std::sin(local.mesh().x()(q,e)),
          -.3*std::cos(local.mesh().y()(q,e)),.4*std::sin(local.mesh().z()(q,e)),1,eq.partialDensities(original),2.);
      for(int k=0;k<7;++k)constantTheta.var(k)(q,e)=varied(k);
    }
    const auto constantRhs=distributed.computeHyperbolicRHSWithMPIInterfaceFaces(constantTheta,.17,local,exchange);
    require(constantRhs.var(6).isZero(0),"Full PE operator modified constant theta in a variable velocity field.");
    if(!useRusanov && mode==1)for(const auto& method:methods()) {
      auto actual=state,expected=all;auto hook=std::make_shared<PressureEquilibriumPositivityHook3D>();
      DGSolver3D(distributed,method,hook).advanceOneStepHyperbolicWithMPIInterfaceFaces(actual,.17,1e-4,local,exchange);
      DGSolver3D(serial,method,std::make_shared<PressureEquilibriumPositivityHook3D>()).advanceOneStepHyperbolic(expected,.17,1e-4);
      require(mpiAllReduceMax(difference(actual,extractLocalField3D(expected,local)),comm)<2e-12,"PE RK MPI stages differ from serial.");
      for(int e=0;e<actual.numElements();++e)for(int q=0;q<ref.numNodes();++q) {
        const auto v=node(actual,q,e);require(std::abs(eq.pressure(v)-1)<2e-12 && std::abs(eq.temperature(v)-1)<2e-12,"PE RK changed material-contact pressure/temperature.");
      }
    }
  }
  auto flux=std::make_shared<PressureEquilibriumHLLCFlux3D>();const auto vol=volume(true,1,flux);
  auto distributed=spatial(ref,local.meshPtr(),flux,vol);
  auto bad=state;if(mpi.rank()==0)bad.var(6)(0,0)=0;
  failure([&]{distributed.computeHyperbolicRHSWithMPIInterfaceFaces(bad,0,local,exchange);},comm);
  failure([&]{distributed.estimateGlobalHyperbolicDt(bad,.1,comm);},comm);
  const SourceTermFunction3D badSource=[&](const HyperbolicEquation3D&,const Eigen::VectorXd&,const Eigen::Vector3d&,double){
    if(mpi.rank()==0)throw std::runtime_error("Intentional rank-local PE source failure.");return Eigen::VectorXd::Zero(7).eval();};
  const auto sourced=spatial(ref,local.meshPtr(),flux,vol,std::make_shared<HyperbolicBoundaryRegistry3D>(),badSource);
  failure([&]{sourced.computeHyperbolicRHSWithMPIInterfaceFaces(state,0,local,exchange);},comm);
  const auto recovered=distributed.computeHyperbolicRHSWithMPIInterfaceFaces(state,0,local,exchange);invariants(recovered);
  auto undershoot=state;
  if(mpi.rank()==0) {
    // Deliberately construct an inadmissible node without passing it through
    // a primitive conversion that correctly rejects negative species.
    Eigen::VectorXd raw(7);raw(4)=1.1;raw(5)=-.1/constants(1);raw(6)=2.6;
    raw.head<3>()=(raw(4)+raw(5))*velocity;
    raw(3)=raw(6)+.5*(raw(4)+raw(5))*velocity.squaredNorm();
    for(int k=0;k<7;++k)undershoot.var(k)(0,0)=raw(k);
  }
  const auto before=integral(ref,local.mesh(),undershoot);
  PressureEquilibriumPositivityHook3D hook;hook.applyWithMPI(distributed,undershoot,comm);
  require(hook.globalCumulativeStatistics(comm).limitedElements>0,"PE positivity did not limit a negative species.");
  require((integral(ref,local.mesh(),undershoot)-before).norm()<2e-12,"PE positivity modified a weighted cell mean.");
  for(int e=0;e<undershoot.numElements();++e)for(int q=0;q<ref.numNodes();++q) {
    const auto v=node(undershoot,q,e);
    require(eq.isAdmissible(v,0,1e-12,1e-12) && std::abs(eq.pressure(v)-1)<2e-12 &&
        std::abs(eq.temperature(v)-1)<2e-12,"PE positivity lost admissibility or contact equilibrium.");
  }
}
void boundaries(const MPIEnvironment& mpi) {
  const Equation eq(gammas,constants);const OrthonormalLegendre3D ref(2);
  HyperbolicFaceGeometry3D face;face.outwardNormal=Eigen::Vector3d(2,-1,3).normalized();face.coordinate={.2,.3,.4};
  const auto a=value(eq,.2),b=value(eq,.7);
  PressureEquilibriumFixedStateBoundary3D fixed(b);PressureEquilibriumExtrapolateBoundary3D extrapolate;
  PressureEquilibriumSlipWallBoundary3D wall;
  require(fixed.exteriorState(eq,face,a,.3).isApprox(b,0) && extrapolate.exteriorState(eq,face,a,.3).isApprox(a,0),"PE fixed/extrapolate boundary mismatch.");
  const auto reflected=wall.exteriorState(eq,face,a,.3);
  require(std::abs(eq.velocity(reflected).dot(face.outwardNormal)+velocity.dot(face.outwardNormal))<1e-13 &&
      std::abs(eq.pressure(reflected)-1)<1e-13 && reflected.tail(4).isApprox(a.tail(4),0),"PE wall modified thermodynamics/species/theta.");
  auto analytic=std::make_shared<PressureEquilibriumAnalyticBoundary3D>([&](const Eigen::Vector3d& x,double t){return value(eq,.4+.1*std::sin(x.sum()+t));});
  require(analytic->exteriorState(eq,face,a,.7).isApprox(value(eq,.4+.1*std::sin(.9+.7)),1e-14),"PE analytic boundary lost stage time/coordinate.");
  const StaticElementPartition3D partition(4,2,2,mpi.rank(),mpi.size());
  auto global=std::make_shared<CartesianHexMesh3D>(-1,1,-1,1,-1,1,4,2,2,ref);
  const auto local=buildStaticLocalCartesianMesh3D(-1,1,-1,1,-1,1,4,2,2,ref,partition);
  const MPIInterfaceExchangeCache3D exchange(local,ref,mpi.communicator());
  auto registry=std::make_shared<HyperbolicBoundaryRegistry3D>();
  for(const auto* name:{"left","right","bottom","top","front","back"})registry->registerBoundary(name,analytic);
  auto f=std::make_shared<PressureEquilibriumHLLCFlux3D>();const auto v=volume(true,1,f);
  const auto serial=spatial(ref,global,f,v,registry),distributed=spatial(ref,local.meshPtr(),f,v,registry);
  Field3D all(7,ref.numNodes(),global->numElements());
  for(int e=0;e<all.numElements();++e)for(int q=0;q<ref.numNodes();++q)for(int k=0;k<7;++k)all.var(k)(q,e)=a(k);
  const auto rhs=distributed.computeHyperbolicRHSWithMPIInterfaceFaces(extractLocalField3D(all,local),.2,local,exchange);
  require(mpiAllReduceMax(difference(rhs,extractLocalField3D(serial.computeHyperbolicRHS(all,.2),local)),mpi.communicator())<2e-11,"PE nonperiodic MPI boundaries differ from serial.");
  invariants(rhs);
}
class RankFailure final:public HyperbolicStageHook3D {
 public:
  explicit RankFailure(int rank):rank_(rank) {}
  std::string name() const override{return "IntentionalRankFailure";}
  void apply(const DGSpatialOperator3D&,Field3D&) const override {++calls;if(rank_==0)throw std::runtime_error("Intentional stage failure.");}
  mutable int calls=0;
 private:int rank_;
};
void retryAndPureContact(const MPIEnvironment& mpi) {
  const Equation eq(gammas,constants);const OrthonormalLegendre3D ref(2);const auto comm=mpi.communicator();
  const StaticElementPartition3D partition(4,2,2,mpi.rank(),mpi.size());
  const auto local=buildStaticLocalCartesianMesh3D(-1,1,-1,1,-1,1,4,2,2,ref,partition,{true,true,true});
  const MPIInterfaceExchangeCache3D exchange(local,ref,comm);
  auto f=std::make_shared<PressureEquilibriumHLLCFlux3D>();const auto v=volume(true,1,f);
  auto distributed=spatial(ref,local.meshPtr(),f,v);
  Field3D initial(7,ref.numNodes(),local.mesh().numElements());
  const auto still=value(eq,0,Eigen::Vector3d::Zero());
  for(int e=0;e<initial.numElements();++e)for(int k=0;k<7;++k)initial.var(k).col(e).setConstant(still(k));
  const SourceTermFunction3D sink=[](const HyperbolicEquation3D&,const Eigen::VectorXd&,const Eigen::Vector3d&,double){auto r=Eigen::VectorXd::Zero(7).eval();r(4)=-3;return r;};
  const auto sourced=spatial(ref,local.meshPtr(),f,v,std::make_shared<HyperbolicBoundaryRegistry3D>(),sink);
  for(const auto& method:methods()) {
    DGSolver3D solver(sourced,method,std::make_shared<PressureEquilibriumPositivityHook3D>());auto u=initial;
    const auto result=solver.advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(u,0,1,local,exchange);
    require(result.rejectedAttempts>0 && result.acceptedTimeStep<=.25,"PE retry did not reduce an inadmissible step.");
    require((u.var(4).array()-(1-3*result.acceptedTimeStep)).abs().maxCoeff()<2e-12 &&
        (u.var(6)-initial.var(6)).norm()<2e-12,"PE retry did not restart from the original state.");
    u=initial;HyperbolicStepRetryOptions3D options;options.maximumAttempts=1;
    failure([&]{solver.advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(u,0,1,local,exchange,options);},comm,true);
    require(difference(u,initial)==0,"Failed PE retry modified caller state.");
    if(mpi.size()>1) {
      options.maximumAttempts=mpi.rank()==0 ? 0:2;
      failure([&]{solver.advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(u,0,.01,local,exchange,options);},comm);
      options.maximumAttempts=mpi.rank()==0 ? 2:3;
      failure([&]{solver.advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(u,0,.01,local,exchange,options);},comm);
      failure([&]{solver.advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(u,0,mpi.rank()==0 ? .01:.02,local,exchange);},comm);
    }
    auto badHook=std::make_shared<RankFailure>(mpi.rank());auto sequence=std::make_shared<SequentialHyperbolicStageHook3D>();
    sequence->append(badHook);sequence->append(std::make_shared<PressureEquilibriumPositivityHook3D>());
    DGSolver3D failing(distributed,method,sequence);u=initial;
    failure([&]{failing.advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(u,0,.01,local,exchange);},comm);
    require(badHook->calls==1 && difference(u,initial)==0,"Unrelated stage failure was retried or failed to roll back.");
  }
  // Exact absent species and a spherical jump exercise stage limiting rather
  // than only the smooth, strictly positive contact used in assembly().
  auto pure=initial;
  for(int e=0;e<pure.numElements();++e)for(int q=0;q<ref.numNodes();++q) {
    const Eigen::Vector3d x(local.mesh().x()(q,e),local.mesh().y()(q,e),local.mesh().z()(q,e));
    const auto state=value(eq,x.norm()<.75 ? 1:0);for(int k=0;k<7;++k)pure.var(k)(q,e)=state(k);
  }
  const auto mass0=integral(ref,local.mesh(),pure);auto hook=std::make_shared<PressureEquilibriumPositivityHook3D>();
  DGSolver3D solver(distributed,std::make_shared<SSPRK3Integrator3D>(),hook);double time=0;
  for(int step=0;step<12;++step)time+=solver.advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(pure,time,1e-4,local,exchange).acceptedTimeStep;
  for(int e=0;e<pure.numElements();++e)for(int q=0;q<ref.numNodes();++q) {
    const auto state=node(pure,q,e);require(eq.isAdmissible(state,0,1e-12,1e-12) &&
        std::abs(eq.pressure(state)-1)<2e-11 && std::abs(eq.temperature(state)-1)<2e-11 &&
        (eq.velocity(state)-velocity).norm()<2e-11,"Pure PE contact evolution lost p/u/T or positivity.");
  }
  const auto changes=(integral(ref,local.mesh(),pure)-mass0).eval();
  for(int k=0;k<6;++k)require(std::abs(mpiAllReduceSum(changes(k),comm))<2e-11,"Pure PE contact is not globally conservative.");
  require(hook->globalCumulativeStatistics(comm).limitedElements>0,"Pure PE contact did not exercise stage limiting.");
}
}  // namespace

int main(int argc,char** argv) {
  const dgsem::MPIEnvironment mpi(argc,argv);
  try { require(mpi.size()==1 || mpi.size()==4,"PE discretization regression requires one or four ranks.");
    fluxTests();assembly(mpi,false);assembly(mpi,true);boundaries(mpi);retryAndPureContact(mpi);
    if(mpi.isRoot())std::cout<<"PE3D flux/volume/surface/MPI contact-balance regression passed.\n";return 0;
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
