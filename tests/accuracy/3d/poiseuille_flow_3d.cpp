#include "tests/common/test_utils_3d.hpp"
#include "examples/3d/navier_stokes/poiseuille_flow_3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <iostream>

namespace {
using namespace dgsem;
using dgsem::test::require;
namespace ns=dgsem::examples::ns3d;
void near(double actual,double expected,double tolerance,const char* message) {
  require(std::isfinite(actual) && std::isfinite(expected) && std::abs(actual-expected)<tolerance,message);
}
template<class Function> void invalid(Function&& function) {
  bool caught=false;
  try { function(); } catch (const std::invalid_argument&) { caught=true; }
  require(caught,"Invalid Poiseuille reference accepted.");
}
std::shared_ptr<HyperbolicParabolicTimeIntegrator3D> integrator(const std::string& method) {
  if (method=="ssprk3") return std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>();
  if (method=="ck2n54") return std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>();
  return std::make_shared<RK4HyperbolicParabolicIntegrator3D>();
}
void references() {
  const ns::PoiseuilleFlow3D exact;
  near(exact.velocityX(0),0,1e-30,"Wrong stationary bottom velocity.");
  near(exact.velocityX(1),0,1e-30,"Wrong stationary top velocity.");
  near(exact.velocityX(.5),.25,1e-15,"Wrong centerline velocity.");
  near(exact.volumetricFlow(),1./6,1e-15,"Wrong volumetric flow.");
  near(exact.temperature(.5),1+.03/7,1e-15,"Missing quartic viscous heating.");
  near(exact.drivingPower(),1./300,1e-16,"Wrong force work.");
  near(exact.wallTractionX(),-.01,1e-16,"Wrong wall resistance.");
  near(exact.bottomHeatOut(),1./600,1e-16,"Wrong lower wall heat.");
  near(exact.topHeatOut(),1./600,1e-16,"Wrong upper wall heat.");
  for (double force : {-.02,0.,.02}) for (double top : {1.,1.4}) {
    const ns::PoiseuilleFlow3D state(1.4,.01,.72,1,1,top,force);
    auto energyFlux=[&](double y) {
      const auto w=state.diffusion().gradientVariables(state.conservative(y));
      Eigen::VectorXd wx=Eigen::VectorXd::Zero(5),wy=wx,wz=wx;
      wy(0)=-state.pressure()*state.temperatureDerivative(y)/std::pow(state.temperature(y),2);
      wy(1)=state.velocityDerivative(y); wy(4)=state.temperatureDerivative(y);
      const auto flux=state.diffusion().viscousFluxY(w,wx,wy,wz);
      near(flux(1),state.shearStress(y),2e-15,"Wrong constitutive shear stress.");
      near(ns::poiseuilleDissipation3D(state.diffusion(),w,wx,wy,wz),.01*wy(1)*wy(1),2e-15,"Wrong viscous heating.");
      return flux(4);
    };
    for (double y : {.1,.27,.5,.83}) {
      near(state.temperatureSecondDerivative(y)*state.diffusion().thermalConductivity()+.01*std::pow(state.velocityDerivative(y),2),
           0,2e-15,"Temperature does not balance viscous heating.");
      const double h=1e-5;
      near((energyFlux(y+h)-energyFlux(y-h))/(2*h)+force*state.velocityX(y),0,5e-10,"Energy flux/source balance failed.");
    }
    near(2*state.wallTractionX()+force,0,1e-30,"Wall forces do not balance driving.");
    near(state.bottomHeatOut()+state.topHeatOut(),state.drivingPower(),2e-15,"Wall heat does not balance force work.");
    const auto current=state.equation().primitiveToConservative(1.7,.61,0,0,1);
    const auto source=state.source(current);
    near(source(1),force,1e-30,"Driving is incorrectly treated as acceleration.");
    near(source(4),force*.61,1e-16,"Work must use CURRENT velocity, not an analytic profile.");
    require(source(0)==0 && source(2)==0 && source(3)==0,"Driving has spurious source components.");
  }
  invalid([] { ns::PoiseuilleFlow3D bad(1.4,0,.72); });
  invalid([] { ns::PoiseuilleFlow3D bad(1.4,.01,0); });
  invalid([] { ns::PoiseuilleFlow3D bad(1.4,.01,.72,-1); });
  invalid([] { ns::PoiseuilleFlow3D bad(1.4,.01,.72,1,0); });
  invalid([] { ns::PoiseuilleFlow3D bad(1.4,.01,.72,1,1,1,std::numeric_limits<double>::quiet_NaN()); });
}
ns::PoiseuilleDiagnostics3D runCase(int degree,int k,int rank,int ranks,MPI_Comm comm,bool split,
    double force=.02,double bottom=1,double top=1,const std::string& method="rk4") {
  const OrthonormalLegendre3D ref(degree);
  const ns::PoiseuilleFlow3D exact(1.4,.01,.72,1,bottom,top,force);
  const StaticElementPartition3D partition(k,k,k,rank,ranks);
  const auto local=buildStaticLocalCartesianMesh3D(0,1,0,1,0,1,k,k,k,ref,partition,{true,false,true});
  const MPIInterfaceExchangeCache3D exchange(local,ref,comm);
  auto hyperBC=std::make_shared<HyperbolicBoundaryRegistry3D>();
  auto viscousBC=std::make_shared<ParabolicBoundaryRegistry3D>();
  for (const char* name : {"bottom","top"}) hyperBC->registerBoundary(name,std::make_shared<SlipWallEulerBoundary3D>());
  viscousBC->registerBoundary("bottom",std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(bottom));
  viscousBC->registerBoundary("top",std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(top));
  std::shared_ptr<VolumeIntegral3D> volume=std::make_shared<StandardVolumeIntegral3D>();
  if (split) volume=std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<EulerRanochaFlux3D>());
  DGSpatialOperator3D h(ref,local.meshPtr(),std::make_shared<EulerEquation3D>(1.4),std::make_shared<RusanovFlux3D>(),hyperBC,volume,
      [&exact](const HyperbolicEquation3D&,const Eigen::VectorXd& current,const Eigen::Vector3d&,double) { return exact.source(current); });
  auto br1=std::make_shared<BR1ParabolicOperator3D>(ref,local,std::make_shared<CompressibleNavierStokesDiffusion3D>(exact.diffusion()),viscousBC);
  DGHyperbolicParabolicOperator3D spatial(h,br1);
  const auto initial=h.sample([&](double,double y,double) { return exact.conservative(y); });
  const auto first=ns::poiseuilleDiagnostics3D(spatial,*br1,initial,initial,exact,0,local,exchange);
  near(first.volume,1,4e-14,"Wrong distributed volume.");
  near(first.bottomArea,1,3e-14,"Wrong bottom area.");
  near(first.topArea,1,3e-14,"Wrong top area.");
  near(first.centerArea,1,3e-14,"Center plane was missing or double-counted.");
  near(first.centerVelocity,exact.velocityX(.5),3e-14,"Center plane interpolation is wrong.");
  near(first.volumetricFlow,exact.volumetricFlow(),3e-14,"Wrong volume flow quadrature.");
  near(first.bodyForce,force,3e-14,"Wrong source integral.");
  near(first.bodyPower,exact.drivingPower(),3e-14,"Wrong source work integral.");
  DGHyperbolicParabolicSolver3D solver(spatial,integrator(method));
  auto state=initial;
  for (int step=0; step<3; ++step) solver.advanceOneStepWithMPIInterfaceFaces(state,.0001*step,.0001,local,exchange);
  const auto final=ns::poiseuilleDiagnostics3D(spatial,*br1,state,initial,exact,.0003,local,exchange);
  near(final.energyRate+final.bottomHeatOut+final.topHeatOut-final.bodyPower,0,3e-12,"Energy rate does not balance heat and force work.");
  near(final.momentumXRate-final.bottomTractionX-final.topTractionX-final.bodyForce,0,3e-12,"Momentum rate does not balance wall/source forces.");
  near(final.mass,first.mass,3e-13,"Poiseuille leaked mass.");
  require(std::isfinite(final.temperatureL2) && final.temperatureL2<.001 && final.rhoMin>0 && final.pressureMin>0,
          "Small Poiseuille evolution is invalid.");
  if (degree>=4 || force==0) {
    require(final.velocityL2<4e-12 && final.temperatureL2<4e-12 && final.pressureError<4e-12,"Representable Poiseuille equilibrium not preserved.");
    require(final.stateDrift<8e-12 && final.rhsLinf<5e-9 && final.transverseSpeed<2e-12,"Representable Poiseuille state drifted.");
    near(final.bottomTractionX/final.bottomArea,exact.wallTractionX(),3e-12,"Wrong lower wall resistance.");
    near(final.topTractionX/final.topArea,exact.wallTractionX(),3e-12,"Wrong upper wall resistance.");
    near(final.bottomHeatOut/final.bottomArea,exact.bottomHeatOut(),3e-12,"Wrong lower wall heat.");
    near(final.topHeatOut/final.topArea,exact.topHeatOut(),3e-12,"Wrong upper wall heat.");
    near(final.dissipation,exact.drivingPower(),3e-12,"Wrong volume dissipation.");
    near(final.energy,first.energy,4e-13,"Representable Poiseuille energy drifted.");
    near(final.momentumX,first.momentumX,3e-13,"Representable Poiseuille momentum drifted.");
  }
  return final;
}

// Independent time-dependent source check: uniform periodic flow accelerates
// with F/rho and E gains F*u0*t+F^2*t^2/(2*rho). This detects frozen analytic
// work, missing stage updates and double-counting, without spatial error.
void sourceStages(int rank,int ranks,MPI_Comm comm,const std::string& method) {
  const OrthonormalLegendre3D ref(2);
  const ns::PoiseuilleFlow3D exact;
  const StaticElementPartition3D partition(2,2,2,rank,ranks);
  const auto local=buildStaticLocalCartesianMesh3D(0,1,0,1,0,1,2,2,2,ref,partition,{true,true,true});
  const MPIInterfaceExchangeCache3D exchange(local,ref,comm);
  DGSpatialOperator3D h(ref,local.meshPtr(),std::make_shared<EulerEquation3D>(1.4),std::make_shared<RusanovFlux3D>(),
      std::make_shared<HyperbolicBoundaryRegistry3D>(),std::make_shared<StandardVolumeIntegral3D>(),
      [&exact](const HyperbolicEquation3D&,const Eigen::VectorXd& current,const Eigen::Vector3d&,double) { return exact.source(current); });
  auto br1=std::make_shared<BR1ParabolicOperator3D>(ref,local,std::make_shared<CompressibleNavierStokesDiffusion3D>(exact.diffusion()));
  DGHyperbolicParabolicSolver3D solver(DGHyperbolicParabolicOperator3D(h,br1),integrator(method));
  const auto initial=exact.equation().primitiveToConservative(1.7,.13,0,0,1);
  auto state=h.sample([&](double,double,double) { return initial; });
  for (int step=0; step<5; ++step) solver.advanceOneStepWithMPIInterfaceFaces(state,.002*step,.002,local,exchange);
  const double force=exact.drivingForce(),t=.01;
  for (int e=0; e<state.numElements(); ++e) for (int q=0; q<ref.numNodes(); ++q) {
    near(state.var(1)(q,e),initial(1)+force*t,3e-13,"Force source is missing, doubled or treated as acceleration.");
    near(state.var(4)(q,e),initial(4)+force*.13*t+force*force*t*t/(2*1.7),3e-13,"RK source work did not use current stage velocity.");
    near(exact.equation().pressure(ns::poiseuilleNode3D(state,q,e)),1,3e-13,"Uniform acceleration changed internal energy.");
  }
}
}  // namespace

int main(int argc,char** argv) {
  const MPIEnvironment mpi(argc,argv);
  try {
    require(mpi.size()==1 || mpi.size()==4,"Run Poiseuille tests with one or four ranks.");
    references();
    for (bool split : {false,true}) for (const std::string method : {"rk4","ssprk3","ck2n54"})
      (void)runCase(4,3,mpi.rank(),mpi.size(),mpi.communicator(),split,.02,1,1,method);
    for (const std::string method : {"rk4","ssprk3","ck2n54"}) sourceStages(mpi.rank(),mpi.size(),mpi.communicator(),method);
    for (int degree : {2,3}) (void)runCase(degree,3,mpi.rank(),mpi.size(),mpi.communicator(),true);
    (void)runCase(4,3,mpi.rank(),mpi.size(),mpi.communicator(),true,-.02);
    (void)runCase(4,3,mpi.rank(),mpi.size(),mpi.communicator(),true,.02,.8,1.3);
    (void)runCase(3,3,mpi.rank(),mpi.size(),mpi.communicator(),true,0,1,2);
    (void)runCase(3,3,mpi.rank(),mpi.size(),mpi.communicator(),true,0,1,1);
    const auto coarse=runCase(3,2,mpi.rank(),mpi.size(),mpi.communicator(),true);
    const auto fine=runCase(3,4,mpi.rank(),mpi.size(),mpi.communicator(),true);
    require(coarse.temperatureL2>0 && fine.temperatureL2<coarse.temperatureL2/2,"Quartic temperature error did not improve under refinement.");
#if DGSEM_USE_MPI
    const auto distributed=runCase(3,3,mpi.rank(),mpi.size(),mpi.communicator(),true);
    const auto serial=runCase(3,3,0,1,MPI_COMM_SELF,true);
    near(distributed.densityL2,serial.densityL2,5e-14,"Rank count changed density RMS.");
    near(distributed.velocityL2,serial.velocityL2,5e-14,"Rank count changed velocity RMS.");
    near(distributed.temperatureL2,serial.temperatureL2,5e-14,"Rank count changed temperature RMS.");
    near(distributed.centerVelocity,serial.centerVelocity,5e-14,"Rank count changed center plane velocity.");
    near(distributed.topTractionX,serial.topTractionX,5e-14,"Rank count changed wall resistance.");
    near(distributed.bodyPower,serial.bodyPower,5e-14,"Rank count changed driving power.");
    near(distributed.topHeatOut,serial.topHeatOut,5e-14,"Rank count changed wall heat.");
#endif
    if (mpi.isRoot()) std::cout<<"3D Poiseuille reference/physical source stages/force/heat/flow/RK/MPI tests passed\n";
  } catch (const std::exception& error) {
    std::cerr<<"rank "<<mpi.rank()<<": "<<error.what()<<'\n';
#if DGSEM_USE_MPI
    MPI_Abort(mpi.communicator(),1);
#endif
    return 1;
  }
}
