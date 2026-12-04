#include "tests/common/test_utils_3d.hpp"
#include "examples/3d/navier_stokes/couette_flow_3d.hpp"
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
  require(caught,"Invalid Couette reference accepted.");
}
void references() {
  const ns::CouetteFlow3D exact;
  near(exact.temperature(0),1,1e-15,"Wrong bottom temperature.");
  near(exact.temperature(1),1,1e-15,"Wrong top temperature.");
  near(exact.temperature(.5),1+.72/(8*3.5),1e-15,"Missing viscous heating.");
  near(exact.shearStress(),.01,1e-16,"Wrong Couette shear stress.");
  near(exact.wallPower(),.01,1e-16,"Wrong Couette wall work.");
  near(exact.bottomHeatOut(),.005,1e-16,"Wrong bottom heat direction.");
  near(exact.topHeatOut(),.005,1e-16,"Wrong top heat direction.");
  for (double speed : {-1.,0.,1.}) for (double top : {1.,1.4}) {
    const ns::CouetteFlow3D state(1.4,.01,.72,1,1,top,speed);
    const double energyFlux=.5*.01*speed*speed+state.diffusion().thermalConductivity()*(top-1);
    for (double y : {0.,.17,.5,.83,1.}) {
      const auto u=state.conservative(y);
      const auto w=state.diffusion().gradientVariables(u);
      Eigen::VectorXd wx=Eigen::VectorXd::Zero(5),wy=wx,wz=wx;
      wy(0)=-state.pressure()*state.temperatureDerivative(y)/std::pow(state.temperature(y),2);
      wy(1)=speed; wy(4)=state.temperatureDerivative(y);
      const auto fy=state.diffusion().viscousFluxY(w,wx,wy,wz);
      near(w(0)*w(4),1,2e-15,"Couette EOS/pressure mismatch.");
      near(w(1),speed*y,2e-15,"Wrong Couette velocity.");
      near(fy(0),0,1e-30,"Couette has mass diffusion.");
      near(fy(1),.01*speed,1e-15,"Constitutive shear mismatch.");
      near(fy(4),energyFlux,2e-15,"Couette energy flux is not constant.");
      near(ns::couetteDissipation3D(state.diffusion(),w,wx,wy,wz),.01*speed*speed,1e-15,
           "Wrong full-tensor viscous dissipation.");
    }
    near(state.bottomHeatOut()+state.topHeatOut(),state.wallPower(),2e-15,
         "Exact heat transfer does not balance mechanical wall input.");
  }
  invalid([] { ns::CouetteFlow3D bad(1.4,0,.72); });
  invalid([] { ns::CouetteFlow3D bad(1.4,.01,0); });
  invalid([] { ns::CouetteFlow3D bad(1.4,.01,.72,-1); });
  invalid([] { ns::CouetteFlow3D bad(1.4,.01,.72,1,0); });
  invalid([] { ns::CouetteFlow3D bad(1.4,.01,.72,1,1,1,std::numeric_limits<double>::quiet_NaN()); });
}
ns::CouetteDiagnostics3D runCase(int degree,int k,int rank,int ranks,MPI_Comm comm,bool split,
    double speed=1,double bottom=1,double top=1,const std::string& method="rk4") {
  const OrthonormalLegendre3D ref(degree);
  const ns::CouetteFlow3D exact(1.4,.01,.72,1,bottom,top,speed);
  const StaticElementPartition3D partition(k,k,k,rank,ranks);
  const auto local=buildStaticLocalCartesianMesh3D(0,1,0,1,0,1,k,k,k,ref,partition,{true,false,true});
  const MPIInterfaceExchangeCache3D exchange(local,ref,comm);
  auto hyperBC=std::make_shared<HyperbolicBoundaryRegistry3D>();
  auto viscousBC=std::make_shared<ParabolicBoundaryRegistry3D>();
  for (const char* name : {"bottom","top"}) hyperBC->registerBoundary(name,std::make_shared<SlipWallEulerBoundary3D>());
  viscousBC->registerBoundary("bottom",std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(bottom));
  viscousBC->registerBoundary("top",std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(Eigen::Vector3d(speed,0,0),top));
  std::shared_ptr<VolumeIntegral3D> volume=std::make_shared<StandardVolumeIntegral3D>();
  if (split) volume=std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<EulerRanochaFlux3D>());
  DGSpatialOperator3D h(ref,local.meshPtr(),std::make_shared<EulerEquation3D>(1.4),std::make_shared<RusanovFlux3D>(),hyperBC,volume);
  auto br1=std::make_shared<BR1ParabolicOperator3D>(ref,local,std::make_shared<CompressibleNavierStokesDiffusion3D>(exact.diffusion()),viscousBC);
  DGHyperbolicParabolicOperator3D spatial(h,br1);
  require(!h.hasSourceTerm(),"Couette must have no manufactured source.");
  const auto initial=h.sample([&](double,double y,double) { return exact.conservative(y); });
  const auto first=ns::couetteDiagnostics3D(spatial,*br1,initial,initial,exact,0,local,exchange);
  near(first.volume,1,4e-14,"Wrong distributed volume.");
  near(first.bottomArea,1,3e-14,"Wrong distributed bottom area.");
  near(first.topArea,1,3e-14,"Wrong distributed top area.");
  std::shared_ptr<HyperbolicParabolicTimeIntegrator3D> rk=std::make_shared<RK4HyperbolicParabolicIntegrator3D>();
  if (method=="ssprk3") rk=std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>();
  if (method=="ck2n54") rk=std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>();
  DGHyperbolicParabolicSolver3D solver(spatial,rk);
  auto state=initial;
  for (int step=0; step<3; ++step) solver.advanceOneStepWithMPIInterfaceFaces(state,.0001*step,.0001,local,exchange);
  ParabolicGradient3D gradient;
  const auto final=ns::couetteDiagnostics3D(spatial,*br1,state,initial,exact,.0003,local,exchange,&gradient);
  require(final.velocityL2<4e-12 && final.temperatureL2<4e-12 && final.pressureError<4e-12,"Couette primitive equilibrium not preserved.");
  require(final.stateDrift<8e-12 && final.rhsLinf<4e-9 && final.transverseSpeed<2e-12,"Couette developed spurious evolution.");
  near(final.bottomTractionX/final.bottomArea,-exact.shearStress(),3e-12,"Wrong bottom traction ON fluid.");
  near(final.topTractionX/final.topArea,exact.shearStress(),3e-12,"Wrong top traction ON fluid.");
  near(final.topPowerIn,exact.wallPower(),3e-12,"Moving-wall mechanical input lost.");
  near(final.bottomPowerIn,0,1e-30,"Stationary wall has mechanical work.");
  near(final.bottomHeatOut/final.bottomArea,exact.bottomHeatOut(),3e-12,"Wrong bottom heat transfer.");
  near(final.topHeatOut/final.topArea,exact.topHeatOut(),3e-12,"Moving-wall work was misreported as heat.");
  near(final.dissipation,exact.wallPower(),3e-12,"Wrong volume dissipation.");
  near(final.energyRate+final.bottomHeatOut+final.topHeatOut-final.bottomPowerIn-final.topPowerIn,0,3e-12,
       "Instantaneous energy rate does not balance heat and work.");
  near(final.momentumXRate-final.bottomTractionX-final.topTractionX,0,3e-12,"Momentum rate does not balance wall forces.");
  near(final.mass,first.mass,3e-13,"Couette leaked mass.");
  near(final.energy,first.energy,4e-13,"Steady Couette changed energy.");
  near(final.momentumX,first.momentumX,3e-13,"Steady Couette changed momentum.");
  near(final.densityL2,first.densityL2,3e-13,"Initial density interpolation error was not preserved.");
  return final;
}
}  // namespace

int main(int argc,char** argv) {
  const MPIEnvironment mpi(argc,argv);
  try {
    require(mpi.size()==1 || mpi.size()==4,"Run Couette tests with one or four ranks.");
    references();
    for (bool split : {false,true}) for (const std::string method : {"rk4","ssprk3","ck2n54"})
      (void)runCase(3,3,mpi.rank(),mpi.size(),mpi.communicator(),split,1,1,1,method);
    for (int degree : {2,4}) (void)runCase(degree,3,mpi.rank(),mpi.size(),mpi.communicator(),true);
    (void)runCase(3,3,mpi.rank(),mpi.size(),mpi.communicator(),true,-1);
    (void)runCase(3,3,mpi.rank(),mpi.size(),mpi.communicator(),true,1,.8,1.3);
    (void)runCase(3,3,mpi.rank(),mpi.size(),mpi.communicator(),true,0,1,2);
    (void)runCase(3,3,mpi.rank(),mpi.size(),mpi.communicator(),true,0,1,1);
    const auto coarse=runCase(3,2,mpi.rank(),mpi.size(),mpi.communicator(),true);
    const auto fine=runCase(3,4,mpi.rank(),mpi.size(),mpi.communicator(),true);
    require(coarse.densityL2>0 && fine.densityL2<coarse.densityL2/8,"Couette density interpolation did not improve with refinement.");
#if DGSEM_USE_MPI
    const auto distributed=runCase(3,3,mpi.rank(),mpi.size(),mpi.communicator(),true);
    const auto serial=runCase(3,3,0,1,MPI_COMM_SELF,true);
    near(distributed.densityL2,serial.densityL2,4e-14,"Rank count changed density RMS.");
    near(distributed.velocityL2,serial.velocityL2,4e-14,"Rank count changed velocity RMS.");
    near(distributed.temperatureL2,serial.temperatureL2,4e-14,"Rank count changed temperature RMS.");
    near(distributed.topTractionX,serial.topTractionX,4e-14,"Rank count changed wall force.");
    near(distributed.topPowerIn,serial.topPowerIn,4e-14,"Rank count changed wall work.");
    near(distributed.topHeatOut,serial.topHeatOut,4e-14,"Rank count changed wall heat.");
    near(distributed.mass,serial.mass,6e-14,"Rank count changed mass.");
#endif
    if (mpi.isRoot()) std::cout<<"3D Couette reference/viscous heating/wall traction/work/heat/RK/MPI tests passed\n";
  } catch (const std::exception& error) {
    std::cerr<<"rank "<<mpi.rank()<<": "<<error.what()<<'\n';
#if DGSEM_USE_MPI
    MPI_Abort(mpi.communicator(),1);
#endif
    return 1;
  }
}
