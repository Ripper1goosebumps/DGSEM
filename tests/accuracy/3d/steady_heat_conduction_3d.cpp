#include "tests/common/test_utils_3d.hpp"
#include "examples/3d/navier_stokes/steady_heat_conduction_3d.hpp"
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
  require(caught,"Invalid conduction reference accepted.");
}
void references() {
  const ns::SteadyHeatConduction3D exact;
  near(exact.temperature(0),1,1e-15,"Wrong bottom temperature.");
  near(exact.temperature(1),2,1e-15,"Wrong top temperature.");
  near(exact.mass(),std::log(2.),1e-15,"Wrong analytic conduction mass.");
  near(exact.energy(),2.5,1e-15,"Wrong analytic conduction energy.");
  near(exact.heatFluxY(),-7.0/144,1e-15,"Wrong Fourier heat flux.");
  for (double y : {.0,.17,.5,1.}) {
    const auto u=exact.conservative(y);
    const auto w=exact.diffusion().gradientVariables(u);
    near(w(0)*w(4),1,1e-15,"Equilibrium pressure must remain constant.");
    near(w(4),exact.temperature(y),1e-15,"Equilibrium EOS is inconsistent.");
    require(w.segment<3>(1).isZero(0),"Conduction reference is not stationary.");
    Eigen::VectorXd wx=Eigen::VectorXd::Zero(5),wy=wx,wz=wx;
    wy(0)=-1/std::pow(1+y,2); wy(4)=1;
    const auto f=exact.diffusion().viscousFluxY(w,wx,wy,wz);
    require(f.head<4>().isZero(0),"Conduction reference has spurious momentum/mass diffusion.");
    near(f(4),-exact.heatFluxY(),1e-15,"Viscous energy and physical heat have wrong relative signs.");
  }
  const ns::SteadyHeatConduction3D reverse(1.4,.01,.72,1,2,1),equal(1.4,.01,.72,1,2,2);
  near(reverse.mass(),std::log(2.),1e-15,"Reversed wall temperatures changed reference mass.");
  near(reverse.heatFluxY(),-exact.heatFluxY(),1e-15,"Reversed temperature difference did not reverse heat flux.");
  near(equal.mass(),.5,1e-15,"Equal-temperature reference mass is invalid.");
  near(equal.heatFluxY(),0,1e-30,"Equal wall temperatures must yield zero heat flux.");
  invalid([] { ns::SteadyHeatConduction3D bad(1.4,.01,.72,-1,1,2); });
  invalid([] { ns::SteadyHeatConduction3D bad(1.4,.01,.72,1,0,2); });
  invalid([] { ns::SteadyHeatConduction3D bad(1.4,.01,.72,1,1,std::numeric_limits<double>::quiet_NaN()); });
}
ns::ConductionDiagnostics3D runCase(int degree,int k,int rank,int ranks,MPI_Comm comm,bool split,
                                  double bottom=1,double top=2,const std::string& method="rk4") {
  const OrthonormalLegendre3D ref(degree);
  const ns::SteadyHeatConduction3D exact(1.4,.01,.72,1,bottom,top);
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
  DGSpatialOperator3D h(ref,local.meshPtr(),std::make_shared<EulerEquation3D>(1.4),std::make_shared<RusanovFlux3D>(),hyperBC,volume);
  auto br1=std::make_shared<BR1ParabolicOperator3D>(ref,local,std::make_shared<CompressibleNavierStokesDiffusion3D>(exact.diffusion()),viscousBC);
  DGHyperbolicParabolicOperator3D spatial(h,br1);
  require(!h.hasSourceTerm(),"Conduction must not use a manufactured source.");
  const auto initial=h.sample([&](double,double y,double) { return exact.conservative(y); });
  const auto first=ns::conductionDiagnostics3D(spatial,*br1,initial,initial,exact,0,local,exchange);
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
  const auto final=ns::conductionDiagnostics3D(spatial,*br1,state,initial,exact,.0003,local,exchange,&gradient);
  require(final.temperatureL2<2e-12 && final.temperatureLinf<4e-12,"Linear equilibrium temperature was not preserved.");
  require(final.stateDrift<4e-12 && final.rhsLinf<3e-9 && final.maxSpeed<1e-12,"Unforced conduction developed spurious evolution.");
  near(final.bottomHeatOut/final.bottomArea,-exact.heatFluxY(),3e-12,"Wrong bottom physical outward heat.");
  near(final.topHeatOut/final.topArea,exact.heatFluxY(),3e-12,"Wrong top physical outward heat.");
  near(final.energyRate+final.bottomHeatOut+final.topHeatOut,0,2e-12,"Energy rate is inconsistent with wall heat transfer.");
  near(final.mass,first.mass,2e-13,"Conduction leaked mass.");
  near(final.energy,first.energy,3e-13,"Steady conduction changed total energy.");
  near(final.densityL2,first.densityL2,2e-13,"Density reconstruction error changed during exact equilibrium evolution.");
  return final;
}
}  // namespace

int main(int argc,char** argv) {
  const MPIEnvironment mpi(argc,argv);
  try {
    require(mpi.size()==1 || mpi.size()==4,"Run conduction tests with one or four ranks.");
    references();
    for (bool split : {false,true}) for (const std::string method : {"rk4","ssprk3","ck2n54"})
      (void)runCase(3,3,mpi.rank(),mpi.size(),mpi.communicator(),split,1,2,method);
    for (int degree : {2,4}) (void)runCase(degree,3,mpi.rank(),mpi.size(),mpi.communicator(),true);
    (void)runCase(3,3,mpi.rank(),mpi.size(),mpi.communicator(),true,2,1);
    (void)runCase(3,3,mpi.rank(),mpi.size(),mpi.communicator(),true,1,1);
    const auto coarse=runCase(3,2,mpi.rank(),mpi.size(),mpi.communicator(),true);
    const auto fine=runCase(3,4,mpi.rank(),mpi.size(),mpi.communicator(),true);
    require(coarse.densityL2>0 && fine.densityL2<coarse.densityL2/8,
            "Rational density interpolation did not improve under refinement.");
#if DGSEM_USE_MPI
    const auto distributed=runCase(3,3,mpi.rank(),mpi.size(),mpi.communicator(),true);
    const auto serial=runCase(3,3,0,1,MPI_COMM_SELF,true);
    near(distributed.densityL2,serial.densityL2,3e-14,"Rank count changed reconstructed density RMS.");
    near(distributed.temperatureL2,serial.temperatureL2,3e-14,"Rank count changed reconstructed temperature RMS.");
    near(distributed.bottomHeatOut,serial.bottomHeatOut,3e-14,"Rank count changed wall heat integration.");
    near(distributed.mass,serial.mass,4e-14,"Rank count changed mass integration.");
#endif
    if (mpi.isRoot()) std::cout<<"3D unforced steady conduction reference/thermal balance/RK/MPI tests passed\n";
  } catch (const std::exception& error) {
    std::cerr<<"rank "<<mpi.rank()<<": "<<error.what()<<'\n';
#if DGSEM_USE_MPI
    MPI_Abort(mpi.communicator(),1);
#endif
    return 1;
  }
}
