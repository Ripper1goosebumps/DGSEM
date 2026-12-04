#include "tests/common/test_utils_3d.hpp"
#include "examples/3d/navier_stokes/wall_manufactured_solution_3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"
#include <iostream>

namespace {
using namespace dgsem;
using dgsem::test::require;
namespace ns=dgsem::examples::ns3d;
void near(double value,double expected,double tolerance,const char* message) {
  require(std::isfinite(value) && std::isfinite(expected) && std::abs(value-expected)<tolerance,message);
}
template<class Exact>
void analyticSource(const Exact& exact,const CompressibleNavierStokesDiffusion3D& diffusion) {
  for(const Eigen::Vector3d x:{Eigen::Vector3d(.23,.37,.41),Eigen::Vector3d(.61,.72,.13)}) {
    const double t=.17,step=1e-5;
    const auto jets=exact.jets(x,t);
    const auto upper=exact.jets(x,t+step),lower=exact.jets(x,t-step);
    for(int v=0;v<5;++v)near((upper[v].value-lower[v].value)/(2*step),jets[v].time,2e-8,"MMS analytic time derivative is wrong.");
    for(int d=0;d<3;++d) {
      auto xp=x,xm=x;xp(d)+=step;xm(d)-=step;
      const auto wp=exact.jets(xp,t),wm=exact.jets(xm,t);
      for(int v=0;v<5;++v) {
        near((wp[v].value-wm[v].value)/(2*step),jets[v].gradient(d),2e-8,"MMS spatial derivative is wrong.");
        for(int j=0;j<3;++j)near((wp[v].gradient(j)-wm[v].gradient(j))/(2*step),jets[v].hessian(j,d),2e-7,"MMS mixed Hessian is wrong.");
      }
    }
    EulerState3D residual=(exact.conservative(x,t+step)-exact.conservative(x,t-step))/(2*step);
    auto flux=[&](const Eigen::Vector3d& p,int direction)->EulerState3D {
      const auto u=exact.conservative(p,t);const auto w=diffusion.gradientVariables(u);const auto g=exact.gradient(p,t);
      if(direction==0)return diffusion.equation().fluxX(u)-diffusion.viscousFluxX(w,g.col(0),g.col(1),g.col(2));
      if(direction==1)return diffusion.equation().fluxY(u)-diffusion.viscousFluxY(w,g.col(0),g.col(1),g.col(2));
      return diffusion.equation().fluxZ(u)-diffusion.viscousFluxZ(w,g.col(0),g.col(1),g.col(2));
    };
    for(int d=0;d<3;++d) {auto xp=x,xm=x;xp(d)+=step;xm(d)-=step;residual+=(flux(xp,d)-flux(xm,d))/(2*step);}
    require((residual-exact.source(x,t)).cwiseAbs().maxCoeff()<2e-7,"Conservative MMS source fails an independent physical flux-divergence check.");
  }
}
void analyticContracts() {
  const ns::ManufacturedSolution3D previous;
  analyticSource(previous,CompressibleNavierStokesDiffusion3D(previous.equation(),previous.mu(),previous.prandtl()));
  for(const std::string thermal:{"isothermal","adiabatic"}) {
    const ns::WallManufacturedSolution3D exact(thermal);
    analyticSource(exact,exact.diffusion());
    HyperbolicBoundaryRegistry3D h;ParabolicBoundaryRegistry3D p;exact.boundaries(h,p);
    for(double time:{0.,.17,.2})for(double y:{0.,1.}) {
      const Eigen::Vector3d x(.23,y,.41),n(0,y==0 ? -1:1,0);
      const auto w=exact.jets(x,time);
      require(exact.equation().pressure(exact.conservative(x,time))>0 && w[0].value>0 && w[4].value>0,"Invalid analytic wall state.");
      for(int v=1;v<4;++v)near(w[v].value,0,2e-16,"Manufactured velocity does not satisfy no-slip.");
      if(thermal=="isothermal") {
        near(w[4].value,1,2e-16,"Manufactured temperature does not satisfy T_wall=1.");
        require(exact.heatOut(x,n,time)>1e-3,"Isothermal MMS failed to activate wall heat conduction.");
      } else near(w[4].gradient.dot(n),0,1e-15,"Adiabatic manufactured solution has nonzero normal heat flux.");
      const char* name=y==0 ? "bottom":"top";
      require(p.boundaryForName(name).name().find(thermal=="isothermal" ? "NoSlipIsothermal":"NoSlipAdiabatic")!=std::string::npos,
          "Wall MMS substituted a full Dirichlet boundary for a real viscous wall.");
      Eigen::VectorXd inside(5);inside<<1.7,.12,-.07,.03,1.2;
      ParabolicFaceGeometry3D face;face.boundaryName=name;face.coordinate=x;face.outwardNormal=n;
      const auto trace=p.boundaryGradientVariables(exact.diffusion(),face,inside,time);
      near(trace(0),inside(0),1e-15,"Wall MMS accidentally prescribed density.");
      near(trace.segment<3>(1).norm(),0,1e-30,"Wall trace did not impose stationary no-slip.");
      near(trace(4),thermal=="isothermal" ? 1:inside(4),1e-15,"Wrong wall thermal trace.");
      const double ht=exact.diffusion().thermalConductivity()*.08*ns::kPi;
      if(thermal=="isothermal")near(exact.heatOut(x,n,time),ht*(1+.25*std::sin(2*ns::kPi*(x(0)-x(2)-.8*time)+.4)),1e-15,"Wrong analytic wall heat sign.");
    }
    for(int d:{0,2}) {
      Eigen::Vector3d a(.21,.43,.65),b=a;a(d)=0;b(d)=1;
      require((exact.conservative(a,.13)-exact.conservative(b,.13)).cwiseAbs().maxCoeff()<2e-14,"Wall MMS is not x/z periodic.");
      require((exact.gradient(a,.13)-exact.gradient(b,.13)).cwiseAbs().maxCoeff()<2e-14,"Wall MMS derivative is not periodic.");
    }
  }
}
std::shared_ptr<HyperbolicParabolicTimeIntegrator3D> method(const std::string& name) {
  if(name=="ssprk3")return std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>();
  if(name=="ck2n54")return std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>();
  return std::make_shared<RK4HyperbolicParabolicIntegrator3D>();
}
ns::WallMmsDiagnostics3D run(const ns::WallManufacturedSolution3D& exact,int k,int rank,int ranks,MPI_Comm comm,
    const std::string& integrator="rk4",bool curved=false,bool split=true,int degree=3,int geometryDegree=0) {
  const OrthonormalLegendre3D ref(degree),geometryRef(geometryDegree ? geometryDegree:degree);
  const StaticElementPartition3D partition(k,k,k,rank,ranks);
  auto local=buildStaticLocalCartesianMesh3D(0,1,0,1,0,1,k,k,k,ref,partition,{true,false,true});
  if(curved)local=buildStaticLocalCurvilinearHexMesh3D(k,k,k,ref,geometryRef,partition,ns::periodicMmsMapping3D(),{true,false,true});
  const MPIInterfaceExchangeCache3D exchange(local,ref,comm);
  auto hb=std::make_shared<HyperbolicBoundaryRegistry3D>();auto pb=std::make_shared<ParabolicBoundaryRegistry3D>();exact.boundaries(*hb,*pb);
  std::shared_ptr<VolumeIntegral3D> volume=std::make_shared<StandardVolumeIntegral3D>();
  if(split)volume=std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<EulerRanochaFlux3D>());
  DGSpatialOperator3D h(ref,local.meshPtr(),std::make_shared<EulerEquation3D>(exact.equation()),std::make_shared<RusanovFlux3D>(),hb,volume,
      [&exact](const HyperbolicEquation3D&,const Eigen::VectorXd&,const Eigen::Vector3d& x,double t) {return exact.source(x,t);});
  auto br1=std::make_shared<BR1ParabolicOperator3D>(ref,local,std::make_shared<CompressibleNavierStokesDiffusion3D>(exact.diffusion()),pb);
  DGHyperbolicParabolicOperator3D spatial(h,br1);DGHyperbolicParabolicSolver3D solver(spatial,method(integrator));
  auto state=h.sample([&exact](double x,double y,double z) {return exact.conservative({x,y,z},0);});
  for(int step=0;step<3;++step)solver.advanceOneStepWithMPIInterfaceFaces(state,.0002*step,.0002,local,exchange);
  const auto d=ns::wallMmsDiagnostics3D(spatial,*br1,state,exact,.0006,local,exchange);
  near(d.error.volume,1,3e-12,"Wall MMS analysis volume is wrong.");
  near(d.area[0],1,3e-12,"Bottom wall area is wrong.");near(d.area[1],1,3e-12,"Top wall area is wrong.");
  for(double b:d.balance)near(b,0,3e-11,"Wall/source instantaneous discrete balance failed.");
  near(d.wallMassFlux,0,1e-14,"A stationary manufactured wall leaks numerical mass.");
  require(d.rhoMin>0 && d.pMin>0 && d.tMin>0 && d.error.combinedRmsL2>0 && d.tractionRms>0,"Invalid short wall MMS evolution or inactive shear.");
  if(exact.thermal()=="adiabatic") {
    near(d.heatOut[0],0,1e-30,"Bottom adiabatic numerical energy flux is not exactly zero.");
    near(d.heatOut[1],0,1e-30,"Top adiabatic numerical energy flux is not exactly zero.");
  } else for(int side=0;side<2;++side) {
    near(d.exactHeatOut[side],exact.diffusion().thermalConductivity()*.08*ns::kPi,3e-14,"Integrated analytic wall heat sign or measure is wrong.");
    require(d.heatOut[side]>0,"Isothermal manufactured wall did not remove heat.");
  }
  return d;
}
} // namespace
int main(int argc,char** argv) {
  const MPIEnvironment mpi(argc,argv);
  try {
    analyticContracts();
    for(const std::string thermal:{"isothermal","adiabatic"}) {
      const ns::WallManufacturedSolution3D exact(thermal);
      const auto coarse=run(exact,2,mpi.rank(),mpi.size(),mpi.communicator());
      const auto fine=run(exact,4,mpi.rank(),mpi.size(),mpi.communicator());
      require(fine.error.combinedRmsL2<coarse.error.combinedRmsL2 && fine.error.temperatureRmsL2<coarse.error.temperatureRmsL2,
          "Refinement did not improve wall MMS state/temperature error.");
      require(fine.tractionRms<coarse.tractionRms,"Refinement did not improve wall traction.");
      if(thermal=="isothermal")require(fine.heatRms<coarse.heatRms,"Refinement did not improve isothermal wall heat flux.");
      for(bool curved:{false,true})for(const std::string name:{"rk4","ssprk3","ck2n54"})
        (void)run(exact,3,mpi.rank(),mpi.size(),mpi.communicator(),name,curved);
      (void)run(exact,3,mpi.rank(),mpi.size(),mpi.communicator(),"rk4",false,false);
      (void)run(exact,3,mpi.rank(),mpi.size(),mpi.communicator(),"rk4",true,true,3,2);
      (void)run(exact,3,mpi.rank(),mpi.size(),mpi.communicator(),"rk4",true,true,3,4);
      (void)run(exact,3,mpi.rank(),mpi.size(),mpi.communicator(),"rk4",false,true,2);
#if DGSEM_USE_MPI
      const auto distributed=run(exact,3,mpi.rank(),mpi.size(),mpi.communicator(),"rk4",true);
      const auto serial=run(exact,3,0,1,MPI_COMM_SELF,"rk4",true);
      near(distributed.error.combinedRmsL2,serial.error.combinedRmsL2,5e-14,"Wall MMS error depends on partition count.");
      near(distributed.heatRms,serial.heatRms,5e-14,"Wall heat error depends on partition count.");
      near(distributed.tractionRms,serial.tractionRms,5e-14,"Wall traction depends on partition count.");
      for(int v=0;v<5;++v)near(distributed.total[v],serial.total[v],3e-13,"Wall MMS integral depends on partition count.");
#endif
    }
    if(mpi.isRoot())std::cout<<"NS3D real-wall MMS analytic derivatives/source, no-slip/thermal conditions, fluxes, curved mesh, RK and MPI tests passed\n";
  } catch(const std::exception& error) {
    std::cerr<<"rank "<<mpi.rank()<<": "<<error.what()<<'\n';
#if DGSEM_USE_MPI
    MPI_Abort(mpi.communicator(),1);
#endif
    return 1;
  }
}
