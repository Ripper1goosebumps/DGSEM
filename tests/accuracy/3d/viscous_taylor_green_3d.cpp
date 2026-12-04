#include "tests/common/test_utils_3d.hpp"
#include "examples/3d/navier_stokes/viscous_taylor_green_3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"
#include <iostream>

namespace {
using namespace dgsem;
using dgsem::test::require;
namespace ns=dgsem::examples::ns3d;
void near(double a,double b,double tol,const char* message) {
  require(std::isfinite(a) && std::isfinite(b) && std::abs(a-b)<tol,message);
}
template<class Function> void invalid(Function&& f) {
  bool caught=false;
  try { f(); } catch (const std::invalid_argument&) { caught=true; }
  require(caught,"Invalid viscous TGV parameters accepted.");
}
std::shared_ptr<HyperbolicParabolicTimeIntegrator3D> rk(const std::string& name) {
  if (name=="rk4") return std::make_shared<RK4HyperbolicParabolicIntegrator3D>();
  if (name=="ssprk3") return std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>();
  return std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>();
}
void reference() {
  const ns::ViscousTaylorGreen3D model;
  near(model.diffusion().dynamicViscosity(),.000625,1e-18,"Wrong Re1600 viscosity.");
  near(model.referencePressure(),100/1.4,3e-14,"Mach parameter did not set reference pressure.");
  near(model.initialPrimitive({0,0,0})(4),model.referencePressure()+.375,1e-13,"Old inviscid pressure offset leaked into NS benchmark.");
  for (Eigen::Vector3d x : {Eigen::Vector3d(.31,-.72,1.41),Eigen::Vector3d(-2.2,1.1,-.4)}) {
    const auto g=model.initialGradient(x);
    for (int axis=0; axis<3; ++axis) {
      auto plus=x,minus=x; plus(axis)+=1e-5; minus(axis)-=1e-5;
      const Eigen::VectorXd derivative=(model.diffusion().gradientVariables(model.initialState(plus))-
          model.diffusion().gradientVariables(model.initialState(minus)))/2e-5;
      require((derivative-g.col(axis)).lpNorm<Eigen::Infinity>()<2e-9,"Analytic initial W gradient is wrong.");
      plus=x; plus(axis)+=2*ns::viscousTGVPi3D;
      require((model.initialState(plus)-model.initialState(x)).norm()<1e-12,"Initial state is not triply periodic.");
    }
    near(g(1,0)+g(2,1)+g(3,2),0,1e-15,"Initial TGV is not divergence free.");
  }
  double kinetic=0,internal=0,enstrophy=0,dissipation=0;
  // Independent midpoint Fourier quadrature, exact for these t=0 trigonometric products.
  for (int i=0; i<16; ++i) for (int j=0; j<16; ++j) for (int k=0; k<16; ++k) {
    const Eigen::Vector3d x=(2*ns::viscousTGVPi3D/16)*Eigen::Vector3d(i+.5,j+.5,k+.5);
    const auto g=model.initialGradient(x);
    const auto p=ns::viscousTGVPoint3D(model.diffusion(),model.initialState(x),g.col(0),g.col(1),g.col(2));
    kinetic+=p.kinetic/4096; internal+=p.internal/4096;
    enstrophy+=.5*p.rho*p.vorticity.squaredNorm()/4096; dissipation+=p.dissipation/4096;
  }
  near(kinetic,.125,2e-14,"Analytic initial kinetic integral is wrong.");
  near(internal,model.initialInternalMean(),2e-11,"Analytic initial internal integral is wrong.");
  near(enstrophy,.375,3e-14,"Analytic initial density-weighted enstrophy is wrong.");
  near(dissipation,.00046875,2e-16,"Physical viscous dissipation is wrong.");
  const Eigen::Vector3d zero=Eigen::Vector3d::Zero(),center(ns::viscousTGVPi3D/2,ns::viscousTGVPi3D/2,0);
  for (const auto& x : {zero,center}) {
    const auto g=model.initialGradient(x);
    const auto p=ns::viscousTGVPoint3D(model.diffusion(),model.initialState(x),g.col(0),g.col(1),g.col(2));
    near(p.qCriterion,x==zero ? -1 : 1,2e-14,"Q criterion has incorrect sign/factor.");
  }
  const ns::ViscousTaylorGreen3D scaled(1.67,800,.8,.2,2,.5);
  near(scaled.diffusion().dynamicViscosity(),.00125,1e-18,"Re scaling is inconsistent.");
  near(scaled.initialKineticMean(),.0625,1e-16,"Kinetic normalization ignores reference density/speed.");
  invalid([] { ns::ViscousTaylorGreen3D m(1.4,0); });
  invalid([] { ns::ViscousTaylorGreen3D m(1.4,1600,0); });
  invalid([] { ns::ViscousTaylorGreen3D m(1.4,1600,.72,0); });
  invalid([] { ns::ViscousTaylorGreen3D m(1.4,1600,.72,2); });
  invalid([] { ns::ViscousTaylorGreen3D m(1.4,1600,.72,.1,-1); });
}
double kinetic(const Field3D& state,const OrthonormalLegendre3D& ref,const Mesh3D& mesh,MPI_Comm comm) {
  double sum=0;
  for (int e=0; e<state.numElements(); ++e) for (int q=0; q<ref.numNodes(); ++q) {
    const auto u=ns::viscousTGVNode3D(state,q,e);
    sum+=ref.weights()(q)*mesh.jacobians()(q,e)*.5*u.segment<3>(1).squaredNorm()/u(0);
  }
  return mpiAllReduceSum(sum,comm)/std::pow(2*ns::viscousTGVPi3D,3);
}
ns::ViscousTGVDiagnostics3D runCase(int rank,int ranks,MPI_Comm comm,bool split,const std::string& method,
    bool uniform=false,bool zeroViscosity=false,int degree=3) {
  const ns::ViscousTaylorGreen3D model;
  const OrthonormalLegendre3D ref(degree);
  const StaticElementPartition3D partition(3,3,3,rank,ranks);
  const double pi=ns::viscousTGVPi3D;
  const auto local=buildStaticLocalCartesianMesh3D(-pi,pi,-pi,pi,-pi,pi,3,3,3,ref,partition,{true,true,true});
  const MPIInterfaceExchangeCache3D exchange(local,ref,comm);
  std::shared_ptr<VolumeIntegral3D> volume=std::make_shared<StandardVolumeIntegral3D>();
  if (split) volume=std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<EulerRanochaFlux3D>());
  DGSpatialOperator3D h(ref,local.meshPtr(),std::make_shared<EulerEquation3D>(model.equation()),std::make_shared<EulerRanochaRusanovFlux3D>(),
      std::make_shared<HyperbolicBoundaryRegistry3D>(),volume);
  auto diffusion=std::make_shared<CompressibleNavierStokesDiffusion3D>(model.equation(),zeroViscosity ? 0 : model.diffusion().dynamicViscosity(),.72);
  auto br1=std::make_shared<BR1ParabolicOperator3D>(ref,local,diffusion);
  DGHyperbolicParabolicOperator3D spatial(h,br1);
  const auto initial=h.sample([&](double x,double y,double z) {
    return uniform ? model.equation().primitiveToConservative(2,.3,-.4,.1,1.3) : model.initialState({x,y,z});
  });
  const auto first=ns::analyzeViscousTGV3D(spatial,*br1,initial,0,local,exchange);
  near(first.volume,std::pow(2*pi,3),2e-11,"Wrong MPI domain volume.");
  near(first.totalEnergyRateMean,0,2e-12,"Periodic initial total energy rate is nonzero.");
  if (!uniform) {
    near(first.kineticMean,.125,5e-14,"TGV initial kinetic normalization is wrong.");
    near(first.internalMean,model.initialInternalMean(),3e-11,"TGV pressure offset/quadrature is wrong.");
    if (!zeroViscosity) require(first.dissipationMean>0,"Physical dissipation is missing.");
    if (degree>=6) {
      near(first.enstrophyMean,.375,2e-5,"Initial BR1 vorticity fails smooth reference check.");
      near(first.dissipationMean,model.initialDissipationMean(),5e-8,"Initial BR1 dissipation fails smooth reference check.");
    }
  } else {
    near(first.enstrophyMean,0,1e-25,"Uniform state produced vorticity.");
    near(first.dissipationMean,0,1e-26,"Uniform state produced dissipation.");
  }
  const auto rhs=spatial.computeRHSWithMPIInterfaceFaces(initial,0,local,exchange);
  auto plus=initial,minus=initial;
  const double epsilon=1e-5;
  for (int v=0; v<5; ++v) { plus.var(v)+=epsilon*rhs.var(v); minus.var(v)-=epsilon*rhs.var(v); }
  near((kinetic(plus,ref,local.mesh(),comm)-kinetic(minus,ref,local.mesh(),comm))/(2*epsilon),
       first.kineticRateMean,2e-10,"Semidiscrete Kdot is not the derivative of the nodal kinetic functional.");
  if (zeroViscosity) {
    const auto euler=h.computeHyperbolicRHSWithMPIInterfaceFaces(initial,0,local,exchange);
    for (int v=0; v<5; ++v) require((rhs.var(v)-euler.var(v)).lpNorm<Eigen::Infinity>()<1e-13,"Zero mu does not recover Euler.");
    near(first.dissipationMean,0,1e-30,"Analysis uses reference mu instead of actual operator viscosity.");
    near(first.heatFluxRms,0,1e-30,"Analysis uses reference kappa instead of actual operator conductivity.");
  }
  DGHyperbolicParabolicSolver3D solver(spatial,rk(method));
  auto state=initial;
  const double dt=1e-5;
  require(solver.estimateGlobalHyperbolicDt(state,.15,comm)>dt && solver.estimateGlobalParabolicDt(state,.15,comm)>dt,
          "Short-test dt violates estimated bounds.");
  for (int step=0; step<3; ++step) solver.advanceOneStepWithMPIInterfaceFaces(state,dt*step,dt,local,exchange);
  const auto final=ns::analyzeViscousTGV3D(spatial,*br1,state,3*dt,local,exchange);
  for (int v=0; v<5; ++v) near(final.totals[v],first.totals[v],3e-9,"Periodic source-free NS violated global conservation.");
  near(final.totalEnergyRateMean,0,2e-12,"Periodic final total energy rate is nonzero.");
  require(final.rhoMin>0 && final.pMin>0 && final.kineticMean>0,"Invalid TGV small evolution.");
  if (uniform) {
    for (int v=0; v<5; ++v) require((state.var(v)-initial.var(v)).lpNorm<Eigen::Infinity>()<1e-12,"Uniform periodic NS state drifted.");
    near(final.kineticRateMean,0,1e-13,"Uniform periodic kinetic energy changed.");
  } else require(mpiAllReduceMax(state.var(3).cwiseAbs().maxCoeff(),comm)>1e-9,"TGV did not evolve the third momentum component.");
  return final;
}
}  // namespace

int main(int argc,char** argv) {
  const MPIEnvironment mpi(argc,argv);
  try {
    require(mpi.size()==1 || mpi.size()==4,"Use one or four ranks for viscous TGV tests.");
    reference();
    for (bool split : {false,true}) for (const std::string method : {"rk4","ssprk3","ck2n54"})
      (void)runCase(mpi.rank(),mpi.size(),mpi.communicator(),split,method);
    (void)runCase(mpi.rank(),mpi.size(),mpi.communicator(),true,"rk4",true);
    (void)runCase(mpi.rank(),mpi.size(),mpi.communicator(),true,"rk4",false,true);
    (void)runCase(mpi.rank(),mpi.size(),mpi.communicator(),true,"rk4",false,false,6);
#if DGSEM_USE_MPI
    const auto distributed=runCase(mpi.rank(),mpi.size(),mpi.communicator(),true,"ck2n54");
    const auto serial=runCase(0,1,MPI_COMM_SELF,true,"ck2n54");
    near(distributed.kineticMean,serial.kineticMean,3e-14,"MPI changed kinetic energy.");
    near(distributed.enstrophyMean,serial.enstrophyMean,5e-14,"MPI changed BR1 enstrophy.");
    near(distributed.dissipationMean,serial.dissipationMean,3e-16,"MPI changed BR1 dissipation.");
    near(distributed.kineticRateMean,serial.kineticRateMean,5e-14,"MPI changed Kdot.");
    near(distributed.pressureDilatationMean,serial.pressureDilatationMean,2e-13,"MPI changed pressure work.");
    near(distributed.divergenceRms,serial.divergenceRms,3e-14,"MPI changed BR1 divergence.");
    near(distributed.heatFluxRms,serial.heatFluxRms,1e-14,"MPI changed thermal flux.");
#endif
    if (mpi.isRoot()) std::cout<<"Viscous TGV initial reference/gradient/budget/Euler limit/uniform state/RK/MPI tests passed\n";
  } catch (const std::exception& error) {
    std::cerr<<"rank "<<mpi.rank()<<": "<<error.what()<<'\n';
#if DGSEM_USE_MPI
    MPI_Abort(mpi.communicator(),1);
#endif
    return 1;
  }
}
