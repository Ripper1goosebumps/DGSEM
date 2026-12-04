#include "open_boundary_problem_3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace {
using namespace dgsem;
namespace ns=dgsem::examples::ns3d;
namespace fs=std::filesystem;
constexpr double nan=std::numeric_limits<double>::quiet_NaN();
struct Config {
  ns::OpenBoundaryProblem3D problem;
  int degree=3,logInterval=100,maxSteps=1000000,transverse=0;
  std::vector<int> meshes{10,20,40};
  double endTime=.2,cfl=.15,cflV=.15;
  bool vtk=false;
  std::string integrator="rk4",volume="ranocha",viscous="extrapolate";
  std::string output="docs/results/3d/navier_stokes/open_boundary_mpi";
};
int integer(const std::string& x) { std::size_t n=0; int v=std::stoi(x,&n); if(n!=x.size()) throw std::invalid_argument("Invalid integer: "+x); return v; }
double real(const std::string& x) { std::size_t n=0; double v=std::stod(x,&n); if(n!=x.size() || !std::isfinite(v)) throw std::invalid_argument("Invalid finite number: "+x); return v; }
bool boolean(const std::string& x) { if(x=="true") return true; if(x=="false") return false; throw std::invalid_argument("Boolean must be true or false."); }
Config parse(int argc,char** argv) {
  Config c; bool givenTime=false,givenMu=false;
  for(int i=1;i<argc;++i) {
    const std::string arg(argv[i]); const auto equals=arg.find('=');
    if(equals==std::string::npos) throw std::invalid_argument("Expected --option=value: "+arg);
    const auto key=arg.substr(0,equals),v=arg.substr(equals+1);
    if(key=="--problem") c.problem.kind=v;
    else if(key=="--degree") c.degree=integer(v);
    else if(key=="--meshes") {
      c.meshes.clear(); if(v.empty() || v.back()==',') throw std::invalid_argument("Empty mesh list entry.");
      std::stringstream input(v); std::string token; while(std::getline(input,token,',')) c.meshes.push_back(integer(token));
    } else if(key=="--transverse-elements") c.transverse=integer(v);
    else if(key=="--t-end") {c.endTime=real(v);givenTime=true;}
    else if(key=="--mu") {c.problem.mu=real(v);givenMu=true;}
    else if(key=="--gamma") c.problem.gamma=real(v);
    else if(key=="--prandtl") c.problem.pr=real(v);
    else if(key=="--force-x") c.problem.force=real(v);
    else if(key=="--pulse-amplitude") c.problem.amplitude=real(v);
    else if(key=="--outlet") c.problem.outlet=v;
    else if(key=="--viscous-outflow") c.viscous=v;
    else if(key=="--cfl") c.cfl=real(v);
    else if(key=="--cfl-parabolic") c.cflV=real(v);
    else if(key=="--integrator") c.integrator=v;
    else if(key=="--volume-form") c.volume=v;
    else if(key=="--log-interval") c.logInterval=integer(v);
    else if(key=="--max-steps") c.maxSteps=integer(v);
    else if(key=="--vtk") c.vtk=boolean(v);
    else if(key=="--output-dir") c.output=v;
    else throw std::invalid_argument("Unknown open-boundary option: "+key);
  }
  if(c.problem.kind!="uniform" && c.problem.kind!="mms" && c.problem.kind!="channel" && c.problem.kind!="pulse") throw std::invalid_argument("Problem: uniform, mms, channel or pulse.");
  if(c.problem.kind=="pulse") { if(!givenTime)c.endTime=1.5; if(!givenMu)c.problem.mu=.0001; if(!c.transverse)c.transverse=1; }
  if(c.degree<1 || c.degree>12 || c.logInterval<0 || c.maxSteps<1 || c.transverse<0 || c.meshes.empty()) throw std::invalid_argument("Invalid degree, mesh or step limits.");
  int previous=0;
  for(int k:c.meshes) {
    const int t=c.transverse ? c.transverse:k;
    if(k<=previous || 1LL*t*t>std::numeric_limits<int>::max()/k) throw std::invalid_argument("Mesh list must increase and element count fit int.");
    previous=k;
  }
  if(c.endTime<=0 || c.cfl<=0 || c.cflV<=0 || c.problem.mu<=0 || c.problem.pr<=0 || c.problem.gamma<=1 || c.problem.force<=0 || c.problem.amplitude<=0 || c.problem.amplitude>.001)
    throw std::invalid_argument("Invalid positive physical/time parameters; pulse amplitude must be <=0.001.");
  if(c.problem.kind!="pulse" && c.transverse) throw std::invalid_argument("--transverse-elements is reserved for the plane pulse case.");
  if(c.problem.outlet!="farfield" && c.problem.outlet!="pressure") throw std::invalid_argument("Pulse outlet: farfield or pressure.");
  if(c.viscous!="extrapolate" && c.viscous!="zero-normal-gradient") throw std::invalid_argument("Viscous outflow: extrapolate or zero-normal-gradient.");
  if(c.integrator!="rk4" && c.integrator!="ssprk3" && c.integrator!="ck2n54") throw std::invalid_argument("Integrator: rk4, ssprk3 or ck2n54.");
  if(c.volume!="ranocha" && c.volume!="standard") throw std::invalid_argument("Volume form: ranocha or standard.");
  if(c.vtk && c.output.empty()) throw std::invalid_argument("VTK requires an output directory.");
  (void)c.problem.diffusion(); return c;
}
std::shared_ptr<HyperbolicParabolicTimeIntegrator3D> rk(const Config& c) {
  if(c.integrator=="ssprk3") return std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>();
  if(c.integrator=="ck2n54") return std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>();
  return std::make_shared<RK4HyperbolicParabolicIntegrator3D>();
}
void header(std::ostream& out) {
  out<<"sample,problem,degree,mpi_ranks,num_elements_x,num_elements_y,num_elements_z,dofs,mesh_size,time,steps,"
      "rms_l2_error,rho_rms_l2_error,u_rms_l2_error,v_rms_l2_error,w_rms_l2_error,temperature_rms_l2_error,"
      "rho_linf_error,u_linf_error,v_linf_error,w_linf_error,temperature_linf_error,observed_order,expected_order,pressure_error_linf,"
      "state_drift_linf,rhs_linf,mass_change,momentum_x_change,momentum_y_change,momentum_z_change,energy_change,"
      "mass_rate_balance,momentum_x_rate_balance,momentum_y_rate_balance,momentum_z_rate_balance,energy_rate_balance,"
      "mass_boundary_net_out,momentum_x_boundary_net_out,momentum_y_boundary_net_out,momentum_z_boundary_net_out,energy_boundary_net_out,"
      "pressure_perturbation_rms,incoming_acoustic_max,outgoing_acoustic_max,incoming_amplitude_ratio,post_exit_incoming_ratio_max,"
      "rho_min,rho_max,pressure_min,pressure_max,temperature_min,temperature_max,dt_hyperbolic,dt_parabolic,dt_min,dt_max,wall_time,"
      "gamma,mu,prandtl,force_x,pulse_amplitude,pulse_outlet,viscous_outflow,integrator,volume_form\n";
}
void row(std::ostream& out,const char* sample,const Config& c,int ranks,int k,int t,int nodes,double time,int steps,
    const ns::OpenBoundaryDiagnostics3D& d,const ns::OpenBoundaryDiagnostics3D& first,double order,
    double postExit,double dtH,double dtV,double dtMin,double dtMax,double wall) {
  out<<sample<<','<<c.problem.kind<<','<<c.degree<<','<<ranks<<','<<k<<','<<t<<','<<t<<','<<5LL*nodes*k*t*t
      <<','<<std::setprecision(17)<<1./std::min(k,t)<<','<<std::fixed<<time<<std::defaultfloat<<','<<steps<<','<<d.combined;
  for(int v=0;v<5;++v) out<<','<<d.l2(v);
  for(int v=0;v<5;++v) out<<','<<d.linf(v);
  out<<','<<order<<','<<(c.problem.hasExact() ? c.degree+1:nan)<<','<<d.pressureError<<','<<d.stateDrift<<','<<d.rhsMax;
  for(int v=0;v<5;++v) out<<','<<d.total[v]-first.total[v];
  for(double value:d.balance) out<<','<<value;
  for(double value:d.netOut) out<<','<<value;
  out<<','<<d.pressurePerturbationRms<<','<<d.incomingAcousticMax<<','<<d.outgoingAcousticMax<<','
      <<(c.problem.kind=="pulse" ? d.incomingAcousticMax/c.problem.amplitude:nan)<<','<<postExit
      <<','<<d.rhoMin<<','<<d.rhoMax<<','<<d.pMin<<','<<d.pMax<<','<<d.temperatureMin<<','<<d.temperatureMax
      <<','<<dtH<<','<<dtV<<','<<dtMin<<','<<dtMax<<','<<std::fixed<<wall<<std::defaultfloat
      <<','<<c.problem.gamma<<','<<c.problem.mu<<','<<c.problem.pr<<','<<c.problem.force<<','<<c.problem.amplitude<<','<<c.problem.outlet
      <<','<<c.viscous<<','<<c.integrator<<','<<c.volume<<'\n';
  out.flush(); if(!out) throw std::runtime_error("Cannot write open-boundary CSV.");
}
int run(const Config& c,const MPIEnvironment& mpi) {
  const auto comm=mpi.communicator(); const auto& problem=c.problem; auto method=rk(c);
  if(mpi.isRoot()) {
    std::cout<<"DGSEM 3D Navier-Stokes open-boundary MPI verification\nProblem      : "<<problem.kind
        <<"\nEquation     : full compressible NS, R=1; matched Euler/BR1 boundary pair\nDomain       : [0,1]^3\n"
        <<"Trace rule   : inlet uses characteristic W*; outflow W_inner; Dirichlet Divergence uses INNER viscous flux (Trixi)\n"
        <<"Surface flux : Rusanov\nVolume form  : "<<c.volume<<"\nViscous form : BR1; outflow="<<c.viscous
        <<"\nIntegrator   : "<<method->name()<<"\nMPI ranks    : "<<mpi.size()<<"\nDegree       : "<<c.degree
        <<"\nGamma/mu/Pr  : "<<problem.gamma<<" / "<<problem.mu<<" / "<<problem.pr
        <<"\nTime span    : [0, "<<std::fixed<<std::setprecision(8)<<c.endTime<<"]\n"<<std::defaultfloat
        <<"CFL / CFL_v  : "<<c.cfl<<" / "<<c.cflV
        <<"\nErrors       : overintegrated W=(rho,u,v,w,T) interpolation, volume-normalized RMS L2; Linf is max absolute error\n"
        <<"Order output : N+1 reference for exact cases; no automatic pass/fail\n"
        <<"Rate balance : integral(RHS)+net outward NUMERICAL (advective-viscous) boundary flux-integral(source); instantaneous, NOT time-integrated\n"
        <<"Conservation : raw mass/energy changes include open-boundary transport and source; not standalone conservation errors\n"
        <<"VTK output   : "<<(c.vtk ? "final binary VTU pieces + PVTU":"disabled")<<'\n';
    if(problem.kind=="channel") std::cout<<"Boundary     : x inlet analytic profile / pressure outlet; y no-slip T=1; z periodic\n"
        <<"Initialization: exact steady Poiseuille; physical volume force F="<<problem.force<<", work=F*u_current; no manufactured correction\n"
        <<"Outlet backflow: explicit reservoir uses analytic rho/p and reversed reference x velocity; stagnation corners have roundoff tolerance\n";
    else if(problem.kind=="mms") std::cout<<"Boundary     : full analytic Dirichlet on all six faces, including correct RK stage time; analytic manufactured source\n";
    else if(problem.kind=="uniform") std::cout<<"Boundary     : characteristic farfield on all six faces; uniform free stream\n";
    else std::cout<<"Boundary     : x characteristic inlet / "<<problem.outlet<<" outlet; y,z periodic\n"
        <<"Pulse        : small right-going Gaussian at x=0.25, width=0.05; amplitude="<<problem.amplitude
        <<"\nPulse meaning: linear incoming acoustic indicator |(p-p0)-rho0*c0*(u-u0)|/2; NOT an exact nonlinear NS solution or pure boundary-reflection coefficient\n"
        <<"Pulse analysis: no exact error/orders (CSV nan); post-exit maximum sampled at diagnostic times after t="<<problem.pulseExitTime()<<"\n";
    std::cout<<std::flush;
  }
  std::ofstream history,summary;
  mpiCollectiveTry(comm,"open-boundary CSV initialization",[&] {
    if(!mpi.isRoot() || c.output.empty()) return;
    fs::create_directories(c.output); history.open(fs::path(c.output)/"ns_open_boundary_3d_mpi_history.csv"); summary.open(fs::path(c.output)/"ns_open_boundary_3d_mpi_summary.csv");
    if(!history || !summary) throw std::runtime_error("Cannot open NS open-boundary CSV."); header(history);header(summary);
  });
  double previousError=nan; int previousK=0;
  for(int k:c.meshes) {
    const int t=c.transverse ? c.transverse:k; const auto start=std::chrono::steady_clock::now(); const OrthonormalLegendre3D ref(c.degree);
    if(mpi.isRoot()) std::cout<<"Starting degree "<<c.degree<<", Kx = "<<k<<", Ky = "<<t<<", Kz = "<<t<<std::endl;
    std::unique_ptr<StaticLocalMesh3D> local;
    mpiCollectiveTry(comm,"open-boundary local mesh",[&] {
      if(1LL*k*t*t<mpi.size()) throw std::invalid_argument("More ranks than elements; reduce ranks or increase transverse-elements for pulse.");
      local=std::make_unique<StaticLocalMesh3D>(buildStaticLocalCartesianMesh3D(0,1,0,1,0,1,k,t,t,ref,StaticElementPartition3D(k,t,t,mpi.rank(),mpi.size()),problem.periodicity()));
      if(!local->hasMesh()) throw std::invalid_argument("Empty MPI ranks are unsupported.");
    });
    const MPIInterfaceExchangeCache3D exchange(*local,ref,comm);
    std::shared_ptr<BR1ParabolicOperator3D> br1; std::shared_ptr<DGHyperbolicParabolicOperator3D> spatial; Field3D initial;
    mpiCollectiveTry(comm,"open-boundary NS setup",[&] {
      auto hb=std::make_shared<HyperbolicBoundaryRegistry3D>(); auto pb=std::make_shared<ParabolicBoundaryRegistry3D>();
      problem.boundaries(*hb,*pb,c.viscous=="extrapolate" ? ViscousOpenBoundaryTreatment3D::kExtrapolate:ViscousOpenBoundaryTreatment3D::kZeroNormalGradient);
      std::shared_ptr<VolumeIntegral3D> volume=std::make_shared<StandardVolumeIntegral3D>();
      if(c.volume=="ranocha") volume=std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<EulerRanochaFlux3D>());
      DGSpatialOperator3D h(ref,local->meshPtr(),std::make_shared<EulerEquation3D>(problem.equation()),std::make_shared<RusanovFlux3D>(),hb,volume,problem.source());
      br1=std::make_shared<BR1ParabolicOperator3D>(ref,*local,std::make_shared<CompressibleNavierStokesDiffusion3D>(problem.diffusion()),pb);
      spatial=std::make_shared<DGHyperbolicParabolicOperator3D>(h,br1);
      initial=h.sample([&](double x,double y,double z) { return problem.initial({x,y,z}); });
    });
    DGHyperbolicParabolicSolver3D solver(*spatial,method); auto state=initial;
    const auto first=ns::analyzeOpenBoundary3D(*spatial,*br1,state,initial,problem,0,*local,exchange);
    double time=0,dtH=solver.estimateGlobalHyperbolicDt(state,c.cfl,comm),dtV=solver.estimateGlobalParabolicDt(state,c.cflV,comm),dtMin=0,dtMax=0;
    double postExit=problem.kind=="pulse" ? 0:nan; int steps=0;
    auto output=[&](const char* sample,const ns::OpenBoundaryDiagnostics3D& d,bool final) {
      if(problem.kind=="pulse" && time>problem.pulseExitTime()) postExit=std::max(postExit,d.incomingAcousticMax/problem.amplitude);
      const double wall=mpiAllReduceMax(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count(),comm);
      const double order=final && problem.hasExact() && previousK && previousError>1e-11 && d.combined>1e-11 ? std::log(previousError/d.combined)/std::log(double(k)/previousK):nan;
      mpiCollectiveTry(comm,"open-boundary diagnostic output",[&] {
        if(!mpi.isRoot()) return;
        std::cout<<(final ? "Final":(steps ? "Progress":"Initial"))<<": Kx = "<<k<<", Ky = "<<t<<", Kz = "<<t
            <<", time = "<<std::fixed<<std::setprecision(8)<<time<<", steps = "<<steps<<std::scientific<<std::setprecision(8);
        if(problem.hasExact()) {
          std::cout<<", rms_l2_error = "<<d.combined<<", variable_l2 = [rho="<<d.l2(0)<<", u="<<d.l2(1)<<", v="<<d.l2(2)<<", w="<<d.l2(3)<<", T="<<d.l2(4)<<"]";
          if(std::isfinite(order)) std::cout<<", order = "<<std::defaultfloat<<order<<std::scientific;
          std::cout<<", expected = "<<c.degree+1<<", state_drift_linf = "<<d.stateDrift;
        } else std::cout<<", pressure_perturbation_rms = "<<d.pressurePerturbationRms<<", incoming_amplitude_ratio = "<<d.incomingAcousticMax/problem.amplitude<<", post_exit_incoming_ratio_max = "<<postExit;
        std::cout<<", rate_balance = [";
        for(int v=0;v<5;++v) std::cout<<(v ? ", ":"")<<d.balance[v];
        std::cout<<"], mass_change = "<<d.total[0]-first.total[0]<<", energy_change = "<<d.total[4]-first.total[4]
            <<", rho_range = ["<<d.rhoMin<<", "<<d.rhoMax<<"], pressure_range = ["<<d.pMin<<", "<<d.pMax
            <<"], dt_hyperbolic = "<<dtH<<", dt_parabolic = "<<dtV<<", wall_time = "<<std::fixed<<std::setprecision(3)<<wall<<" s"<<std::endl;
        if(history.is_open()) row(history,sample,c,mpi.size(),k,t,ref.numNodes(),time,steps,d,first,order,postExit,dtH,dtV,dtMin,dtMax,wall);
        if(final && summary.is_open()) row(summary,"final",c,mpi.size(),k,t,ref.numNodes(),time,steps,d,first,order,postExit,dtH,dtV,dtMin,dtMax,wall);
      });
    };
    output("initial",first,false);
    while(time<c.endTime) {
      if(steps>=c.maxSteps) throw std::runtime_error("NS open boundary reached --max-steps before t_end.");
      dtH=solver.estimateGlobalHyperbolicDt(state,c.cfl,comm);dtV=solver.estimateGlobalParabolicDt(state,c.cflV,comm);
      const double remaining=c.endTime-time,dt=std::min({dtH,dtV,remaining});
      solver.advanceOneStepWithMPIInterfaceFaces(state,time,dt,*local,exchange);
      time=dt>=remaining ? c.endTime:time+dt; ++steps;dtMin=steps==1 ? dt:std::min(dtMin,dt);dtMax=std::max(dtMax,dt);
      if(c.logInterval && steps%c.logInterval==0 && time<c.endTime) output("progress",ns::analyzeOpenBoundary3D(*spatial,*br1,state,initial,problem,time,*local,exchange),false);
    }
    const auto final=ns::analyzeOpenBoundary3D(*spatial,*br1,state,initial,problem,time,*local,exchange); output("final",final,true);
    if(c.vtk) {
      Field3D fields;
      mpiCollectiveTry(comm,"open-boundary visualization fields",[&] {
        fields=Field3D(6,ref.numNodes(),state.numElements());
        for(int e=0;e<state.numElements();++e)for(int q=0;q<ref.numNodes();++q) {
          const auto p=problem.equation().conservativeToPrimitive(ns::openNode3D(state,q,e));
          for(int v=0;v<5;++v)fields.var(v)(q,e)=p(v);fields.var(5)(q,e)=p(4)/p(0);
        }
      });
      VtuOutputOptions3D options;options.format=VtuDataFormat3D::kAppendedRaw;
      writeMPIFieldSolutionVtu3D(fs::path(c.output)/"vtk","ns_open_"+problem.kind+"_p"+std::to_string(c.degree)+"_k"+std::to_string(k)+"_final",ref,local->mesh(),*local,fields,
          {"density","velocity_x","velocity_y","velocity_z","pressure","temperature"},time,options,comm);
    }
    previousError=final.combined;previousK=k;
  }
  if(mpi.isRoot() && !c.output.empty())std::cout<<"Output       : "<<c.output<<std::endl;
  return 0;
}
}  // namespace
int main(int argc,char** argv) {
  const MPIEnvironment mpi(argc,argv);
  try {
    if(argc==2 && std::string(argv[1])=="--help") {
      if(mpi.isRoot())std::cout<<"NS3D open-boundary verification; --option=value\n--problem=channel|uniform|mms|pulse --degree=3 --meshes=10,20,40 --t-end=0.2\n"
          <<"Pulse defaults: t_end=1.5, mu=0.0001, transverse-elements=1; incoming acoustic indicator is NOT exact NS error/reflection coefficient.\n"
          <<"--mu=0.01 --prandtl=0.72 --gamma=1.4 --force-x=0.02 --pulse-amplitude=0.00001 --outlet=farfield|pressure\n"
          <<"--viscous-outflow=extrapolate|zero-normal-gradient --transverse-elements=0 (pulse only)\n"
          <<"--integrator=rk4|ssprk3|ck2n54 --volume-form=ranocha|standard --cfl=0.15 --cfl-parabolic=0.15\n"
          <<"--log-interval=100 --max-steps=1000000 --vtk=false|true (final only) --output-dir=path (empty disables CSV)\n";
      return 0;
    }
    Config c;mpiCollectiveTry(mpi.communicator(),"open-boundary options",[&]{c=parse(argc,argv);});return run(c,mpi);
  } catch(const std::exception& error) {if(mpi.isRoot())std::cerr<<"NS3D open boundary error: "<<error.what()<<'\n';return 1;}
}
