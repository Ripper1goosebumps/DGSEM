#include "pressure_equilibrium_open_problem_3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace {
using namespace dgsem;
namespace pe=dgsem::examples::pe_open3d;
struct Config {
  std::string problem="uniform",outlet="farfield",geometry="cartesian",method="rk4",form="split",mode="dg",flux="hllc",transport="constant",viscous="extrapolate";
  std::string output="docs/results/3d/navier_stokes/pressure_equilibrium_open_boundary_mpi";
  int degree=3,transverse=4,axis=0,logInterval=100,maxSteps=10000000;
  std::vector<int> meshes{10,20,40};
  double end=-1,mu=.001,kappa=.002,d=.0005,cfl=.15,cflV=.15,helium=.25,theta=1,amplitude=1e-4;
  bool vtk=false,help=false;
};
int integer(const std::string& s) {std::size_t n=0;const int v=std::stoi(s,&n);if(n!=s.size())throw std::invalid_argument("Invalid integer: "+s);return v;}
double real(const std::string& s) {std::size_t n=0;const double v=std::stod(s,&n);if(n!=s.size() || !std::isfinite(v))throw std::invalid_argument("Invalid real: "+s);return v;}
bool boolean(const std::string& s) {if(s=="true" || s=="1")return true;if(s=="false" || s=="0")return false;throw std::invalid_argument("Boolean must be true/false.");}
Config parse(int argc,char** argv) {
  Config c;bool explicitD=false;
  for(int i=1;i<argc;++i) {
    const std::string arg=argv[i];if(arg=="--help" || arg=="-h"){c.help=true;continue;}
    const auto at=arg.find('=');const auto key=arg.substr(0,at);
    if(at==std::string::npos && i+1>=argc)throw std::invalid_argument("Missing option value: "+key);
    const auto value=at==std::string::npos?std::string(argv[++i]):arg.substr(at+1);
    if(key=="--problem")c.problem=value;else if(key=="--outlet")c.outlet=value;else if(key=="--geometry")c.geometry=value;
    else if(key=="--degree")c.degree=integer(value);
    else if(key=="--meshes"){c.meshes.clear();std::istringstream in(value);std::string token;while(std::getline(in,token,','))c.meshes.push_back(integer(token));}
    else if(key=="--transverse-elements")c.transverse=integer(value);
    else if(key=="--direction"){if(value!="x" && value!="y" && value!="z")throw std::invalid_argument("Direction must be x/y/z.");c.axis=value=="x"?0:value=="y"?1:2;}
    else if(key=="--t-end")c.end=real(value);else if(key=="--mu")c.mu=real(value);else if(key=="--kappa")c.kappa=real(value);
    else if(key=="--diffusivity"){c.d=real(value);explicitD=true;}
    else if(key=="--cfl")c.cfl=real(value);else if(key=="--cfl-parabolic")c.cflV=real(value);
    else if(key=="--helium")c.helium=real(value);else if(key=="--theta-factor")c.theta=real(value);else if(key=="--pulse-amplitude")c.amplitude=real(value);
    else if(key=="--integrator")c.method=value;else if(key=="--volume-form")c.form=value;else if(key=="--mode")c.mode=value;else if(key=="--flux")c.flux=value;
    else if(key=="--transport")c.transport=value;else if(key=="--viscous-outflow")c.viscous=value;
    else if(key=="--log-interval")c.logInterval=integer(value);else if(key=="--max-steps")c.maxSteps=integer(value);
    else if(key=="--output-dir")c.output=value;else if(key=="--vtk")c.vtk=boolean(value);
    else throw std::invalid_argument("Unknown PE open option: "+key);
  }
  if(c.help)return c;
  if(c.problem=="contact" && !explicitD)c.d=0;
  if(c.transport=="inviscid"){c.mu=0;c.kappa=0;c.d=0;}
  if(c.degree<1 || c.degree>32 || c.transverse<1 || c.meshes.empty() || c.logInterval<0 || c.maxSteps<1 ||
      (c.end!=-1 && c.end<=0) || c.mu<0 || c.kappa<0 || c.d<0 || c.cfl<=0 || c.cflV<=0 || c.output.empty())throw std::invalid_argument("Invalid PE open degree/grid/time/coefficient/output.");
  int old=0;for(int k:c.meshes){const int limit=std::numeric_limits<int>::max();if(k<=old || k>limit/k/k || c.transverse>limit/c.transverse || k>limit/(c.transverse*c.transverse))throw std::invalid_argument("Meshes must be increasing and fit element indices.");old=k;}
  if(c.geometry!="cartesian" && c.geometry!="curvilinear")throw std::invalid_argument("Geometry must be cartesian/curvilinear.");
  if(c.method!="rk4" && c.method!="ssprk3" && c.method!="ck2n54")throw std::invalid_argument("Integrator must be rk4/ssprk3/ck2n54.");
  if(c.form!="split" && c.form!="standard")throw std::invalid_argument("Volume form must be split/standard.");
  if(c.mode!="dg" && c.mode!="hybrid" && c.mode!="full-fv")throw std::invalid_argument("Mode must be dg/hybrid/full-fv.");
  if(c.flux!="hllc" && c.flux!="rusanov")throw std::invalid_argument("Flux must be hllc/rusanov.");
  if(c.transport!="constant" && c.transport!="mu-pr" && c.transport!="chapman-enskog" && c.transport!="inviscid")throw std::invalid_argument("Transport must be constant/mu-pr/chapman-enskog/inviscid.");
  if(c.viscous!="extrapolate" && c.viscous!="zero-normal-gradient")throw std::invalid_argument("Viscous outflow must be extrapolate/zero-normal-gradient.");
  return c;
}
std::string decimal(double x) {
  std::ostringstream out;out<<std::fixed<<std::setprecision(12)<<x;auto s=out.str();while(s.size()>2 && s.back()=='0')s.pop_back();if(s.back()=='.')s+='0';return s;
}
double order(double before,double after,double ratio) {
  return std::isfinite(before) && std::isfinite(after) && before>1e-13 && after>1e-13?std::log(before/after)/std::log(ratio):std::numeric_limits<double>::quiet_NaN();
}
const std::array<const char*,10> names{{"rho","u","v","w","p","T","Y_He","theta","rho_air","rho_helium"}};
const std::array<const char*,6> conserved{{"momentum_x","momentum_y","momentum_z","energy","mass_air","mass_helium"}};
void header(std::ostream& csv) {
  csv<<"sample,problem,degree,mpi_ranks,num_elements_x,num_elements_y,num_elements_z,dofs,mesh_size,time,steps,rms_l2_error,observed_order,expected_order";
  for(const auto* n:names)csv<<','<<n<<"_rms_l2_error,"<<n<<"_linf_error,"<<n<<"_observed_order";
  csv<<",rho_min,rho_max,pressure_min,pressure_max,temperature_min,temperature_max,Y_He_min,Y_He_max,theta_min,closure_mismatch_linf,closure_relative_linf,rhs_linf";
  for(const auto* n:conserved)csv<<','<<n<<','<<n<<"_change,"<<n<<"_rhs_integral,"<<n<<"_source_integral,"<<n<<"_net_out,"<<n<<"_rate_balance";
  csv<<",boundary_backflow_nodes,incoming_amplitude_ratio,outgoing_amplitude_ratio,peak_incoming_ratio,post_exit_incoming_ratio_max,pressure_perturbation_rms,dt_hyperbolic,dt_parabolic,dt_accepted,rejected_attempts,positivity_limited,wall_time,geometry,outlet,transport,integrator,volume_form,mode\n";
}
// Sample every accepted step (independently of log-interval), since a small
// reflected packet can leave before the next history row is written.
std::pair<double,double> acousticRatios(const pe::Problem& problem,const Field3D& u,MPI_Comm comm) {
  double minus=0,plus=0;
  mpiCollectiveTry(comm,"PE acoustic monitoring",[&] {
    const auto& eq=problem.equation();const auto bg=problem.background();const double p0=eq.pressure(bg);
    const double z=eq.density(bg)*pressureEquilibriumBoundaryAcousticSpeed3D(eq,bg);
    for(int e=0;e<u.numElements();++e)for(int q=0;q<u.numNodesPerElement();++q) {
      const auto state=pe::node(u,q,e);const double dp=eq.pressure(state)-p0,du=eq.velocity(state)(problem.axis)-.5;
      minus=std::max(minus,.5*std::abs(dp-z*du)/(problem.amplitude*p0));plus=std::max(plus,.5*std::abs(dp+z*du)/(problem.amplitude*p0));
    }
  });return {mpiAllReduceMax(minus,comm),mpiAllReduceMax(plus,comm)};
}
int run(Config c,const MPIEnvironment& mpi) {
  if(c.help) {
    if(mpi.isRoot())std::cout<<"Pressure-equilibrium NS open-boundary MPI verification\n"
        <<"--problem=uniform|mms|pulse|contact --degree=3 --meshes=10,20,40\n"
        <<"--t-end=... --direction=x|y|z --transverse-elements=4\n"
        <<"--outlet=farfield|pressure|extrapolate --viscous-outflow=extrapolate|zero-normal-gradient\n"
        <<"--transport=constant|mu-pr|chapman-enskog|inviscid --mu=0.001 --kappa=0.002 --diffusivity=0.0005\n"
        <<"--helium=0.25 --theta-factor=1 --pulse-amplitude=0.0001\n"
        <<"--geometry=cartesian|curvilinear --integrator=rk4|ssprk3|ck2n54\n"
        <<"--volume-form=split|standard --mode=dg|hybrid|full-fv --flux=hllc|rusanov\n"
        <<"--cfl=0.15 --cfl-parabolic=0.15 --log-interval=100 --max-steps=10000000\n"
        <<"--vtk=false --output-dir=...\nContact defaults to D=0 (exact advected material pulse); pulse has no exact NS error.\n";
    return 0;
  }
  const pe::Problem problem(c.problem,c.outlet,c.axis,c.mu,c.kappa,c.d,c.transport=="inviscid"?"constant":c.transport,c.helium,c.theta,c.amplitude);
  if(c.end==-1)c.end=c.problem=="pulse"?1.5*problem.pulseExitTime():c.problem=="contact"?1.8:.2;
  const auto comm=mpi.communicator();const auto output=std::filesystem::path(c.output)/c.problem/c.geometry/c.outlet;
  std::ofstream csv;auto eq=std::make_shared<pe::Equation>(problem.equation());
  mpiCollectiveTry(comm,"PE open output setup",[&] {
    if(!mpi.isRoot())return;std::filesystem::create_directories(output);csv.open(output/"pe_ns_open_boundary_3d_mpi_history.csv");
    if(!csv)throw std::runtime_error("Cannot create PE open CSV.");header(csv);
    std::cout<<"DGSEM 3D pressure-equilibrium multicomponent NS open-boundary MPI verification\n"
        <<"Problem      : "<<c.problem<<"\nEquation     : seven-variable pressure-equilibrium NS; independent theta, zero theta diffusion\n"
        <<"Boundary     : "<<(c.problem=="uniform"?"six characteristic farfields":c.problem=="mms"?"six time-dependent analytic Dirichlet faces":"characteristic inlet / selected outlet; transverse periodic")
        <<"\nOutlet       : "<<c.outlet<<"\nViscous exit : "<<c.viscous<<"\nTransport    : "<<c.transport
        <<"\nCoefficients : mu="<<c.mu<<", kappa="<<c.kappa<<", D="<<problem.base.diffusivity()<<" (constant mode)"
        <<"\nDomain       : [0, 1]^3\nGeometry     : "<<c.geometry<<"\nMPI ranks    : "<<mpi.size()<<"\nDegree       : "<<c.degree<<"\nMeshes       : ";for(int k:c.meshes)std::cout<<k<<' ';
    std::cout<<"\nTime span    : [0, "<<decimal(c.end)<<"]\nIntegrator   : "<<c.method<<"\nVolume form  : "<<c.form<<" / "<<c.mode<<"\nSurface flux : "<<c.flux
        <<"\nError norm   : overintegrated volume-normalized RMS L2 and pointwise Linf; analysis degree 2N+3"
        <<"\nConservation : integral(RHS) + actual numerical net outflow - integral(source); six conservative variables"
        <<"\nOrder output : observed orders; expected N+1 for DG, 1 for full-FV; no automatic pass/fail\n";
    if(c.problem=="pulse")std::cout<<"Pulse monitor: acoustic amplitudes normalized by initial pressure amplitude; sampled every accepted step; no exact NS error\nPost-exit time: "<<decimal(problem.pulseExitTime())<<'\n';
    if(c.problem=="contact")std::cout<<"Contact      : smooth material pulse, constant velocity/pressure/temperature, D=0\n";
    std::cout<<"VTK output   : "<<(c.vtk?"final VTU pieces/PVTU per mesh":"disabled")<<'\n'<<std::flush;
  });
  const OrthonormalLegendre3D ref(c.degree);pe::Diagnostics previous;int previousK=0;
  for(int k:c.meshes) {
    int dimensions[]={k,k,k};if(problem.tube()){for(auto& n:dimensions)n=c.transverse;dimensions[c.axis]=k;}
    const int kx=dimensions[0],ky=dimensions[1],kz=dimensions[2];
    if(mpi.isRoot())std::cout<<"Starting degree "<<c.degree<<", Kx = "<<kx<<", Ky = "<<ky<<", Kz = "<<kz<<'\n'<<std::flush;
    const StaticElementPartition3D partition(kx,ky,kz,mpi.rank(),mpi.size());
    const auto local=c.geometry=="curvilinear"?buildStaticLocalCurvilinearHexMesh3D(kx,ky,kz,ref,partition,examples::ns3d::periodicMmsMapping3D(.04),problem.periodicity()):
        buildStaticLocalCartesianMesh3D(0,1,0,1,0,1,kx,ky,kz,ref,partition,problem.periodicity());
    const auto& mesh=local.mesh();const MPIInterfaceExchangeCache3D exchange(local,ref,comm);
    auto hb=std::make_shared<HyperbolicBoundaryRegistry3D>();auto pb=std::make_shared<ParabolicBoundaryRegistry3D>();
    problem.boundaries(*hb,*pb,c.viscous=="extrapolate"?ViscousOpenBoundaryTreatment3D::kExtrapolate:ViscousOpenBoundaryTreatment3D::kZeroNormalGradient);
    std::shared_ptr<HyperbolicNumericalFlux3D> flux=std::make_shared<PressureEquilibriumHLLCFlux3D>();if(c.flux=="rusanov")flux=std::make_shared<PressureEquilibriumRusanovFlux3D>();
    auto br1=std::make_shared<BR1ParabolicOperator3D>(ref,local,problem.diffusion(),pb);
    DGHyperbolicParabolicOperator3D spatial(DGSpatialOperator3D(ref,local.meshPtr(),eq,flux,hb,pe::volume(c.form,c.mode,flux),problem.source()),br1);
    std::shared_ptr<HyperbolicParabolicTimeIntegrator3D> method=std::make_shared<RK4HyperbolicParabolicIntegrator3D>();if(c.method=="ssprk3")method=std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>();if(c.method=="ck2n54")method=std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>();
    auto hook=std::make_shared<PressureEquilibriumPositivityHook3D>();DGHyperbolicParabolicSolver3D solver(spatial,method,hook);
    Field3D u(7,ref.numNodes(),mesh.numElements());
    mpiCollectiveTry(comm,"PE open initialization",[&]{for(int e=0;e<u.numElements();++e)for(int q=0;q<ref.numNodes();++q){const auto v=problem.conservative({mesh.x()(q,e),mesh.y()(q,e),mesh.z()(q,e)},0);for(int j=0;j<7;++j)u.var(j)(q,e)=v(j);}});
    const auto start=std::chrono::steady_clock::now();const auto initial=pe::analyze(problem,spatial,*br1,u,0,local,exchange);
    double time=0,dtH=0,dtV=0,dt=0,peakIncoming=0,postExitPeak=0;int steps=0;long long rejected=0;
    const auto monitor=[&]{if(c.problem=="pulse"){const auto a=acousticRatios(problem,u,comm);peakIncoming=std::max(peakIncoming,a.first);if(time>=problem.pulseExitTime())postExitPeak=std::max(postExitPeak,a.first);}};
    monitor();
    const auto report=[&](const char* sample,const pe::Diagnostics& d,bool final) {
      const auto limits=hook->globalCumulativeStatistics(comm);const double wall=mpiAllReduceMax(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count(),comm);
      mpiCollectiveTry(comm,"PE open history output",[&] {
        if(!mpi.isRoot())return;
        const bool showOrder=final && previousK>0 && problem.hasExact() && c.problem!="uniform";
        const double observed=showOrder?order(previous.errors.combined,d.errors.combined,double(k)/previousK):std::numeric_limits<double>::quiet_NaN();
        const int expected=(c.problem=="mms" || c.problem=="contact")?(c.mode=="full-fv"?1:c.degree+1):0;
        std::cout<<sample<<": time = "<<decimal(time)<<", steps = "<<steps<<std::scientific<<std::setprecision(6);
        if(problem.hasExact())std::cout<<", rms_l2_error = "<<d.errors.combined;
        if(showOrder)std::cout<<", order = "<<std::defaultfloat<<std::setprecision(7)<<observed<<std::scientific<<std::setprecision(6);
        if(expected)std::cout<<", expected = "<<expected;
        if(problem.hasExact()){std::cout<<", variable_l2 = [";for(int v=0;v<10;++v)std::cout<<(v?", ":"")<<names[v]<<'='<<d.errors.l2(v);std::cout<<']';}
        std::cout<<", rho_range = ["<<d.rhoMin<<", "<<d.rhoMax<<"], pressure_range = ["<<d.pMin<<", "<<d.pMax<<"], temperature_range = ["<<d.tMin<<", "<<d.tMax<<"], Y_He_range = ["<<d.yMin<<", "<<d.yMax<<']'
            <<", closure_relative_linf = "<<d.closureRelative<<", rate_balance_linf = "<<d.balance.cwiseAbs().maxCoeff()<<", backflow_nodes = "<<d.backflowNodes;
        if(c.problem=="pulse")std::cout<<", incoming_ratio = "<<d.incoming/(c.amplitude*eq->pressure(problem.background()))<<", post_exit_incoming_ratio_max = "<<postExitPeak;
        std::cout<<", rejected_attempts = "<<rejected<<", positivity_limited = "<<limits.limitedElements<<", wall_time = "<<std::fixed<<std::setprecision(3)<<wall<<" s\n"<<std::flush;
        csv<<sample<<','<<c.problem<<','<<c.degree<<','<<mpi.size()<<','<<kx<<','<<ky<<','<<kz<<','<<7LL*ref.numNodes()*kx*ky*kz<<','<<std::setprecision(17)<<1./k<<','<<decimal(time)<<','<<steps<<','<<d.errors.combined<<','<<observed<<','<<expected;
        for(int v=0;v<10;++v)csv<<','<<d.errors.l2(v)<<','<<d.errors.linf(v)<<','<<(showOrder?order(previous.errors.l2(v),d.errors.l2(v),double(k)/previousK):std::numeric_limits<double>::quiet_NaN());
        csv<<','<<d.rhoMin<<','<<d.rhoMax<<','<<d.pMin<<','<<d.pMax<<','<<d.tMin<<','<<d.tMax<<','<<d.yMin<<','<<d.yMax<<','<<d.thetaMin<<','<<d.closure<<','<<d.closureRelative<<','<<d.rhsMax;
        for(int v=0;v<6;++v)csv<<','<<d.total(v)<<','<<d.total(v)-initial.total(v)<<','<<d.rate(v)<<','<<d.source(v)<<','<<d.netOut(v)<<','<<d.balance(v);
        const double scale=c.amplitude*eq->pressure(problem.background());
        csv<<','<<d.backflowNodes<<','<<(c.problem=="pulse"?d.incoming/scale:std::numeric_limits<double>::quiet_NaN())<<','<<(c.problem=="pulse"?d.outgoing/scale:std::numeric_limits<double>::quiet_NaN())<<','<<peakIncoming<<','<<postExitPeak<<','<<d.pressureRms<<','<<dtH<<','<<dtV<<','<<dt<<','<<rejected<<','<<limits.limitedElements<<','<<wall<<','<<c.geometry<<','<<c.outlet<<','<<c.transport<<','<<c.method<<','<<c.form<<','<<c.mode<<'\n';
        csv.flush();if(!csv)throw std::runtime_error("PE open CSV write failed.");
      });
    };
    report("Initial",initial,false);
    while(time<c.end) {
      if(steps>=c.maxSteps)throw std::runtime_error("PE open maximum steps reached before final time.");
      dtH=solver.estimateGlobalHyperbolicDt(u,c.cfl,comm);dtV=solver.estimateGlobalParabolicDt(u,c.cflV,comm);dt=std::min({dtH,dtV,c.end-time});
      const auto step=solver.advanceOneStepWithMPIInterfaceFacesAndRetry(u,time,dt,local,exchange);
      dt=step.acceptedTimeStep;rejected+=step.rejectedAttempts;time=dt>=c.end-time?c.end:time+dt;++steps;monitor();
      if(time<c.end && c.logInterval>0 && steps%c.logInterval==0)report("Progress",pe::analyze(problem,spatial,*br1,u,time,local,exchange),false);
    }
    const auto final=pe::analyze(problem,spatial,*br1,u,time,local,exchange);report("Final",final,true);previous=final;previousK=k;
    if(c.vtk) {
      Field3D view(12,ref.numNodes(),mesh.numElements());
      mpiCollectiveTry(comm,"PE open VTK fields",[&]{for(int e=0;e<u.numElements();++e)for(int q=0;q<ref.numNodes();++q){const auto state=pe::node(u,q,e),v=problem.observable(state);for(int j=0;j<10;++j)view.var(j)(q,e)=v(j);view.var(10)(q,e)=eq->equationOfStatePressure(state);view.var(11)(q,e)=eq->pressureClosureMismatch(state);}});
      VtuOutputOptions3D options;options.format=VtuDataFormat3D::kAppendedRaw;
      writeMPIFieldSolutionVtu3D(output,"pe_ns_open_k"+std::to_string(k)+"_final",ref,mesh,local,view,{"density","velocity_x","velocity_y","velocity_z","pressure_theta","temperature","Y_He","theta","rho_air","rho_helium","pressure_EOS","closure_mismatch"},time,options,comm);
    }
  }
  if(mpi.isRoot())std::cout<<"CSV: "<<output/"pe_ns_open_boundary_3d_mpi_history.csv"<<'\n';return 0;
}
}  // namespace
int main(int argc,char** argv) {
  const dgsem::MPIEnvironment mpi(argc,argv);
  try{return run(parse(argc,argv),mpi);}catch(const std::exception& e){std::cerr<<"Rank "<<mpi.rank()<<": PE NS open-boundary error: "<<e.what()<<'\n';return 1;}
}
