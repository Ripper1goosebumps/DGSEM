#include "wall_manufactured_solution_3d.hpp"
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
const std::array<const char*,5> names{{"rho","u","v","w","p"}};
struct Config {
  int degree=3,geometryDegree=0,logInterval=0,maxSteps=1000000;
  std::vector<int> meshes{10,20,40};
  double endTime=.2,cfl=.15,cflV=.15,mu=.01,pr=.72,gamma=1.4,warp=.04;
  bool vtk=false;
  std::string thermal="isothermal",geometry="cartesian",integrator="rk4",volume="ranocha";
  std::string output="docs/results/3d/navier_stokes/wall_mms_mpi";
};
int integer(const std::string& x) {
  std::size_t end=0;const int result=std::stoi(x,&end);
  if (end!=x.size())throw std::invalid_argument("Invalid integer: "+x);return result;
}
double real(const std::string& x) {
  std::size_t end=0;const double result=std::stod(x,&end);
  if (end!=x.size() || !std::isfinite(result))throw std::invalid_argument("Invalid finite number: "+x);return result;
}
Config parse(int argc,char** argv) {
  Config c;bool explicitOutput=false;
  for (int i=1;i<argc;++i) {
    const std::string arg(argv[i]);const auto equal=arg.find('=');
    if (equal==std::string::npos)throw std::invalid_argument("Expected --option=value: "+arg);
    const auto key=arg.substr(0,equal),value=arg.substr(equal+1);
    if (key=="--degree")c.degree=integer(value);
    else if (key=="--wall")c.thermal=value;
    else if (key=="--geometry")c.geometry=value;
    else if (key=="--geometry-degree")c.geometryDegree=integer(value);
    else if (key=="--warp-amplitude")c.warp=real(value);
    else if (key=="--meshes") {
      c.meshes.clear();if(value.empty() || value.back()==',')throw std::invalid_argument("Empty mesh list entry.");
      std::stringstream input(value);std::string token;while(std::getline(input,token,','))c.meshes.push_back(integer(token));
    } else if (key=="--t-end")c.endTime=real(value);
    else if (key=="--mu")c.mu=real(value);
    else if (key=="--prandtl")c.pr=real(value);
    else if (key=="--gamma")c.gamma=real(value);
    else if (key=="--cfl")c.cfl=real(value);
    else if (key=="--cfl-parabolic")c.cflV=real(value);
    else if (key=="--integrator")c.integrator=value;
    else if (key=="--volume-form")c.volume=value;
    else if (key=="--log-interval")c.logInterval=integer(value);
    else if (key=="--max-steps")c.maxSteps=integer(value);
    else if (key=="--output-dir") {c.output=value;explicitOutput=true;}
    else if (key=="--vtk") {
      if (value!="true" && value!="false")throw std::invalid_argument("VTK must be true or false.");c.vtk=value=="true";
    } else throw std::invalid_argument("Unknown wall MMS option: "+key);
  }
  if(c.degree<1 || c.degree>12 || c.geometryDegree<0 || c.geometryDegree>12 || c.logInterval<0 || c.maxSteps<1 || c.meshes.empty())
    throw std::invalid_argument("Invalid degree, geometry degree or step limits.");
  if(c.thermal!="isothermal" && c.thermal!="adiabatic")throw std::invalid_argument("Wall: isothermal or adiabatic.");
  if(c.geometry!="cartesian" && c.geometry!="curvilinear")throw std::invalid_argument("Geometry: cartesian or curvilinear.");
  if(c.integrator!="rk4" && c.integrator!="ssprk3" && c.integrator!="ck2n54")throw std::invalid_argument("Integrator: rk4, ssprk3 or ck2n54.");
  if(c.volume!="ranocha" && c.volume!="standard")throw std::invalid_argument("Volume: ranocha or standard.");
  if(c.endTime<=0 || c.cfl<=0 || c.cflV<=0 || c.mu<=0 || c.pr<=0 || c.gamma<=1)
    throw std::invalid_argument("Time, CFLs, mu, Pr must be positive; gamma > 1.");
  (void)ns::periodicMmsMapping3D(c.warp);
  int previous=0;
  for(int k:c.meshes) {
    if(k<=previous || k>std::numeric_limits<int>::max()/k/k)throw std::invalid_argument("Mesh list must increase, K^3 must fit integer indices.");
    previous=k;
  }
  if(!c.geometryDegree)c.geometryDegree=c.degree;
  if(!explicitOutput)c.output+="/"+c.thermal+"/"+c.geometry;
  if(c.vtk && c.output.empty())throw std::invalid_argument("VTK requires a nonempty output directory.");
  return c;
}
std::shared_ptr<HyperbolicParabolicTimeIntegrator3D> integrator(const std::string& name) {
  if(name=="ssprk3")return std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>();
  if(name=="ck2n54")return std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>();
  return std::make_shared<RK4HyperbolicParabolicIntegrator3D>();
}
double order(double before,double after,int previousK,int k) {
  return previousK && before>1e-13 && after>1e-13 ? std::log(before/after)/std::log(double(k)/previousK):nan;
}
void variables(const EulerState3D& values) {
  std::cout<<'[';for(int v=0;v<5;++v)std::cout<<(v ? ", ":"")<<names[v]<<'='<<values(v);std::cout<<']';
}
void header(std::ostream& out) {
  out<<"sample,degree,mpi_ranks,num_elements_x,num_elements_y,num_elements_z,dofs,mesh_size,time,steps,wall,geometry,geometry_degree,warp_amplitude,"
      "rms_l2_error,max_linf_error,observed_order,observed_linf_order,expected_order";
  for(const char* name:names)out<<','<<name<<"_rms_l2_error,"<<name<<"_linf_error,"<<name<<"_l2_order,"<<name<<"_linf_order";
  out<<",temperature_rms_l2_error,temperature_linf_error,temperature_l2_order,temperature_linf_order,"
      "wall_heat_rms_error,wall_heat_linf_error,wall_heat_order,wall_traction_rms_error,wall_traction_linf_error,wall_traction_order,"
      "wall_interior_speed_max,wall_interior_temperature_linf_error,wall_mass_flux_max,bottom_area,top_area,bottom_heat_out,top_heat_out,bottom_exact_heat_out,top_exact_heat_out";
  for(const char* prefix:{"bottom_traction_","top_traction_","bottom_exact_traction_","top_exact_traction_"})
    for(const char* axis:{"x","y","z"})out<<','<<prefix<<axis;
  for(const char* prefix:{"change","rate_balance","boundary_net_out","source_integral"})
    for(const char* name:{"mass","momentum_x","momentum_y","momentum_z","energy"})out<<','<<name<<'_'<<prefix;
  out<<",rho_min,rho_max,pressure_min,pressure_max,temperature_min,temperature_max,metric_residual,jacobian_min,jacobian_max,analysis_volume,"
      "dt_hyperbolic,dt_parabolic,dt_min,dt_max,wall_time,gamma,mu,prandtl,integrator,volume_form\n";
}
void row(std::ostream& out,const char* sample,const Config& c,int ranks,int k,int nodes,double time,int steps,
    const ns::WallMmsDiagnostics3D& d,const ns::WallMmsDiagnostics3D& initial,
    const ns::WallMmsDiagnostics3D& previous,int previousK,double dtH,double dtV,double dtMin,double dtMax,double wall) {
  out<<sample<<','<<c.degree<<','<<ranks<<','<<k<<','<<k<<','<<k<<','<<5LL*nodes*k*k*k<<','<<std::setprecision(17)<<1./k
      <<','<<std::fixed<<time<<std::defaultfloat<<','<<steps<<','<<c.thermal<<','<<c.geometry<<','<<(c.geometry=="cartesian" ? 1:c.geometryDegree)
      <<','<<(c.geometry=="cartesian" ? 0:c.warp)<<','<<d.error.combinedRmsL2<<','<<d.error.linf.maxCoeff()
      <<','<<order(previous.error.combinedRmsL2,d.error.combinedRmsL2,previousK,k)
      <<','<<order(previous.error.linf.maxCoeff(),d.error.linf.maxCoeff(),previousK,k)<<','<<c.degree+1;
  for(int v=0;v<5;++v)out<<','<<d.error.rmsL2(v)<<','<<d.error.linf(v)
      <<','<<order(previous.error.rmsL2(v),d.error.rmsL2(v),previousK,k)<<','<<order(previous.error.linf(v),d.error.linf(v),previousK,k);
  out<<','<<d.error.temperatureRmsL2<<','<<d.error.temperatureLinf
      <<','<<order(previous.error.temperatureRmsL2,d.error.temperatureRmsL2,previousK,k)
      <<','<<order(previous.error.temperatureLinf,d.error.temperatureLinf,previousK,k)
      <<','<<d.heatRms<<','<<d.heatLinf<<','<<order(previous.heatRms,d.heatRms,previousK,k)
      <<','<<d.tractionRms<<','<<d.tractionLinf<<','<<order(previous.tractionRms,d.tractionRms,previousK,k)
      <<','<<d.interiorWallSpeed<<','<<d.wallTemperatureError<<','<<d.wallMassFlux;
  for(const auto* values:{&d.area,&d.heatOut,&d.exactHeatOut})for(double value:*values)out<<','<<value;
  for(const auto* values:{&d.traction,&d.exactTraction})for(const auto& value:*values)for(int v=0;v<3;++v)out<<','<<value(v);
  for(int v=0;v<5;++v)out<<','<<d.total[v]-initial.total[v];
  for(const auto* values:{&d.balance,&d.netOut,&d.source})for(double value:*values)out<<','<<value;
  out<<','<<d.rhoMin<<','<<d.rhoMax<<','<<d.pMin<<','<<d.pMax<<','<<d.tMin<<','<<d.tMax<<','<<d.metricResidual
      <<','<<d.jacobianMin<<','<<d.jacobianMax<<','<<d.error.volume<<','<<dtH<<','<<dtV<<','<<dtMin<<','<<dtMax
      <<','<<std::fixed<<wall<<std::defaultfloat<<','<<c.gamma<<','<<c.mu<<','<<c.pr<<','<<c.integrator<<','<<c.volume<<'\n';
  out.flush();if(!out)throw std::runtime_error("Cannot write wall MMS CSV.");
}
int run(const Config& c,const MPIEnvironment& mpi) {
  const auto comm=mpi.communicator();const ns::WallManufacturedSolution3D exact(c.thermal,c.gamma,c.mu,c.pr);
  auto method=integrator(c.integrator);
  if(mpi.isRoot()) {
    std::cout<<"DGSEM 3D Navier-Stokes viscous-wall manufactured-solution MPI convergence study\n"
        <<"Equation     : Euler3D + constant-mu NS diffusion + analytic conservative source\n"
        <<"Variables    : rho, u, v, w, T vary in 3D and time; p=rho*T, R=1\n"
        <<"Boundary     : x,z periodic; y=0,1 stationary no-slip / "<<c.thermal<<" walls\n"
        <<"Wall operator: SlipWallEuler + NoSlipIsothermal(T=1) or NoSlipAdiabatic; no full-state Dirichlet\n"
        <<"Source       : analytic product-rule derivatives; evaluated at every RK stage\n"
        <<"Domain       : [0,1]^3\nGeometry     : "<<c.geometry<<"; physical y walls stay planar\n"
        <<"Surface flux : Rusanov\nVolume form  : "<<c.volume<<"\nViscous form : BR1\nIntegrator   : "<<method->name()
        <<"\nMPI ranks    : "<<mpi.size()<<"\nDegree       : "<<c.degree<<"\nMesh sizes   : ";
    for(int k:c.meshes)std::cout<<k<<' ';
    std::cout<<"\nGamma/mu/Pr  : "<<c.gamma<<" / "<<c.mu<<" / "<<c.pr
        <<"\nTime span    : [0, "<<std::fixed<<std::setprecision(8)<<c.endTime<<"]\n"<<std::defaultfloat
        <<"CFL / CFL_v  : "<<c.cfl<<" / "<<c.cflV
        <<"\nError norm   : interpolate conservative U, then convert; overintegrated rho/u/v/w/p RMS L2 and Linf, analysis degree 2N+3; T separately\n"
        <<"Wall errors  : area-normalized heat/traction RMS and Linf using actual numerical wall flux; q_out=-kappa*grad(T).n\n"
        <<"Wall traces  : no-slip is imposed weakly; interior wall-node velocity is not overwritten\n"
        <<"Rate balance : integral(RHS)+net outward numerical flux-integral(source); instantaneous, not time-integrated\n"
        <<"Order output : observed state/temperature/wall-flux orders; state reference N+1; no automatic pass/fail\n"
        <<"VTK output   : "<<(c.vtk ? "final binary VTU pieces + PVTU":"disabled")<<std::endl;
  }
  std::ofstream history,summary;
  mpiCollectiveTry(comm,"wall MMS CSV initialization",[&] {
    if(!mpi.isRoot() || c.output.empty())return;
    fs::create_directories(c.output);
    history.open(fs::path(c.output)/"ns_wall_mms_3d_mpi_history.csv");summary.open(fs::path(c.output)/"ns_wall_mms_3d_mpi_convergence.csv");
    if(!history || !summary)throw std::runtime_error("Cannot open wall MMS CSV.");header(history);header(summary);
  });
  ns::WallMmsDiagnostics3D previous;int previousK=0;
  for(int k:c.meshes) {
    const auto start=std::chrono::steady_clock::now();const OrthonormalLegendre3D ref(c.degree),geometryRef(c.geometryDegree);
    if(mpi.isRoot())std::cout<<"Starting degree "<<c.degree<<", Kx = "<<k<<", Ky = "<<k<<", Kz = "<<k<<std::endl;
    std::unique_ptr<StaticLocalMesh3D> local;
    mpiCollectiveTry(comm,"wall MMS local mesh",[&] {
      if(1LL*k*k*k<mpi.size())throw std::invalid_argument("More MPI ranks than elements; reduce ranks or increase the coarsest mesh.");
      const StaticElementPartition3D partition(k,k,k,mpi.rank(),mpi.size());
      if(c.geometry=="cartesian")local=std::make_unique<StaticLocalMesh3D>(buildStaticLocalCartesianMesh3D(0,1,0,1,0,1,k,k,k,ref,partition,{true,false,true}));
      else local=std::make_unique<StaticLocalMesh3D>(buildStaticLocalCurvilinearHexMesh3D(k,k,k,ref,geometryRef,partition,ns::periodicMmsMapping3D(c.warp),{true,false,true}));
      if(!local->hasMesh())throw std::invalid_argument("Empty MPI ranks are unsupported.");
    });
    const MPIInterfaceExchangeCache3D exchange(*local,ref,comm);
    std::shared_ptr<BR1ParabolicOperator3D> br1;std::shared_ptr<DGHyperbolicParabolicOperator3D> spatial;Field3D state;
    mpiCollectiveTry(comm,"wall MMS NS operator and initial state",[&] {
      auto hb=std::make_shared<HyperbolicBoundaryRegistry3D>();auto pb=std::make_shared<ParabolicBoundaryRegistry3D>();exact.boundaries(*hb,*pb);
      std::shared_ptr<VolumeIntegral3D> volume=std::make_shared<StandardVolumeIntegral3D>();
      if(c.volume=="ranocha")volume=std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<EulerRanochaFlux3D>());
      DGSpatialOperator3D h(ref,local->meshPtr(),std::make_shared<EulerEquation3D>(exact.equation()),std::make_shared<RusanovFlux3D>(),hb,volume,
          [&exact](const HyperbolicEquation3D&,const Eigen::VectorXd&,const Eigen::Vector3d& x,double t) {return exact.source(x,t);});
      br1=std::make_shared<BR1ParabolicOperator3D>(ref,*local,std::make_shared<CompressibleNavierStokesDiffusion3D>(exact.diffusion()),pb);
      spatial=std::make_shared<DGHyperbolicParabolicOperator3D>(h,br1);
      state=h.sample([&exact](double x,double y,double z) {return exact.conservative({x,y,z},0);});
    });
    DGHyperbolicParabolicSolver3D solver(*spatial,method);
    const auto first=ns::wallMmsDiagnostics3D(*spatial,*br1,state,exact,0,*local,exchange);
    double time=0,dtH=solver.estimateGlobalHyperbolicDt(state,c.cfl,comm),dtV=solver.estimateGlobalParabolicDt(state,c.cflV,comm),dtMin=0,dtMax=0;
    int steps=0;
    auto output=[&](const char* sample,const ns::WallMmsDiagnostics3D& d,bool final) {
      const double wall=mpiAllReduceMax(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count(),comm);
      const int before=final ? previousK:0;
      mpiCollectiveTry(comm,"wall MMS diagnostic output",[&] {
        if(!mpi.isRoot())return;
        std::cout<<(final ? "Final":(steps ? "Progress":"Initial"))<<": Degree "<<c.degree<<", MPI ranks = "<<mpi.size()<<", Kx = "<<k<<", Ky = "<<k<<", Kz = "<<k
            <<", time = "<<std::fixed<<std::setprecision(8)<<time<<", steps = "<<steps<<std::scientific<<std::setprecision(8)
            <<", rms_l2_error = "<<d.error.combinedRmsL2<<", max_linf_error = "<<d.error.linf.maxCoeff();
        if(before)std::cout<<std::defaultfloat<<", order = "<<order(previous.error.combinedRmsL2,d.error.combinedRmsL2,before,k)
            <<", linf_order = "<<order(previous.error.linf.maxCoeff(),d.error.linf.maxCoeff(),before,k);
        std::cout<<", expected = "<<c.degree+1<<std::scientific<<", variable_l2 = ";variables(d.error.rmsL2);
        std::cout<<", variable_linf = ";variables(d.error.linf);
        if(before) {
          EulerState3D orders;for(int v=0;v<5;++v)orders(v)=order(previous.error.rmsL2(v),d.error.rmsL2(v),before,k);
          std::cout<<std::defaultfloat<<", variable_orders = ";variables(orders);std::cout<<std::scientific;
        }
        std::cout<<", temperature_l2 = "<<d.error.temperatureRmsL2<<", temperature_linf = "<<d.error.temperatureLinf
            <<", wall_heat_rms_error = "<<d.heatRms<<", wall_traction_rms_error = "<<d.tractionRms;
        if(before)std::cout<<std::defaultfloat<<", temperature_order = "<<order(previous.error.temperatureRmsL2,d.error.temperatureRmsL2,before,k)
            <<", wall_heat_order = "<<order(previous.heatRms,d.heatRms,before,k)<<", wall_traction_order = "<<order(previous.tractionRms,d.tractionRms,before,k)<<std::scientific;
        std::cout<<", heat_out = [bottom="<<d.heatOut[0]<<", top="<<d.heatOut[1]<<"], exact_heat_out = ["<<d.exactHeatOut[0]<<", "<<d.exactHeatOut[1]
            <<"], wall_interior_speed_max = "<<d.interiorWallSpeed<<", wall_mass_flux_max = "<<d.wallMassFlux
            <<", dofs = "<<5LL*ref.numNodes()*k*k*k<<", mesh_size = "<<1./k<<", mass_change = "<<d.total[0]-first.total[0]
            <<", energy_change = "<<d.total[4]-first.total[4]<<", rate_balance = [";
        for(int v=0;v<5;++v)std::cout<<(v ? ", ":"")<<d.balance[v];
        std::cout<<"], rho_range = ["<<d.rhoMin<<", "<<d.rhoMax<<"], pressure_range = ["<<d.pMin<<", "<<d.pMax
            <<"], temperature_range = ["<<d.tMin<<", "<<d.tMax<<"], dt_hyperbolic = "<<dtH<<", dt_parabolic = "<<dtV
            <<", metric_residual = "<<d.metricResidual<<", wall_time = "<<std::fixed<<std::setprecision(3)<<wall<<" s"<<std::endl;
        if(history.is_open())row(history,sample,c,mpi.size(),k,ref.numNodes(),time,steps,d,first,previous,before,dtH,dtV,dtMin,dtMax,wall);
        if(final && summary.is_open())row(summary,"final",c,mpi.size(),k,ref.numNodes(),time,steps,d,first,previous,before,dtH,dtV,dtMin,dtMax,wall);
      });
    };
    output("initial",first,false);
    while(time<c.endTime) {
      if(steps>=c.maxSteps)throw std::runtime_error("Wall MMS reached --max-steps before t_end.");
      dtH=solver.estimateGlobalHyperbolicDt(state,c.cfl,comm);dtV=solver.estimateGlobalParabolicDt(state,c.cflV,comm);
      const double remaining=c.endTime-time,dt=std::min({dtH,dtV,remaining});
      solver.advanceOneStepWithMPIInterfaceFaces(state,time,dt,*local,exchange);
      time=dt>=remaining ? c.endTime:time+dt;++steps;dtMin=steps==1 ? dt:std::min(dtMin,dt);dtMax=std::max(dtMax,dt);
      if(c.logInterval && steps%c.logInterval==0 && time<c.endTime)output("progress",ns::wallMmsDiagnostics3D(*spatial,*br1,state,exact,time,*local,exchange),false);
    }
    const auto final=ns::wallMmsDiagnostics3D(*spatial,*br1,state,exact,time,*local,exchange);output("final",final,true);
    if(c.vtk) {
      Field3D fields;
      mpiCollectiveTry(comm,"wall MMS visualization fields",[&] {
        fields=Field3D(6,ref.numNodes(),state.numElements());
        for(int e=0;e<state.numElements();++e)for(int q=0;q<ref.numNodes();++q) {
          const auto p=exact.equation().conservativeToPrimitive(ns::wallMmsNode3D(state,q,e));
          for(int v=0;v<5;++v)fields.var(v)(q,e)=p(v);fields.var(5)(q,e)=p(4)/p(0);
        }
      });
      VtuOutputOptions3D options;options.format=VtuDataFormat3D::kAppendedRaw;
      writeMPIFieldSolutionVtu3D(fs::path(c.output)/"vtk","ns_wall_mms_"+c.thermal+"_p"+std::to_string(c.degree)+"_k"+std::to_string(k)+"_final",
          ref,local->mesh(),*local,fields,{"density","velocity_x","velocity_y","velocity_z","pressure","temperature"},time,options,comm);
    }
    previous=final;previousK=k;
  }
  if(mpi.isRoot() && !c.output.empty())std::cout<<"Output       : "<<c.output<<std::endl;
  return 0;
}
} // namespace
int main(int argc,char** argv) {
  const MPIEnvironment mpi(argc,argv);
  try {
    if(argc==2 && std::string(argv[1])=="--help") {
      if(mpi.isRoot())std::cout<<"NS3D manufactured solution with real stationary no-slip walls; --option=value\n"
          <<"--wall=isothermal|adiabatic --degree=3 --meshes=10,20,40 --t-end=0.2\n"
          <<"--mu=0.01 --prandtl=0.72 --gamma=1.4 --cfl=0.15 --cfl-parabolic=0.15\n"
          <<"--geometry=cartesian|curvilinear --geometry-degree=0 (follows N) --warp-amplitude=0.04\n"
          <<"--integrator=rk4|ssprk3|ck2n54 --volume-form=ranocha|standard --log-interval=0 --max-steps=1000000\n"
          <<"--vtk=false|true (final only) --output-dir=path (empty disables CSV)\n"
          <<"Default output: docs/results/3d/navier_stokes/wall_mms_mpi/<wall>/<geometry>\n";
      return 0;
    }
    Config c;mpiCollectiveTry(mpi.communicator(),"wall MMS options",[&] {c=parse(argc,argv);});return run(c,mpi);
  } catch(const std::exception& error) {if(mpi.isRoot())std::cerr<<"NS3D wall MMS error: "<<error.what()<<'\n';return 1;}
}
