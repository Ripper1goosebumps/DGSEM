#include "steady_heat_conduction_3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

namespace {
using namespace dgsem;
namespace ns=dgsem::examples::ns3d;
namespace fs=std::filesystem;
constexpr double nan=std::numeric_limits<double>::quiet_NaN();
struct Config {
  int degree=3,logInterval=100,maxSteps=1000000;
  std::vector<int> meshes{10,20,40};
  double endTime=.2,gamma=1.4,mu=.01,pr=.72,pressure=1,bottom=1,top=2,cfl=.15,cflV=.15;
  std::string integrator="rk4",volume="ranocha";
  std::string output="docs/results/3d/navier_stokes/steady_heat_conduction_mpi";
  bool profiles=true,vtk=false;
};
int integer(const std::string& value) {
  std::size_t used=0;
  const int result=std::stoi(value,&used);
  if (used!=value.size()) throw std::invalid_argument("Invalid integer: "+value);
  return result;
}
double real(const std::string& value) {
  std::size_t used=0;
  const double result=std::stod(value,&used);
  if (used!=value.size() || !std::isfinite(result)) throw std::invalid_argument("Invalid finite number: "+value);
  return result;
}
bool boolean(const std::string& value) {
  if (value=="true") return true;
  if (value=="false") return false;
  throw std::invalid_argument("Boolean must be true or false.");
}
Config parse(int argc,char** argv) {
  Config c;
  for (int i=1; i<argc; ++i) {
    const std::string argument(argv[i]);
    const auto equals=argument.find('=');
    if (equals==std::string::npos) throw std::invalid_argument("Expected --option=value: "+argument);
    const auto key=argument.substr(0,equals),value=argument.substr(equals+1);
    if (key=="--degree") c.degree=integer(value);
    else if (key=="--meshes") {
      c.meshes.clear();
      if (value.empty() || value.back()==',') throw std::invalid_argument("Empty mesh size.");
      std::stringstream input(value); std::string token;
      while (std::getline(input,token,',')) c.meshes.push_back(integer(token));
    } else if (key=="--t-end") c.endTime=real(value);
    else if (key=="--gamma") c.gamma=real(value);
    else if (key=="--mu") c.mu=real(value);
    else if (key=="--prandtl") c.pr=real(value);
    else if (key=="--pressure") c.pressure=real(value);
    else if (key=="--temperature-bottom") c.bottom=real(value);
    else if (key=="--temperature-top") c.top=real(value);
    else if (key=="--cfl") c.cfl=real(value);
    else if (key=="--cfl-parabolic") c.cflV=real(value);
    else if (key=="--integrator") c.integrator=value;
    else if (key=="--volume-form") c.volume=value;
    else if (key=="--output-dir") c.output=value;
    else if (key=="--log-interval") c.logInterval=integer(value);
    else if (key=="--max-steps") c.maxSteps=integer(value);
    else if (key=="--profiles") c.profiles=boolean(value);
    else if (key=="--vtk") c.vtk=boolean(value);
    else throw std::invalid_argument("Unknown conduction option: "+key);
  }
  if (c.degree<1 || c.meshes.empty() || c.logInterval<0 || c.maxSteps<1)
    throw std::invalid_argument("Invalid degree, mesh list or step/log limit.");
  int previous=0;
  for (int k : c.meshes) {
    if (k<=previous || k>std::numeric_limits<int>::max()/k/k)
      throw std::invalid_argument("Mesh sizes must be positive, increasing, and K^3 must fit integer indices.");
    previous=k;
  }
  for (double value : {c.endTime,c.mu,c.pr,c.pressure,c.bottom,c.top,c.cfl,c.cflV})
    if (!(value>0)) throw std::invalid_argument("Time, mu, Pr, pressure, temperatures and CFLs must be positive.");
  if (!(c.gamma>1)) throw std::invalid_argument("Gamma must exceed one.");
  if (c.integrator!="rk4" && c.integrator!="ssprk3" && c.integrator!="ck2n54")
    throw std::invalid_argument("Integrator: rk4, ssprk3 or ck2n54.");
  if (c.volume!="standard" && c.volume!="ranocha") throw std::invalid_argument("Volume form: standard or ranocha.");
  if (c.vtk && c.output.empty()) throw std::invalid_argument("VTK output requires a nonempty output directory.");
  return c;
}
std::shared_ptr<HyperbolicParabolicTimeIntegrator3D> integrator(const Config& c) {
  if (c.integrator=="rk4") return std::make_shared<RK4HyperbolicParabolicIntegrator3D>();
  if (c.integrator=="ssprk3") return std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>();
  return std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>();
}
double order(double previous,double current,double ratio,double scale) {
  const double floor=1e-11*std::max(1.0,scale);
  return previous>floor && current>floor ? std::log(previous/current)/std::log(ratio) : nan;
}
std::string orderText(double value) {
  if (!std::isfinite(value)) return "n/a (roundoff or first mesh)";
  std::ostringstream out; out<<std::setprecision(7)<<value; return out.str();
}
void csvHeader(std::ostream& out) {
  out << "sample,degree,mpi_ranks,num_elements_x,num_elements_y,num_elements_z,dofs,mesh_size,time,steps,"
      "temperature_rms_l2_error,temperature_linf_error,density_rms_l2_error,density_linf_error,"
      "temperature_observed_order,density_observed_order,expected_interpolation_order,initial_density_rms_l2_error,"
      "state_drift_linf,max_speed,rhs_linf,bottom_heat_flux_outward,top_heat_flux_outward,"
      "exact_bottom_heat_flux_outward,exact_top_heat_flux_outward,bottom_heat_flux_abs_error,top_heat_flux_abs_error,"
      "heat_flux_balance,energy_rate_balance_error,mass_change,energy_change,mass_quadrature_error,energy_integral_error,"
      "rho_min,rho_max,temperature_min,temperature_max,pressure_min,pressure_max,dt_hyperbolic,dt_parabolic,dt_min,dt_max,"
      "wall_time,gamma,mu,prandtl,pressure,temperature_bottom,temperature_top,integrator,volume_form\n";
}
void csvRow(std::ostream& out,const char* sample,const Config& c,int ranks,int k,int nodes,double time,int steps,
    const ns::ConductionDiagnostics3D& d,const ns::ConductionDiagnostics3D& initial,
    const ns::SteadyHeatConduction3D& exact,double tOrder,double rOrder,double dtH,double dtV,double dtMin,double dtMax,double wall) {
  const double qb=d.bottomHeatOut/d.bottomArea,qt=d.topHeatOut/d.topArea,q=exact.heatFluxY();
  out<<sample<<','<<c.degree<<','<<ranks<<','<<k<<','<<k<<','<<k<<','<<5LL*nodes*k*k*k<<','
      <<std::setprecision(17)<<1.0/k<<','<<std::fixed<<time<<std::defaultfloat<<','<<steps
      <<','<<d.temperatureL2<<','<<d.temperatureLinf<<','<<d.densityL2<<','<<d.densityLinf
      <<','<<tOrder<<','<<rOrder<<','<<c.degree+1<<','<<initial.densityL2
      <<','<<d.stateDrift<<','<<d.maxSpeed<<','<<d.rhsLinf<<','<<qb<<','<<qt<<','<<-q<<','<<q
      <<','<<std::abs(qb+q)<<','<<std::abs(qt-q)<<','<<d.bottomHeatOut+d.topHeatOut
      <<','<<d.energyRate+d.bottomHeatOut+d.topHeatOut<<','<<d.mass-initial.mass<<','<<d.energy-initial.energy
      <<','<<d.mass-exact.mass()<<','<<d.energy-exact.energy()<<','<<d.rhoMin<<','<<d.rhoMax
      <<','<<d.temperatureMin<<','<<d.temperatureMax<<','<<d.pressureMin<<','<<d.pressureMax
      <<','<<dtH<<','<<dtV<<','<<dtMin<<','<<dtMax<<','<<wall<<','<<c.gamma<<','<<c.mu<<','<<c.pr
      <<','<<c.pressure<<','<<c.bottom<<','<<c.top<<','<<c.integrator<<','<<c.volume<<'\n';
  out.flush();
  if (!out) throw std::runtime_error("Conduction CSV write failed.");
}
void printState(const char* sample,int k,double time,int steps,const ns::ConductionDiagnostics3D& d,
                const ns::ConductionDiagnostics3D& initial) {
  std::cout<<sample<<": Kx = "<<k<<", Ky = "<<k<<", Kz = "<<k<<", time = "<<std::fixed<<std::setprecision(8)<<time
      <<", steps = "<<steps<<std::scientific<<std::setprecision(6)
      <<", T_range = ["<<d.temperatureMin<<", "<<d.temperatureMax<<"], rho_range = ["<<d.rhoMin<<", "<<d.rhoMax
      <<"], p_range = ["<<d.pressureMin<<", "<<d.pressureMax<<"], max_speed = "<<d.maxSpeed
      <<", temperature_rms_l2_error = "<<d.temperatureL2<<", density_rms_l2_error = "<<d.densityL2
      <<", state_drift_linf = "<<d.stateDrift<<", rhs_linf = "<<d.rhsLinf
      <<", bottom_heat_flux_outward = "<<d.bottomHeatOut/d.bottomArea<<", top_heat_flux_outward = "<<d.topHeatOut/d.topArea
      <<", heat_flux_balance = "<<d.bottomHeatOut+d.topHeatOut
      <<", mass_change = "<<d.mass-initial.mass<<", energy_change = "<<d.energy-initial.energy<<std::endl;
}

void writeProfile(const Config& c,int k,const ns::SteadyHeatConduction3D& exact,
    const OrthonormalLegendre3D& ref,const StaticLocalMesh3D& local,const Field3D& state,
    const ParabolicGradient3D& gradient,const MPIEnvironment& mpi) {
  const auto comm=mpi.communicator();
  const int n=ref.numNodes1D();
  std::vector<double> bins;
  mpiCollectiveTry(comm,"conduction profile preparation",[&] {
    if (8LL*k*n>std::numeric_limits<int>::max()) throw std::invalid_argument("Profile exceeds MPI count capacity.");
    bins.assign(static_cast<std::size_t>(8LL*k*n),0);
    const auto w=computeNavierStokesGradientVariables3D(exact.diffusion(),state);
    for (int e=0; e<state.numElements(); ++e) {
      const int cellY=(local.globalElement(e)/k)%k;
      for (int j=0; j<n; ++j) for (int z=0; z<n; ++z) for (int x=0; x<n; ++x) {
        const int q=ref.volumeNodeIndex(x,j,z),bin=8*(cellY*n+j);
        const double area=ref.weights1D()(x)*ref.weights1D()(z)/(4.0*k*k);
        const auto p=exact.equation().conservativeToPrimitive(ns::conductionNode3D(state,q,e));
        bins[bin]+=area;
        for (int v=0; v<5; ++v) bins[bin+1+v]+=area*p(v);
        bins[bin+6]+=area*w.var(4)(q,e);
        bins[bin+7]-=area*exact.diffusion().thermalConductivity()*gradient.dWdy().var(4)(q,e);
      }
    }
  });
#if DGSEM_USE_MPI
  MPI_Allreduce(MPI_IN_PLACE,bins.data(),static_cast<int>(bins.size()),MPI_DOUBLE,MPI_SUM,comm);
#endif
  mpiCollectiveTry(comm,"conduction profile output",[&] {
    if (!mpi.isRoot()) return;
    std::ofstream out(fs::path(c.output)/("steady_heat_conduction_p"+std::to_string(c.degree)+"_k"+std::to_string(k)+"_profile.csv"));
    if (!out) throw std::runtime_error("Cannot open conduction profile CSV.");
    out<<"cell_y,node_y,y,area,rho,u,v,w,pressure,temperature,heat_flux_y,exact_density,exact_temperature,exact_heat_flux_y\n"<<std::setprecision(17);
    for (int j=0; j<k; ++j) for (int a=0; a<n; ++a) {
      const int bin=8*(j*n+a);
      if (!(bins[bin]>0)) throw std::runtime_error("Empty transverse profile plane.");
      const double y=(j+.5*(ref.nodes1D()(a)+1))/k;
      out<<j<<','<<a<<','<<y<<','<<bins[bin];
      for (int v=1; v<8; ++v) out<<','<<bins[bin+v]/bins[bin];
      out<<','<<exact.density(y)<<','<<exact.temperature(y)<<','<<exact.heatFluxY()<<'\n';
    }
    out.flush(); if (!out) throw std::runtime_error("Conduction profile write failed.");
  });
}
void writeVtk(const Config& c,int k,const ns::SteadyHeatConduction3D& exact,
    const OrthonormalLegendre3D& ref,const StaticLocalMesh3D& local,const Field3D& state,
    const ParabolicGradient3D& gradient,const MPIEnvironment& mpi) {
  Field3D fields;
  mpiCollectiveTry(mpi.communicator(),"conduction VTK fields",[&] {
    fields=Field3D(9,ref.numNodes(),state.numElements());
    for (int e=0; e<state.numElements(); ++e) for (int q=0; q<ref.numNodes(); ++q) {
      const auto p=exact.equation().conservativeToPrimitive(ns::conductionNode3D(state,q,e));
      for (int v=0; v<5; ++v) fields.var(v)(q,e)=p(v);
      const double y=local.mesh().y()(q,e),t=p(4)/p(0);
      fields.var(5)(q,e)=t; fields.var(6)(q,e)=t-exact.temperature(y);
      fields.var(7)(q,e)=p(0)-exact.density(y);
      fields.var(8)(q,e)=-exact.diffusion().thermalConductivity()*gradient.dWdy().var(4)(q,e);
    }
  });
  VtuOutputOptions3D options; options.format=VtuDataFormat3D::kAppendedRaw;
  writeMPIFieldSolutionVtu3D(fs::path(c.output)/"vtk","steady_heat_conduction_p"+std::to_string(c.degree)+"_k"+std::to_string(k)+"_final",
      ref,local.mesh(),local,fields,{"density","velocity_x","velocity_y","velocity_z","pressure","temperature",
      "temperature_error","density_error","heat_flux_y"},c.endTime,options,mpi.communicator());
}

int run(const Config& c,const MPIEnvironment& mpi) {
  const auto comm=mpi.communicator();
  const ns::SteadyHeatConduction3D exact(c.gamma,c.mu,c.pr,c.pressure,c.bottom,c.top);
  auto rk=integrator(c);
  if (mpi.isRoot()) {
    std::cout<<"DGSEM 3D Navier-Stokes steady heat conduction MPI verification\n"
        <<"Equation     : full compressible NS, R=1, constant mu/kappa, NO source\n"
        <<"Domain       : [0,1]^3; bottom y=0, top y=1\nBoundary     : stationary no-slip/isothermal y walls; periodic x,z\n"
        <<"Exact state  : T=T_bottom+(T_top-T_bottom)*y; rho=p0/T; velocity=0; pressure=p0\n"
        <<"Initialization: exact equilibrium at solution LGL nodes; steady preservation, NOT relaxation from uniform T\n"
        <<"Geometry     : direct rank-local Cartesian hexahedra\nSurface flux : Rusanov\nVolume form  : "<<c.volume
        <<"\nViscous form : BR1\nIntegrator   : "<<rk->name()<<"\nMPI ranks    : "<<mpi.size()<<"\nDegree       : "<<c.degree<<"\nMesh sizes   : ";
    for (int k : c.meshes) std::cout<<k<<' ';
    std::cout<<"\nGamma/mu/Pr  : "<<c.gamma<<" / "<<c.mu<<" / "<<c.pr<<"\nkappa        : "<<exact.diffusion().thermalConductivity()
        <<"\np0 / T walls : "<<c.pressure<<" / "<<c.bottom<<", "<<c.top<<"\nExact q_y    : "<<exact.heatFluxY()
        <<" (physical heat: q=-kappa*grad(T))\nTime span    : [0, "<<std::fixed<<std::setprecision(8)<<c.endTime<<"]\n"<<std::defaultfloat
        <<"CFL / CFL_v  : "<<c.cfl<<" / "<<c.cflV<<"\nError norm   : nodal primitive T/rho interpolation, RMS L2 and pointwise Linf at analysis degree 2N+3\n"
        <<"Order output : interpolation orders above 1e-11*variable_scale only; reference N+1, no pass/fail\n"
        <<"Interpretation: linear T can be exact; density errors include initial interpolation, not solely evolution error\n"
        <<"VTK output   : "<<(c.vtk ? "optional final snapshot enabled" : "disabled")<<"\n";
  }
  std::ofstream summary,history;
  mpiCollectiveTry(comm,"conduction output initialization",[&] {
    if (!mpi.isRoot() || c.output.empty()) return;
    fs::create_directories(c.output);
    summary.open(fs::path(c.output)/"steady_heat_conduction_3d_mpi_summary.csv");
    history.open(fs::path(c.output)/"steady_heat_conduction_3d_mpi_history.csv");
    if (!summary || !history) throw std::runtime_error("Cannot open conduction summary/history CSV.");
    csvHeader(summary); csvHeader(history);
  });
  ns::ConductionDiagnostics3D previous;
  int previousK=0;
  for (int k : c.meshes) {
    if (mpi.isRoot()) std::cout<<"Starting degree "<<c.degree<<", Kx = "<<k<<", Ky = "<<k<<", Kz = "<<k<<std::endl;
    const auto start=std::chrono::steady_clock::now();
    const OrthonormalLegendre3D ref(c.degree);
    std::unique_ptr<StaticLocalMesh3D> local;
    mpiCollectiveTry(comm,"conduction rank-local mesh",[&] {
      if (1LL*k*k*k<mpi.size()) throw std::invalid_argument("More ranks than elements; reduce rank count.");
      const StaticElementPartition3D partition(k,k,k,mpi.rank(),mpi.size());
      local=std::make_unique<StaticLocalMesh3D>(buildStaticLocalCartesianMesh3D(
          0,1,0,1,0,1,k,k,k,ref,partition,{true,false,true}));
      if (!local->hasMesh()) throw std::invalid_argument("Empty MPI ranks are not supported.");
    });
    const MPIInterfaceExchangeCache3D exchange(*local,ref,comm);
    std::shared_ptr<DGHyperbolicParabolicOperator3D> spatial;
    std::shared_ptr<BR1ParabolicOperator3D> br1;
    Field3D initial;
    mpiCollectiveTry(comm,"conduction NS setup",[&] {
      auto hyperBC=std::make_shared<HyperbolicBoundaryRegistry3D>();
      auto viscousBC=std::make_shared<ParabolicBoundaryRegistry3D>();
      for (const char* name : {"bottom","top"}) hyperBC->registerBoundary(name,std::make_shared<SlipWallEulerBoundary3D>());
      viscousBC->registerBoundary("bottom",std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(c.bottom));
      viscousBC->registerBoundary("top",std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(c.top));
      std::shared_ptr<VolumeIntegral3D> volume=std::make_shared<StandardVolumeIntegral3D>();
      if (c.volume=="ranocha") volume=std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<EulerRanochaFlux3D>());
      DGSpatialOperator3D h(ref,local->meshPtr(),std::make_shared<EulerEquation3D>(c.gamma),std::make_shared<RusanovFlux3D>(),hyperBC,volume);
      br1=std::make_shared<BR1ParabolicOperator3D>(ref,*local,std::make_shared<CompressibleNavierStokesDiffusion3D>(exact.diffusion()),viscousBC);
      spatial=std::make_shared<DGHyperbolicParabolicOperator3D>(h,br1);
      initial=h.sample([&](double,double y,double) { return exact.conservative(y); });
    });
    DGHyperbolicParabolicSolver3D solver(*spatial,rk);
    auto state=initial;
    const auto first=ns::conductionDiagnostics3D(*spatial,*br1,state,initial,exact,0,*local,exchange);
    auto current=first;
    double time=0,dtH=0,dtV=0,dtMin=std::numeric_limits<double>::infinity(),dtMax=0;
    int steps=0;
    mpiCollectiveTry(comm,"conduction initial output",[&] {
      if (!mpi.isRoot()) return;
      printState("Initial",k,time,steps,first,first);
      if (history.is_open()) csvRow(history,"initial",c,mpi.size(),k,ref.numNodes(),time,steps,first,first,exact,nan,nan,nan,nan,nan,nan,0);
    });
    while (time<c.endTime) {
      if (steps>=c.maxSteps) throw std::runtime_error("Conduction reached --max-steps before t_end.");
      dtH=solver.estimateGlobalHyperbolicDt(state,c.cfl,comm);
      dtV=solver.estimateGlobalParabolicDt(state,c.cflV,comm);
      const double remaining=c.endTime-time,dt=std::min({dtH,dtV,remaining});
      solver.advanceOneStepWithMPIInterfaceFaces(state,time,dt,*local,exchange);
      time=dt>=remaining ? c.endTime : time+dt;
      ++steps; dtMin=std::min(dtMin,dt); dtMax=std::max(dtMax,dt);
      if (c.logInterval && steps%c.logInterval==0 && time<c.endTime) {
        current=ns::conductionDiagnostics3D(*spatial,*br1,state,initial,exact,time,*local,exchange);
        const double wall=mpiAllReduceMax(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count(),comm);
        mpiCollectiveTry(comm,"conduction progress output",[&] {
          if (!mpi.isRoot()) return;
          printState("Progress",k,time,steps,current,first);
          if (history.is_open()) csvRow(history,"progress",c,mpi.size(),k,ref.numNodes(),time,steps,current,first,exact,nan,nan,dtH,dtV,dtMin,dtMax,wall);
        });
      }
    }
    ParabolicGradient3D gradient;
    current=ns::conductionDiagnostics3D(*spatial,*br1,state,initial,exact,time,*local,exchange,&gradient);
    const double wall=mpiAllReduceMax(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count(),comm);
    const double ratio=previousK ? static_cast<double>(k)/previousK : 1;
    const double tOrder=previousK ? order(previous.temperatureL2,current.temperatureL2,ratio,std::max(c.bottom,c.top)) : nan;
    const double rOrder=previousK ? order(previous.densityL2,current.densityL2,ratio,c.pressure/std::min(c.bottom,c.top)) : nan;
    mpiCollectiveTry(comm,"conduction final output",[&] {
      if (!mpi.isRoot()) return;
      printState("Final",k,time,steps,current,first);
      std::cout<<"Degree "<<c.degree<<", MPI ranks = "<<mpi.size()<<", Kx = "<<k<<", Ky = "<<k<<", Kz = "<<k
          <<", time = "<<std::fixed<<std::setprecision(8)<<time<<std::scientific<<std::setprecision(8)
          <<", temperature_rms_l2_error = "<<current.temperatureL2<<", temperature_linf_error = "<<current.temperatureLinf
          <<", density_rms_l2_error = "<<current.densityL2<<", density_linf_error = "<<current.densityLinf
          <<", temperature_order = "<<orderText(tOrder)<<", density_order = "<<orderText(rOrder)
          <<", expected_interpolation_order = "<<c.degree+1<<", dofs = "<<5LL*ref.numNodes()*k*k*k<<", mesh_size = "<<1.0/k
          <<", initial_density_rms_l2_error = "<<first.densityL2
          <<", bottom_heat_flux_abs_error = "<<std::abs(current.bottomHeatOut/current.bottomArea+exact.heatFluxY())
          <<", top_heat_flux_abs_error = "<<std::abs(current.topHeatOut/current.topArea-exact.heatFluxY())
          <<", energy_rate_balance_error = "<<current.energyRate+current.bottomHeatOut+current.topHeatOut
          <<", dt_hyperbolic = "<<dtH<<", dt_parabolic = "<<dtV<<", wall_time = "<<std::fixed<<std::setprecision(3)<<wall<<" s\n"
          <<"  temperature RMS L2 = "<<std::scientific<<std::setprecision(8)<<current.temperatureL2<<", density RMS L2 = "<<current.densityL2
          <<", order(T) = "<<orderText(tOrder)<<", order(rho) = "<<orderText(rOrder)<<std::endl;
      if (summary.is_open()) {
        csvRow(summary,"final",c,mpi.size(),k,ref.numNodes(),time,steps,current,first,exact,tOrder,rOrder,dtH,dtV,dtMin,dtMax,wall);
        csvRow(history,"final",c,mpi.size(),k,ref.numNodes(),time,steps,current,first,exact,tOrder,rOrder,dtH,dtV,dtMin,dtMax,wall);
      }
    });
    if (c.profiles && !c.output.empty()) writeProfile(c,k,exact,ref,*local,state,gradient,mpi);
    if (c.vtk) writeVtk(c,k,exact,ref,*local,state,gradient,mpi);
    previous=current; previousK=k;
  }
  if (mpi.isRoot() && !c.output.empty()) std::cout<<"Output       : "<<c.output<<std::endl;
  return 0;
}
}  // namespace

int main(int argc,char** argv) {
  const MPIEnvironment mpi(argc,argv);
  try {
    if (argc==2 && std::string(argv[1])=="--help") {
      if (mpi.isRoot()) std::cout<<"Steady heat conduction: exact steady initialization; no source or automatic convergence decision.\n"
          <<"--degree=3 --meshes=10,20,40 --t-end=0.2 --gamma=1.4 --mu=0.01 --prandtl=0.72 --pressure=1\n"
          <<"--temperature-bottom=1 --temperature-top=2 --cfl=0.15 --cfl-parabolic=0.15\n"
          <<"--integrator=rk4|ssprk3|ck2n54 --volume-form=standard|ranocha --log-interval=100 --max-steps=1000000\n"
          <<"--output-dir=path (empty disables CSV) --profiles=true|false --vtk=false|true (final snapshot only)\n";
      return 0;
    }
    Config c;
    mpiCollectiveTry(mpi.communicator(),"conduction options",[&] { c=parse(argc,argv); });
    return run(c,mpi);
  } catch (const std::exception& error) {
    if (mpi.isRoot()) std::cerr<<"NS3D conduction error: "<<error.what()<<'\n';
    return 1;
  }
}
