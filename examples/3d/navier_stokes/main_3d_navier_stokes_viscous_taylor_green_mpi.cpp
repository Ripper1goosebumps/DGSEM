#include "viscous_taylor_green_3d.hpp"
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
struct Config {
  int degree=3,kx=32,ky=32,kz=32,logInterval=100,maxSteps=1000000,vtkInterval=0;
  double endTime=20,reynolds=1600,mach=.1,pr=.72,gamma=1.4,rho=1,speed=1,cfl=.15,cflV=.15;
  std::string integrator="ck2n54",volume="ranocha",surface="ranocha-rusanov";
  std::string output="docs/results/3d/navier_stokes/viscous_taylor_green_mpi";
  bool vtk=false,initialVtk=false,finalVtk=true;
  std::vector<double> vtkTimes;
  VtuOutputOptions3D vtkOptions;
  Config() { vtkOptions.format=VtuDataFormat3D::kAppendedRaw; }
};
int integer(const std::string& value) {
  std::size_t used=0; const int result=std::stoi(value,&used);
  if (used!=value.size()) throw std::invalid_argument("Invalid integer: "+value);
  return result;
}
double real(const std::string& value) {
  std::size_t used=0; const double result=std::stod(value,&used);
  if (used!=value.size() || !std::isfinite(result)) throw std::invalid_argument("Invalid finite number: "+value);
  return result;
}
bool boolean(const std::string& value) {
  if (value=="true") return true;
  if (value=="false") return false;
  throw std::invalid_argument("Boolean must be true or false.");
}
std::vector<std::string> list(const std::string& text) {
  if (text.empty() || text.back()==',') throw std::invalid_argument("Empty list entry.");
  std::vector<std::string> result; std::stringstream input(text); std::string token;
  while (std::getline(input,token,',')) {
    if (token.empty()) throw std::invalid_argument("Empty list entry.");
    result.push_back(token);
  }
  return result;
}
const std::vector<std::string>& fieldNames() {
  static const std::vector<std::string> names={"density","velocity_x","velocity_y","velocity_z","pressure","temperature","mach",
      "kinetic_energy_density","internal_energy_density","vorticity_x","vorticity_y","vorticity_z","vorticity_magnitude",
      "enstrophy_density","unweighted_enstrophy_density","velocity_divergence","viscous_dissipation_density",
      "pressure_dilatation","heat_flux_magnitude","q_criterion"};
  return names;
}
Config parse(int argc,char** argv) {
  Config c;
  for (int i=1; i<argc; ++i) {
    const std::string argument(argv[i]);
    if (argument=="--no-vtk") { c.vtk=false; continue; }
    if (argument=="--no-initial-vtk") { c.initialVtk=false; continue; }
    if (argument=="--no-final-vtk") { c.finalVtk=false; continue; }
    const auto equals=argument.find('=');
    const auto key=argument.substr(0,equals);
    if (equals==std::string::npos && (i+1>=argc || std::string(argv[i+1]).rfind("--",0)==0))
      throw std::invalid_argument("Missing option value: "+key);
    const std::string value=equals==std::string::npos ? argv[++i] : argument.substr(equals+1);
    if (key=="--degree") c.degree=integer(value);
    else if (key=="--elements") c.kx=c.ky=c.kz=integer(value);
    else if (key=="--elements-x") c.kx=integer(value);
    else if (key=="--elements-y") c.ky=integer(value);
    else if (key=="--elements-z") c.kz=integer(value);
    else if (key=="--t-end") c.endTime=real(value);
    else if (key=="--reynolds") c.reynolds=real(value);
    else if (key=="--mach") c.mach=real(value);
    else if (key=="--prandtl") c.pr=real(value);
    else if (key=="--gamma") c.gamma=real(value);
    else if (key=="--density") c.rho=real(value);
    else if (key=="--velocity") c.speed=real(value);
    else if (key=="--cfl") c.cfl=real(value);
    else if (key=="--cfl-parabolic") c.cflV=real(value);
    else if (key=="--integrator") c.integrator=value;
    else if (key=="--volume-form") c.volume=value;
    else if (key=="--surface-flux") c.surface=value;
    else if (key=="--output-dir") c.output=value;
    else if (key=="--log-interval") c.logInterval=integer(value);
    else if (key=="--max-steps") c.maxSteps=integer(value);
    else if (key=="--vtk") c.vtk=boolean(value);
    else if (key=="--initial-vtk") c.initialVtk=boolean(value);
    else if (key=="--final-vtk") c.finalVtk=boolean(value);
    else if (key=="--vtk-interval") c.vtkInterval=integer(value);
    else if (key=="--vtk-times") for (const auto& entry : list(value)) c.vtkTimes.push_back(real(entry));
    else if (key=="--vtk-subcells") c.vtkOptions.subcellsPerDirection=integer(value);
    else if (key=="--vtk-fields") c.vtkOptions.selectedVariables=value=="all" ? std::vector<std::string>{} : list(value);
    else if (key=="--vtk-format") {
      if (value=="binary") c.vtkOptions.format=VtuDataFormat3D::kAppendedRaw;
      else if (value=="ascii") c.vtkOptions.format=VtuDataFormat3D::kAscii;
      else throw std::invalid_argument("VTK format: binary or ascii.");
    } else if (key=="--vtk-compression") {
      if (value=="none") c.vtkOptions.compression=VtuCompression3D::kNone;
      else if (value=="zlib") c.vtkOptions.compression=VtuCompression3D::kZlib;
      else throw std::invalid_argument("VTK compression: none or zlib.");
    } else throw std::invalid_argument("Unknown viscous TGV option: "+key);
  }
  if (c.degree<1 || c.degree>12 || c.kx<1 || c.ky<1 || c.kz<1 ||
      static_cast<long long>(c.kx)*c.ky>std::numeric_limits<int>::max()/c.kz ||
      c.logInterval<0 || c.maxSteps<1 || c.vtkInterval<0 || c.vtkOptions.subcellsPerDirection<0 || c.vtkOptions.subcellsPerDirection>64)
    throw std::invalid_argument("Invalid degree, mesh dimensions or step/output limits.");
  for (double value : {c.endTime,c.cfl,c.cflV})
    if (!(value>0)) throw std::invalid_argument("Time and CFLs must be positive.");
  (void)ns::ViscousTaylorGreen3D(c.gamma,c.reynolds,c.pr,c.mach,c.rho,c.speed);
  if (c.integrator=="ck54") c.integrator="ck2n54";
  if (c.integrator!="rk4" && c.integrator!="ssprk3" && c.integrator!="ck2n54")
    throw std::invalid_argument("Integrator: rk4, ssprk3 or ck2n54.");
  if (c.volume!="ranocha" && c.volume!="standard") throw std::invalid_argument("Volume form: ranocha or standard.");
  if (c.surface!="ranocha-rusanov" && c.surface!="rusanov" && c.surface!="hllc")
    throw std::invalid_argument("Surface flux: ranocha-rusanov, rusanov or hllc.");
  double previous=0;
  for (double time : c.vtkTimes) {
    if (!(time>previous && time<c.endTime)) throw std::invalid_argument("VTK times must increase strictly inside (0,t_end); use initial/final-vtk for endpoints.");
    previous=time;
  }
  std::vector<std::string> seen;
  for (const auto& name : c.vtkOptions.selectedVariables) {
    if (std::find(fieldNames().begin(),fieldNames().end(),name)==fieldNames().end() || std::find(seen.begin(),seen.end(),name)!=seen.end())
      throw std::invalid_argument("Unknown or repeated VTK field: "+name);
    seen.push_back(name);
  }
  if (c.vtkOptions.compression==VtuCompression3D::kZlib &&
      (c.vtkOptions.format!=VtuDataFormat3D::kAppendedRaw || !vtuZlibCompressionAvailable3D()))
    throw std::invalid_argument("VTK zlib requires binary format and a zlib-enabled build.");
  if (c.vtk && c.output.empty()) throw std::invalid_argument("VTK requires a nonempty output directory.");
  return c;
}
std::shared_ptr<HyperbolicParabolicTimeIntegrator3D> integrator(const Config& c) {
  if (c.integrator=="rk4") return std::make_shared<RK4HyperbolicParabolicIntegrator3D>();
  if (c.integrator=="ssprk3") return std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>();
  return std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>();
}
std::shared_ptr<HyperbolicNumericalFlux3D> surfaceFlux(const Config& c) {
  if (c.surface=="rusanov") return std::make_shared<RusanovFlux3D>();
  if (c.surface=="hllc") return std::make_shared<HLLCFlux3D>();
  return std::make_shared<EulerRanochaRusanovFlux3D>();
}
void csvHeader(std::ostream& out) {
  out<<"sample,time,nondimensional_time,steps,degree,mpi_ranks,num_elements_x,num_elements_y,num_elements_z,dofs,mesh_size,domain_volume,"
      "kinetic_energy,kinetic_energy_mean,kinetic_energy_nondimensional,kinetic_energy_ratio,internal_energy_mean,"
      "enstrophy,enstrophy_mean,enstrophy_nondimensional,unweighted_enstrophy_mean,"
      "kinetic_energy_rate_mean,kinetic_energy_decay_rate_mean,kinetic_energy_decay_nondimensional,"
      "viscous_dissipation_mean,viscous_dissipation_nondimensional,pressure_dilatation_mean,"
      "numerical_dissipation_estimate_mean,total_energy_rate_mean,internal_energy_rate_mean,"
      "mass,momentum_x,momentum_y,momentum_z,total_energy,mass_change,mass_relative_change,"
      "momentum_x_change,momentum_y_change,momentum_z_change,energy_change,energy_relative_change,"
      "rho_min,rho_max,pressure_min,pressure_max,temperature_min,temperature_max,speed_max,mach_max,"
      "vorticity_max,divergence_rms,heat_flux_rms,dt,dt_hyperbolic,dt_parabolic,dt_min,dt_max,wall_time,"
      "reynolds,mach_parameter,mu,prandtl,kappa,gamma,reference_density,reference_velocity,reference_length,reference_pressure,"
      "integrator,volume_form,surface_flux\n";
}
void csvRow(std::ostream& out,const char* sample,const Config& c,int ranks,int nodes,double time,int steps,
    const ns::ViscousTGVDiagnostics3D& d,const ns::ViscousTGVDiagnostics3D& first,const ns::ViscousTaylorGreen3D& model,
    double dt,double dtH,double dtV,double dtMin,double dtMax,double wall) {
  out<<sample<<','<<std::setprecision(17)<<std::fixed<<time<<','<<time*c.speed<<std::defaultfloat
      <<','<<steps<<','<<c.degree<<','<<ranks<<','<<c.kx<<','<<c.ky<<','<<c.kz<<','<<5LL*nodes*c.kx*c.ky*c.kz
      <<','<<2*ns::viscousTGVPi3D/std::min({c.kx,c.ky,c.kz})<<','<<d.volume
      <<','<<d.kineticMean*d.volume<<','<<d.kineticMean<<','<<d.kineticMean/model.energyScale()<<','<<d.kineticMean/first.kineticMean
      <<','<<d.internalMean<<','<<d.enstrophyMean*d.volume<<','<<d.enstrophyMean<<','<<d.enstrophyMean/model.energyScale()<<','<<d.unweightedEnstrophyMean
      <<','<<d.kineticRateMean<<','<<-d.kineticRateMean<<','<<-d.kineticRateMean/model.rateScale()
      <<','<<d.dissipationMean<<','<<d.dissipationMean/model.rateScale()<<','<<d.pressureDilatationMean
      <<','<<d.numericalDissipationEstimateMean()<<','<<d.totalEnergyRateMean<<','<<d.totalEnergyRateMean-d.kineticRateMean;
  for (double value : d.totals) out<<','<<value;
  out<<','<<d.totals[0]-first.totals[0]<<','<<(d.totals[0]-first.totals[0])/first.totals[0];
  for (int v=1; v<4; ++v) out<<','<<d.totals[v]-first.totals[v];
  out<<','<<d.totals[4]-first.totals[4]<<','<<(d.totals[4]-first.totals[4])/first.totals[4]
      <<','<<d.rhoMin<<','<<d.rhoMax<<','<<d.pMin<<','<<d.pMax<<','<<d.temperatureMin<<','<<d.temperatureMax
      <<','<<d.speedMax<<','<<d.machMax<<','<<d.vorticityMax<<','<<d.divergenceRms<<','<<d.heatFluxRms
      <<','<<dt<<','<<dtH<<','<<dtV<<','<<dtMin<<','<<dtMax<<','<<std::fixed<<wall<<std::defaultfloat
      <<','<<c.reynolds<<','<<c.mach<<','<<model.diffusion().dynamicViscosity()<<','<<c.pr<<','<<model.diffusion().thermalConductivity()
      <<','<<c.gamma<<','<<c.rho<<','<<c.speed<<",1,"<<model.referencePressure()<<','<<c.integrator<<','<<c.volume<<','<<c.surface<<'\n';
  out.flush();
  if (!out) throw std::runtime_error("Failed to write viscous TGV CSV.");
}
void printState(const char* sample,double time,int steps,const ns::ViscousTGVDiagnostics3D& d,
    const ns::ViscousTGVDiagnostics3D& first,const Config& c,double dt,double dtH,double dtV,double wall) {
  std::cout<<sample<<": time = "<<std::fixed<<std::setprecision(10)<<time<<", t* = "<<time*c.speed
      <<", steps = "<<steps<<std::scientific<<std::setprecision(8)
      <<", kinetic_energy_mean = "<<d.kineticMean<<", K/K0 = "<<d.kineticMean/first.kineticMean
      <<", enstrophy_mean = "<<d.enstrophyMean<<", kinetic_decay_mean = "<<-d.kineticRateMean
      <<", viscous_dissipation_mean = "<<d.dissipationMean<<", pressure_dilatation_mean = "<<d.pressureDilatationMean
      <<", numerical_dissipation_estimate_mean = "<<d.numericalDissipationEstimateMean()
      <<", mass_change = "<<d.totals[0]-first.totals[0]<<", energy_change = "<<d.totals[4]-first.totals[4]
      <<", rho_range = ["<<d.rhoMin<<", "<<d.rhoMax<<"], pressure_range = ["<<d.pMin<<", "<<d.pMax
      <<"], temperature_range = ["<<d.temperatureMin<<", "<<d.temperatureMax<<"], Mach_max = "<<d.machMax
      <<", div_u_rms = "<<d.divergenceRms<<", dt = "<<dt<<", dt_hyperbolic = "<<dtH<<", dt_parabolic = "<<dtV
      <<", wall_time = "<<std::fixed<<std::setprecision(3)<<wall<<" s"<<std::endl;
}
void writeVtk(const Config& c,const ns::ViscousTaylorGreen3D& model,const OrthonormalLegendre3D& ref,
    const StaticLocalMesh3D& local,const Field3D& state,const ParabolicGradient3D& gradient,
    double time,int steps,MPI_Comm comm) {
  Field3D fields;
  mpiCollectiveTry(comm,"viscous TGV visualization fields",[&] {
    fields=Field3D(static_cast<int>(fieldNames().size()),ref.numNodes(),state.numElements());
    for (int e=0; e<state.numElements(); ++e) for (int q=0; q<ref.numNodes(); ++q) {
      const auto p=ns::viscousTGVPoint3D(model.diffusion(),ns::viscousTGVNode3D(state,q,e),
          ns::viscousTGVNode3D(gradient.dWdx(),q,e),ns::viscousTGVNode3D(gradient.dWdy(),q,e),ns::viscousTGVNode3D(gradient.dWdz(),q,e));
      const std::array<double,20> values={p.rho,p.velocity(0),p.velocity(1),p.velocity(2),p.pressure,p.temperature,p.mach,
          p.kinetic,p.internal,p.vorticity(0),p.vorticity(1),p.vorticity(2),p.vorticity.norm(),.5*p.rho*p.vorticity.squaredNorm(),
          .5*p.vorticity.squaredNorm(),p.divergence,p.dissipation,p.pressureDilatation,p.heatFluxMagnitude,p.qCriterion};
      for (int v=0; v<fields.numVars(); ++v) fields.var(v)(q,e)=values[v];
    }
  });
  std::ostringstream name;
  name<<"viscous_tgv_p"<<c.degree<<"_k"<<c.kx<<'x'<<c.ky<<'x'<<c.kz<<"_step"<<std::setw(8)<<std::setfill('0')<<steps;
  writeMPIFieldSolutionVtu3D(fs::path(c.output)/"vtk",name.str(),ref,local.mesh(),local,fields,fieldNames(),time,c.vtkOptions,comm);
}
int run(const Config& c,const MPIEnvironment& mpi) {
  const auto comm=mpi.communicator();
  const ns::ViscousTaylorGreen3D model(c.gamma,c.reynolds,c.pr,c.mach,c.rho,c.speed);
  auto rk=integrator(c);
  if (mpi.isRoot()) {
    std::cout<<"DGSEM 3D viscous Taylor-Green vortex MPI evolution\nEquation     : compressible Navier-Stokes, R=1, no source\n"
        <<"Domain       : [-pi,pi]^3; fully periodic\nGeometry     : direct rank-local Cartesian LGL hexahedra\n"
        <<"Degree       : "<<c.degree<<"\nMesh         : "<<c.kx<<" x "<<c.ky<<" x "<<c.kz<<"\nMPI ranks    : "<<mpi.size()
        <<"\nDOFs         : "<<5LL*(c.degree+1)*(c.degree+1)*(c.degree+1)*c.kx*c.ky*c.kz<<" (five conservative variables)"
        <<"\nMesh size    : "<<2*ns::viscousTGVPi3D/std::min({c.kx,c.ky,c.kz})<<" (largest directional cell edge)"
        <<"\nRe / Ma / Pr : "<<c.reynolds<<" / "<<c.mach<<" / "<<c.pr<<"\nGamma        : "<<c.gamma
        <<"\nReference    : rho0="<<c.rho<<", U0="<<c.speed<<", L0=1; p0=rho0*U0^2/(gamma*Ma^2)="<<model.referencePressure()
        <<"\nMu / kappa   : "<<model.diffusion().dynamicViscosity()<<" / "<<model.diffusion().thermalConductivity()
        <<"\nSurface flux : "<<c.surface<<"\nVolume form  : "<<c.volume<<"\nViscous form : BR1 with primitive gradients\nIntegrator   : "<<rk->name()
        <<"\nLimiter      : NoOp; no DG/FV blending or time-step retry\nTime span    : [0, "<<std::fixed<<std::setprecision(10)<<c.endTime
        <<"]\n"<<std::defaultfloat<<"CFL / CFL_v  : "<<c.cfl<<" / "<<c.cflV
        <<"\nDiagnostics  : LGL mass quadrature; kinetic/internal energy and DENSITY-WEIGHTED enstrophy, volume means\n"
        <<"Gradients    : numerical BR1 gradients including face lifts and MPI traces\n"
        <<"Kinetic rate : current FULL NS semidiscrete RHS; decay is NOT just physical viscous dissipation\n"
        <<"Rate budget  : Kdot = pressure_dilatation - viscous_dissipation - numerical_dissipation_estimate\n"
        <<"Interpretation: numerical estimate includes interface/quadrature/aliasing effects; may be negative\n"
        <<"Reference    : analytic integrals at t=0 only; NO general evolved exact solution or error convergence order\n"
        <<"Analytic t=0 : K_mean="<<model.initialKineticMean()<<", enstrophy_mean="<<model.initialEnstrophyMean()
        <<", viscous_dissipation_mean="<<model.initialDissipationMean()
        <<"\nVTK output   : "<<(c.vtk ? "enabled" : "disabled")<<"; initial="<<c.initialVtk<<", final="<<c.finalVtk
        <<", step interval="<<c.vtkInterval<<", scheduled interior times="<<c.vtkTimes.size()<<std::endl;
  }
  const auto start=std::chrono::steady_clock::now();
  const OrthonormalLegendre3D ref(c.degree);
  std::unique_ptr<StaticLocalMesh3D> local;
  mpiCollectiveTry(comm,"viscous TGV rank-local mesh",[&] {
    if (1LL*c.kx*c.ky*c.kz<mpi.size()) throw std::invalid_argument("More ranks than elements; reduce rank count.");
    const StaticElementPartition3D partition(c.kx,c.ky,c.kz,mpi.rank(),mpi.size());
    const double pi=ns::viscousTGVPi3D;
    local=std::make_unique<StaticLocalMesh3D>(buildStaticLocalCartesianMesh3D(-pi,pi,-pi,pi,-pi,pi,c.kx,c.ky,c.kz,ref,partition,{true,true,true}));
    if (!local->hasMesh()) throw std::invalid_argument("Empty MPI ranks are not supported.");
  });
  const MPIInterfaceExchangeCache3D exchange(*local,ref,comm);
  std::shared_ptr<BR1ParabolicOperator3D> br1;
  std::shared_ptr<DGHyperbolicParabolicOperator3D> spatial;
  Field3D state;
  mpiCollectiveTry(comm,"viscous TGV NS setup",[&] {
    std::shared_ptr<VolumeIntegral3D> volume=std::make_shared<StandardVolumeIntegral3D>();
    if (c.volume=="ranocha") volume=std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<EulerRanochaFlux3D>());
    DGSpatialOperator3D h(ref,local->meshPtr(),std::make_shared<EulerEquation3D>(model.equation()),surfaceFlux(c),
        std::make_shared<HyperbolicBoundaryRegistry3D>(),volume);
    br1=std::make_shared<BR1ParabolicOperator3D>(ref,*local,std::make_shared<CompressibleNavierStokesDiffusion3D>(model.diffusion()));
    spatial=std::make_shared<DGHyperbolicParabolicOperator3D>(h,br1);
    state=h.sample([&](double x,double y,double z) { return model.initialState({x,y,z}); });
  });
  DGHyperbolicParabolicSolver3D solver(*spatial,rk);
  std::ofstream history,summary;
  mpiCollectiveTry(comm,"viscous TGV CSV initialization",[&] {
    if (!mpi.isRoot() || c.output.empty()) return;
    fs::create_directories(c.output);
    history.open(fs::path(c.output)/"viscous_tgv_3d_mpi_history.csv");
    summary.open(fs::path(c.output)/"viscous_tgv_3d_mpi_summary.csv");
    if (!history || !summary) throw std::runtime_error("Cannot open viscous TGV CSV.");
    csvHeader(history); csvHeader(summary);
  });
  ParabolicGradient3D gradient;
  const auto first=ns::analyzeViscousTGV3D(*spatial,*br1,state,0,*local,exchange,c.vtk && c.initialVtk ? &gradient : nullptr);
  double time=0,dt=0,dtH=solver.estimateGlobalHyperbolicDt(state,c.cfl,comm),dtV=solver.estimateGlobalParabolicDt(state,c.cflV,comm),dtMin=0,dtMax=0;
  int steps=0;
  auto output=[&](const char* sample,const ns::ViscousTGVDiagnostics3D& d,bool final) {
    const double wall=mpiAllReduceMax(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count(),comm);
    mpiCollectiveTry(comm,"viscous TGV history output",[&] {
      if (!mpi.isRoot()) return;
      printState(final ? "Final" : (steps ? "Progress" : "Initial"),time,steps,d,first,c,dt,dtH,dtV,wall);
      if (history.is_open()) csvRow(history,sample,c,mpi.size(),ref.numNodes(),time,steps,d,first,model,dt,dtH,dtV,dtMin,dtMax,wall);
      if (final && summary.is_open()) csvRow(summary,"final",c,mpi.size(),ref.numNodes(),time,steps,d,first,model,dt,dtH,dtV,dtMin,dtMax,wall);
    });
  };
  output("initial",first,false);
  if (c.vtk && c.initialVtk) writeVtk(c,model,ref,*local,state,gradient,0,0,comm);
  gradient=ParabolicGradient3D();
  std::size_t nextVtk=0;
  while (time<c.endTime) {
    if (steps>=c.maxSteps) throw std::runtime_error("Viscous TGV reached --max-steps before t_end.");
    dtH=solver.estimateGlobalHyperbolicDt(state,c.cfl,comm); dtV=solver.estimateGlobalParabolicDt(state,c.cflV,comm);
    const double target=c.vtk && nextVtk<c.vtkTimes.size() ? c.vtkTimes[nextVtk] : c.endTime;
    dt=std::min({dtH,dtV,target-time});
    if (!std::isfinite(dt) || !(dt>0) || !(time+dt>time)) throw std::runtime_error("Invalid viscous TGV time step.");
    solver.advanceOneStepWithMPIInterfaceFaces(state,time,dt,*local,exchange);
    time=dt>=target-time ? target : time+dt;
    ++steps; dtMin=steps==1 ? dt : std::min(dtMin,dt); dtMax=std::max(dtMax,dt);
    const bool final=time==c.endTime;
    const bool timed=c.vtk && nextVtk<c.vtkTimes.size() && time==c.vtkTimes[nextVtk];
    if (timed) ++nextVtk;
    const bool snapshot=c.vtk && (final ? c.finalVtk : (timed || (c.vtkInterval && steps%c.vtkInterval==0)));
    if (final || snapshot || (c.logInterval && steps%c.logInterval==0)) {
      const auto d=ns::analyzeViscousTGV3D(*spatial,*br1,state,time,*local,exchange,snapshot ? &gradient : nullptr);
      output(final ? "final" : "progress",d,final);
      if (snapshot) writeVtk(c,model,ref,*local,state,gradient,time,steps,comm);
      gradient=ParabolicGradient3D();
    }
  }
  if (mpi.isRoot() && !c.output.empty()) std::cout<<"Output       : "<<c.output<<std::endl;
  return 0;
}
}  // namespace

int main(int argc,char** argv) {
  const MPIEnvironment mpi(argc,argv);
  try {
    if (argc==2 && std::string(argv[1])=="--help") {
      if (mpi.isRoot()) std::cout<<"3D viscous TGV MPI: nonlinear NS evolution, no analytic time-dependent error/order. Options accept = or a space.\n"
          <<"--degree=3 --elements=32 [--elements-x=32 --elements-y=32 --elements-z=32] --t-end=20\n"
          <<"--reynolds=1600 --mach=0.1 --prandtl=0.72 --gamma=1.4 --density=1 --velocity=1\n"
          <<"--cfl=0.15 --cfl-parabolic=0.15 --integrator=ck2n54|rk4|ssprk3\n"
          <<"--volume-form=ranocha|standard --surface-flux=ranocha-rusanov|rusanov|hllc\n"
          <<"--log-interval=100 --max-steps=1000000 --output-dir=path (empty disables CSV)\n"
          <<"--vtk=false --initial-vtk=false --final-vtk=true --vtk-interval=0 --vtk-times=5,10,15\n"
          <<"--vtk-format=binary|ascii --vtk-compression=none|zlib --vtk-subcells=0 --vtk-fields=all|density,q_criterion,...\n"
          <<"VTK times are interior physical times, not nondimensional times; endpoints have separate switches.\n";
      return 0;
    }
    Config c;
    mpiCollectiveTry(mpi.communicator(),"viscous TGV options",[&] { c=parse(argc,argv); });
    return run(c,mpi);
  } catch (const std::exception& error) {
    if (mpi.isRoot()) std::cerr<<"NS3D viscous TGV error: "<<error.what()<<'\n';
    return 1;
  }
}
