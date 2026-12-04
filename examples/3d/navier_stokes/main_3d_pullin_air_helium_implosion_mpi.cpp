#include "pullin_air_helium_implosion_output_3d.hpp"
#include <chrono>
#include <iostream>
#include <map>

namespace {
using namespace dgsem;
namespace pullin=dgsem::examples::pullin_implosion;
namespace fs=std::filesystem;
struct Config {
  pullin::Parameters physical;
  int degree=3,elements=32,logInterval=50,maxSteps=1000000,polar=128,azimuthal=256,rayPoints=513;
  double cfl=.08,cflV=.1,repair=1e-7,csvInterval=.000001,vtkInterval=.00001;
  bool vtk=true,vtkInitial=true,vtkSnapshots=true,fullFV=false,initialOnly=false;
  std::string output="docs/results/3d/navier_stokes/pullin_air_helium_implosion_mpi";
  VtuOutputOptions3D vtkOptions;HyperbolicParabolicStepRetryOptions3D retry;
  Config(){vtkOptions.format=VtuDataFormat3D::kAppendedRaw;}
};
int integer(const std::string& value) {
  std::size_t used=0;const int n=std::stoi(value,&used);
  if(used!=value.size())throw std::invalid_argument("Expected integer: "+value);return n;
}
double real(const std::string& value) {
  std::size_t used=0;const double n=std::stod(value,&used);
  if(used!=value.size() || !std::isfinite(n))throw std::invalid_argument("Expected finite number: "+value);return n;
}
bool boolean(const std::string& value) {
  if(value=="true")return true;if(value=="false")return false;throw std::invalid_argument("Expected true/false: "+value);
}
Config parse(int argc,char** argv) {
  Config c;std::map<std::string,std::string> args;
  for(int i=1;i<argc;++i) {
    const std::string a(argv[i]);const auto split=a.find('=');
    if(a.rfind("--",0)!=0 || split==std::string::npos || !args.emplace(a.substr(2,split-2),a.substr(split+1)).second)
      throw std::invalid_argument("Use each --key=value once: "+a);
  }
  for(const auto& [key,value]:args) {
    if(key=="degree")c.degree=integer(value);
    else if(key=="elements")c.elements=integer(value);
    else if(key=="bubble-radius")c.physical.radius=real(value);
    else if(key=="shock-radius-ratio")c.physical.shockRatio=real(value);
    else if(key=="half-width")c.physical.halfWidth=real(value);
    else if(key=="background")c.physical.background=value;
    else if(key=="background-intervals")c.physical.backgroundOptions.intervals=integer(value);
    else if(key=="background-table-intervals")c.physical.backgroundOptions.tableIntervals=integer(value);
    else if(key=="background-time-intervals")c.physical.backgroundOptions.timeIntervals=integer(value);
    else if(key=="background-launch-mach")c.physical.backgroundOptions.launchMach=real(value);
    else if(key=="background-xi-max")c.physical.backgroundOptions.maximumXi=real(value);
    else if(key=="background-cfl")c.physical.backgroundOptions.cfl=real(value);
    else if(key=="impact-mach")c.physical.impactMach=real(value);
    else if(key=="pressure")c.physical.pressure=real(value);
    else if(key=="temperature")c.physical.temperature=real(value);
    else if(key=="gamma-air")c.physical.gammaAir=real(value);
    else if(key=="gamma-helium")c.physical.gammaHelium=real(value);
    else if(key=="molar-mass-air")c.physical.molarAir=real(value);
    else if(key=="molar-mass-helium")c.physical.molarHelium=real(value);
    else if(key=="transport")c.physical.transport=value;
    else if(key=="t-end")c.physical.endTime=real(value);
    else if(key=="interface-perturbation")c.physical.perturbation=boolean(value);
    else if(key=="perturbation-degree")c.physical.dominantDegree=integer(value);
    else if(key=="perturbation-amplitude")c.physical.relativeAmplitude=real(value);
    else if(key=="perturbation-seed")c.physical.seed=integer(value);
    else if(key=="interface-thickness-ratio")c.physical.thicknessRatio=real(value);
    else if(key=="projection-depth")c.physical.projectionDepth=integer(value);
    else if(key=="perturbation-normalization")c.physical.normalization=value;
    else if(key=="initialization")c.physical.initialization=value;
    else if(key=="initial-only")c.initialOnly=boolean(value);
    else if(key=="mode") {if(value!="hybrid" && value!="full-fv")throw std::invalid_argument("mode: hybrid or full-fv.");c.fullFV=value=="full-fv";}
    else if(key=="cfl")c.cfl=real(value);
    else if(key=="cfl-parabolic")c.cflV=real(value);
    else if(key=="species-mean-repair-tol")c.repair=real(value);
    else if(key=="retry-attempts")c.retry.maximumAttempts=integer(value);
    else if(key=="retry-factor")c.retry.reductionFactor=real(value);
    else if(key=="minimum-dt")c.retry.minimumTimeStep=real(value);
    else if(key=="log-interval")c.logInterval=integer(value);
    else if(key=="max-steps")c.maxSteps=integer(value);
    else if(key=="angular-polar")c.polar=integer(value);
    else if(key=="angular-azimuthal")c.azimuthal=integer(value);
    else if(key=="ray-points")c.rayPoints=integer(value);
    else if(key=="csv-interval")c.csvInterval=real(value);
    else if(key=="vtk-interval")c.vtkInterval=real(value);
    else if(key=="vtk")c.vtk=boolean(value);
    else if(key=="vtk-initial")c.vtkInitial=boolean(value);
    else if(key=="vtk-snapshots")c.vtkSnapshots=boolean(value);
    else if(key=="vtk-subcells")c.vtkOptions.subcellsPerDirection=integer(value);
    else if(key=="vtk-compression") {
      if(value!="none" && value!="zlib")throw std::invalid_argument("VTK compression: none or zlib.");
      c.vtkOptions.compression=value=="zlib"?VtuCompression3D::kZlib:VtuCompression3D::kNone;
    }
    else if(key=="output-dir")c.output=value;
    else throw std::invalid_argument("Unknown independent Pullin option: --"+key);
  }
  if(c.initialOnly)c.physical.endTime=0;
  c.physical.validate();
  if(c.degree<1 || c.degree>12 || c.elements<2 || c.elements>1024 || c.cfl<=0 || c.cfl>1 || c.cflV<=0 || c.cflV>1 ||
      c.repair<0 || c.repair>1e-3 || c.logInterval<0 || c.maxSteps<1 || c.polar<2 || c.polar>512 ||
      c.azimuthal<4 || c.azimuthal>1024 || c.rayPoints<17 || c.rayPoints>16385 ||
      c.csvInterval<0 || c.vtkInterval<0 || c.output.empty() || c.vtkOptions.subcellsPerDirection<0 ||
      c.retry.maximumAttempts<1 || c.retry.reductionFactor<=0 || c.retry.reductionFactor>=1 || c.retry.minimumTimeStep<=0)
    throw std::invalid_argument("Invalid Pullin mesh, sampling, CFL, retry or output setting.");
  for(double interval:{c.csvInterval,c.vtkInterval})if(interval>0 && c.physical.endTime/interval>10000)
    throw std::invalid_argument("More than 10000 requested output intervals.");
  if(!c.vtk)c.vtkInitial=c.vtkSnapshots=false;
  if(c.vtk && c.vtkOptions.compression==VtuCompression3D::kZlib && !vtuZlibCompressionAvailable3D())
    throw std::invalid_argument("VTK zlib unavailable in this build; use vtk-compression=none.");
  return c;
}

std::string description(const Config& c,const pullin::Problem& problem,const MPIEnvironment& mpi) {
  const auto& p=problem.parameters();const auto air=problem.mixture(0),he=problem.mixture(1);const auto& e=problem.equation();
  const auto initialBackground=pullin::backgroundRange(problem,0),finalBackground=pullin::backgroundRange(problem,p.endTime);
  std::ostringstream out;out<<std::setprecision(12)
    <<"DGSEM 3D Pullin-inspired air-helium implosion MPI\n"
    <<"Case         : independent Cartesian initial-boundary-value problem; no old implosion data\n"
    <<"Paper        : Lombardini, Pullin & Meiron, JFM 748 (2014), 85-112; DOI 10.1017/jfm.2014.161\n"
    <<"Background   : "<<p.background<<"; "<<(p.background=="ponchaut"?
      "Ponchaut et al., JFM 560 (2006), 103-122; DOI 10.1017/S0022112006000590":
      "Chisnell, JFM 354 (1998), 357-375; DOI 10.1017/S0022112097007775")<<"\n"
    <<"Approximation: "<<(p.background=="ponchaut"?
      "finite-strength inviscid characteristics + exact finite-Mach RH at every preparation RK stage; weak-acoustic startup":
      "legacy strong-shock normalized shapes + finite-Mach RH scaling, weak-shock thermodynamics unvalidated")<<"\n"
    <<"Data input   : none; background and harmonics generated independently at startup; no exact NS reference\n"
    <<"Equation     : seven-variable pressure equilibrium; theta independently advected, never reset\n"
    <<"Transport    : "<<p.transport<<"; no explicit LES subgrid model\n"
    <<"Geometry     : full Cartesian cube [-"<<p.halfWidth<<", "<<p.halfWidth<<"]^3 m; fluid center, no inner wall\n"
    <<"Bubble       : nominal R0="<<p.radius<<" m; He inside, air outside; mass-fraction tanh interface\n"
    <<"Gas gamma/R  : air="<<p.gammaAir<<'/'<<p.gasAir()<<", He="<<p.gammaHelium<<'/'<<p.gasHelium()<<"\n"
    <<"Initial p/T  : "<<p.pressure<<" Pa / "<<p.temperature<<" K; rho_air="<<e.density(air)<<", rho_He="<<e.density(he)<<"\n"
    <<"Atwood       : "<<(e.density(he)-e.density(air))/(e.density(he)+e.density(air))<<" (inner minus outer)\n"
    <<"Initial shock: radius="<<p.radius*p.shockRatio<<" m; Mach="<<problem.initialMach()<<"; speed="<<problem.backgroundSpeed(0)<<" m/s\n"
    <<"Nominal Mach : "<<p.impactMach<<" at background R=R0; actual shock Mach is diagnosed separately\n"
    <<"Nominal impact [s]: "<<pullin::decimal(problem.nominalImpactTime())<<"\n"
    <<"Time span [s]: [0.0, "<<pullin::decimal(p.endTime)<<"]; incoming background only, no reflected-background extension\n"
    <<"Background initial T range [K]: ["<<initialBackground.temperatureMinimum<<", "<<initialBackground.temperatureMaximum<<"]\n"
    <<"Background final T range [K]: ["<<finalBackground.temperatureMinimum<<", "<<finalBackground.temperatureMaximum<<"]\n"
    <<"Background entropy indicator min (initial/final): "<<initialBackground.entropyMinimum<<" / "<<finalBackground.entropyMinimum
    <<"; indicator=(p/p0)/(rho/rho0)^gamma; values below 1 flag an entropy/history inconsistency\n"
    <<"Perturbation : "<<p.perturbation<<"; R=R0-a0*abs(f), l0="<<p.dominantDegree<<", sigma="<<problem.interface().sigma()
    <<", band="<<problem.interface().lowDegree()<<".."<<problem.interface().highDegree()<<", a0/R0="<<p.relativeAmplitude<<", seed="<<p.seed<<"\n"
    <<"Harmonics    : stored in orthonormal real basis, integral(Y_lm^2)=1; characteristic amplitude is NOT angular RMS\n"
    <<"Field RMS    : "<<std::sqrt(problem.interface().fieldVariance())<<" before abs, under the stated harmonic normalization\n"
    <<"Normalization: "<<p.normalization<<"; paper unit-power harmonics converted by sqrt(4*pi); legacy-integral reproduces former smaller amplitude\n"
    <<"Interface L  : "<<p.thicknessRatio*p.radius<<" m; primary contour Y_He=0.5 (mass fraction)\n"
    <<"Projection   : "<<p.initialization<<"; independent convex quadrature depth="<<p.projectionDepth<<"; terminal 2x2x2 points; bounded mole-fraction fit in unshocked cells\n"
    <<"Contour      : element-local tensor-product DG polynomial; Y_He=0.5; bracketed roots; outermost intersection\n"
    <<"Ray profiles : convex LGL-subcell trilinear conservative-state interpolation (separate from DG contours)\n"
    <<"Initial only : "<<c.initialOnly<<"; initial equilibrium/integral/geometry audit exported\n"
    <<"Boundary     : generated radial characteristic farfield + paired BR1, at every RK-stage time, all six faces\n"
    <<"Volume       : pressure-equilibrium split, "<<(c.fullFV?"full-fv":"HG DG/FV")<<"; first-order FV, HLLC, MPI alpha smoothing\n"
    <<"Integrator   : SSPRK3, stage positivity and full-step retry; CFL h/p="<<c.cfl<<'/'<<c.cflV<<"\n"
    <<"Mean repair  : "<<c.repair<<"; repair mass recorded\n"
    <<"Degree       : "<<c.degree<<"\nMPI ranks    : "<<mpi.size()<<"\nMesh         : "<<c.elements<<" x "<<c.elements<<" x "<<c.elements
    <<"\nDOFs         : "<<7LL*(c.degree+1)*(c.degree+1)*(c.degree+1)*c.elements*c.elements*c.elements
    <<"\nMesh size    : "<<2*p.halfWidth/c.elements<<" m\n"
    <<"Angular grid : "<<c.polar<<" x "<<c.azimuthal<<"; outermost Y=0.5 crossing in the inscribed sphere\n"
    <<"Wave proxies : 26-ray pressure/velocity gradients; measured Mach uses temporal secants, not an exact front tracker\n"
    <<"Core pressure: nodal quadrature within R0/4; absent core nodes yield NaN\n"
    <<"CSV interval [s]: "<<pullin::decimal(c.csvInterval)<<"; initial/final included\n"
    <<"VTK          : "<<c.vtk<<"; initial="<<c.vtkInitial<<"; intermediates="<<c.vtkSnapshots<<"; interval [s]="<<pullin::decimal(c.vtkInterval)<<"; final included\n"
    <<"Spectra      : radius powers through degree 2*l0, at VTK schedule even if VTK disabled; initial/final included\n"
    <<"Budgets      : instantaneous integral(RHS)+outward numerical flux for six conservative variables\n"
    <<"Validation   : observational diagnostics, no exact-reference error, order test or automatic pass/fail\n"
    <<"Resolution   : coarse mesh may not resolve l0=40 or the paper interface thickness\n"
    <<"Restart/AMR  : none\n";
  if(p.background=="ponchaut") {
    const auto& b=problem.finiteBackground();const auto& o=b.options();
    out<<"Preparation  : rank 0 only, compact in-memory MPI broadcast; log-x characteristic intervals="<<o.intervals
      <<", launch Mach="<<o.launchMach<<", xi_max="<<o.maximumXi<<", CFL="<<o.cfl<<", steps="<<b.preparationSteps()<<"\n"
      <<"Interpolation: "<<o.tableIntervals<<" radial intervals; "<<b.frameCount()<<" time frames; cubic log p/u and linear entropy interpolation, no thermodynamic clipping\n"
      <<"Weak-scale diagnostic tau_w/tau: "<<b.weakTimeRatio()<<" (Ponchaut Table 1 at gamma=1.4: 2.727; diagnostic, not a fitted input)\n"
      <<"Validation scope: numerical finite-strength background; weak-start and table refinement still matter; not a verbatim reproduction of the paper's algorithm\n";
  } else out<<"Chisnell n   : "<<problem.profile().exponent()<<"; matching residual="<<problem.profile().matchingResidual()
      <<"\nBackground focus [s]: "<<pullin::decimal(problem.focusTime())<<"\n";
  return out.str();
}

void writePvd(const fs::path& directory,const std::vector<std::pair<double,std::string>>& entries) {
  std::ofstream out(directory/"pullin_air_helium_implosion.pvd");
  out<<"<?xml version=\"1.0\"?>\n<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n<Collection>\n";
  for(const auto& [time,name]:entries)out<<"<DataSet timestep=\""<<pullin::decimal(time)<<"\" group=\"\" part=\"0\" file=\""<<name<<".pvtu\"/>\n";
  out<<"</Collection>\n</VTKFile>\n";out.close();if(!out)throw std::runtime_error("Cannot write Pullin PVD collection.");
}
int run(const Config& c,const MPIEnvironment& mpi) {
  const auto comm=mpi.communicator();std::shared_ptr<pullin::Problem> problem;
  if(mpi.isRoot())std::cout<<"Preparing independent "<<c.physical.background<<" background...\n"<<std::flush;
  const auto background=pullin::prepareBackgroundWithMPI(c.physical,mpi);
  mpiCollectiveTry(comm,"independent background and Pullin interface",[&]{problem=std::make_shared<pullin::Problem>(c.physical,background);});
  const auto& p=problem->parameters();const OrthonormalLegendre3D ref(c.degree);std::unique_ptr<StaticLocalMesh3D> local;
  mpiCollectiveTry(comm,"Pullin local Cartesian mesh",[&] {
    if(1LL*c.elements*c.elements*c.elements<mpi.size())throw std::invalid_argument("More MPI ranks than elements.");
    local=std::make_unique<StaticLocalMesh3D>(buildStaticLocalCartesianMesh3D(-p.halfWidth,p.halfWidth,-p.halfWidth,p.halfWidth,-p.halfWidth,p.halfWidth,
        c.elements,c.elements,c.elements,ref,StaticElementPartition3D(c.elements,c.elements,c.elements,mpi.rank(),mpi.size())));
  });
  const MPIInterfaceExchangeCache3D exchange(*local,ref,comm);pullin::System system;Field3D u;pullin::InitializationAudit initialization;
  mpiCollectiveTry(comm,"Pullin independent initialization",[&] {
    system=pullin::makeSystem(ref,*local,problem,c.fullFV);u=pullin::sampleInitial(*problem,ref,local->mesh(),&initialization);
  });
  auto hook=std::make_shared<PressureEquilibriumPositivityHook3D>(0,1e-12,1e-12,1e-12,c.repair);hook->applyWithMPI(*system.hyperbolic,u,comm);
  std::unique_ptr<DGSolver3D> inviscid;std::unique_ptr<DGHyperbolicParabolicSolver3D> viscous;
  if(system.coupled)viscous=std::make_unique<DGHyperbolicParabolicSolver3D>(*system.coupled,std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>(),hook);
  else inviscid=std::make_unique<DGSolver3D>(*system.hyperbolic,std::make_shared<SSPRK3Integrator3D>(),hook);
  std::unique_ptr<pullin::InterfaceRays> rays;
  mpiCollectiveTry(comm,"Pullin distributed angular ray geometry",[&]{rays=std::make_unique<pullin::InterfaceRays>(p.halfWidth,c.elements,*local,c.polar,c.azimuthal);});
  const fs::path directory(c.output);std::ofstream history,manifest;std::vector<std::pair<double,std::string>> pvd;
  mpiCollectiveTry(comm,"Pullin output setup",[&] {
    if(!mpi.isRoot())return;fs::create_directories(directory);
    std::ofstream params(directory/"run_parameters.txt");params<<description(c,*problem,mpi);params.close();if(!params)throw std::runtime_error("Pullin parameters write failed.");
    std::cout<<description(c,*problem,mpi)<<"Starting degree "<<c.degree<<", Kx = "<<c.elements<<", Ky = "<<c.elements<<", Kz = "<<c.elements<<'\n'<<std::flush;
    pullin::writeGeometry(directory,*problem,*rays);
    history.open(directory/"pullin_air_helium_implosion_3d_mpi_history.csv");manifest.open(directory/"samples.csv");
    if(!history || !manifest)throw std::runtime_error("Cannot create Pullin history/manifest.");
    history<<"sample,time,time_since_nominal_impact,steps,degree,mpi_ranks,num_elements_x,num_elements_y,num_elements_z,dofs,mesh_size,dt,rejected_attempts,background_radius,background_mach,air_compression_radius_proxy,air_valid_rays,measured_air_front_mach_secant,helium_compression_radius_proxy,helium_valid_rays,outward_compression_radius_proxy,outward_valid_rays,interface_mean_radius,interface_rms,interface_min,interface_max,interface_valid_rays,interface_valid_weight";
    for(const auto& name:pullin::plotNames)history<<','<<name<<"_min,"<<name<<"_max";
    history<<",closure_rms,alpha_mean,active_fraction,helium_center_x,helium_center_y,helium_center_z,helium_mole_volume,core_pressure_mean,core_quadrature_volume";
    for(const char* prefix:{"integral","change","rate","outward_flux","rate_balance"})
      for(const char* variable:{"momentum_x","momentum_y","momentum_z","energy","mass_air","mass_helium"})history<<','<<prefix<<'_'<<variable;
    history<<",positivity_limited,positivity_failed,species_mean_repaired,species_mass_redistributed,hllc_fallbacks,hot_x,hot_y,hot_z,wall_time\n";
    manifest<<"index,sample,time,stem,csv_written,vtk_written,spectrum_written\n";
  });
  // Union of exact target times. Integer multiples avoid accumulating time drift.
  std::map<double,int> events;
  const double eventTolerance=64*std::numeric_limits<double>::epsilon()*std::max(p.endTime,1e-12);
  const auto addEvent=[&](double t,int flag) {
    auto hi=events.lower_bound(t);
    if(hi!=events.end() && std::abs(hi->first-t)<=eventTolerance){hi->second|=flag;return;}
    if(hi!=events.begin()) {auto lo=std::prev(hi);if(std::abs(lo->first-t)<=eventTolerance){lo->second|=flag;return;}}
    events[t]|=flag;
  };
  for(const auto& setting:std::array<std::pair<double,int>,2>{{{c.csvInterval,1},{c.vtkInterval,2}}})
    if(setting.first>0)for(int i=1;i*setting.first<p.endTime-eventTolerance;++i)addEvent(i*setting.first,setting.second);
  if(p.endTime>0)events[p.endTime]|=3;
  const auto start=std::chrono::steady_clock::now();double time=0,dt=0,previousAir=0,previousAirTime=0;
  bool havePreviousAir=false;int steps=0,snapshotIndex=0;long long rejected=0;pullin::Budget initial=pullin::Budget::Zero();
  const auto report=[&](const char* sample,bool csv,bool vtkSlot,bool initialSample,bool finalSample) {
    const auto alpha=pullin::blending(system,u,*local,exchange);
    const auto gradient=system.br1->computeGradientWithMPIInterfaceFaces(u,time,*local,exchange);
    const auto d=pullin::analyze(*problem,system,u,time,gradient,alpha,*local,exchange);
    const auto radii=rays->radii(u,ref,comm);const auto shape=pullin::interfaceStatistics(*rays,radii);
    if(initialSample)pullin::writeInitializationAudit(directory,*problem,u,ref,local->mesh(),initialization,*rays,radii,mpi);
    const auto profiles=pullin::radialProfiles(*problem,u,alpha,ref,*local,c.elements,c.rayPoints,comm);
    const auto wave=pullin::waves(*problem,profiles,c.rayPoints);
    double measured=std::numeric_limits<double>::quiet_NaN();
    if(wave.airRays>0) {
      if(havePreviousAir && time>previousAirTime)measured=-(wave.airRadius-previousAir)/(time-previousAirTime)/std::sqrt(p.gammaAir*p.gasAir()*p.temperature);
      previousAir=wave.airRadius;previousAirTime=time;havePreviousAir=true;
    } else havePreviousAir=false;
    if(initialSample)initial=d.integral;const pullin::Budget change=d.integral-initial,balance=d.rate+d.outward;
    const auto limits=hook->globalCumulativeStatistics(comm);
    const auto fallbacks=mpiAllReduceSum(system.flux->fallbackCount(),comm);
    const double wall=mpiAllReduceMax(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count(),comm);
    const bool spectrum=vtkSlot || initialSample || finalSample;
    const bool saveVtk=c.vtk && (initialSample?c.vtkInitial:finalSample || (vtkSlot && c.vtkSnapshots));
    const bool saveCsv=csv || spectrum;std::ostringstream name;name<<"pullin_"<<std::setw(4)<<std::setfill('0')<<snapshotIndex;
    const std::string stem=name.str();
    mpiCollectiveTry(comm,"Pullin history and small CSV output",[&] {
      if(!mpi.isRoot())return;
      std::cout<<sample<<": time = "<<pullin::decimal(time)<<", steps = "<<steps<<std::scientific<<std::setprecision(6)
          <<", bg_Mach = "<<problem->backgroundMach(time)<<", measured_air_Mach_secant = "<<measured
          <<", air_front_proxy = "<<wave.airRadius<<", He_front_proxy = "<<wave.heliumRadius<<", outward_front_proxy = "<<wave.outwardRadius
          <<", interface_radius = "<<shape.mean<<", interface_rms = "<<shape.rms<<", valid_interface_rays = "<<shape.valid
          <<", rho_range = ["<<d.minimum(0)<<", "<<d.maximum(0)<<"], pressure_range = ["<<d.minimum(4)<<", "<<d.maximum(4)
          <<"], temperature_range = ["<<d.minimum(5)<<", "<<d.maximum(5)<<"], Y_He_range = ["<<d.minimum(6)<<", "<<d.maximum(6)
          <<"], helium_mass_change = "<<change(5)<<", closure_linf = "<<std::max(std::abs(d.minimum(11)),std::abs(d.maximum(11)))
          <<", rate_balance_linf = "<<balance.cwiseAbs().maxCoeff()<<", alpha_max = "<<d.maximum(12)
          <<", mean_repaired = "<<limits.meanRepairedElements<<", retries = "<<rejected
          <<", wall_time = "<<std::fixed<<std::setprecision(3)<<wall<<" s\n"<<std::flush;
      history<<std::setprecision(17)<<sample<<','<<pullin::decimal(time)<<','<<pullin::decimal(time-problem->nominalImpactTime())<<','<<steps<<','<<c.degree<<','<<mpi.size()
          <<','<<c.elements<<','<<c.elements<<','<<c.elements<<','<<7LL*ref.numNodes()*c.elements*c.elements*c.elements<<','<<2*p.halfWidth/c.elements
          <<','<<dt<<','<<rejected<<','<<problem->backgroundRadius(time)<<','<<problem->backgroundMach(time)
          <<','<<wave.airRadius<<','<<wave.airRays<<','<<measured<<','<<wave.heliumRadius<<','<<wave.heliumRays<<','<<wave.outwardRadius<<','<<wave.outwardRays
          <<','<<shape.mean<<','<<shape.rms<<','<<shape.minimum<<','<<shape.maximum<<','<<shape.valid<<','<<shape.validWeight;
      for(int a=0;a<pullin::plotVariables;++a)history<<','<<d.minimum(a)<<','<<d.maximum(a);
      history<<','<<d.closureRms<<','<<d.alphaMean<<','<<d.activeFraction<<','<<d.heliumCenter.x()<<','<<d.heliumCenter.y()<<','<<d.heliumCenter.z()
          <<','<<d.heliumMoleVolume<<','<<d.corePressure<<','<<d.coreVolume;
      for(const auto* b:{&d.integral,&change,&d.rate,&d.outward,&balance})for(int a=0;a<6;++a)history<<','<<(*b)(a);
      history<<','<<limits.limitedElements<<','<<limits.failedElements<<','<<limits.meanRepairedElements<<','<<limits.redistributedSpeciesMass<<','<<fallbacks
          <<','<<d.hotCoordinate.x()<<','<<d.hotCoordinate.y()<<','<<d.hotCoordinate.z()<<','<<wall<<'\n';history.flush();
      if(!history)throw std::runtime_error("Pullin history write failed.");
      if(saveCsv)pullin::writeSnapshotCsv(directory,stem,time,*problem,*rays,radii,profiles,c.rayPoints,spectrum);
    });
    if(saveVtk) {
      Field3D plotting;mpiCollectiveTry(comm,"Pullin VTK fields",[&]{plotting=pullin::plotField(*problem,u,gradient,alpha);});
      writeMPIFieldSolutionVtu3D(directory,stem,ref,local->mesh(),*local,plotting,pullin::plotNames,time,c.vtkOptions,comm);
    }
    mpiCollectiveTry(comm,"Pullin output manifest",[&] {
      if(!mpi.isRoot() || !(saveCsv || saveVtk))return;
      manifest<<snapshotIndex<<','<<sample<<','<<pullin::decimal(time)<<','<<stem<<','<<saveCsv<<','<<saveVtk<<','<<spectrum<<'\n';manifest.flush();
      if(!manifest)throw std::runtime_error("Pullin manifest write failed.");
      if(saveVtk){pvd.emplace_back(time,stem);writePvd(directory,pvd);}
    });
    if(saveCsv || saveVtk)++snapshotIndex;
  };
  report("Initial",true,true,true,p.endTime==0);
  for(const auto& [target,flags]:events) {
    while(time<target) {
      if(steps>=c.maxSteps)throw std::runtime_error("Maximum steps reached before Pullin final time.");
      const double dtH=system.hyperbolic->estimateGlobalHyperbolicDt(u,c.cfl,comm);
      const double dtV=viscous?viscous->estimateGlobalParabolicDt(u,c.cflV,comm):std::numeric_limits<double>::infinity();
      const double remaining=target-time,requested=std::min({dtH,dtV,remaining});
      if(!std::isfinite(requested) || requested<=0)throw std::runtime_error("Invalid Pullin time step.");
      if(viscous) {
        const auto result=viscous->advanceOneStepWithMPIInterfaceFacesAndRetry(u,time,requested,*local,exchange,c.retry);
        dt=result.acceptedTimeStep;rejected+=result.rejectedAttempts;
      } else {
        const HyperbolicStepRetryOptions3D retry{c.retry.maximumAttempts,c.retry.reductionFactor,c.retry.minimumTimeStep};
        const auto result=inviscid->advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(u,time,requested,*local,exchange,retry);
        dt=result.acceptedTimeStep;rejected+=result.rejectedAttempts;
      }
      if(time+dt==time)throw std::runtime_error("Pullin time step cannot advance physical time.");
      time=dt>=remaining?target:time+dt;++steps;
      if(time<target && c.logInterval && steps%c.logInterval==0)report("Progress",false,false,false,false);
    }
    report(target==p.endTime?"Final":"Snapshot",flags&1,flags&2,false,target==p.endTime);
  }
  if(mpi.isRoot())std::cout<<"CSV: "<<directory/"pullin_air_helium_implosion_3d_mpi_history.csv"<<"\nSamples: "<<directory/"samples.csv"<<'\n';
  return 0;
}
void help() {
  std::cout<<"Independent Pullin-inspired air-helium Cartesian implosion; no reference file or old-case input\n"
      <<"--degree=3 --elements=32 --bubble-radius=0.0254 --shock-radius-ratio=1.1 --half-width=0.0508\n"
      <<"--background=ponchaut|chisnell (default ponchaut; legacy Chisnell retained)\n"
      <<"--background-intervals=2048 --background-table-intervals=512 --background-time-intervals=128\n"
      <<"--background-launch-mach=1.005 --background-xi-max=32 --background-cfl=0.3\n"
      <<"--impact-mach=1.222 (BACKGROUND Mach at R0, not a guaranteed measured 3D value)\n"
      <<"--pressure=101300 --temperature=293 --gamma-air=1.4 --gamma-helium=1.6666666666666667\n"
      <<"--molar-mass-air=28.967 --molar-mass-helium=4.003 --transport=chapman-enskog|inviscid\n"
      <<"--interface-perturbation=true --perturbation-degree=40 --perturbation-amplitude=0.03 --perturbation-seed=42\n"
      <<"--interface-thickness-ratio=0.002 --projection-depth=3\n"
      <<"--perturbation-normalization=unit-power|legacy-integral --initialization=conservative-nodal|legacy-dual\n"
      <<"--initial-only=true (override t-end to zero; export initial state/audit, no evolution)\n"
      <<"--t-end=0.00004 (incoming background only; no post-focus extrapolation)\n"
      <<"--mode=hybrid|full-fv --cfl=0.08 --cfl-parabolic=0.1 --species-mean-repair-tol=0.0000001\n"
      <<"--retry-attempts=8 --retry-factor=0.5 --minimum-dt=0.00000000000001 --max-steps=1000000 --log-interval=50\n"
      <<"--angular-polar=128 --angular-azimuthal=256 --ray-points=513\n"
      <<"--csv-interval=0.000001 --vtk-interval=0.00001 (0 disables intermediates; endpoints remain)\n"
      <<"--vtk=true --vtk-initial=true --vtk-snapshots=true --vtk-subcells=0 --vtk-compression=none|zlib\n"
      <<"--output-dir=docs/results/3d/navier_stokes/pullin_air_helium_implosion_mpi\n"
      <<"Chisnell strong-shock shapes are finite-Mach rescaled approximations, not exact NS reference data.\n";
}
}  // namespace
int main(int argc,char** argv) {
  const dgsem::MPIEnvironment mpi(argc,argv);
  try {
    if(argc==2 && std::string(argv[1])=="--help"){if(mpi.isRoot())help();return 0;}
    Config config;dgsem::mpiCollectiveTry(mpi.communicator(),"Pullin options",[&]{config=parse(argc,argv);});
    return run(config,mpi);
  } catch(const std::exception& e) {
    if(mpi.isRoot())std::cerr<<"Pullin air-helium implosion: "<<e.what()<<'\n';return 1;
  }
}
