#include "wu_full_center_diagnostics_3d.hpp"
#include <chrono>
#include <iostream>
#include <map>

namespace {
using namespace dgsem;
namespace model=dgsem::examples::wu_sf6;
namespace common=dgsem::examples::adaptive_shock_bubble;
struct Config {
  model::Parameters p;
  model::FullSphereSpectrum spectrum;
  std::array<int,3> base{{12,12,12}};
  int degree=3,levels=3,bins=64,logInterval=50,maxSteps=1000000;
  double endTime=.0007104,cfl=.08,cflV=.1,sourceCfl=.5;
  double csvInterval=.000005,diagnosticInterval=.000001,radialMaximum=.157,repair=1e-7;
  double assignmentRadius=.005;
  std::string centerAssignment="none",path="uniform";
  bool initialOnly=false,fullFV=false,vtk=true,vtkInitial=true;
  std::string output="docs/results/3d/navier_stokes/wu_air_sf6_implosion_full_mpi";
  std::uint64_t budget=2500000;
  std::vector<double> snapshots{.0000814,.0002,.000259,.00037,.0005291,.000629};
  AdaptivePositivityRetryOptions3D retry;
  VtuOutputOptions3D vtkOptions;
  Config(){
    p.amplitude=0; // no octant amplitude, the full-sphere RMS is dimensional
    vtkOptions.format=VtuDataFormat3D::kAppendedRaw;
    vtkOptions.selectedVariables={"rho","pressure","temperature","Y_air","Y_SF6",
        "velocity_x","velocity_y","velocity_z","theta","alpha","closure_relative"};
  }
  int count(int d) const {return base[d]*(1<<levels);}
};
double real(const std::string& s){std::size_t n=0;double v=std::stod(s,&n);if(n!=s.size() || !std::isfinite(v))throw std::invalid_argument("Invalid finite real: "+s);return v;}
int integer(const std::string& s){std::size_t n=0;int v=std::stoi(s,&n);if(n!=s.size())throw std::invalid_argument("Invalid integer: "+s);return v;}
bool boolean(const std::string& s){if(s=="true" || s=="1")return true;if(s=="false" || s=="0")return false;throw std::invalid_argument("Expected true/false");}
std::vector<std::string> list(const std::string& s){
  std::vector<std::string> result;if(s.empty())return result;
  if(s.front()==',' || s.back()==',')throw std::invalid_argument("Invalid comma-separated list");
  std::stringstream stream(s);std::string item;
  while(std::getline(stream,item,',')){if(item.empty())throw std::invalid_argument("Empty list entry");result.push_back(item);}return result;
}
Config parse(int argc,char** argv){
  Config c;std::map<std::string,std::string> options;
  for(int i=1;i<argc;++i){const std::string a=argv[i];const auto pos=a.find('=');
    if(a.rfind("--",0)!=0 || pos==std::string::npos || !options.emplace(a.substr(2,pos-2),a.substr(pos+1)).second)
      throw std::invalid_argument("Use each --key=value once");}
  for(const auto& option:options){const auto& k=option.first;const auto& v=option.second;
    if(k=="degree")c.degree=integer(v);
    else if(k=="base-elements"){auto a=list(v);if(a.size()!=3)throw std::invalid_argument("Three base counts required");for(int d=0;d<3;++d)c.base[d]=integer(a[d]);}
    else if(k=="levels")c.levels=integer(v);
    else if(k=="mesh-path")c.path=v;
    else if(k=="problem")c.p.problem=v;
    else if(k=="transport")c.p.transport=v;
    else if(k=="mode"){if(v!="hybrid" && v!="full-fv")throw std::invalid_argument("mode: hybrid/full-fv");c.fullFV=v=="full-fv";}
    else if(k=="bubble-radius")c.p.radius=real(v);
    else if(k=="shock-radius-ratio")c.p.shockRatio=real(v);
    else if(k=="domain-half-length")c.p.length=real(v);
    else if(k=="diagnostic-interval")c.diagnosticInterval=real(v);
    else if(k=="initial-shock-mach")c.p.mach=real(v);
    else if(k=="pressure")c.p.pressure=real(v);
    else if(k=="temperature")c.p.temperature=real(v);
    else if(k=="gamma-air")c.p.gammaAir=real(v);
    else if(k=="gamma-sf6")c.p.gammaSF6=real(v);
    else if(k=="molar-mass-air")c.p.molarAir=real(v);
    else if(k=="molar-mass-sf6")c.p.molarSF6=real(v);
    else if(k=="lj-epsilon-air")c.p.epsilonAir=real(v);
    else if(k=="lj-epsilon-sf6")c.p.epsilonSF6=real(v);
    else if(k=="lj-sigma-air")c.p.sigmaAir=real(v);
    else if(k=="lj-sigma-sf6")c.p.sigmaSF6=real(v);
    else if(k=="prandtl-air")c.p.prAir=real(v);
    else if(k=="prandtl-sf6")c.p.prSF6=real(v);
    else if(k=="interface-perturbation")c.p.perturbation=boolean(v);
    else if(k=="perturbation-seed")c.spectrum.seed=integer(v);
    else if(k=="perturbation-rms")c.spectrum.rms=real(v);
    else if(k=="perturbation-ell-min")c.spectrum.low=integer(v);
    else if(k=="perturbation-ell-max")c.spectrum.high=integer(v);
    else if(k=="perturbation-ell-peak")c.spectrum.peak=integer(v);
    else if(k=="perturbation-sigma")c.spectrum.sigma=real(v);
    else if(k=="interface-thickness-ratio")c.p.interfaceWidth=real(v);
    else if(k=="shock-thickness-ratio")c.p.shockWidth=real(v);
    else if(k=="projection-depth")c.p.projectionDepth=integer(v);
    else if(k=="sponge")c.p.sponge=boolean(v);
    else if(k=="sponge-fraction")c.p.spongeFraction=real(v);
    else if(k=="sponge-strength")c.p.spongeStrength=real(v);
    else if(k=="center-assignment")c.centerAssignment=v;
    else if(k=="center-assignment-radius")c.assignmentRadius=real(v);
    else if(k=="initial-only")c.initialOnly=boolean(v);
    else if(k=="amr-max-global-leaves"){const double n=real(v);if(n<0 || n>1e9 || std::floor(n)!=n)throw std::invalid_argument("Invalid leaf budget");c.budget=std::uint64_t(n);}
    else if(k=="t-end")c.endTime=real(v);
    else if(k=="cfl")c.cfl=real(v);
    else if(k=="cfl-parabolic")c.cflV=real(v);
    else if(k=="cfl-sponge")c.sourceCfl=real(v);
    else if(k=="mean-repair-relative-tolerance")c.repair=real(v);
    else if(k=="max-retries")c.retry.maximumRetries=integer(v);
    else if(k=="minimum-dt")c.retry.minimumDt=real(v);
    else if(k=="max-steps")c.maxSteps=integer(v);
    else if(k=="csv-interval")c.csvInterval=real(v);
    else if(k=="log-interval")c.logInterval=integer(v);
    else if(k=="radial-bins")c.bins=integer(v);
    else if(k=="radial-max")c.radialMaximum=real(v);
    else if(k=="snapshots"){c.snapshots.clear();for(const auto& t:list(v))c.snapshots.push_back(real(t));}
    else if(k=="vtk")c.vtk=boolean(v);
    else if(k=="vtk-initial")c.vtkInitial=boolean(v);
    else if(k=="vtk-subcells")c.vtkOptions.subcellsPerDirection=integer(v);
    else if(k=="vtk-format"){if(v!="ascii" && v!="binary")throw std::invalid_argument("vtk-format: ascii/binary");c.vtkOptions.format=v=="ascii"?VtuDataFormat3D::kAscii:VtuDataFormat3D::kAppendedRaw;}
    else if(k=="vtk-compression"){if(v!="none" && v!="zlib")throw std::invalid_argument("vtk-compression: none/zlib");c.vtkOptions.compression=v=="none"?VtuCompression3D::kNone:VtuCompression3D::kZlib;}
    else if(k=="vtk-variables")c.vtkOptions.selectedVariables=list(v=="all"?"":v);
    else if(k=="output-dir")c.output=v;
    else throw std::invalid_argument("Unknown Wu full sphere option --"+k);
  }
  c.p.validate();c.spectrum.validate(c.p.radius);
  if(c.p.problem=="uniform" || c.spectrum.rms==0)c.p.perturbation=false;
  if(c.endTime==0)c.initialOnly=true;
  if(c.degree<1 || c.degree>6 || c.levels<0 || c.levels>6 || c.endTime<0 ||
      c.cfl<=0 || c.cfl>1 || c.cflV<=0 || c.cflV>1 || c.sourceCfl<=0 || c.sourceCfl>1 ||
      c.diagnosticInterval<=0 || c.csvInterval<=0 || c.bins<4 || c.bins>4096 ||
      c.radialMaximum<=0 || c.radialMaximum>c.p.length || c.repair<0 || c.logInterval<0 ||
      c.retry.maximumRetries<0 || c.retry.minimumDt<=0 || c.maxSteps<1 || c.output.empty() ||
      c.vtkOptions.subcellsPerDirection<0 || c.vtkOptions.subcellsPerDirection>32 ||
      c.p.length<.04 || c.path!="uniform")
    throw std::invalid_argument("Invalid full-sphere settings. Only --mesh-path=uniform is supported.");
  if((c.centerAssignment!="nearest" && c.centerAssignment!="none") ||
      c.assignmentRadius<=0 || c.assignmentRadius>=c.p.radius ||
      !std::isnormal(c.assignmentRadius*c.assignmentRadius*std::numeric_limits<double>::epsilon()))
    throw std::invalid_argument("Center assignment: nearest/none, with a positive radius below R0");
  std::uint64_t leaves=1;
  for(int d=0;d<3;++d) {
    if(c.base[d]<1 || c.base[d]>256 || c.count(d)%2)
      throw std::invalid_argument("Need 1..256 roots per axis and even final counts for eight origin traces");
    leaves*=c.count(d);
  }
  if(c.budget && leaves>c.budget)
    throw std::invalid_argument("Initial mesh exceeds configured leaf budget");
  if(c.vtkOptions.compression==VtuCompression3D::kZlib &&
      (!vtuZlibCompressionAvailable3D() || c.vtkOptions.format==VtuDataFormat3D::kAscii))
    throw std::invalid_argument("VTK zlib compression requires binary output and a zlib-enabled build");
  if(c.centerAssignment=="nearest" && !options.count("vtk-variables")) {
    c.vtkOptions.selectedVariables.push_back("center_assignment_mask");
    c.vtkOptions.selectedVariables.push_back("center_donor_distance");
  }
  const auto names=model::plotNames();for(const auto& name:c.vtkOptions.selectedVariables)
    if(std::find(names.begin(),names.end(),name)==names.end())throw std::invalid_argument("Unknown VTK field: "+name);
  for(double t:c.snapshots)if(t<0 || (options.count("snapshots") && t>c.endTime))throw std::invalid_argument("Snapshot outside time window");
  c.snapshots.erase(std::remove_if(c.snapshots.begin(),c.snapshots.end(),[&](double t){return t<=0 || t>=c.endTime;}),c.snapshots.end());
  std::sort(c.snapshots.begin(),c.snapshots.end());c.snapshots.erase(std::unique(c.snapshots.begin(),c.snapshots.end()),c.snapshots.end());
  return c;
}

std::string description(const Config& c,const model::Problem& p,const model::FullSphereInterface3D& surface,int ranks) {
  const auto& band=c.spectrum;
  std::ostringstream s;const auto& a=c.p;
  s<<std::setprecision(12)<<"DGSEM 3D Wu air-SF6 full-sphere random implosion MPI\n"
    <<"Reference    : Wu/Liu/Xiao, AAMM 11 (2019), 583-597, doi:10.4208/aamm.2018.s03\n"
    <<"Model        : Cartesian pressure-equilibrium NS, seven variables, independent theta\n"
    <<"Problem      : "<<a.problem<<"\nTransport    : "<<a.transport
    <<"\nGas gamma    : air="<<a.gammaAir<<", SF6="<<a.gammaSF6<<" (constant-cp approximation)\n"
    <<"Molar [g/mol]: air="<<a.molarAir<<", SF6="<<a.molarSF6
    <<"\nLJ [K,A], Pr: air=["<<a.epsilonAir<<','<<a.sigmaAir<<"], "<<a.prAir
    <<"; SF6=["<<a.epsilonSF6<<','<<a.sigmaSF6<<"], "<<a.prSF6
    <<"\nDomain [m]   : [-"<<a.length<<","<<a.length<<"]^3, six characteristic farfields with matched BR1\n"
    <<"Origin       : interior fluid, no mirror planes or inner wall\n"
    <<"Center core  : "<<c.centerAssignment<<", configured radius="<<c.assignmentRadius<<" m, nearest copies all seven fields\n"
    <<"Diagnostics  : pressure peak within 20 mm every accepted step, eight vertex traces and means at 10/20/40 mm every "
    <<model::decimal(c.diagnosticInterval)<<" s and at reports\n"
    <<"Interface    : R0="<<a.radius<<", width="<<a.interfaceWidth*a.radius<<", signed random harmonics="<<a.perturbation
    <<", seed="<<band.seed<<", ell="<<band.low<<".."<<band.high<<", peak="<<band.peak<<", sigma="<<band.sigma<<"\n"
    <<"Surface      : centered RMS="<<surface.rms()<<" m, mean R="<<surface.meanRadius()<<" m, sharp volume ratio="<<surface.volumeRatio()<<"\n"
    <<"Initial fit  : independent Gauss4 means, projection_depth="<<a.projectionDepth<<", common bounded nodal scaling\n"
    <<"Shock        : R_s0/R0="<<a.shockRatio<<", M_initial="<<a.mach<<", epsilon="<<a.shockWidth*a.radius<<"; all initial velocities zero\n"
    <<"Unshocked    : p="<<a.pressure<<" Pa, T="<<a.temperature<<" K\n"
    <<"Driver       : rho="<<p.exterior()(4)<<", p="<<p.equation().pressure(p.exterior())<<", T="<<p.temperature(p.exterior())
    <<", density_ratio="<<p.densityRatio()<<", pressure_ratio="<<p.pressureRatio()<<"\n"
    <<"Sponge       : enabled="<<a.sponge<<", fraction="<<a.spongeFraction<<", start="<<a.spongeStart()
    <<", A_nd="<<a.spongeStrength<<", power=3; sigma=sum(axis sigma), L_ref=R0, a_ref="<<a.referenceSoundSpeed()
    <<", sigma_corner_max="<<a.sigmaMaximum()<<" s^-1; six conservative sources, S_theta=0\n"
    <<"Sponge target: static high-pressure pure-air driver; material-in-sponge fraction is monitored\n"
    <<"Integrator   : SSPRK3; CFL H/V/source="<<c.cfl<<'/'<<c.cflV<<'/'<<c.sourceCfl
    <<"; retry_factor=0.5, max_retries="<<c.retry.maximumRetries<<", minimum_dt="<<c.retry.minimumDt<<", max_steps="<<c.maxSteps<<"\n"
    <<"DG/FV        : N="<<c.degree<<", PE split form, HLLC/fallback, HG alpha=[0.001,1], smoothing, first-order FV; mode="<<(c.fullFV?"full-fv":"hybrid")<<"\n"
    <<"MPI ranks    : "<<ranks<<"\nMesh path    : "<<c.path<<"\nMain roots   : "<<c.base[0]<<','<<c.base[1]<<','<<c.base[2]
    <<"\nFixed mesh   : "<<c.count(0)<<'x'<<c.count(1)<<'x'<<c.count(2)<<", levels="<<c.levels
    <<", h_x="<<2*a.length/c.count(0)<<" m\nMean repair  : relative threshold="<<c.repair
    <<"\nRadial output: "<<c.bins<<" shells, maximum radius="<<c.radialMaximum<<" m"
    <<"\nTime span    : [0, "<<model::decimal(c.initialOnly?0:c.endTime)<<"] s, initial only="<<c.initialOnly
    <<"\nLog interval : "<<c.logInterval<<" steps, history interval="<<model::decimal(c.csvInterval)<<" s"
    <<"\nVTK          : enabled="<<c.vtk<<", initial="<<c.vtkInitial
    <<", format="<<(c.vtkOptions.format==VtuDataFormat3D::kAscii?"ascii":"binary")
    <<", compression="<<(c.vtkOptions.compression==VtuCompression3D::kZlib?"zlib":"none")
    <<", subcells="<<c.vtkOptions.subcellsPerDirection<<"\nVTK fields   :";
  if(c.vtkOptions.selectedVariables.empty())s<<" all";
  for(const auto& v:c.vtkOptions.selectedVariables)s<<' '<<v;
  s<<"\nSnapshots [s]:";
  if(!c.initialOnly)for(double t:c.snapshots)s<<' '<<model::decimal(t);
  s<<"\nOutput dir   : "<<c.output<<"\n";return s.str();
}
} // namespace

int main(int argc,char** argv){
  MPIEnvironment mpi(argc,argv);const auto comm=mpi.communicator();
  try {
    for(int i=1;i<argc;++i)if(std::string(argv[i])=="--help"){
      if(mpi.isRoot())std::cout<<"Wu air-SF6 full-sphere random implosion MPI, uniform 96^3\n"
        <<"--degree=3 --base-elements=12,12,12 --levels=3 --mesh-path=uniform --amr-max-global-leaves=2500000\n"
        <<"--problem=implosion|uniform --transport=chapman-enskog|inviscid --mode=hybrid|full-fv\n"
        <<"--bubble-radius=0.1 --shock-radius-ratio=1.4 --domain-half-length=0.2 --initial-shock-mach=1.5\n"
        <<"--pressure=23000 --temperature=298 --gamma-air=1.4 --gamma-sf6=1.094\n"
        <<"--molar-mass-air=28.967 --molar-mass-sf6=146.055\n"
        <<"--lj-epsilon-air=78.6 --lj-epsilon-sf6=222.1 --lj-sigma-air=3.711 --lj-sigma-sf6=5.128 --prandtl-air=0.71 --prandtl-sf6=0.90\n"
        <<"--interface-perturbation=true --perturbation-seed=42 --perturbation-rms=0.0015004 (m)\n"
        <<"--perturbation-ell-min=36 --perturbation-ell-max=52 --perturbation-ell-peak=44 --perturbation-sigma=2\n"
        <<"--initial-only=false --diagnostic-interval=0.000001 --center-assignment=none|nearest --center-assignment-radius=0.005\n"
        <<"--interface-thickness-ratio=0.05 --shock-thickness-ratio=0.05 --projection-depth=3\n"
        <<"--sponge=true --sponge-fraction=0.1 --sponge-strength=4\n"
        <<"--t-end=0.0007104 --cfl=0.08 --cfl-parabolic=0.1 --cfl-sponge=0.5\n"
        <<"--mean-repair-relative-tolerance=0.0000001 --max-retries=8 --minimum-dt=0.00000000000001 --max-steps=1000000\n"
        <<"--csv-interval=0.000005 --log-interval=50 --snapshots=0.0000814,0.0002,0.000259,0.00037,0.0005291,0.000629\n"
        <<"--radial-bins=64 --radial-max=0.157 --vtk=true --vtk-initial=true --vtk-format=binary|ascii --vtk-compression=none|zlib --vtk-subcells=0\n"
        <<"--vtk-variables=all or a comma-separated field list (default 11 flow fields, plus donor mask and distance if enabled) --output-dir=PATH\n";
      return 0;
    }
    Config c;
    adaptiveMPICollectiveTry3D(comm,"Wu full sphere options",[&]{c=parse(argc,argv);});
    auto surface=std::make_shared<model::FullSphereInterface3D>(c.p,c.spectrum,comm);
    auto p=std::make_shared<model::Problem>(c.p,model::fullGeometry(surface));
    if(mpi.isRoot())std::cout<<description(c,*p,*surface,mpi.size())<<std::flush;
    const auto started=std::chrono::steady_clock::now();const auto wall=[&]{return std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();};
    OrthonormalLegendre3D ref(c.degree);
    const double half=c.p.length;
    CartesianHexMesh3D roots(-half,half,-half,half,-half,half,c.base[0],c.base[1],c.base[2],ref);
    auto setup=model::discretization(ref,roots,p,c.fullFV);
    auto forest=discoverDistributedOctForest3D(roots.topology(),uniformDistributedLeaves3D(roots.numElements(),c.levels,comm),comm);
    auto h=std::make_unique<DistributedAdaptiveDGSpatialOperator3D>(ref,roots,std::move(forest),setup.recipe.equation,
        setup.flux,setup.boundary,setup.recipe.volume,setup.recipe.source,comm);
    ShockBubbleInitialSamplingAudit3D audit;
    auto initial=model::sampleInitial(*h,*p,&audit);h.reset();
    DistributedAdaptiveRuntime3D runtime(setup.recipe,std::move(initial),comm);
    DistributedAdaptivePressureEquilibriumPositivityHook3D positive({},c.repair);
    std::ofstream history,manifest,initialHistory,coreHistory,probeHistory;
    const std::filesystem::path directory=c.output;
    adaptiveMPICollectiveTry3D(comm,"Wu output setup",[&]{if(mpi.isRoot()){
      std::filesystem::create_directories(directory);
      history.open(directory/"wu_air_sf6_implosion_full_3d_mpi_history.csv");
      manifest.open(directory/"snapshot_manifest.csv");initialHistory.open(directory/"initialization_audit.csv");
      coreHistory.open(directory/"center_assignment_audit.csv");probeHistory.open(directory/"center_diagnostics.csv");
      std::ofstream parameters(directory/"parameters.txt");parameters<<description(c,*p,*surface,mpi.size());
      if(!history || !manifest || !initialHistory || !coreHistory || !parameters || !probeHistory)
        throw std::runtime_error("Cannot open full-sphere output files");
      surface->write(directory);
      model::FullCenterDiagnostics3D::header(probeHistory);
      history<<"sample,time,steps,degree,mpi_ranks,leaf_elements,dofs,revision,h_min,h_max,dt_h,dt_v,dt_sponge,dt,rejected_attempts,rho_min,rho_max,pressure_min,pressure_max,temperature_min,temperature_max,Y_SF6_min,Y_SF6_max,closure_linf,closure_rms,sponge_Y_SF6_max,uniform_relative_error,equivalent_volume_radius,r_Yair_001,r_Yair_050,r_Yair_099,mixing_width,radial_coverage,pressure_gradient_radius_proxy,local_leaves_min,local_leaves_max,limited_elements,repaired_means,redistributed_species_mass,repair_relative_max,hllc_fallbacks";
      for(const auto* type:{"integral","change","boundary_integral","sponge_integral","balance","raw_balance","core_integral","core_absolute_integral","core_raw_absolute_integral","positivity_integral"})
        for(const auto* name:{"momentum_x","momentum_y","momentum_z","energy","mass_air","mass_SF6"})history<<','<<type<<'_'<<name;
      history<<",core_nodes,core_elements,core_quadrature_volume,core_donor_distance_max,core_calls,core_theta_change,core_theta_absolute_change,positivity_theta_change";
      for(int l=0;l<=c.levels;++l)history<<",leaves_level_"<<l;
      history<<",advance_wall_time,output_wall_time,wall_time\n";
      manifest<<"index,sample,time,stem,vtk_written,revision,leaf_elements\n";
      initialHistory<<"pass,leaves,mean_residual,minimum_scaling,limited_elements,target_mass_air,target_mass_SF6\n";
      coreHistory<<"event,time,steps,revision,radius,target_nodes,target_elements,quadrature_volume,max_donor_distance,min_donor_radius,hook_calls";
      for(const auto* type:{"change","absolute_change","raw_absolute_change","positivity_change"})
        for(const auto* name:{"momentum_x","momentum_y","momentum_z","energy","mass_air","mass_SF6","theta"})coreHistory<<','<<type<<'_'<<name;
      coreHistory<<'\n';
    }});
    auto auditInitial=[&](int pass){adaptiveMPICollectiveTry3D(comm,"Wu initial audit",[&]{if(mpi.isRoot()){
      initialHistory<<pass<<','<<runtime.hyperbolic().forest().numGlobalLeaves()<<','<<std::setprecision(17)<<audit.relativeMeanResidual<<','<<audit.minimumScaling<<','<<audit.limitedElements<<','<<audit.targetIntegral(4)<<','<<audit.targetIntegral(5)<<'\n';initialHistory.flush();
    }});};
    auditInitial(0);
    auto state=runtime.state();positive.apply(runtime.hyperbolic(),state);runtime.acceptState(std::move(state));
    const model::State baseline=runtime.hyperbolic().integral(runtime.state());
    model::State boundary=model::State::Zero(),source=model::State::Zero();
    auto center=std::make_unique<model::CenterAssignment3D>(runtime.hyperbolic(),c.centerAssignment=="nearest"?c.assignmentRadius:0.,model::CenterAssignment3D::Domain::Full);
    model::CenterStepAudit3D coreTotal;
    auto recordCore=[&](const char* event,double t,std::uint64_t step,const model::CenterStepAudit3D& a) {
      coreTotal.change+=a.change;coreTotal.absolute+=a.absolute;
      coreTotal.rawAbsolute+=a.rawAbsolute;coreTotal.positivity+=a.positivity;coreTotal.calls+=a.calls;
      adaptiveMPICollectiveTry3D(comm,"Wu center audit output",[&]{if(mpi.isRoot()) {
        coreHistory<<event<<','<<model::decimal(t)<<','<<step<<','<<runtime.meshRevision()<<','<<std::setprecision(17)<<center->radius()
          <<','<<center->targetNodes()<<','<<center->targetElements()<<','<<center->quadratureVolume()
          <<','<<center->maximumDonorDistance()<<','<<center->donorMinimumRadius()<<','<<a.calls;
        for(const auto* value:{&a.change,&a.absolute,&a.rawAbsolute,&a.positivity})for(int v=0;v<7;++v)coreHistory<<','<<(*value)(v);
        coreHistory<<'\n';coreHistory.flush();if(!coreHistory)throw std::runtime_error("Cannot write center assignment audit");
      }});
    };
    if(c.centerAssignment=="nearest") {
      state=runtime.state();
      recordCore("initial",0,0,model::globalCenterAudit(model::assignCenterAndLimit(runtime.hyperbolic(),state,*center,positive),comm));
      runtime.acceptState(std::move(state));
    }else {model::CenterStepAudit3D a;recordCore("initial",0,0,a);}
    auto cache=common::snapshotCache(runtime.hyperbolic(),roots);
    double time=0,dt=0,dtH=0,dtV=0,dtS=0,advanceSeconds=0,outputSeconds=0;
    std::uint64_t steps=0,rejected=0,diagnosticIndex=1,csvIndex=1;std::size_t nextSnapshot=0;int snapshot=0;
    std::vector<std::pair<double,std::string>> series;
    const double tolerance=128*std::numeric_limits<double>::epsilon()*std::max(c.endTime,1e-9);
    model::FullCenterDiagnostics3D probes(runtime.hyperbolic(),*p,c.base,c.levels);
    auto observe=[&](bool detailed) {
      const double start=wall();
      probes.observe(runtime.state(),time,detailed);
      if(detailed)adaptiveMPICollectiveTry3D(comm,"Wu center observation",[&]{
        if(mpi.isRoot())probes.write(probeHistory,steps,dt,rejected);
      });
      outputSeconds+=wall()-start;
    };
    auto report=[&](const std::string& sample,bool save){
      const double begin=wall();const auto& op=runtime.hyperbolic();const auto& row=probes.row();
      const auto a=model::analyze(op,runtime.state(),*p,cache,c.levels,c.bins,c.radialMaximum);
      const model::State change=a.integral-baseline,rawBalance=change+boundary-source,
          balance=rawBalance-coreTotal.change-coreTotal.positivity;
      const auto local=positive.cumulativeStatistics();
      const auto counts=amr_mpi3d::reduceVector({double(local.limitedElements),double(local.meanRepairedElements),local.redistributedSpeciesMass},comm);
      const double repair=mpiAllReduceMax(local.maximumRelativeMeanRepair,comm);
      const double fallbacks=mpiAllReduceSum(double(dynamic_cast<const PressureEquilibriumHLLCFlux3D&>(*setup.flux).fallbackCount()),comm);
      const auto timing=amr_mpi3d::reduceVector({advanceSeconds,outputSeconds,wall()},comm,true);
      adaptiveMPICollectiveTry3D(comm,"Wu history",[&]{if(mpi.isRoot()){
        std::cout<<sample<<": time = "<<model::decimal(time)<<", steps = "<<steps<<", leaves = "<<op.forest().numGlobalLeaves()
          <<std::scientific<<std::setprecision(6)<<", rho_range = ["<<a.minimum(0)<<','<<a.maximum(0)<<"], p_range = ["<<a.minimum(1)<<','<<a.maximum(1)
          <<"], T_range = ["<<a.minimum(2)<<','<<a.maximum(2)<<"], R_Yair_050 = "<<a.r50<<", mixing_width = "<<a.mixingWidth
          <<", closure = "<<std::max(std::abs(a.minimum(4)),std::abs(a.maximum(4)))<<", mass_balance = "<<balance(4)+balance(5)
          <<", energy_balance = "<<balance(3)<<", sponge_Y_SF6 = "<<a.spongeSF6<<", rejected = "<<rejected<<", dt = "<<dt
          <<", core_nodes = "<<center->targetNodes()<<", core_mass_change = "<<coreTotal.change(4)+coreTotal.change(5)
          <<", core_energy_change = "<<coreTotal.change(3)<<", core_abs_energy_change = "<<coreTotal.absolute(3)
          <<", center_p_max = "<<row.current.pressure<<", p_mean_10_20_40mm = ["<<row.mean[0]<<','<<row.mean[1]<<','<<row.mean[2]<<']'
          <<", center_T_max = "<<row.temperature<<", center_rho_max = "<<row.density
          <<", vertex_p_spread = "<<row.spread<<", center_alpha_max = "<<row.alpha<<", center_energy = "<<row.energy
          <<", pmax_xyz = ["<<row.current.x.transpose()<<"], peak_p = "<<probes.peak().pressure
          <<", peak_time = "<<model::decimal(probes.peak().time)<<", wall_time = "<<std::fixed<<std::setprecision(3)<<timing[2]<<" s\n"<<std::flush;
        history<<sample<<','<<model::decimal(time)<<','<<std::setprecision(17)<<steps<<','<<c.degree<<','<<mpi.size()<<','<<op.forest().numGlobalLeaves()<<','<<op.forest().numGlobalLeaves()*ref.numNodes()*7<<','<<runtime.meshRevision()<<','<<a.hmin<<','<<a.hmax<<','<<dtH<<','<<dtV<<','<<dtS<<','<<dt<<','<<rejected;
        for(int j:{0,1,2,3})history<<','<<a.minimum(j)<<','<<a.maximum(j);
        history<<','<<std::max(std::abs(a.minimum(4)),std::abs(a.maximum(4)))<<','<<a.closureRMS<<','<<a.spongeSF6<<','<<a.uniformError<<','<<a.equivalentRadius<<','<<a.r01<<','<<a.r50<<','<<a.r99<<','<<a.mixingWidth<<','<<a.radialCoverage<<','<<a.pressureGradientRadius<<','<<a.localMin<<','<<a.localMax<<','<<counts[0]<<','<<counts[1]<<','<<counts[2]<<','<<repair<<','<<fallbacks;
        for(const auto* v:std::array<const model::State*,10>{{&a.integral,&change,&boundary,&source,&balance,&rawBalance,&coreTotal.change,&coreTotal.absolute,&coreTotal.rawAbsolute,&coreTotal.positivity}})for(int j=0;j<6;++j)history<<','<<(*v)(j);
        history<<','<<center->targetNodes()<<','<<center->targetElements()<<','<<center->quadratureVolume()<<','<<center->maximumDonorDistance()
          <<','<<coreTotal.calls<<','<<coreTotal.change(6)<<','<<coreTotal.absolute(6)<<','<<coreTotal.positivity(6);
        for(double v:a.levels)history<<','<<v;for(double v:timing)history<<','<<v;history<<'\n';history.flush();
        if(!history)throw std::runtime_error("Cannot write Wu history");
      }});
      if(save){
        const std::string stem=sample=="Initial"?"wu_sf6_full_initial":sample=="Final"?"wu_sf6_full_final":"wu_sf6_full_sample_"+std::to_string(snapshot);
        const bool writeVTK=c.vtk && (sample!="Initial" || c.vtkInitial);
        if(writeVTK){auto fields=model::plotField(op,runtime.state(),*p,center.get());writeDistributedAdaptiveSolutionVtu3D(directory/(stem+".pvtu"),op,fields,model::plotNames(),time,runtime.meshRevision(),c.vtkOptions);series.emplace_back(time,stem+".pvtu");}
        adaptiveMPICollectiveTry3D(comm,"Wu radial output and manifest",[&]{if(mpi.isRoot()){
          std::ofstream profile(directory/(stem+"_radial.csv"));profile<<"radius,quadrature_volume,rho,pressure,temperature,Y_air,radial_velocity,Y_SF6,rho_angular_rms,pressure_angular_rms\n"<<std::setprecision(17);
          for(int row=0;row<a.shells.rows();++row){for(int col=0;col<a.shells.cols();++col){if(col)profile<<',';profile<<a.shells(row,col);}profile<<'\n';}
          if(!profile)throw std::runtime_error("Cannot write Wu radial profile");
          manifest<<snapshot<<','<<sample<<','<<model::decimal(time)<<','<<stem<<','<<writeVTK<<','<<runtime.meshRevision()<<','<<op.forest().numGlobalLeaves()<<'\n';manifest.flush();
          if(c.vtk){std::ofstream pvd(directory/"wu_air_sf6_implosion_full.pvd");pvd<<"<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\"><Collection>\n";
            for(const auto& v:series)pvd<<"<DataSet timestep=\""<<model::decimal(v.first)<<"\" file=\""<<v.second<<"\"/>\n";
            pvd<<"</Collection></VTKFile>\n";if(!pvd)throw std::runtime_error("Cannot write Wu PVD");}
        }});++snapshot;
      }
      outputSeconds+=wall()-begin;
    };
    observe(true);
    report("Initial",true);
    while(!c.initialOnly && time<c.endTime-tolerance){
      if(steps>=std::uint64_t(c.maxSteps))throw std::runtime_error("Maximum steps reached before final time");
      const double begin=wall();const auto& op=runtime.hyperbolic();
      dtH=op.estimateHyperbolicDt(runtime.state(),c.cfl);
      dtV=c.p.transport=="inviscid"?std::numeric_limits<double>::infinity():runtime.parabolic()->estimateParabolicDt(runtime.state(),c.cflV);
      dtS=c.p.sigmaMaximum()>0?c.sourceCfl/c.p.sigmaMaximum():std::numeric_limits<double>::infinity();
      const double csvTarget=csvIndex*c.csvInterval;
      const double diagnosticTarget=diagnosticIndex*c.diagnosticInterval;
      const double target=std::min({c.endTime,csvTarget,diagnosticTarget,nextSnapshot<c.snapshots.size()?c.snapshots[nextSnapshot]:c.endTime});
      const double requested=std::min({dtH,dtV,dtS,target-time});
      if(!std::isfinite(requested) || requested<=0)throw std::runtime_error("Nonpositive Wu timestep/event interval");
      auto accepted=model::advance(runtime,time,requested,positive,cache,setup,*p,c.retry,center.get());
      dt=accepted.dt;boundary+=accepted.boundary;source+=accepted.source;rejected+=accepted.rejected;
      runtime.acceptState(std::move(accepted.state));time+=dt;if(std::abs(time-target)<=tolerance)time=target;
      ++steps;
      if(c.centerAssignment=="none")accepted.center.calls=0;
      recordCore("step",time,steps,accepted.center);
      advanceSeconds+=wall()-begin;
      const bool snap=nextSnapshot<c.snapshots.size() && std::abs(time-c.snapshots[nextSnapshot])<=tolerance;
      const bool csv=std::abs(time-csvTarget)<=tolerance;
      const bool probe=std::abs(time-diagnosticTarget)<=tolerance;
      const bool progress=csv || (c.logInterval && steps%std::uint64_t(c.logInterval)==0);
      const bool final=time>=c.endTime-tolerance;
      if(csv)++csvIndex;
      if(probe)++diagnosticIndex;
      if(snap)++nextSnapshot;
      observe(probe || progress || snap || final);
      if(final)report("Final",true);
      else if(snap)report("Snapshot",true);
      else if(progress)report("Progress",false);
    }
    const double elapsed=mpiAllReduceMax(wall(),comm);
    adaptiveMPICollectiveTry3D(comm,"Wu full-sphere summary",[&]{if(mpi.isRoot()) {
      const auto& peak=probes.peak();
      std::ofstream out(directory/"center_peak_summary.csv");
      out<<"end_time,steps,rejected_attempts,peak_pressure,focus_time,focus_x,focus_y,focus_z,focus_r,wall_seconds\n"
         <<model::decimal(time)<<','<<steps<<','<<rejected<<','<<std::setprecision(17)<<peak.pressure<<','<<model::decimal(peak.time)
         <<','<<peak.x.x()<<','<<peak.x.y()<<','<<peak.x.z()<<','<<peak.x.norm()<<','<<elapsed<<'\n';
      if(!out)throw std::runtime_error("Cannot write center peak summary");
      std::cout<<"Completed Wu air-SF6 full sphere, time = "<<model::decimal(time)<<", steps = "<<steps
               <<", rejected = "<<rejected<<", sampled center peak [Pa] = "<<std::scientific<<peak.pressure
               <<", time = "<<model::decimal(peak.time)<<", xyz [m] = ["<<peak.x.transpose()<<"]\nOutput directory: "<<directory<<'\n';
    }});
    return 0;
  }catch(const std::exception& e){std::cerr<<"rank "<<mpi.rank()<<": "<<e.what()<<'\n';return 1;}
}
