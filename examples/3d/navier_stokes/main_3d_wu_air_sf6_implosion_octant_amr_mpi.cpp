#include "adaptive_wu_air_sf6_implosion_3d.hpp"
#include <chrono>
#include <iostream>
#include <map>

namespace {
using namespace dgsem;
namespace model=dgsem::examples::wu_sf6;
namespace common=dgsem::examples::adaptive_shock_bubble;
struct Config {
  model::Parameters p;
  std::array<int,3> base{{8,8,8}};
  int degree=3,levels=3,bins=64,logInterval=50,coarseningDelay=2,maxSteps=1000000;
  double endTime=.0007104,cfl=.08,cflV=.1,sourceCfl=.5,motion=.5,amrInterval=0;
  double csvInterval=.000005,centerRadius=.02,radialMaximum=.157,repair=1e-7;
  bool initialOnly=false,initialRefine=true,fullFV=false,vtk=true,vtkInitial=true;
  std::string path="dynamic",output="docs/results/3d/navier_stokes/wu_air_sf6_implosion_octant_amr_mpi";
  std::vector<double> snapshots{.0000814,.0002,.000259,.00037,.0005291,.000629};
  ShockBubbleAMRIndicatorConfig3D sensor;
  DistributedAMROptions3D adaptation;
  AdaptivePositivityRetryOptions3D retry;
  VtuOutputOptions3D vtkOptions;
  Config(){adaptation.maximumGlobalLeaves=300000;vtkOptions.format=VtuDataFormat3D::kAppendedRaw;}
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
    else if(k=="domain-length")c.p.length=real(v);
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
    else if(k=="perturbation-amplitude")c.p.amplitude=real(v);
    else if(k=="perturbation-wavenumber")c.p.wavenumber=integer(v);
    else if(k=="interface-thickness-ratio")c.p.interfaceWidth=real(v);
    else if(k=="shock-thickness-ratio")c.p.shockWidth=real(v);
    else if(k=="projection-depth")c.p.projectionDepth=integer(v);
    else if(k=="sponge")c.p.sponge=boolean(v);
    else if(k=="sponge-fraction")c.p.spongeFraction=real(v);
    else if(k=="sponge-strength")c.p.spongeStrength=real(v);
    else if(k=="center-refine-radius")c.centerRadius=real(v);
    else if(k=="initial-refine")c.initialRefine=boolean(v);
    else if(k=="initial-only")c.initialOnly=boolean(v);
    else if(k=="amr-repartition")c.adaptation.repartition=boolean(v);
    else if(k=="amr-max-global-leaves"){const double n=real(v);if(n<0 || n>1e9 || std::floor(n)!=n)throw std::invalid_argument("Invalid leaf budget");c.adaptation.maximumGlobalLeaves=std::uint64_t(n);}
    else if(k=="amr-time-interval")c.amrInterval=real(v);
    else if(k=="amr-motion-cfl")c.motion=real(v);
    else if(k=="amr-coarsening-delay")c.coarseningDelay=integer(v);
    else if(k=="amr-buffer-layers")c.sensor.bufferLayers=integer(v);
    else if(k=="amr-buffer-decay")c.sensor.bufferDecay=real(v);
    else if(k=="amr-material-scale")c.sensor.materialScale=real(v);
    else if(k=="amr-pressure-scale")c.sensor.pressureScale=real(v);
    else if(k=="amr-compression-scale")c.sensor.compressionScale=real(v);
    else if(k=="amr-vorticity-scale")c.sensor.vorticityScale=real(v);
    else if(k=="amr-hg-scale")c.sensor.hgScale=real(v);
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
    else if(k=="vtk-variables")c.vtkOptions.selectedVariables=list(v);
    else if(k=="output-dir")c.output=v;
    else throw std::invalid_argument("Unknown Wu octant option --"+k);
  }
  c.p.validate();c.sensor.validate();
  if(c.degree<1 || c.degree>6 || c.levels<0 || c.levels>6 || c.endTime<0 ||
      c.cfl<=0 || c.cfl>1 || c.cflV<=0 || c.cflV>1 || c.sourceCfl<=0 || c.sourceCfl>1 ||
      c.motion<=0 || c.motion>1 || c.amrInterval<0 || c.csvInterval<=0 || c.centerRadius<0 ||
      c.centerRadius>c.p.length || c.coarseningDelay<1 || c.bins<4 || c.bins>4096 ||
      c.radialMaximum<=0 || c.radialMaximum>c.p.length || c.repair<0 || c.logInterval<0 ||
      c.retry.maximumRetries<0 || c.retry.minimumDt<=0 || c.maxSteps<1 || c.output.empty() ||
      c.vtkOptions.subcellsPerDirection<0 || c.vtkOptions.subcellsPerDirection>32 ||
      (c.path!="dynamic" && c.path!="fixed" && c.path!="uniform"))
    throw std::invalid_argument("Invalid Wu mesh, time, diagnostics or AMR settings");
  std::uint64_t roots=1;for(int n:c.base){if(n<1 || n>256)throw std::invalid_argument("Invalid base elements");roots*=n;}
  if(c.adaptation.maximumGlobalLeaves && roots*(c.path=="uniform"?(1ULL<<(3*c.levels)):1ULL)>c.adaptation.maximumGlobalLeaves)
    throw std::invalid_argument("Initial mesh exceeds configured leaf budget");
  if(c.vtkOptions.compression==VtuCompression3D::kZlib && !vtuZlibCompressionAvailable3D())throw std::invalid_argument("Build has no zlib support");
  const auto names=model::plotNames();for(const auto& name:c.vtkOptions.selectedVariables)
    if(std::find(names.begin(),names.end(),name)==names.end())throw std::invalid_argument("Unknown VTK field: "+name);
  for(double t:c.snapshots)if(t<0 || (options.count("snapshots") && t>c.endTime))throw std::invalid_argument("Snapshot outside time window");
  c.snapshots.erase(std::remove_if(c.snapshots.begin(),c.snapshots.end(),[&](double t){return t<=0 || t>=c.endTime;}),c.snapshots.end());
  std::sort(c.snapshots.begin(),c.snapshots.end());c.snapshots.erase(std::unique(c.snapshots.begin(),c.snapshots.end()),c.snapshots.end());
  c.adaptation.minimumLevel=0;c.adaptation.maximumLevel=c.levels;return c;
}
std::string description(const Config& c,const model::Problem& p,int ranks){
  std::ostringstream s;const auto& a=c.p;
  s<<std::setprecision(12)<<"DGSEM 3D Wu air-SF6 octant implosion MPI\n"
    <<"Reference    : Wu/Liu/Xiao, AAMM 11 (2019), 583-597, doi:10.4208/aamm.2018.s03\n"
    <<"Boundary ref : Bhagatwala (2011), pp.13,158-168; https://purl.stanford.edu/fr407rm7881\n"
    <<"Model        : Cartesian pressure-equilibrium NS, seven variables, independent theta\n"
    <<"Problem      : "<<a.problem<<"\nTransport    : "<<a.transport
    <<"\nGas gamma    : air="<<a.gammaAir<<", SF6="<<a.gammaSF6<<" (constant-cp approximation)\n"
    <<"Molar [g/mol]: air="<<a.molarAir<<", SF6="<<a.molarSF6
    <<"\nLJ [K,A], Pr: air=["<<a.epsilonAir<<','<<a.sigmaAir<<"], "<<a.prAir
    <<"; SF6=["<<a.epsilonSF6<<','<<a.sigmaSF6<<"], "<<a.prSF6
    <<"\nTransport ref: NIST jpcrd329.pdf p.508; NIST Semiconductor Process Gases/SF6; not an exact recovery of Wu transport constants\n"
    <<"Domain [m]   : [0,"<<a.length<<"]^3; origin remains fluid; no central solid ball\n"
    <<"Boundary     : three planar mirrors + three characteristic farfields, matched BR1\n"
    <<"Interface    : R0="<<a.radius<<", width="<<a.interfaceWidth*a.radius<<", perturbation="<<a.perturbation
    <<", a0/R0="<<a.amplitude<<", k="<<a.wavenumber<<"; positive-octant egg-carton, mirror extension\n"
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
    <<"MPI ranks    : "<<ranks<<"\nMesh path    : "<<c.path<<"\nRoot elements: "<<c.base[0]<<','<<c.base[1]<<','<<c.base[2]
    <<"\nMax level    : "<<c.levels<<"; finest h="<<a.length/(c.base[0]*(1<<c.levels))<<" m (x direction)\n"
    <<"AMR          : initial="<<c.initialRefine<<", center radius="<<c.centerRadius<<", sponge protected to min(3,max_level), repartition="<<c.adaptation.repartition
    <<", leaf_budget="<<c.adaptation.maximumGlobalLeaves<<", motion_cfl="<<c.motion<<", coarsening_delay="<<c.coarseningDelay<<"\n"
    <<"AMR controls : interval="<<model::decimal(c.amrInterval)<<", refine_thresholds=.25/1, coarsen_thresholds=.125/.5; medium_level="<<(c.levels>1?c.levels-1:0)<<"\n"
    <<"AMR scales   : material="<<c.sensor.materialScale<<", pressure="<<c.sensor.pressureScale<<", compression="<<c.sensor.compressionScale
    <<", vorticity="<<c.sensor.vorticityScale<<", HG="<<c.sensor.hgScale<<", buffer_layers="<<c.sensor.bufferLayers<<", buffer_decay="<<c.sensor.bufferDecay<<"\n"
    <<"Mean repair  : relative_threshold="<<c.repair<<"; independent theta is retained\n"
    <<"Time span [s]: [0,"<<model::decimal(c.initialOnly?0:c.endTime)<<"]\n"
    <<"Diagnostics  : octant integrals; delta I + stage boundary flux - stage sponge source; theta is not a conserved quantity\n"
    <<"Profiles     : LGL-volume-weighted radial shells, bins="<<c.bins<<", r_max="<<c.radialMaximum
    <<"; coverage reported; pressure-gradient radius is a proxy, not an exact shock trajectory\n"
    <<"VTK          : "<<c.vtk<<", initial="<<c.vtkInitial<<", format="<<vtuDataFormatName3D(c.vtkOptions.format)<<", compression="<<vtuCompressionName3D(c.vtkOptions.compression)<<", subcells="<<c.vtkOptions.subcellsPerDirection<<"\n"
    <<"VTK fields   : ";
  if(c.vtkOptions.selectedVariables.empty())s<<"all";
  else for(const auto& name:c.vtkOptions.selectedVariables)s<<name<<' ';
  s<<"\nCSV interval : "<<model::decimal(c.csvInterval)<<" s; log_interval_steps="<<c.logInterval<<"\nSnapshots [s]: initial ";
  for(double t:c.snapshots)s<<model::decimal(t)<<' ';
  s<<"final\nOutput dir   : "<<c.output<<"\nDecision     : diagnostics only, no automatic physical/convergence PASS/FAIL\n";
  return s.str();
}
} // namespace

int main(int argc,char** argv){
  MPIEnvironment mpi(argc,argv);const auto comm=mpi.communicator();
  try {
    for(int i=1;i<argc;++i)if(std::string(argv[i])=="--help"){
      if(mpi.isRoot())std::cout<<"Independent Wu air-SF6 octant implosion, dynamic AMR/MPI\n"
        <<"--degree=3 --base-elements=8,8,8 --levels=3 --mesh-path=dynamic|fixed|uniform\n"
        <<"--problem=implosion|uniform --transport=chapman-enskog|inviscid --mode=hybrid|full-fv\n"
        <<"--bubble-radius=0.1 --shock-radius-ratio=1.4 --domain-length=0.2 --initial-shock-mach=1.5\n"
        <<"--pressure=23000 --temperature=298 --gamma-air=1.4 --gamma-sf6=1.094\n"
        <<"--molar-mass-air=28.967 --molar-mass-sf6=146.055\n"
        <<"--lj-epsilon-air=78.6 --lj-epsilon-sf6=222.1 --lj-sigma-air=3.711 --lj-sigma-sf6=5.128 --prandtl-air=0.71 --prandtl-sf6=0.90\n"
        <<"--interface-perturbation=true --perturbation-amplitude=0.03 --perturbation-wavenumber=32\n"
        <<"--interface-thickness-ratio=0.05 --shock-thickness-ratio=0.05 --projection-depth=3\n"
        <<"--sponge=true --sponge-fraction=0.1 --sponge-strength=4 --center-refine-radius=0.02\n"
        <<"--initial-only=false --initial-refine=true --amr-repartition=true --amr-max-global-leaves=300000\n"
        <<"--amr-motion-cfl=0.5 --amr-time-interval=0 --amr-coarsening-delay=2 --amr-buffer-layers=1 --amr-buffer-decay=0.5\n"
        <<"--amr-material-scale=0.1 --amr-pressure-scale=0.1 --amr-compression-scale=0.1 --amr-vorticity-scale=0.1 --amr-hg-scale=0.25\n"
        <<"--t-end=0.0007104 --cfl=0.08 --cfl-parabolic=0.1 --cfl-sponge=0.5\n"
        <<"--mean-repair-relative-tolerance=0.0000001 --max-retries=8 --minimum-dt=0.00000000000001 --max-steps=1000000\n"
        <<"--csv-interval=0.000005 --log-interval=50 --snapshots=0.0000814,0.0002,0.000259,0.00037,0.0005291,0.000629\n"
        <<"--radial-bins=64 --radial-max=0.157 --vtk=true --vtk-initial=true --vtk-format=binary|ascii --vtk-compression=none|zlib --vtk-subcells=0 --vtk-variables= --output-dir=PATH\n";
      return 0;
    }
    Config c;adaptiveMPICollectiveTry3D(comm,"Wu options",[&]{c=parse(argc,argv);});
    std::shared_ptr<model::Problem> p;adaptiveMPICollectiveTry3D(comm,"Wu independent physics",[&]{p=std::make_shared<model::Problem>(c.p);});
    const auto started=std::chrono::steady_clock::now();const auto wall=[&]{return std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();};
    OrthonormalLegendre3D ref(c.degree);
    CartesianHexMesh3D roots(0,c.p.length,0,c.p.length,0,c.p.length,c.base[0],c.base[1],c.base[2],ref);
    auto setup=model::discretization(ref,roots,p,c.fullFV);
    auto forest=discoverDistributedOctForest3D(roots.topology(),uniformDistributedLeaves3D(roots.numElements(),c.path=="uniform"?c.levels:0,comm),comm);
    auto h=std::make_unique<DistributedAdaptiveDGSpatialOperator3D>(ref,roots,std::move(forest),setup.recipe.equation,
        setup.flux,setup.boundary,setup.recipe.volume,setup.recipe.source,comm);
    ShockBubbleInitialSamplingAudit3D audit;
    auto initial=model::sampleInitial(*h,*p,&audit);h.reset();
    DistributedAdaptiveRuntime3D runtime(setup.recipe,std::move(initial),comm);
    DistributedAdaptivePressureEquilibriumPositivityHook3D positive({},c.repair);
    ThreeLevelAMRController3D controller({0,c.levels>1?c.levels-1:0,c.levels,.25,1,.125,.5});
    std::ofstream history,amrHistory,manifest,initialHistory;
    const std::filesystem::path directory=c.output;
    adaptiveMPICollectiveTry3D(comm,"Wu output setup",[&]{if(mpi.isRoot()){
      std::filesystem::create_directories(directory);
      history.open(directory/"wu_air_sf6_implosion_octant_amr_3d_mpi_history.csv");
      amrHistory.open(directory/"amr_history.csv");manifest.open(directory/"snapshot_manifest.csv");initialHistory.open(directory/"initialization_audit.csv");
      std::ofstream parameters(directory/"parameters.txt");parameters<<description(c,*p,mpi.size());
      if(!history || !amrHistory || !manifest || !initialHistory || !parameters)throw std::runtime_error("Cannot open Wu output files");
      std::cout<<description(c,*p,mpi.size())<<std::flush;
      history<<"sample,time,steps,degree,mpi_ranks,leaf_elements,dofs,revision,h_min,h_max,dt_h,dt_v,dt_sponge,dt,rejected_attempts,rho_min,rho_max,pressure_min,pressure_max,temperature_min,temperature_max,Y_SF6_min,Y_SF6_max,closure_linf,closure_rms,sponge_Y_SF6_max,symmetry_normal_velocity_max,uniform_relative_error,equivalent_volume_radius,r_Yair_001,r_Yair_050,r_Yair_099,mixing_width,radial_coverage,pressure_gradient_radius_proxy,local_leaves_min,local_leaves_max,limited_elements,repaired_means,redistributed_species_mass,repair_relative_max,hllc_fallbacks";
      for(const auto* type:{"integral","change","boundary_integral","sponge_integral","balance"})
        for(const auto* name:{"momentum_x","momentum_y","momentum_z","energy","mass_air","mass_SF6"})history<<','<<type<<'_'<<name;
      for(int l=0;l<=c.levels;++l)history<<",leaves_level_"<<l;
      history<<",advance_wall_time,amr_wall_time,output_wall_time,wall_time\n";
      amrHistory<<"time,event,revision,old_leaves,new_leaves,refined,coarsened,balance_refined,migrated,transfer_change_max,seconds\n";
      manifest<<"index,sample,time,stem,vtk_written,revision,leaf_elements\n";
      initialHistory<<"pass,leaves,mean_residual,minimum_scaling,limited_elements,target_mass_air,target_mass_SF6\n";
    }});
    auto auditInitial=[&](int pass){adaptiveMPICollectiveTry3D(comm,"Wu initial audit",[&]{if(mpi.isRoot()){
      initialHistory<<pass<<','<<runtime.hyperbolic().forest().numGlobalLeaves()<<','<<std::setprecision(17)<<audit.relativeMeanResidual<<','<<audit.minimumScaling<<','<<audit.limitedElements<<','<<audit.targetIntegral(4)<<','<<audit.targetIntegral(5)<<'\n';initialHistory.flush();
    }});};
    auditInitial(0);
    if(c.initialRefine && c.path!="uniform") {
      bool settled=false;
      for(int pass=0;pass<c.levels+4;++pass){
        const auto& op=runtime.hyperbolic();const auto eta=computeShockBubbleAMRIndicators3D(op,roots.topology(),runtime.state(),c.sensor);
        auto decisions=controller.decisions(op.layout(),eta.buffered);
        model::protectDecisions(op,c.p,c.levels,c.centerRadius,true,decisions);
        double requested=0;for(auto& d:decisions){if(d==AMRDecision3D::kCoarsen)d=AMRDecision3D::kKeep;requested+=d==AMRDecision3D::kRefine;}
        if(mpiAllReduceSum(requested,comm)==0){settled=true;break;}
        runtime.adapt(decisions,c.adaptation);
        runtime.acceptState(model::sampleInitial(runtime.hyperbolic(),*p,&audit));auditInitial(pass+1);
        if(mpi.isRoot())std::cout<<"Initial AMR pass "<<pass+1<<", leaves = "<<runtime.hyperbolic().forest().numGlobalLeaves()<<", mean_residual = "<<audit.relativeMeanResidual<<'\n'<<std::flush;
      }
      if(!settled)throw std::runtime_error("Wu initial refinement did not settle");
    }
    auto state=runtime.state();positive.apply(runtime.hyperbolic(),state);runtime.acceptState(std::move(state));
    const model::State baseline=runtime.hyperbolic().integral(runtime.state());
    model::State boundary=model::State::Zero(),source=model::State::Zero();
    auto cache=common::snapshotCache(runtime.hyperbolic(),roots);
    ConsecutiveAMRCoarseningDelay3D delay(c.coarseningDelay);
    double time=0,dt=0,dtH=0,dtV=0,dtS=0,travel=0,lastAMR=0,advanceSeconds=0,amrSeconds=0,outputSeconds=0;
    std::uint64_t steps=0,rejected=0,events=0,csvIndex=1;std::size_t nextSnapshot=0;int snapshot=0;
    std::vector<std::pair<double,std::string>> series;
    const double tolerance=128*std::numeric_limits<double>::epsilon()*std::max(c.endTime,1e-9);
    auto report=[&](const std::string& sample,bool save){
      const double begin=wall();const auto& op=runtime.hyperbolic();
      const auto a=model::analyze(op,runtime.state(),*p,cache,c.levels,c.bins,c.radialMaximum);
      const model::State change=a.integral-baseline,balance=change+boundary-source;
      const auto local=positive.cumulativeStatistics();
      const auto counts=amr_mpi3d::reduceVector({double(local.limitedElements),double(local.meanRepairedElements),local.redistributedSpeciesMass},comm);
      const double repair=mpiAllReduceMax(local.maximumRelativeMeanRepair,comm);
      const double fallbacks=mpiAllReduceSum(double(dynamic_cast<const PressureEquilibriumHLLCFlux3D&>(*setup.flux).fallbackCount()),comm);
      const auto timing=amr_mpi3d::reduceVector({advanceSeconds,amrSeconds,outputSeconds,wall()},comm,true);
      adaptiveMPICollectiveTry3D(comm,"Wu history",[&]{if(mpi.isRoot()){
        std::cout<<sample<<": time = "<<model::decimal(time)<<", steps = "<<steps<<", leaves = "<<op.forest().numGlobalLeaves()
          <<std::scientific<<std::setprecision(6)<<", rho_range = ["<<a.minimum(0)<<','<<a.maximum(0)<<"], p_range = ["<<a.minimum(1)<<','<<a.maximum(1)
          <<"], T_range = ["<<a.minimum(2)<<','<<a.maximum(2)<<"], R_Yair_050 = "<<a.r50<<", mixing_width = "<<a.mixingWidth
          <<", closure = "<<std::max(std::abs(a.minimum(4)),std::abs(a.maximum(4)))<<", mass_balance = "<<balance(4)+balance(5)
          <<", energy_balance = "<<balance(3)<<", sponge_Y_SF6 = "<<a.spongeSF6<<", rejected = "<<rejected<<", dt = "<<dt
          <<", wall_time = "<<std::fixed<<std::setprecision(3)<<timing[3]<<" s\n"<<std::flush;
        history<<sample<<','<<model::decimal(time)<<','<<std::setprecision(17)<<steps<<','<<c.degree<<','<<mpi.size()<<','<<op.forest().numGlobalLeaves()<<','<<op.forest().numGlobalLeaves()*ref.numNodes()*7<<','<<runtime.meshRevision()<<','<<a.hmin<<','<<a.hmax<<','<<dtH<<','<<dtV<<','<<dtS<<','<<dt<<','<<rejected;
        for(int j:{0,1,2,3})history<<','<<a.minimum(j)<<','<<a.maximum(j);
        history<<','<<std::max(std::abs(a.minimum(4)),std::abs(a.maximum(4)))<<','<<a.closureRMS<<','<<a.spongeSF6<<','<<a.symmetryVelocity<<','<<a.uniformError<<','<<a.equivalentRadius<<','<<a.r01<<','<<a.r50<<','<<a.r99<<','<<a.mixingWidth<<','<<a.radialCoverage<<','<<a.pressureGradientRadius<<','<<a.localMin<<','<<a.localMax<<','<<counts[0]<<','<<counts[1]<<','<<counts[2]<<','<<repair<<','<<fallbacks;
        for(const auto* v:std::array<const model::State*,5>{{&a.integral,&change,&boundary,&source,&balance}})for(int j=0;j<6;++j)history<<','<<(*v)(j);
        for(double v:a.levels)history<<','<<v;for(double v:timing)history<<','<<v;history<<'\n';history.flush();
        if(!history)throw std::runtime_error("Cannot write Wu history");
      }});
      if(save){
        const std::string stem=sample=="Initial"?"wu_sf6_initial":sample=="Final"?"wu_sf6_final":"wu_sf6_sample_"+std::to_string(snapshot);
        const bool writeVTK=c.vtk && (sample!="Initial" || c.vtkInitial);
        if(writeVTK){auto fields=model::plotField(op,runtime.state(),*p);writeDistributedAdaptiveSolutionVtu3D(directory/(stem+".pvtu"),op,fields,model::plotNames(),time,runtime.meshRevision(),c.vtkOptions);series.emplace_back(time,stem+".pvtu");}
        adaptiveMPICollectiveTry3D(comm,"Wu radial output and manifest",[&]{if(mpi.isRoot()){
          std::ofstream profile(directory/(stem+"_radial.csv"));profile<<"radius,quadrature_volume,rho,pressure,temperature,Y_air,radial_velocity,Y_SF6,rho_angular_rms,pressure_angular_rms\n"<<std::setprecision(17);
          for(int row=0;row<a.shells.rows();++row){for(int col=0;col<a.shells.cols();++col){if(col)profile<<',';profile<<a.shells(row,col);}profile<<'\n';}
          if(!profile)throw std::runtime_error("Cannot write Wu radial profile");
          manifest<<snapshot<<','<<sample<<','<<model::decimal(time)<<','<<stem<<','<<writeVTK<<','<<runtime.meshRevision()<<','<<op.forest().numGlobalLeaves()<<'\n';manifest.flush();
          if(c.vtk){std::ofstream pvd(directory/"wu_air_sf6_implosion_octant.pvd");pvd<<"<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\"><Collection>\n";
            for(const auto& v:series)pvd<<"<DataSet timestep=\""<<model::decimal(v.first)<<"\" file=\""<<v.second<<"\"/>\n";
            pvd<<"</Collection></VTKFile>\n";if(!pvd)throw std::runtime_error("Cannot write Wu PVD");}
        }});++snapshot;
      }
      outputSeconds+=wall()-begin;
    };
    report("Initial",true);
    while(!c.initialOnly && time<c.endTime-tolerance){
      if(steps>=std::uint64_t(c.maxSteps))throw std::runtime_error("Maximum steps reached before final time");
      if(c.path=="dynamic" && (travel>=c.motion-128*std::numeric_limits<double>::epsilon() ||
          (c.amrInterval>0 && time>=lastAMR+c.amrInterval-tolerance))){
        const double begin=wall();const auto eta=computeShockBubbleAMRIndicators3D(runtime.hyperbolic(),roots.topology(),runtime.state(),c.sensor);
        auto decisions=delay.filter(runtime.state().layout(),controller.decisions(runtime.state().layout(),eta.buffered));
        model::protectDecisions(runtime.hyperbolic(),c.p,c.levels,c.centerRadius,false,decisions);
        const auto before=runtime.hyperbolic().integral(runtime.state());const auto stats=runtime.adapt(decisions,c.adaptation);
        delay.redistribute(runtime.state().layout(),comm);
        const Eigen::VectorXd delta=runtime.hyperbolic().integral(runtime.state())-before;
        if(stats.meshChanged() || stats.migratedCells)cache=common::snapshotCache(runtime.hyperbolic(),roots);
        ++events;const double seconds=mpiAllReduceMax(wall()-begin,comm);amrSeconds+=wall()-begin;
        adaptiveMPICollectiveTry3D(comm,"Wu AMR history",[&]{if(mpi.isRoot()){
          amrHistory<<model::decimal(time)<<','<<events<<','<<runtime.meshRevision()<<','<<stats.oldLeaves<<','<<stats.newLeaves<<','<<stats.requestedRefinedParents<<','<<stats.coarsenedParents<<','<<stats.balanceRefinedParents<<','<<stats.migratedCells<<','<<std::setprecision(17)<<delta.cwiseAbs().maxCoeff()<<','<<seconds<<'\n';amrHistory.flush();
          if(stats.meshChanged() || stats.migratedCells)std::cout<<"AMR: time = "<<model::decimal(time)<<", leaves = "<<stats.oldLeaves<<" -> "<<stats.newLeaves<<", refine/coarsen = "<<stats.requestedRefinedParents<<'/'<<stats.coarsenedParents<<", migrated = "<<stats.migratedCells<<'\n'<<std::flush;
        }});lastAMR=time;travel=0;
      }
      const double begin=wall();const auto& op=runtime.hyperbolic();
      dtH=op.estimateHyperbolicDt(runtime.state(),c.cfl);
      dtV=c.p.transport=="inviscid"?std::numeric_limits<double>::infinity():runtime.parabolic()->estimateParabolicDt(runtime.state(),c.cflV);
      dtS=c.p.sigmaMaximum()>0?c.sourceCfl/c.p.sigmaMaximum():std::numeric_limits<double>::infinity();
      const double waveTime=c.path=="dynamic"?common::crossingTime(op,runtime.state(),cache,p->equation()):std::numeric_limits<double>::infinity();
      const double adaptationTarget=c.path=="dynamic"?std::min(time+(c.motion-travel)*waveTime,c.amrInterval>0?lastAMR+c.amrInterval:std::numeric_limits<double>::infinity()):std::numeric_limits<double>::infinity();
      const double csvTarget=csvIndex*c.csvInterval;
      const double target=std::min({c.endTime,csvTarget,nextSnapshot<c.snapshots.size()?c.snapshots[nextSnapshot]:c.endTime,adaptationTarget});
      const double requested=std::min({dtH,dtV,dtS,target-time});
      if(!std::isfinite(requested) || requested<=0)throw std::runtime_error("Nonpositive Wu timestep/event interval");
      auto accepted=model::advance(runtime,time,requested,positive,cache,setup,*p,c.retry);
      dt=accepted.dt;boundary+=accepted.boundary;source+=accepted.source;rejected+=accepted.rejected;
      runtime.acceptState(std::move(accepted.state));time+=dt;if(std::abs(time-target)<=tolerance)time=target;
      ++steps;if(c.path=="dynamic")travel+=dt/waveTime;advanceSeconds+=wall()-begin;
      bool saved=false;
      if(nextSnapshot<c.snapshots.size() && std::abs(time-c.snapshots[nextSnapshot])<=tolerance){++nextSnapshot;report("Snapshot",true);saved=true;}
      if(std::abs(time-csvTarget)<=tolerance){++csvIndex;if(!saved && time<c.endTime-tolerance)report("Progress",false);}
      else if(!saved && c.logInterval && steps%std::uint64_t(c.logInterval)==0 && time<c.endTime-tolerance)report("Progress",false);
    }
    if(!c.initialOnly)report("Final",true);
    const double elapsed=mpiAllReduceMax(wall(),comm);
    const auto finalTimings=amr_mpi3d::reduceVector({advanceSeconds,amrSeconds,outputSeconds},comm,true);
    adaptiveMPICollectiveTry3D(comm,"Wu final timings",[&]{if(mpi.isRoot()){
      std::ofstream timing(directory/"timing_summary.csv");timing<<"steps,rejected_attempts,amr_events,advance_seconds,amr_seconds,output_seconds,total_seconds\n"<<std::setprecision(17)<<steps<<','<<rejected<<','<<events<<','<<finalTimings[0]<<','<<finalTimings[1]<<','<<finalTimings[2]<<','<<elapsed<<'\n';
      if(!timing)throw std::runtime_error("Cannot write Wu timing summary");
      std::cout<<"Completed Wu air-SF6 octant implosion at time = "<<model::decimal(time)<<", steps = "<<steps<<", AMR events = "<<events<<"\nOutput directory: "<<directory<<'\n';
    }});
    return 0;
  }catch(const std::exception& e){std::cerr<<"rank "<<mpi.rank()<<": "<<e.what()<<'\n';return 1;}
}
