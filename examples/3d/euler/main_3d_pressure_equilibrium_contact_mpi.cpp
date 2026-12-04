#include "dgsem3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>

namespace {
using namespace dgsem;
using Equation=PressureEquilibriumMulticomponentEulerEquation3D;
constexpr double pi=3.14159265358979323846,heliumR=2077./287;
struct Config {
  int degree=3,nx=16,ny=16,nz=16,logInterval=100,maxSteps=1000000;
  double end=1,cfl=.15,alphaMax=.5,alphaMin=.001;
  std::string problem="sphere",form="split",mode="hybrid",flux="hllc",method="ssprk3",thetaSpeed="arithmetic";
  std::string output="docs/results/3d/euler/pressure_equilibrium_contact_mpi";
  bool vtk=false,smooth=true;
};
int integer(const std::string& s) {
  std::size_t used=0;int n=std::stoi(s,&used);if(used!=s.size())throw std::invalid_argument("Invalid integer: "+s);return n;
}
double real(const std::string& s) {
  std::size_t used=0;double n=std::stod(s,&used);
  if(used!=s.size() || !std::isfinite(n))throw std::invalid_argument("Invalid finite number: "+s);return n;
}
bool boolean(const std::string& s) {
  if(s=="true")return true;if(s=="false")return false;throw std::invalid_argument("Boolean requires true or false.");
}
Config parse(int argc,char** argv) {
  Config c;
  for(int i=1;i<argc;++i) {
    std::string a(argv[i]);const auto pos=a.find('=');
    if(pos==std::string::npos)throw std::invalid_argument("Expected --option=value: "+a);
    const auto key=a.substr(0,pos),v=a.substr(pos+1);
    if(key=="--degree")c.degree=integer(v);
    else if(key=="--elements")c.nx=c.ny=c.nz=integer(v);
    else if(key=="--elements-x")c.nx=integer(v);
    else if(key=="--elements-y")c.ny=integer(v);
    else if(key=="--elements-z")c.nz=integer(v);
    else if(key=="--t-end")c.end=real(v);
    else if(key=="--cfl")c.cfl=real(v);
    else if(key=="--problem")c.problem=v;
    else if(key=="--volume-form")c.form=v;
    else if(key=="--mode")c.mode=v;
    else if(key=="--flux")c.flux=v;
    else if(key=="--integrator")c.method=v;
    else if(key=="--theta-speed")c.thetaSpeed=v;
    else if(key=="--alpha-max")c.alphaMax=real(v);
    else if(key=="--alpha-min")c.alphaMin=real(v);
    else if(key=="--alpha-smooth")c.smooth=boolean(v);
    else if(key=="--vtk")c.vtk=boolean(v);
    else if(key=="--output-dir")c.output=v;
    else if(key=="--log-interval")c.logInterval=integer(v);
    else if(key=="--max-steps")c.maxSteps=integer(v);
    else throw std::invalid_argument("Unknown material-contact option: "+key);
  }
  if(c.degree<1 || c.degree>1289 || c.nx<1 || c.ny<1 || c.nz<1 ||
      static_cast<long long>(c.nx)*c.ny>std::numeric_limits<int>::max()/c.nz ||
      c.maxSteps<1 || c.logInterval<0 || c.end<=0 || c.cfl<=0 || c.output.empty())
    throw std::invalid_argument("Invalid degree, mesh, time, CFL, step/log limit or output directory.");
  if(c.problem!="sphere" && c.problem!="plane" && c.problem!="smooth")throw std::invalid_argument("Problem: sphere, plane or smooth.");
  if(c.form!="standard" && c.form!="split")throw std::invalid_argument("Volume form: standard or split (paired pressure-equilibrium flux).");
  if(c.mode!="dg" && c.mode!="hybrid" && c.mode!="full-fv")throw std::invalid_argument("Mode: dg, hybrid or full-fv.");
  if(c.flux!="hllc" && c.flux!="rusanov")throw std::invalid_argument("Flux: hllc or rusanov.");
  if(c.method!="rk4" && c.method!="ssprk3" && c.method!="ck2n54")throw std::invalid_argument("Integrator: rk4, ssprk3 or ck2n54.");
  if(c.thetaSpeed!="arithmetic" && c.thetaSpeed!="hllc-contact")throw std::invalid_argument("Theta speed: arithmetic or hllc-contact.");
  if(c.alphaMax<0 || c.alphaMax>1 || c.alphaMin<0 || c.alphaMin>c.alphaMax)throw std::invalid_argument("Require 0 <= alpha-min <= alpha-max <= 1.");
  return c;
}
double wrap(double a) {return a-std::floor(a);}
double phi(const Config& c,const Eigen::Vector3d& x,double t) {
  if(c.problem=="smooth")return .5+.25*std::sin(2*pi*(x.sum()-3*t));
  if(c.problem=="plane")return wrap(x(0)-t)<.5 ? 1:0;
  Eigen::Vector3d r=x-Eigen::Vector3d(.35,.45,.55)-Eigen::Vector3d::Constant(t);
  for(int d=0;d<3;++d)r(d)-=std::floor(r(d)+.5);
  return r.squaredNorm()<.04 ? 1:0;
}
Eigen::VectorXd exact(const Equation& eq,double fraction) {
  // phi is helium volume fraction, not mass fraction. This construction
  // gives p_theta=T=1 and permits exactly absent species in either gas.
  return eq.primitiveToConservative(1,1,1,1,Eigen::Vector2d(1-fraction,fraction/heliumR));
}
Eigen::VectorXd node(const Field3D& u,int q,int e) {
  Eigen::VectorXd v(7);for(int k=0;k<7;++k)v(k)=u.var(k)(q,e);return v;
}
struct Diagnostic {
  Eigen::VectorXd totals=Eigen::VectorXd::Zero(6);
  double rhoMin=1e300,rhoMax=-1e300,pMin=1e300,pMax=-1e300,tMin=1e300,tMax=-1e300;
  double thetaMin=1e300,thetaMax=-1e300,yMin=1e300,yMax=-1e300,airMin=1e300,heMin=1e300;
  double pError=0,tError=0,uError=0,closure=0,yL1=0,yL2=0,alphaMean=0,alphaMax=0,active=0;
};
Diagnostic analyze(const Config& c,const Equation& eq,const OrthonormalLegendre3D& ref,
    const Mesh3D& mesh,const Field3D& u,double time,const Eigen::VectorXd& alpha,MPI_Comm comm) {
  Diagnostic d;double volume=0;
  mpiCollectiveTry(comm,"PE contact diagnostics",[&] {
    for(int e=0;e<mesh.numElements();++e) {
      d.alphaMean+=alpha(e);d.alphaMax=std::max(d.alphaMax,alpha(e));d.active+=alpha(e)>0 ? 1:0;
      for(int q=0;q<ref.numNodes();++q) {
        const auto v=node(u,q,e);const double rho=eq.density(v),p=eq.pressure(v),temperature=eq.temperature(v);
        const double y=eq.massFractions(v)(1),theta=eq.theta(v),w=ref.weights()(q)*mesh.jacobians()(q,e);
        const Eigen::Vector3d x(mesh.x()(q,e),mesh.y()(q,e),mesh.z()(q,e));
        const double yError=y-eq.massFractions(exact(eq,phi(c,x,time)))(1);
        d.rhoMin=std::min(d.rhoMin,rho);d.rhoMax=std::max(d.rhoMax,rho);
        d.pMin=std::min(d.pMin,p);d.pMax=std::max(d.pMax,p);
        d.tMin=std::min(d.tMin,temperature);d.tMax=std::max(d.tMax,temperature);
        d.thetaMin=std::min(d.thetaMin,theta);d.thetaMax=std::max(d.thetaMax,theta);
        d.yMin=std::min(d.yMin,y);d.yMax=std::max(d.yMax,y);
        d.airMin=std::min(d.airMin,v(4));d.heMin=std::min(d.heMin,v(5));
        d.pError=std::max(d.pError,std::abs(p-1));d.tError=std::max(d.tError,std::abs(temperature-1));
        d.uError=std::max(d.uError,(eq.velocity(v)-Eigen::Vector3d::Ones()).cwiseAbs().maxCoeff());
        d.closure=std::max(d.closure,std::abs(eq.pressureClosureMismatch(v)));
        d.yL1+=w*std::abs(yError);d.yL2+=w*yError*yError;volume+=w;
        for(int k=0;k<6;++k)d.totals(k)+=w*v(k);
      }
    }
  });
  for(double* a:{&d.rhoMin,&d.pMin,&d.tMin,&d.thetaMin,&d.yMin,&d.airMin,&d.heMin})*a=mpiAllReduceMin(*a,comm);
  for(double* a:{&d.rhoMax,&d.pMax,&d.tMax,&d.thetaMax,&d.yMax,&d.pError,&d.tError,&d.uError,&d.closure,&d.alphaMax})*a=mpiAllReduceMax(*a,comm);
  for(int k=0;k<6;++k)d.totals(k)=mpiAllReduceSum(d.totals(k),comm);
  volume=mpiAllReduceSum(volume,comm);d.yL1=mpiAllReduceSum(d.yL1,comm)/volume;d.yL2=std::sqrt(mpiAllReduceSum(d.yL2,comm)/volume);
  d.alphaMean=mpiAllReduceSum(d.alphaMean,comm)/(static_cast<double>(c.nx)*c.ny*c.nz);d.active=mpiAllReduceSum(d.active,comm);
  return d;
}
std::string decimal(double a) {std::ostringstream s;s<<std::fixed<<std::setprecision(10)<<a;auto t=s.str();while(t.back()=='0')t.pop_back();if(t.back()=='.')t+='0';return t;}
void report(const char* sample,const Config& c,int ranks,int nodes,int steps,double time,double dt,double wall,
    long long rejected,long long fallbacks,const PressureEquilibriumPositivityStatistics3D& limits,
    const Diagnostic& d,const Diagnostic& initial,std::ostream& csv,bool root,MPI_Comm comm) {
  mpiCollectiveTry(comm,"PE contact history output",[&] {
    if(!root)return;
    std::cout<<sample<<": time = "<<decimal(time)<<", steps = "<<steps<<std::scientific<<std::setprecision(6)
        <<", pressure_error_linf = "<<d.pError<<", temperature_error_linf = "<<d.tError<<", velocity_error_linf = "<<d.uError
        <<", p_range = ["<<d.pMin<<", "<<d.pMax<<"], T_range = ["<<d.tMin<<", "<<d.tMax<<"]"
        <<", Y_He_range = ["<<d.yMin<<", "<<d.yMax<<"], species_mass_change = ["<<d.totals(4)-initial.totals(4)<<", "<<d.totals(5)-initial.totals(5)<<"]"
        <<", closure_mismatch_linf = "<<d.closure<<", Y_He_rms_l2_error = "<<d.yL2<<", alpha_max = "<<d.alphaMax
        <<", active_elements = "<<static_cast<long long>(d.active)<<", positivity_limited = "<<limits.limitedElements
        <<", rejected_attempts = "<<rejected<<", hllc_fallback_evaluations = "<<fallbacks<<", wall_time = "<<std::fixed<<std::setprecision(3)<<wall<<" s\n"<<std::flush;
    csv<<sample<<','<<c.degree<<','<<ranks<<','<<c.nx<<','<<c.ny<<','<<c.nz<<','<<7LL*nodes*c.nx*c.ny*c.nz<<','
        <<std::setprecision(17)<<1./std::max({c.nx,c.ny,c.nz})<<','<<decimal(time)<<','<<steps<<','<<dt<<','
        <<d.pError<<','<<d.tError<<','<<d.uError<<','<<d.pMin<<','<<d.pMax<<','<<d.tMin<<','<<d.tMax<<','
        <<d.rhoMin<<','<<d.rhoMax<<','<<d.thetaMin<<','<<d.thetaMax<<','<<d.yMin<<','<<d.yMax<<','<<d.airMin<<','<<d.heMin<<','
        <<d.closure<<','<<d.yL1<<','<<d.yL2<<','<<d.alphaMean<<','<<d.alphaMax<<','<<static_cast<long long>(d.active);
    for(int k=0;k<6;++k)csv<<','<<d.totals(k)<<','<<d.totals(k)-initial.totals(k);
    csv<<','<<limits.stageApplications<<','<<limits.limitedElements<<','<<limits.failedElements<<','<<rejected<<','<<fallbacks<<','<<wall<<'\n';csv.flush();
    if(!csv)throw std::runtime_error("Failed to write material-contact CSV.");
  });
}
int run(const Config& c,const MPIEnvironment& mpi) {
  const auto comm=mpi.communicator();const OrthonormalLegendre3D ref(c.degree);
  auto eq=std::make_shared<Equation>(Eigen::Vector2d(1.4,5./3),Eigen::Vector2d(1,heliumR),c.thetaSpeed=="arithmetic" ?
      PressureEquilibriumThetaInterfaceSpeed3D::kArithmeticMean:PressureEquilibriumThetaInterfaceSpeed3D::kHLLCContact);
  const StaticElementPartition3D partition(c.nx,c.ny,c.nz,mpi.rank(),mpi.size());
  const auto local=buildStaticLocalCartesianMesh3D(0,1,0,1,0,1,c.nx,c.ny,c.nz,ref,partition,{true,true,true});
  const MPIInterfaceExchangeCache3D exchange(local,ref,comm);const auto& mesh=local.mesh();
  auto hllc=std::make_shared<PressureEquilibriumHLLCFlux3D>();
  std::shared_ptr<HyperbolicNumericalFlux3D> flux=hllc;
  if(c.flux=="rusanov")flux=std::make_shared<PressureEquilibriumRusanovFlux3D>();
  const HennemannGassnerShockIndicator3D indicator(c.alphaMax,c.alphaMin,c.smooth);
  std::shared_ptr<VolumeIntegral3D> high=std::make_shared<StandardVolumeIntegral3D>();
  if(c.form=="split")high=std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<PressureEquilibriumSplitVolumeFlux3D>());
  std::shared_ptr<VolumeIntegral3D> core=high;
  if(c.mode!="dg")core=std::make_shared<VolumeIntegralShockCapturingHG3D>(indicator,high,flux,nullptr,
      SubcellFiniteVolumeReconstruction3D::kFirstOrder,c.mode=="full-fv" ? HybridVolumeMode3D::kFullFiniteVolume:HybridVolumeMode3D::kIndicatorBlend);
  auto volume=std::make_shared<PressureEquilibriumVolumeIntegral3D>(core,c.form=="split" ?
      PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit:PressureEquilibriumThetaVolumeForm3D::kStandardAdvective);
  auto hook=std::make_shared<PressureEquilibriumPositivityHook3D>();
  std::shared_ptr<HyperbolicTimeIntegrator3D> method=std::make_shared<SSPRK3Integrator3D>();
  if(c.method=="rk4")method=std::make_shared<RK4Integrator3D>();if(c.method=="ck2n54")method=std::make_shared<CarpenterKennedy2N54Integrator3D>();
  DGSolver3D solver(DGSpatialOperator3D(ref,local.meshPtr(),eq,flux,std::make_shared<HyperbolicBoundaryRegistry3D>(),volume),method,hook);
  Field3D u(7,ref.numNodes(),mesh.numElements());
  mpiCollectiveTry(comm,"PE contact initialization",[&] {
    for(int e=0;e<u.numElements();++e)for(int q=0;q<ref.numNodes();++q) {
      const auto v=exact(*eq,phi(c,{mesh.x()(q,e),mesh.y()(q,e),mesh.z()(q,e)},0));for(int k=0;k<7;++k)u.var(k)(q,e)=v(k);
    }
  });
  const auto weights=[&] {
    if(c.mode=="hybrid")return indicator.computeAlphaWithMPIInterfaceFaces(ref,mesh,*eq,u,local,exchange);
    return Eigen::VectorXd::Constant(mesh.numElements(),c.mode=="full-fv" ? 1:0).eval();
  };
  std::ofstream csv;const auto csvPath=std::filesystem::path(c.output)/"pressure_equilibrium_contact_3d_mpi_history.csv";
  mpiCollectiveTry(comm,"PE contact output setup",[&] {
    if(!mpi.isRoot())return;std::filesystem::create_directories(c.output);csv.open(csvPath);
    if(!csv)throw std::runtime_error("Cannot open material-contact CSV.");
    csv<<"sample,degree,mpi_ranks,num_elements_x,num_elements_y,num_elements_z,dofs,mesh_size,time,steps,dt,pressure_error_linf,temperature_error_linf,velocity_error_linf,pressure_min,pressure_max,temperature_min,temperature_max,rho_min,rho_max,theta_min,theta_max,Y_He_min,Y_He_max,rho_air_min,rho_helium_min,closure_mismatch_linf,Y_He_l1_error,Y_He_rms_l2_error,alpha_mean,alpha_max,active_elements,";
    for(const auto* name:{"momentum_x","momentum_y","momentum_z","energy","mass_air","mass_helium"})csv<<name<<','<<name<<"_change,";
    csv<<"positivity_stage_applications,positivity_limited_elements,positivity_failed_means_or_poststates,rejected_attempts,hllc_fallback_evaluations,wall_time\n";
    std::cout<<"DGSEM 3D pressure-equilibrium material-contact MPI verification\nEquation     : "<<eq->name()
        <<"\nState        : (rho*u, rho*v, rho*w, rho*E, rho_air, rho_helium, theta)\nProblem      : "<<c.problem
        <<"\nDomain       : [0, 1]^3, periodic\nGeometry     : Cartesian LGL hexahedra\nDegree       : "<<c.degree<<"\nMPI ranks    : "<<mpi.size()
        <<"\nMesh         : "<<c.nx<<" x "<<c.ny<<" x "<<c.nz<<"\nDOFs         : "<<7LL*ref.numNodes()*c.nx*c.ny*c.nz
        <<"\nGas gamma    : (1.4, 5/3)\nGas R        : (1, 2077/287), nondimensional\nReference    : p_theta = T = 1, velocity = (1, 1, 1)"
        <<"\nTime span    : [0, "<<decimal(c.end)<<"] (default one traversal)\nBase CFL     : "<<c.cfl
        <<"\nFlux         : "<<flux->name()<<"\nVolume       : "<<volume->name()<<"\nMode         : "<<c.mode
        <<"\nSubcells     : first-order, shared HG alpha for conservative/theta blocks\nTheta speed  : "<<c.thetaSpeed<<" (Rusanov uses paired acoustic dissipation)"
        <<"\nIntegrator   : "<<method->name()<<"\nPositivity   : full-state conservative scaling; step retry on inadmissible means"
        <<"\nError norm   : nodal quadrature volume-normalized Y_He L1/RMS L2; p/T/u pointwise Linf\nVTK output   : "<<(c.vtk ? "final VTU pieces + PVTU":"disabled")
        <<"\nDiagnostics  : p/T/u drift, species mass changes, closure mismatch, bounds, HG/positivity/retry/fallback counts\n"<<std::flush;
  });
  const auto start=std::chrono::steady_clock::now();const auto initial=analyze(c,*eq,ref,mesh,u,0,weights(),comm);
  double time=0,dt=0;int steps=0;long long rejected=0;
  const auto output=[&](const char* sample,const Diagnostic& d) {
    const auto limits=hook->globalCumulativeStatistics(comm);
    const auto fallback=static_cast<long long>(mpiAllReduceSum(double(hllc->fallbackCount()),comm));
    const double wall=mpiAllReduceMax(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count(),comm);
    report(sample,c,mpi.size(),ref.numNodes(),steps,time,dt,wall,rejected,fallback,limits,d,initial,csv,mpi.isRoot(),comm);
  };
  output("Initial",initial);
  while(time<c.end) {
    if(steps>=c.maxSteps)throw std::runtime_error("Maximum steps reached before requested final time; calculation incomplete.");
    double localDt=0;mpiCollectiveTry(comm,"PE contact CFL estimate",[&]{localDt=solver.estimateHyperbolicDt(u,c.cfl);});
    dt=std::min(mpiAllReduceMin(localDt,comm),c.end-time);
    if(!std::isfinite(dt) || !(dt>0) || !(time+dt>time))throw std::runtime_error("Invalid or non-advancing material-contact time step.");
    const auto result=solver.advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(u,time,dt,local,exchange);
    dt=result.acceptedTimeStep;time=dt>=c.end-time ? c.end:time+dt;++steps;rejected+=result.rejectedAttempts;
    if(time<c.end && c.logInterval>0 && steps%c.logInterval==0)output("Progress",analyze(c,*eq,ref,mesh,u,time,weights(),comm));
  }
  const auto alpha=weights();output("Final",analyze(c,*eq,ref,mesh,u,time,alpha,comm));
  if(c.vtk) {
    Field3D view(13,ref.numNodes(),mesh.numElements());
    mpiCollectiveTry(comm,"PE contact VTK fields",[&]{
      for(int e=0;e<u.numElements();++e)for(int q=0;q<ref.numNodes();++q) {
        const auto v=node(u,q,e);const auto speed=eq->velocity(v);
        const double values[]={eq->density(v),speed(0),speed(1),speed(2),eq->pressure(v),eq->temperature(v),eq->massFractions(v)(1),eq->theta(v),v(4),v(5),eq->equationOfStatePressure(v),eq->pressureClosureMismatch(v),alpha(e)};
        for(int k=0;k<13;++k)view.var(k)(q,e)=values[k];
      }
    });
    VtuOutputOptions3D options;options.format=VtuDataFormat3D::kAppendedRaw;
    writeMPIFieldSolutionVtu3D(c.output,"pressure_equilibrium_contact_final",ref,mesh,local,view,
        {"density","velocity_x","velocity_y","velocity_z","pressure_theta","temperature","Y_He","theta","rho_air","rho_helium","pressure_EOS","closure_mismatch","alpha"},time,options,comm);
  }
  if(mpi.isRoot())std::cout<<"CSV          : "<<csvPath<<'\n';return 0;
}
}  // namespace
int main(int argc,char** argv) {
  const dgsem::MPIEnvironment mpi(argc,argv);
  try {return run(parse(argc,argv),mpi);}catch(const std::exception& e){std::cerr<<"Rank "<<mpi.rank()<<": "<<e.what()<<'\n';return 1;}
}
