#include "pressure_equilibrium_ns_verification_3d.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace {
using namespace dgsem;namespace pe=dgsem::examples::pe_ns3d;
struct Config {
  int degree=3,logInterval=0,maxSteps=1000000;std::vector<int> meshes{10,20,40};
  double end=.2,mu=.01,kappa=.02,d=.005,pr=.72,cfl=.15,cflV=.15;
  std::string problem="mms",transport="constant",geometry="cartesian",boundary="periodic",method="rk4",form="split",mode="dg",flux="hllc";
  std::string output="docs/results/3d/navier_stokes/pressure_equilibrium_mpi";bool vtk=false;
};
int integer(const std::string& s){std::size_t n=0;const int v=std::stoi(s,&n);if(n!=s.size())throw std::invalid_argument("Invalid integer: "+s);return v;}
double real(const std::string& s){std::size_t n=0;const double v=std::stod(s,&n);if(n!=s.size() || !std::isfinite(v))throw std::invalid_argument("Invalid finite number: "+s);return v;}
bool boolean(const std::string& s){if(s=="true")return true;if(s=="false")return false;throw std::invalid_argument("Boolean: true or false.");}
Config parse(int argc,char** argv){Config c;
  for(int i=1;i<argc;++i){const std::string a(argv[i]);const auto p=a.find('=');if(p==std::string::npos)throw std::invalid_argument("Expected --key=value.");const auto key=a.substr(0,p),v=a.substr(p+1);
    if(key=="--degree")c.degree=integer(v);else if(key=="--meshes"){c.meshes.clear();if(v.empty() || v.back()==',')throw std::invalid_argument("Empty mesh.");std::stringstream input(v);std::string token;while(std::getline(input,token,','))c.meshes.push_back(integer(token));}
    else if(key=="--t-end")c.end=real(v);else if(key=="--mu")c.mu=real(v);else if(key=="--kappa")c.kappa=real(v);else if(key=="--diffusivity")c.d=real(v);else if(key=="--prandtl")c.pr=real(v);
    else if(key=="--cfl")c.cfl=real(v);else if(key=="--cfl-parabolic")c.cflV=real(v);else if(key=="--problem")c.problem=v;else if(key=="--transport")c.transport=v;
    else if(key=="--geometry")c.geometry=v;else if(key=="--boundary")c.boundary=v;else if(key=="--integrator")c.method=v;else if(key=="--volume-form")c.form=v;else if(key=="--mode")c.mode=v;
    else if(key=="--flux")c.flux=v;else if(key=="--output-dir")c.output=v;else if(key=="--vtk")c.vtk=boolean(v);else if(key=="--log-interval")c.logInterval=integer(v);else if(key=="--max-steps")c.maxSteps=integer(v);
    else throw std::invalid_argument("Unknown PE NS option: "+key);
  }
  if(c.degree<1 || c.degree>1289 || c.meshes.empty() || c.logInterval<0 || c.maxSteps<1 || c.end<=0 || c.mu<0 || c.kappa<0 || c.d<0 || c.pr<=0 || c.cfl<=0 || c.cflV<=0 || c.output.empty())throw std::invalid_argument("Invalid PE NS degree/coefficients/time/CFL/output.");
  int previous=0;for(int k:c.meshes){if(k<=previous || k>std::numeric_limits<int>::max()/k/k)throw std::invalid_argument("Meshes must be positive, increasing, and fit integer element indices.");previous=k;}
  if(c.geometry!="cartesian" && c.geometry!="curvilinear")throw std::invalid_argument("Geometry: cartesian or curvilinear.");
  if(c.boundary!="periodic" && c.boundary!="dirichlet" && c.boundary!="walls-isothermal" && c.boundary!="walls-adiabatic")throw std::invalid_argument("Boundary: periodic, dirichlet, walls-isothermal or walls-adiabatic.");
  if(c.boundary.rfind("walls-",0)==0 && c.problem!="uniform")throw std::invalid_argument("All-wall verification uses stationary uniform flow.");
  if(c.method!="rk4" && c.method!="ssprk3" && c.method!="ck2n54")throw std::invalid_argument("Integrator: rk4, ssprk3 or ck2n54.");
  if(c.form!="split" && c.form!="standard")throw std::invalid_argument("Volume form: split or standard.");
  if(c.mode!="dg" && c.mode!="hybrid" && c.mode!="full-fv")throw std::invalid_argument("Mode: dg, hybrid or full-fv.");
  if(c.flux!="hllc" && c.flux!="rusanov")throw std::invalid_argument("Flux: hllc or rusanov.");
  return c;
}
std::string decimal(double x){std::ostringstream o;o<<std::fixed<<std::setprecision(10)<<x;auto s=o.str();while(s.back()=='0')s.pop_back();if(s.back()=='.')s+='0';return s;}
double order(double old,double current,double ratio){return old>1e-12 && current>1e-12?std::log(old/current)/std::log(ratio):std::numeric_limits<double>::quiet_NaN();}
const std::array<const char*,10> names{{"rho","u","v","w","p","T","Y_He","theta","rho_air","rho_helium"}};
struct Diagnostics {pe::Errors errors;Eigen::VectorXd integrals=Eigen::VectorXd::Zero(6);double rhoMin=1e300,pMin=1e300,tMin=1e300,yMin=1e300,yMax=-1e300,thetaMin=1e300,closure=0,diffusivity=0;};
double primaryError(const Config& c,const Diagnostics& d){return c.problem=="diffusion"?d.errors.l2(6):d.errors.combined;}
Diagnostics analyze(const pe::VerificationSolution3D& exact,const OrthonormalLegendre3D& ref,const Mesh3D& mesh,const Field3D& u,double time,MPI_Comm comm){
  Diagnostics d;mpiCollectiveTry(comm,"PE NS local diagnostics",[&]{
    d.errors=pe::localErrors(ref,mesh,u,exact,time);
    for(int e=0;e<u.numElements();++e)for(int q=0;q<ref.numNodes();++q){Eigen::VectorXd v(7);for(int k=0;k<7;++k)v(k)=u.var(k)(q,e);
      const auto& eq=exact.equation();d.rhoMin=std::min(d.rhoMin,eq.density(v));d.pMin=std::min(d.pMin,eq.pressure(v));d.tMin=std::min(d.tMin,eq.temperature(v));
      const double y=eq.massFractions(v)(1);d.yMin=std::min(d.yMin,y);d.yMax=std::max(d.yMax,y);d.thetaMin=std::min(d.thetaMin,eq.theta(v));d.closure=std::max(d.closure,std::abs(eq.pressureClosureMismatch(v)));
      d.diffusivity=std::max(d.diffusivity,exact.diffusion()->maxDiffusivity(v));
      for(int k=0;k<6;++k)d.integrals(k)+=ref.weights()(q)*mesh.jacobians()(q,e)*v(k);
    }
  });
  const double volume=mpiAllReduceSum(d.errors.volume,comm);d.errors.volume=volume;
  for(int v=0;v<10;++v){d.errors.l2(v)=std::sqrt(mpiAllReduceSum(d.errors.l2(v),comm)/volume);d.errors.linf(v)=mpiAllReduceMax(d.errors.linf(v),comm);}
  d.errors.combined=std::sqrt(d.errors.l2.head(5).squaredNorm()/5);
  for(int k=0;k<6;++k)d.integrals(k)=mpiAllReduceSum(d.integrals(k),comm);
  for(double* x:{&d.rhoMin,&d.pMin,&d.tMin,&d.yMin,&d.thetaMin})*x=mpiAllReduceMin(*x,comm);
  for(double* x:{&d.yMax,&d.closure,&d.diffusivity})*x=mpiAllReduceMax(*x,comm);return d;
}
void header(std::ostream& csv){csv<<"sample,problem,degree,mpi_ranks,num_elements_x,num_elements_y,num_elements_z,dofs,mesh_size,time,steps,rms_l2_error,primitive_rms_l2_error,observed_order,expected_order";
  for(const auto* n:names)csv<<','<<n<<"_rms_l2_error,"<<n<<"_linf_error,"<<n<<"_observed_order";
  csv<<",rho_min,pressure_min,temperature_min,Y_He_min,Y_He_max,theta_min,closure_mismatch_linf,max_diffusivity";
  for(const auto* n:{"momentum_x","momentum_y","momentum_z","energy","mass_air","mass_helium"})csv<<','<<n<<','<<n<<"_change";
  csv<<",dt_hyperbolic,dt_parabolic,dt_accepted,rejected_attempts,positivity_limited,positivity_failed,wall_time,geometry,boundary,transport,integrator,volume_form,mode\n";
}
void report(std::ostream& csv,const char* sample,const Config& c,int k,int ranks,int nodes,double time,int steps,
    const Diagnostics& d,const Diagnostics& initial,const Diagnostics* previous,int previousK,double dtH,double dtV,double dt,long long rejected,
    const PressureEquilibriumPositivityStatistics3D& limits,double wall,bool root,MPI_Comm comm){
  mpiCollectiveTry(comm,"PE NS history output",[&]{if(!root)return;
    const int expectedOrder=c.mode=="full-fv"?1:c.degree+1;
    const bool hasOrder=previous && c.problem!="uniform";const double combinedOrder=hasOrder?order(primaryError(c,*previous),primaryError(c,d),double(k)/previousK):std::numeric_limits<double>::quiet_NaN();
    std::cout<<sample<<": time = "<<decimal(time)<<", steps = "<<steps<<std::scientific<<std::setprecision(6)<<", rms_l2_error = "<<primaryError(c,d);
    if(std::isfinite(combinedOrder))std::cout<<", order = "<<std::defaultfloat<<std::setprecision(7)<<combinedOrder<<std::scientific<<std::setprecision(6);
    if(c.problem!="uniform")std::cout<<", expected = "<<expectedOrder;
    std::cout<<", variable_l2 = [";for(int v=0;v<10;++v)std::cout<<(v?", ":"")<<names[v]<<'='<<d.errors.l2(v);std::cout<<"]";
    if(hasOrder){std::cout<<", variable_orders = [";for(int v=0;v<10;++v)std::cout<<(v?", ":"")<<names[v]<<'='<<order(previous->errors.l2(v),d.errors.l2(v),double(k)/previousK);std::cout<<"]";}
    std::cout<<", species_mass_change = ["<<d.integrals(4)-initial.integrals(4)<<", "<<d.integrals(5)-initial.integrals(5)<<"], energy_change = "<<d.integrals(3)-initial.integrals(3)
        <<", rho_min = "<<d.rhoMin<<", pressure_min = "<<d.pMin<<", temperature_min = "<<d.tMin<<", Y_He_range = ["<<d.yMin<<", "<<d.yMax<<"], closure_mismatch_linf = "<<d.closure
        <<", dt_hyperbolic = "<<dtH<<", dt_parabolic = "<<dtV<<", rejected_attempts = "<<rejected<<", positivity_limited = "<<limits.limitedElements<<", wall_time = "<<std::fixed<<std::setprecision(3)<<wall<<" s\n"<<std::flush;
    csv<<sample<<','<<c.problem<<','<<c.degree<<','<<ranks<<','<<k<<','<<k<<','<<k<<','<<7LL*nodes*k*k*k<<','<<std::setprecision(17)<<1./k<<','<<decimal(time)<<','<<steps<<','<<primaryError(c,d)<<','<<d.errors.combined<<','<<combinedOrder<<','<<(c.problem=="uniform"?0:expectedOrder);
    for(int v=0;v<10;++v)csv<<','<<d.errors.l2(v)<<','<<d.errors.linf(v)<<','<<(hasOrder?order(previous->errors.l2(v),d.errors.l2(v),double(k)/previousK):std::numeric_limits<double>::quiet_NaN());
    csv<<','<<d.rhoMin<<','<<d.pMin<<','<<d.tMin<<','<<d.yMin<<','<<d.yMax<<','<<d.thetaMin<<','<<d.closure<<','<<d.diffusivity;
    for(int v=0;v<6;++v)csv<<','<<d.integrals(v)<<','<<d.integrals(v)-initial.integrals(v);
    csv<<','<<dtH<<','<<dtV<<','<<dt<<','<<rejected<<','<<limits.limitedElements<<','<<limits.failedElements<<','<<wall<<','<<c.geometry<<','<<c.boundary<<','<<c.transport<<','<<c.method<<','<<c.form<<','<<c.mode<<'\n';csv.flush();if(!csv)throw std::runtime_error("PE NS CSV write failed.");
  });
}
int run(const Config& c,const MPIEnvironment& mpi){const auto comm=mpi.communicator();const bool walls=c.boundary.rfind("walls-",0)==0;
  const pe::VerificationSolution3D exact(c.problem,c.mu,c.kappa,c.d,c.transport,c.pr,walls);auto eq=std::make_shared<pe::Equation>(exact.equation());
  const auto output=std::filesystem::path(c.output)/c.problem/c.geometry/c.boundary;std::ofstream csv;
  mpiCollectiveTry(comm,"PE NS output setup",[&]{if(!mpi.isRoot())return;std::filesystem::create_directories(output);csv.open(output/"pressure_equilibrium_ns_3d_mpi_history.csv");if(!csv)throw std::runtime_error("Cannot create PE NS CSV.");header(csv);
    std::cout<<"DGSEM 3D pressure-equilibrium multicomponent Navier-Stokes MPI verification\nProblem      : "<<c.problem<<"\nEquation     : "<<eq->name()<<" + stress / Fourier / species / diffusion enthalpy\nTheta        : independent advection, exactly zero viscous flux\nGradient vars: actual rho, u, v, w, T, Y_He, optional p_theta\nTransport    : "<<exact.diffusion()->transport().name()
        <<"\nGas gamma    : "<<eq->gammas().transpose()<<"\nGas R        : "<<eq->gasConstants().transpose();
    if(c.transport=="constant")std::cout<<"\nCoefficients : mu="<<c.mu<<", kappa="<<c.kappa<<", D="<<exact.diffusivity();
    else if(c.transport=="mu-pr")std::cout<<"\nCoefficients : mu="<<c.mu<<", Pr="<<c.pr<<", kappa=mu*cp_mix/Pr, D=0";
    else std::cout<<"\nCoefficients : Chapman-Enskog mu(T,Y), kappa(T,Y), D(T,p_theta); SI units, initial T=300 K";
    std::cout<<"\nDomain       : [0, 1]^3\nGeometry     : "<<c.geometry<<"\nBoundary     : "<<c.boundary<<"\nDegree       : "<<c.degree<<"\nMPI ranks    : "<<mpi.size()<<"\nMeshes       : ";for(int k:c.meshes)std::cout<<k<<' ';
    std::cout<<"\nTime span    : [0, "<<decimal(c.end)<<"]\nIntegrator   : "<<c.method<<"\nVolume form  : "<<c.form<<" / "<<c.mode<<"\nSurface/FV   : "<<c.flux<<"\nCFLs         : "<<c.cfl<<" / "<<c.cflV
        <<"\nError norm   : overintegrated volume-normalized RMS L2 and pointwise Linf, analysis degree 2N+3\nPrimary error: Y_He RMS for diffusion; combined rho/u/v/w/p RMS for MMS/uniform; all individual errors retained"
        <<"\nConservation : raw integral changes; MMS has source and nonperiodic boundaries have flux contributions\nOrder output : observed; expected N+1 for DG, 1 for full-FV; no automatic pass/fail; uniform is preservation only\nVTK output   : "<<(c.vtk?"final VTU pieces/PVTU for each mesh":"disabled")<<'\n'<<std::flush;
  });
  const OrthonormalLegendre3D ref(c.degree);Diagnostics previous;int previousK=0;
  for(int k:c.meshes){if(mpi.isRoot())std::cout<<"Starting degree "<<c.degree<<", Kx = "<<k<<", Ky = "<<k<<", Kz = "<<k<<'\n'<<std::flush;
    const StaticElementPartition3D partition(k,k,k,mpi.rank(),mpi.size());const bool periodic=c.boundary=="periodic";const CartesianPeriodicFaces3D periodicFaces{periodic,periodic,periodic};
    const auto local=c.geometry=="curvilinear"?buildStaticLocalCurvilinearHexMesh3D(k,k,k,ref,partition,examples::ns3d::periodicMmsMapping3D(.04),periodicFaces):buildStaticLocalCartesianMesh3D(0,1,0,1,0,1,k,k,k,ref,partition,periodicFaces);
    const auto& mesh=local.mesh();const MPIInterfaceExchangeCache3D exchange(local,ref,comm);
    auto hb=std::make_shared<HyperbolicBoundaryRegistry3D>();auto pb=std::make_shared<ParabolicBoundaryRegistry3D>();
    if(!periodic)for(const auto* face:{"left","right","bottom","top","front","back"}){
      if(walls){hb->registerBoundary(face,std::make_shared<PressureEquilibriumSlipWallBoundary3D>());
        pb->registerBoundary(face,std::make_shared<PressureEquilibriumNoSlipWallBoundary3D>(c.boundary=="walls-isothermal"?PressureEquilibriumWallThermalCondition3D::kIsothermal:PressureEquilibriumWallThermalCondition3D::kAdiabatic,Eigen::Vector3d::Zero(),exact.jets({0,0,0},0)[4].value));}
      else{const auto boundary=[&exact](const Eigen::Vector3d& x,double t){return exact.conservative(x,t);};hb->registerBoundary(face,std::make_shared<PressureEquilibriumAnalyticBoundary3D>(boundary));pb->registerBoundary(face,std::make_shared<PressureEquilibriumDirichletParabolicBoundary3D>(boundary));}
    }
    std::shared_ptr<HyperbolicNumericalFlux3D> flux=std::make_shared<PressureEquilibriumHLLCFlux3D>();if(c.flux=="rusanov")flux=std::make_shared<PressureEquilibriumRusanovFlux3D>();
    std::shared_ptr<VolumeIntegral3D> volume=std::make_shared<StandardVolumeIntegral3D>();if(c.form=="split")volume=std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<PressureEquilibriumSplitVolumeFlux3D>());
    if(c.mode!="dg")volume=std::make_shared<VolumeIntegralShockCapturingHG3D>(HennemannGassnerShockIndicator3D(),volume,flux,nullptr,SubcellFiniteVolumeReconstruction3D::kFirstOrder,c.mode=="full-fv"?HybridVolumeMode3D::kFullFiniteVolume:HybridVolumeMode3D::kIndicatorBlend);
    volume=std::make_shared<PressureEquilibriumVolumeIntegral3D>(volume,c.form=="split"?PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit:PressureEquilibriumThetaVolumeForm3D::kStandardAdvective);
    SourceTermFunction3D source;if(c.problem=="mms")source=[&exact](const HyperbolicEquation3D&,const Eigen::VectorXd&,const Eigen::Vector3d& x,double t){return exact.source(x,t);};
    DGSpatialOperator3D hyper(ref,local.meshPtr(),eq,flux,hb,volume,source);DGHyperbolicParabolicOperator3D spatial(hyper,std::make_shared<BR1ParabolicOperator3D>(ref,local,exact.diffusion(),pb));
    std::shared_ptr<HyperbolicParabolicTimeIntegrator3D> method=std::make_shared<RK4HyperbolicParabolicIntegrator3D>();if(c.method=="ssprk3")method=std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>();if(c.method=="ck2n54")method=std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>();
    auto hook=std::make_shared<PressureEquilibriumPositivityHook3D>();DGHyperbolicParabolicSolver3D solver(spatial,method,hook);Field3D u(7,ref.numNodes(),mesh.numElements());
    mpiCollectiveTry(comm,"PE NS initialization",[&]{for(int e=0;e<u.numElements();++e)for(int q=0;q<ref.numNodes();++q){const auto v=exact.conservative({mesh.x()(q,e),mesh.y()(q,e),mesh.z()(q,e)},0);for(int c=0;c<7;++c)u.var(c)(q,e)=v(c);}});
    const auto start=std::chrono::steady_clock::now();double time=0,dtH=0,dtV=0,dt=0;int steps=0;long long rejected=0;const auto initial=analyze(exact,ref,mesh,u,0,comm);
    const auto outputRow=[&](const char* sample,const Diagnostics& d,const Diagnostics* old){const auto limits=hook->globalCumulativeStatistics(comm);const double wall=mpiAllReduceMax(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count(),comm);
      report(csv,sample,c,k,mpi.size(),ref.numNodes(),time,steps,d,initial,old,previousK,dtH,dtV,dt,rejected,limits,wall,mpi.isRoot(),comm);};
    outputRow("Initial",initial,nullptr);
    while(time<c.end){if(steps>=c.maxSteps)throw std::runtime_error("Maximum steps reached before requested PE NS final time.");
      dtH=solver.estimateGlobalHyperbolicDt(u,c.cfl,comm);dtV=solver.estimateGlobalParabolicDt(u,c.cflV,comm);dt=std::min({dtH,dtV,c.end-time});
      const auto step=solver.advanceOneStepWithMPIInterfaceFacesAndRetry(u,time,dt,local,exchange);dt=step.acceptedTimeStep;rejected+=step.rejectedAttempts;time=dt>=c.end-time?c.end:time+dt;++steps;
      if(time<c.end && c.logInterval>0 && steps%c.logInterval==0)outputRow("Progress",analyze(exact,ref,mesh,u,time,comm),nullptr);
    }
    const auto final=analyze(exact,ref,mesh,u,time,comm);outputRow("Final",final,previousK>0?&previous:nullptr);previous=final;previousK=k;
    if(c.vtk){Field3D view(16,ref.numNodes(),mesh.numElements());mpiCollectiveTry(comm,"PE NS VTK fields",[&]{for(int e=0;e<u.numElements();++e)for(int q=0;q<ref.numNodes();++q){Eigen::VectorXd state(7);for(int v=0;v<7;++v)state(v)=u.var(v)(q,e);
      const auto o=exact.observable(state);for(int v=0;v<10;++v)view.var(v)(q,e)=o(v);view.var(10)(q,e)=eq->equationOfStatePressure(state);view.var(11)(q,e)=eq->pressureClosureMismatch(state);
      const auto p=exact.diffusion()->transportProperties(exact.diffusion()->gradientVariables(state));view.var(12)(q,e)=p.dynamicViscosity;view.var(13)(q,e)=p.thermalConductivity;view.var(14)(q,e)=p.speciesDiffusivities(1);view.var(15)(q,e)=exact.diffusion()->maxDiffusivity(state);}});
      VtuOutputOptions3D options;options.format=VtuDataFormat3D::kAppendedRaw;writeMPIFieldSolutionVtu3D(output,"pe_ns_k"+std::to_string(k)+"_final",ref,mesh,local,view,{"density","velocity_x","velocity_y","velocity_z","pressure_theta","temperature","Y_He","theta","rho_air","rho_helium","pressure_EOS","closure_mismatch","mu","kappa","D_He","max_diffusivity"},time,options,comm);}
  }
  if(mpi.isRoot())std::cout<<"CSV: "<<output/"pressure_equilibrium_ns_3d_mpi_history.csv"<<'\n';return 0;
}
}
int main(int argc,char** argv){const dgsem::MPIEnvironment mpi(argc,argv);try{return run(parse(argc,argv),mpi);}catch(const std::exception& e){std::cerr<<"Rank "<<mpi.rank()<<": PE NS error: "<<e.what()<<'\n';return 1;}}
