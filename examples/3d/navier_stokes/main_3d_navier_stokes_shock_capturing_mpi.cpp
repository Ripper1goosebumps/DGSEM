#include "dgsem3d.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace dgsem;
namespace fs=std::filesystem;
struct Config {
  std::string problem="sod",volume="hybrid",surface="rusanov",fv="rusanov";
  std::string reconstruction="first-order",integrator="ssprk3",output;
  int degree=3,nx=32,ny=32,nz=32,logInterval=100,maxSteps=1000000;
  double end=.15,mu=.001,pr=.72,gamma=1.4,cfl=.08,cflV=.1;
  double alphaMax=.5,alphaMin=.001,rhoFloor=1e-12,pFloor=1e-12;
  bool smooth=true,vtk=false;
  HyperbolicParabolicStepRetryOptions3D retry;
};
bool boolean(const std::string& text) {
  if(text=="true") return true;
  if(text=="false") return false;
  throw std::invalid_argument("Expected true or false, received: "+text);
}
int integer(const std::string& text) {
  std::size_t used=0; const int value=std::stoi(text,&used);
  if(used!=text.size()) throw std::invalid_argument("Invalid integer: "+text);
  return value;
}
double real(const std::string& text) {
  std::size_t used=0; const double value=std::stod(text,&used);
  if(used!=text.size() || !std::isfinite(value)) throw std::invalid_argument("Invalid finite number: "+text);
  return value;
}
Config parse(int argc,char** argv) {
  Config c; std::map<std::string,std::string> args;
  for(int i=1;i<argc;++i) {
    const std::string a=argv[i]; const auto eq=a.find('=');
    if(a.rfind("--",0)!=0 || eq==std::string::npos || !args.emplace(a.substr(2,eq-2),a.substr(eq+1)).second)
      throw std::invalid_argument("Use each --option=value once: "+a);
  }
  if(args.count("elements")) c.nx=c.ny=c.nz=integer(args.at("elements"));
  for(const auto& [key,value]:args) {
    if(key=="elements") continue;
    if(key=="problem") c.problem=value;
    else if(key=="degree") c.degree=integer(value);
    else if(key=="elements-x") c.nx=integer(value);
    else if(key=="elements-y") c.ny=integer(value);
    else if(key=="elements-z") c.nz=integer(value);
    else if(key=="volume-form") c.volume=value;
    else if(key=="surface-flux") c.surface=value;
    else if(key=="fv-flux") c.fv=value;
    else if(key=="reconstruction") c.reconstruction=value;
    else if(key=="integrator") c.integrator=value;
    else if(key=="output-dir") c.output=value;
    else if(key=="mu") c.mu=real(value);
    else if(key=="prandtl") c.pr=real(value);
    else if(key=="gamma") c.gamma=real(value);
    else if(key=="t-end") c.end=real(value);
    else if(key=="cfl") c.cfl=real(value);
    else if(key=="cfl-parabolic") c.cflV=real(value);
    else if(key=="alpha-max") c.alphaMax=real(value);
    else if(key=="alpha-min") c.alphaMin=real(value);
    else if(key=="alpha-smooth") c.smooth=boolean(value);
    else if(key=="density-floor") c.rhoFloor=real(value);
    else if(key=="pressure-floor") c.pFloor=real(value);
    else if(key=="retry-attempts") c.retry.maximumAttempts=integer(value);
    else if(key=="retry-factor") c.retry.reductionFactor=real(value);
    else if(key=="minimum-dt") c.retry.minimumTimeStep=real(value);
    else if(key=="log-interval") c.logInterval=integer(value);
    else if(key=="max-steps") c.maxSteps=integer(value);
    else if(key=="vtk") c.vtk=boolean(value);
    else throw std::invalid_argument("Unknown option: --"+key);
  }
  if(c.problem!="sod" && c.problem!="blast" && c.problem!="uniform") throw std::invalid_argument("problem: sod|blast|uniform.");
  if(c.problem=="blast" && !args.count("t-end")) c.end=.05;
  if(c.volume!="hybrid" && c.volume!="full-fv" && c.volume!="ranocha" && c.volume!="standard") throw std::invalid_argument("volume-form: hybrid|full-fv|ranocha|standard.");
  if(c.reconstruction!="first-order" && c.reconstruction!="muscl-minmod" && c.reconstruction!="muscl-mc") throw std::invalid_argument("Unknown reconstruction.");
  if(c.integrator!="rk4" && c.integrator!="ssprk3" && c.integrator!="ck2n54") throw std::invalid_argument("Unknown integrator.");
  if((c.surface!="rusanov" && c.surface!="hllc") || (c.fv!="rusanov" && c.fv!="hllc")) throw std::invalid_argument("Flux: rusanov|hllc.");
  if(c.degree<1 || c.nx<1 || c.ny<1 || c.nz<1 || c.logInterval<1 || c.maxSteps<1 ||
      c.end<0 || c.mu<0 || c.pr<=0 || c.gamma<=1 || c.cfl<=0 || c.cflV<=0 ||
      c.rhoFloor<=0 || c.pFloor<=0 || c.retry.maximumAttempts<1 ||
      c.retry.reductionFactor<=0 || c.retry.reductionFactor>=1 || c.retry.minimumTimeStep<=0)
    throw std::invalid_argument("Invalid NS shock-capturing parameter range.");
  if(c.vtk && c.output.empty()) throw std::invalid_argument("--vtk=true requires --output-dir.");
  HennemannGassnerShockIndicator3D(c.alphaMax,c.alphaMin,c.smooth);
  return c;
}
std::shared_ptr<HyperbolicNumericalFlux3D> flux(const std::string& name) {
  if(name=="hllc") return std::make_shared<HLLCFlux3D>();
  return std::make_shared<RusanovFlux3D>();
}
std::shared_ptr<HyperbolicParabolicTimeIntegrator3D> method(const Config& c) {
  if(c.integrator=="rk4") return std::make_shared<RK4HyperbolicParabolicIntegrator3D>();
  if(c.integrator=="ck2n54") return std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>();
  return std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>();
}
Eigen::VectorXd node(const Field3D& u,int q,int e) {
  Eigen::VectorXd value(u.numVars());
  for(int v=0;v<u.numVars();++v) value(v)=u.var(v)(q,e);
  return value;
}
Eigen::VectorXd blending(const DGHyperbolicParabolicOperator3D& spatial,const Field3D& u,
    const StaticLocalMesh3D& local,const MPIInterfaceExchangeCache3D& exchange) {
  const auto* hg=dynamic_cast<const VolumeIntegralShockCapturingHG3D*>(&spatial.hyperbolicOperator().volumeIntegral());
  if(!hg) return Eigen::VectorXd::Zero(local.numLocalElements());
  if(hg->mode()==HybridVolumeMode3D::kFullFiniteVolume) return Eigen::VectorXd::Ones(local.numLocalElements());
  return hg->indicator().computeAlphaWithMPIInterfaceFaces(spatial.reference(),local.mesh(),
      spatial.equation(),u,local,exchange);
}
struct Diagnostics {
  EulerState3D total=EulerState3D::Zero(),rate=EulerState3D::Zero(),netOut=EulerState3D::Zero(),balance=EulerState3D::Zero();
  double rhoMin=std::numeric_limits<double>::infinity(),rhoMax=0,pMin=std::numeric_limits<double>::infinity(),pMax=0;
  double tMin=std::numeric_limits<double>::infinity(),tMax=0,alphaMax=0,alphaMean=0,active=0;
};
Diagnostics analyze(const DGHyperbolicParabolicOperator3D& spatial,const BR1ParabolicOperator3D& br1,
    const Field3D& u,double time,const StaticLocalMesh3D& local,const MPIInterfaceExchangeCache3D& exchange) {
  const auto comm=exchange.communicator(); const auto& ref=spatial.reference(); const auto& mesh=local.mesh();
  const auto& h=spatial.hyperbolicOperator(); const auto& eq=dynamic_cast<const EulerEquation3D&>(h.equation());
  const auto alpha=blending(spatial,u,local,exchange);
  const auto gradient=br1.computeGradientWithMPIInterfaceFaces(u,time,local,exchange);
  const auto rhs=spatial.computeRHSWithMPIInterfaceFaces(u,time,local,exchange);
  Diagnostics d;
  mpiCollectiveTry(comm,"NS shock diagnostics",[&] {
    const auto w=br1.computeGradientVariables(u);
    for(int e=0;e<u.numElements();++e) {
      d.alphaMean+=alpha(e); d.alphaMax=std::max(d.alphaMax,alpha(e)); d.active+=alpha(e)>0 ? 1:0;
      for(int q=0;q<ref.numNodes();++q) {
        const auto primitive=eq.conservativeToPrimitive(node(u,q,e)); const double temperature=primitive(4)/primitive(0);
        d.rhoMin=std::min(d.rhoMin,primitive(0));d.rhoMax=std::max(d.rhoMax,primitive(0));
        d.pMin=std::min(d.pMin,primitive(4));d.pMax=std::max(d.pMax,primitive(4));
        d.tMin=std::min(d.tMin,temperature);d.tMax=std::max(d.tMax,temperature);
        const double weight=ref.weights()(q)*mesh.jacobians()(q,e);
        for(int v=0;v<5;++v) { d.total(v)+=weight*u.var(v)(q,e);d.rate(v)+=weight*rhs.var(v)(q,e); }
      }
    }
    for(const auto& face:br1.meshCache().boundaryFaces) {
      if(face.boundaryName.rfind("mpi_",0)==0) continue;
      for(int a=0;a<ref.numFaceNodes();++a) {
        const int e=face.element,q=ref.faceNodeIndices()(face.localFace,a),row=face.localFace*ref.numFaceNodes()+a;
        HyperbolicFaceGeometry3D hf; hf.boundaryName=face.boundaryName;hf.element=e;hf.localFace=face.localFace;hf.localNode=a;
        hf.coordinate={mesh.faceNodeX()(row,e),mesh.faceNodeY()(row,e),mesh.faceNodeZ()(row,e)};
        hf.outwardNormal={mesh.faceNormalsX()(row,e),mesh.faceNormalsY()(row,e),mesh.faceNormalsZ()(row,e)};
        hf.surfaceJacobian=mesh.faceJacobians()(row,e);
        ParabolicFaceGeometry3D pf;pf.boundaryName=hf.boundaryName;pf.element=e;pf.localFace=hf.localFace;pf.localNode=a;
        pf.coordinate=hf.coordinate;pf.outwardNormal=hf.outwardNormal;pf.surfaceJacobian=hf.surfaceJacobian;
        const auto adv=h.hyperbolicBoundary().numericalFlux(h.equation(),h.numericalFlux(),hf,node(u,q,e),time);
        const auto visc=br1.parabolicBoundary().normalViscousFlux(br1.diffusion(),pf,node(w,q,e),
            node(gradient.dWdx(),q,e),node(gradient.dWdy(),q,e),node(gradient.dWdz(),q,e),time);
        d.netOut+=ref.faceWeights()(a)*hf.surfaceJacobian*(adv-visc);
      }
    }
    for(int v=0;v<5;++v) if(!rhs.var(v).allFinite()) throw std::runtime_error("Nonfinite NS shock RHS.");
  });
  for(int v=0;v<5;++v) {
    d.total(v)=mpiAllReduceSum(d.total(v),comm);d.rate(v)=mpiAllReduceSum(d.rate(v),comm);d.netOut(v)=mpiAllReduceSum(d.netOut(v),comm);
    d.balance(v)=d.rate(v)+d.netOut(v);
    if(!std::isfinite(d.total(v)) || !std::isfinite(d.balance(v))) throw std::runtime_error("Nonfinite NS shock budget.");
  }
  for(double* x:{&d.rhoMin,&d.pMin,&d.tMin}) *x=mpiAllReduceMin(*x,comm);
  for(double* x:{&d.rhoMax,&d.pMax,&d.tMax,&d.alphaMax}) *x=mpiAllReduceMax(*x,comm);
  const double elements=mpiAllReduceSum(double(local.numLocalElements()),comm);
  d.alphaMean=mpiAllReduceSum(d.alphaMean,comm)/elements;d.active=mpiAllReduceSum(d.active,comm)/elements;
  return d;
}

int run(const Config& c,const MPIEnvironment& mpi) {
  const auto start=std::chrono::steady_clock::now();const auto comm=mpi.communicator();
  const OrthonormalLegendre3D ref(c.degree);const EulerEquation3D equation(c.gamma);
  const HennemannGassnerShockIndicator3D indicator(c.alphaMax,c.alphaMin,c.smooth);
  std::unique_ptr<StaticLocalMesh3D> local;
  mpiCollectiveTry(comm,"NS shock local mesh",[&] {
    if(1LL*c.nx*c.ny*c.nz<mpi.size()) throw std::invalid_argument("More ranks than elements.");
    local=std::make_unique<StaticLocalMesh3D>(buildStaticLocalCartesianMesh3D(0,1,0,1,0,1,c.nx,c.ny,c.nz,ref,
        StaticElementPartition3D(c.nx,c.ny,c.nz,mpi.rank(),mpi.size()),{c.problem!="sod",true,true}));
    if(!local->hasMesh()) throw std::invalid_argument("Empty MPI ranks unsupported.");
  });
  const MPIInterfaceExchangeCache3D exchange(*local,ref,comm);
  std::shared_ptr<BR1ParabolicOperator3D> br1;std::shared_ptr<DGHyperbolicParabolicOperator3D> spatial;
  std::shared_ptr<EulerPositivityPreservingHook3D> limiter;Field3D state;
  mpiCollectiveTry(comm,"NS shock operator setup",[&] {
    auto hb=std::make_shared<HyperbolicBoundaryRegistry3D>();auto pb=std::make_shared<ParabolicBoundaryRegistry3D>();
    if(c.problem=="sod") {
      makeCharacteristicFarfieldNavierStokesBoundary3D(EulerPrimitiveState3D{1,0,0,0,1}).registerBoundary("left",*hb,*pb);
      makeCharacteristicFarfieldNavierStokesBoundary3D(EulerPrimitiveState3D{.125,0,0,0,.1}).registerBoundary("right",*hb,*pb);
    }
    std::shared_ptr<VolumeIntegral3D> volume=std::make_shared<StandardVolumeIntegral3D>();
    auto dg=std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<EulerRanochaFlux3D>());
    if(c.volume=="ranocha") volume=dg;
    if(c.volume=="hybrid" || c.volume=="full-fv") {
      auto recon=SubcellFiniteVolumeReconstruction3D::kFirstOrder;
      if(c.reconstruction=="muscl-minmod") recon=SubcellFiniteVolumeReconstruction3D::kMUSCLMinmodPrimitiveInner;
      if(c.reconstruction=="muscl-mc") recon=SubcellFiniteVolumeReconstruction3D::kMUSCLMonotonizedCentralPrimitiveInner;
      volume=std::make_shared<VolumeIntegralShockCapturingHG3D>(indicator,dg,flux(c.fv),nullptr,recon,
          c.volume=="full-fv" ? HybridVolumeMode3D::kFullFiniteVolume:HybridVolumeMode3D::kIndicatorBlend);
    }
    DGSpatialOperator3D h(ref,local->meshPtr(),std::make_shared<EulerEquation3D>(equation),flux(c.surface),hb,volume);
    br1=std::make_shared<BR1ParabolicOperator3D>(ref,*local,std::make_shared<CompressibleNavierStokesDiffusion3D>(equation,c.mu,c.pr),pb);
    spatial=std::make_shared<DGHyperbolicParabolicOperator3D>(h,br1);
    limiter=std::make_shared<EulerPositivityPreservingHook3D>(c.rhoFloor,c.pFloor);
    state=h.sample([&](double x,double y,double z) {
      if(c.problem=="uniform") return equation.primitiveToConservative(1,.2,-.1,.05,1);
      if(c.problem=="sod") return x<.5 ? equation.primitiveToConservative(1,0,0,0,1):equation.primitiveToConservative(.125,0,0,0,.1);
      const double r2=(x-.5)*(x-.5)+(y-.5)*(y-.5)+(z-.5)*(z-.5);
      return equation.primitiveToConservative(1,0,0,0,r2<.04 ? 10:1);
    });
  });
  limiter->applyWithMPI(spatial->hyperbolicOperator(),state,comm);
  const auto rk=method(c);DGHyperbolicParabolicSolver3D solver(*spatial,rk,limiter);
  if(mpi.isRoot()) {
    std::cout<<"DGSEM 3D single-component Navier-Stokes DG/FV shock-capturing MPI\nProblem      : "<<c.problem
        <<"\nEquation     : ideal-gas NS, constant mu, R=1; gamma="<<c.gamma<<", mu="<<c.mu<<", Pr="<<c.pr
        <<"\nGeometry     : Cartesian [0,1]^3\nDegree       : "<<c.degree<<"\nMesh         : "<<c.nx<<" x "<<c.ny<<" x "<<c.nz
        <<"\nMPI ranks    : "<<mpi.size()<<"\nDOFs         : "<<5LL*ref.numNodes()*c.nx*c.ny*c.nz
        <<"\nVolume form  : "<<spatial->hyperbolicOperator().volumeIntegral().name()
        <<"\nSurface flux : "<<c.surface<<"\nHG settings  : rho*p, alpha_max="<<c.alphaMax<<", alpha_min="<<c.alphaMin<<", MPI smoothing="<<c.smooth<<" (used in hybrid mode)"
        <<"\nViscous form : independent BR1 stress + heat conduction (not multiplied by 1-alpha)"
        <<"\nIntegrator   : "<<rk->name()<<"; conservative positivity scaling at every stage; full-step rollback/retry"
        <<"\nFloors       : density="<<c.rhoFloor<<", pressure="<<c.pFloor
        <<"\nRetry        : attempts="<<c.retry.maximumAttempts<<", factor="<<c.retry.reductionFactor<<", minimum_dt="<<c.retry.minimumTimeStep
        <<"\nBoundary     : "<<(c.problem=="sod" ? "x characteristic reservoirs + extrapolated viscous flux; y,z periodic":"periodic in all directions")
        <<"\nInitial data : "<<(c.problem=="sod" ? "x<0.5: rho=1,p=1; x>=0.5: rho=0.125,p=0.1; velocity=0":
            (c.problem=="blast" ? "rho=1, velocity=0; sphere center=(0.5,0.5,0.5), radius=0.2; p_inside=10,p_outside=1":
             "rho=1, velocity=(0.2,-0.1,0.05), p=1"))
        <<"\nTime span    : [0, "<<std::fixed<<std::setprecision(8)<<c.end<<"]\n"<<std::defaultfloat
        <<"CFL / CFL_v  : "<<c.cfl<<" / "<<c.cflV
        <<"\nRate balance : integral(RHS) + net outward numerical (advective-viscous) flux; instantaneous, source=0"
        <<"\nChanges      : raw conservative changes; open-boundary transport is included for sod"
        <<"\nVTK output   : "<<(c.vtk ? "final binary VTU pieces + PVTU":"disabled")<<"\n"<<std::flush;
  }
  std::ofstream csv;
  mpiCollectiveTry(comm,"NS shock CSV setup",[&] {
    if(!mpi.isRoot() || c.output.empty()) return;
    fs::create_directories(c.output);csv.open(fs::path(c.output)/"ns_shock_capturing_3d_mpi_history.csv");
    if(!csv) throw std::runtime_error("Cannot open NS shock CSV.");
    csv<<"sample,problem,degree,mpi_ranks,num_elements_x,num_elements_y,num_elements_z,dofs,time,steps,dt_hyperbolic,dt_parabolic,dt_accepted,rejected_attempts,rho_min,rho_max,pressure_min,pressure_max,temperature_min,temperature_max,alpha_max,alpha_mean,active_fraction,limited_elements,density_limited_elements,pressure_limited_elements,failed_elements";
    for(const char* prefix:{"change","rate_balance","net_outward_flux"}) for(const char* v:{"mass","momentum_x","momentum_y","momentum_z","energy"}) csv<<','<<prefix<<'_'<<v;
    csv<<",wall_time,mu,prandtl,gamma,volume_form,reconstruction,surface_flux,fv_flux,integrator\n";
  });
  double time=0,dtH=0,dtV=0,dt=0;int steps=0;long long rejected=0;
  const auto initial=analyze(*spatial,*br1,state,0,*local,exchange);
  auto output=[&](const char* sample,const Diagnostics& d) {
    const auto pos=limiter->globalCumulativeStatistics(comm);
    const double wall=mpiAllReduceMax(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count(),comm);
    mpiCollectiveTry(comm,"NS shock history output",[&] {
      if(!mpi.isRoot()) return;
      std::cout<<sample<<": time = "<<std::fixed<<std::setprecision(8)<<time<<", steps = "<<steps<<std::scientific<<std::setprecision(6)
          <<", rho_range = ["<<d.rhoMin<<", "<<d.rhoMax<<"], pressure_range = ["<<d.pMin<<", "<<d.pMax<<"], temperature_range = ["<<d.tMin<<", "<<d.tMax
          <<"], alpha_max = "<<d.alphaMax<<", alpha_mean = "<<d.alphaMean<<", active_fraction = "<<d.active
          <<", dt_hyperbolic = "<<dtH<<", dt_parabolic = "<<dtV<<", dt_accepted = "<<dt
          <<", limited_elements = "<<pos.limitedElements<<", rejected_attempts = "<<rejected
          <<", mass_change = "<<d.total(0)-initial.total(0)<<", energy_change = "<<d.total(4)-initial.total(4)<<", rate_balance = [";
      for(int v=0;v<5;++v) std::cout<<(v ? ", ":"")<<d.balance(v);
      std::cout<<"], wall_time = "<<std::fixed<<std::setprecision(3)<<wall<<" s"<<std::endl;
      if(!csv.is_open()) return;
      csv<<sample<<','<<c.problem<<','<<c.degree<<','<<mpi.size()<<','<<c.nx<<','<<c.ny<<','<<c.nz<<','<<5LL*ref.numNodes()*c.nx*c.ny*c.nz
          <<','<<std::fixed<<std::setprecision(17)<<time<<std::defaultfloat<<','<<steps<<','<<dtH<<','<<dtV<<','<<dt<<','<<rejected
          <<','<<d.rhoMin<<','<<d.rhoMax<<','<<d.pMin<<','<<d.pMax<<','<<d.tMin<<','<<d.tMax<<','<<d.alphaMax<<','<<d.alphaMean<<','<<d.active
          <<','<<pos.limitedElements<<','<<pos.densityLimitedElements<<','<<pos.pressureLimitedElements<<','<<pos.failedElements;
      for(int v=0;v<5;++v) csv<<','<<d.total(v)-initial.total(v);
      for(int v=0;v<5;++v) csv<<','<<d.balance(v);
      for(int v=0;v<5;++v) csv<<','<<d.netOut(v);
      csv<<','<<wall<<','<<c.mu<<','<<c.pr<<','<<c.gamma<<','<<c.volume<<','<<c.reconstruction<<','<<c.surface<<','<<c.fv<<','<<c.integrator<<'\n';
      csv.flush();if(!csv) throw std::runtime_error("Cannot write NS shock CSV.");
    });
  };
  dtH=solver.estimateGlobalHyperbolicDt(state,c.cfl,comm);dtV=solver.estimateGlobalParabolicDt(state,c.cflV,comm);
  output("Initial",initial);
  while(time<c.end) {
    if(steps>=c.maxSteps) throw std::runtime_error("NS shock reached --max-steps before t_end.");
    dtH=solver.estimateGlobalHyperbolicDt(state,c.cfl,comm);dtV=solver.estimateGlobalParabolicDt(state,c.cflV,comm);
    const double remaining=c.end-time,requested=std::min({dtH,dtV,remaining});
    const auto accepted=solver.advanceOneStepWithMPIInterfaceFacesAndRetry(state,time,requested,*local,exchange,c.retry);
    dt=accepted.acceptedTimeStep;rejected+=accepted.rejectedAttempts;
    time=dt>=remaining ? c.end:time+dt;++steps;
    if(time<c.end && steps%c.logInterval==0) output("Progress",analyze(*spatial,*br1,state,time,*local,exchange));
  }
  output("Final",analyze(*spatial,*br1,state,time,*local,exchange));
  if(c.vtk) {
    const auto alpha=blending(*spatial,state,*local,exchange);Field3D fields;
    mpiCollectiveTry(comm,"NS shock VTK sampling",[&] {
      fields=Field3D(7,ref.numNodes(),state.numElements());
      for(int e=0;e<state.numElements();++e) for(int q=0;q<ref.numNodes();++q) {
        const auto p=equation.conservativeToPrimitive(node(state,q,e));
        for(int v=0;v<5;++v) fields.var(v)(q,e)=p(v);
        fields.var(5)(q,e)=p(4)/p(0);fields.var(6)(q,e)=alpha(e);
      }
    });
    VtuOutputOptions3D options;options.format=VtuDataFormat3D::kAppendedRaw;
    writeMPIFieldSolutionVtu3D(fs::path(c.output)/"vtk","ns_shock_"+c.problem+"_final",ref,local->mesh(),*local,fields,
        {"density","velocity_x","velocity_y","velocity_z","pressure","temperature","alpha"},time,options,comm);
  }
  if(mpi.isRoot() && !c.output.empty()) std::cout<<"Output       : "<<c.output<<std::endl;
  return 0;
}
} // namespace
int main(int argc,char** argv) {
  const MPIEnvironment mpi(argc,argv);
  try {
    if(argc==2 && std::string(argv[1])=="--help") {
      if(mpi.isRoot()) std::cout<<"NS3D DG/FV shock-capturing MPI; --option=value\n"
          <<"--problem=sod|blast|uniform --degree=3 --elements=32 [--elements-x=32 --elements-y=32 --elements-z=32]\n"
          <<"--mu=0.001 --prandtl=0.72 --gamma=1.4 --t-end=0.15 (blast default 0.05)\n"
          <<"--volume-form=hybrid|full-fv|ranocha|standard --surface-flux=rusanov|hllc --fv-flux=rusanov|hllc\n"
          <<"--reconstruction=first-order|muscl-minmod|muscl-mc --alpha-max=0.5 --alpha-min=0.001 --alpha-smooth=true\n"
          <<"--integrator=ssprk3|rk4|ck2n54 --cfl=0.08 --cfl-parabolic=0.1\n"
          <<"--density-floor=1e-12 --pressure-floor=1e-12 --retry-attempts=8 --retry-factor=0.5 --minimum-dt=1e-14\n"
          <<"--log-interval=100 --max-steps=1000000 --output-dir=path (empty disables CSV) --vtk=false (final only)\n";
      return 0;
    }
    Config c;mpiCollectiveTry(mpi.communicator(),"NS shock CLI",[&] { c=parse(argc,argv); });
    return run(c,mpi);
  } catch(const std::exception& error) { if(mpi.isRoot()) std::cerr<<"NS shock error: "<<error.what()<<'\n';return 1; }
}
