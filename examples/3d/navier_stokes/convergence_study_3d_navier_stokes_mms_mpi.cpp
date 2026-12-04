#include "manufactured_solution_3d.hpp"
#include "curvilinear_mms_mesh_3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {
using namespace dgsem;
namespace ns = dgsem::examples::ns3d;

struct Config {
  int degree=3;
  int geometryDegree=0; // zero follows the solution degree
  std::vector<int> meshes{10,20,40};
  double endTime=.2, cfl=.15, cflParabolic=.15, mu=.01, prandtl=.72;
  double warpAmplitude=.04;
  std::string geometry="cartesian";
  std::string integrator="rk4", volume="ranocha",
      csv="docs/results/3d/navier_stokes/mms_mpi/ns_mms_3d_mpi_convergence.csv";
};
const std::array<const char*,5> names{{"rho","u","v","w","p"}};

Config parse(int argc, char** argv) {
  Config config;
  for (int i=1; i<argc; ++i) {
    const std::string argument(argv[i]);
    const auto equals=argument.find('=');
    if (equals==std::string::npos) throw std::invalid_argument("Expected --option=value: "+argument);
    const auto key=argument.substr(0,equals), value=argument.substr(equals+1);
    if (key=="--degree") config.degree=std::stoi(value);
    else if (key=="--geometry") config.geometry=value;
    else if (key=="--geometry-degree") config.geometryDegree=std::stoi(value);
    else if (key=="--warp-amplitude") config.warpAmplitude=std::stod(value);
    else if (key=="--meshes") {
      config.meshes.clear();
      std::stringstream stream(value);
      std::string token;
      while (std::getline(stream,token,',')) {
        if (token.empty()) throw std::invalid_argument("Empty mesh size.");
        config.meshes.push_back(std::stoi(token));
      }
    } else if (key=="--t-end") config.endTime=std::stod(value);
    else if (key=="--cfl") config.cfl=std::stod(value);
    else if (key=="--cfl-parabolic") config.cflParabolic=std::stod(value);
    else if (key=="--mu") config.mu=std::stod(value);
    else if (key=="--prandtl") config.prandtl=std::stod(value);
    else if (key=="--integrator") config.integrator=value;
    else if (key=="--volume-form") config.volume=value;
    else if (key=="--csv") config.csv=value;
    else throw std::invalid_argument("Unknown option: "+key);
  }
  if (config.degree<1 || config.meshes.empty()) throw std::invalid_argument("Invalid degree/mesh list.");
  if (config.geometry!="cartesian" && config.geometry!="curvilinear")
    throw std::invalid_argument("Geometry: cartesian or curvilinear.");
  if (config.geometryDegree<0) throw std::invalid_argument("Geometry degree must be nonnegative (0 follows N).");
  (void)ns::periodicMmsMapping3D(config.warpAmplitude);
  if (config.geometryDegree==0) config.geometryDegree=config.degree;
  // Preserve the original Cartesian output location, but do not overwrite it
  // accidentally when selecting a curved study without an explicit --csv.
  bool explicitCsv=false;
  for (int i=1; i<argc; ++i) explicitCsv |= std::string(argv[i]).rfind("--csv=",0)==0;
  if (!explicitCsv && config.geometry=="curvilinear")
    config.csv="docs/results/3d/navier_stokes/curvilinear_mms_mpi/ns_curvilinear_mms_3d_mpi_convergence.csv";
  int previous=0;
  for (int k : config.meshes) {
    if (k<=previous) throw std::invalid_argument("Mesh sizes must be positive and strictly increasing.");
    if (k>std::numeric_limits<int>::max()/k/k)
      throw std::invalid_argument("K^3 exceeds the mesh's integer index capacity.");
    previous=k;
  }
  for (double value : {config.endTime,config.cfl,config.cflParabolic,config.prandtl}) {
    if (!std::isfinite(value) || value<=0) throw std::invalid_argument("Time/CFL/Pr must be finite positive.");
  }
  if (!std::isfinite(config.mu) || config.mu<0) throw std::invalid_argument("mu must be finite nonnegative.");
  if (config.volume!="standard" && config.volume!="ranocha") throw std::invalid_argument("Volume form: standard or ranocha.");
  if (config.integrator!="rk4" && config.integrator!="ssprk3" && config.integrator!="ck2n54") {
    throw std::invalid_argument("Integrator: rk4, ssprk3 or ck2n54.");
  }
  return config;
}
std::shared_ptr<HyperbolicParabolicTimeIntegrator3D> makeIntegrator(const std::string& name) {
  if (name=="rk4") return std::make_shared<RK4HyperbolicParabolicIntegrator3D>();
  if (name=="ssprk3") return std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>();
  return std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>();
}
double totalMass(const DGHyperbolicParabolicOperator3D& spatial, const Field3D& state, MPI_Comm comm) {
  double mass=0;
  for (int e=0; e<spatial.numElements(); ++e) {
    mass+=(spatial.reference().weights().array()*spatial.mesh().jacobians().col(e).array()*
        state.var(0).col(e).array()).sum();
  }
  return mpiAllReduceSum(mass,comm);
}
void printVariables(const EulerState3D& values) {
  std::cout << '[';
  for (int v=0; v<5; ++v) std::cout << (v ? ", " : "") << names[v] << '=' << values(v);
  std::cout << ']';
}

int run(const Config& config, const MPIEnvironment& mpi) {
  const auto comm=mpi.communicator();
  const ns::ManufacturedSolution3D exact(1.4,config.mu,config.prandtl);
  auto integrator=makeIntegrator(config.integrator);
  if (mpi.isRoot()) {
  std::cout << "DGSEM 3D Navier-Stokes manufactured-solution MPI convergence study\n"
      << "Equation     : Euler3D + constant-viscosity NS diffusion + analytic source\n"
      << "Variables    : density, u, v, w and temperature vary; pressure = rho*T\n"
      << "Surface flux : Rusanov\nVolume form  : " << config.volume
      << "\nViscous form : BR1\nBoundary     : Periodic\nDomain       : [0,1]^3\n"
      << "Geometry     : " << (config.geometry=="cartesian" ? "rank-local Cartesian LGL hexahedra" :
          "rank-local curved LGL hexahedra / invariant-curl metrics")
      << "\nMPI ranks    : " << mpi.size() << "\n"
      << "Integrator   : " << integrator->name() << " (order " << integrator->order() << ")\n"
      << "Gamma        : 1.4\nmu / Pr      : " << config.mu << " / " << config.prandtl
      << "\nDegree       : " << config.degree << "\nMesh sizes   : ";
  for (int k : config.meshes) std::cout << k << ' ';
  std::cout << "\nTime span    : [0, " << std::fixed << std::setprecision(8) << config.endTime << "]\n"
      << std::defaultfloat << "CFL / CFL_v  : " << config.cfl << " / " << config.cflParabolic
      << "\nStep control : min(dt_hyperbolic, dt_parabolic, remaining time)\n"
      << "Error norm   : overintegrated primitive RMS L2 and pointwise Linf, analysis degree 2N+3\n"
      << "Conservation : mass_change is raw integral change, not an integrated source-balance error\n"
      << "Order output : observed orders and expected N+1; no automatic pass/fail decision\n";
  if (config.geometry=="curvilinear") std::cout << "Mapping      : periodic trigonometric warp, amplitude = "
      << config.warpAmplitude << ", geometry degree = " << config.geometryDegree
      << " (coordinate polynomial evaluated at solution LGL nodes)\n";
  }
  std::ofstream csv;
  mpiCollectiveTry(comm,"NS3D MPI CSV initialization",[&] {
  if (mpi.isRoot() && !config.csv.empty()) {
    const auto parent=std::filesystem::path(config.csv).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    csv.open(config.csv);
    if (!csv) throw std::runtime_error("Cannot open CSV: "+config.csv);
    csv << "degree,mpi_ranks,num_elements_x,num_elements_y,num_elements_z,dofs,mesh_size,time,mu,prandtl,integrator,volume_form,rms_l2_error,max_linf_error,observed_order,observed_linf_order,expected_order";
    for (const auto* name : names) csv << ',' << name << "_rms_l2_error," << name << "_linf_error," << name << "_l2_order," << name << "_linf_order";
    csv << ",mass_change,rho_min,rho_max,pressure_min,pressure_max,dt_hyperbolic,dt_parabolic,dt_min,dt_max,steps,wall_time,geometry,geometry_degree,warp_amplitude,metric_residual,jacobian_min,jacobian_max,analysis_volume\n";
  }
  });
  ns::PrimitiveErrors previous;
  int previousK=0;
  const double nan=std::numeric_limits<double>::quiet_NaN();
  for (int k : config.meshes) {
    if (mpi.isRoot()) std::cout << "Starting degree " << config.degree << ", Kx = " << k << ", Ky = " << k << ", Kz = " << k << std::endl;
    const auto start=std::chrono::steady_clock::now();
    const OrthonormalLegendre3D reference(config.degree);
    const OrthonormalLegendre3D geometryReference(config.geometryDegree);
    std::unique_ptr<StaticLocalMesh3D> local;
    mpiCollectiveTry(comm,"NS3D rank-local mesh",[&] {
      if (1LL*k*k*k<mpi.size()) throw std::invalid_argument("More MPI ranks than elements on the coarsest mesh.");
      const StaticElementPartition3D partition(k,k,k,mpi.rank(),mpi.size());
      if (config.geometry=="cartesian")
        local=std::make_unique<StaticLocalMesh3D>(buildStaticLocalCartesianMesh3D(
            0,1,0,1,0,1,k,k,k,reference,partition,{true,true,true}));
      else
        local=std::make_unique<StaticLocalMesh3D>(buildStaticLocalCurvilinearHexMesh3D(
            k,k,k,reference,geometryReference,partition,
            ns::periodicMmsMapping3D(config.warpAmplitude),{true,true,true}));
      if (!local->hasMesh()) throw std::invalid_argument("Empty MPI ranks are not supported; reduce rank count.");
    });
    auto mesh=local->meshPtr();
    const MPIInterfaceExchangeCache3D exchange(*local,reference,comm);
    auto equation=std::make_shared<EulerEquation3D>(1.4);
    std::shared_ptr<VolumeIntegral3D> volume=std::make_shared<StandardVolumeIntegral3D>();
    if (config.volume=="ranocha") volume=std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<EulerRanochaFlux3D>());
    DGSpatialOperator3D euler(reference,mesh,equation,std::make_shared<RusanovFlux3D>(),
        std::make_shared<HyperbolicBoundaryRegistry3D>(),volume,
        [&](const HyperbolicEquation3D&,const Eigen::VectorXd&,const Eigen::Vector3d& x,double t) { return exact.source(x,t); });
    std::shared_ptr<BR1ParabolicOperator3D> br1;
    mpiCollectiveTry(comm,"NS3D MPI operator construction",[&] {
      br1=std::make_shared<BR1ParabolicOperator3D>(reference,*local,
          std::make_shared<CompressibleNavierStokesDiffusion3D>(*equation,config.mu,config.prandtl));
    });
    DGHyperbolicParabolicOperator3D spatial(euler,br1);
    DGHyperbolicParabolicSolver3D solver(spatial,integrator);
    Field3D state;
    mpiCollectiveTry(comm,"NS3D MPI initial state",[&] {
      state=euler.sample([&](double x,double y,double z) { return exact.conservative({x,y,z},0); });
    });
    const double initialMass=totalMass(spatial,state,comm);
    double time=0, minDt=std::numeric_limits<double>::infinity(), maxDt=0, dtH=0, dtV=0;
    long long steps=0;
    while (time<config.endTime) {
      dtH=solver.estimateGlobalHyperbolicDt(state,config.cfl,comm);
      dtV=solver.estimateGlobalParabolicDt(state,config.cflParabolic,comm);
      const double remaining=config.endTime-time;
      const double dt=std::min({dtH,dtV,remaining});
      solver.advanceOneStepWithMPIInterfaceFaces(state,time,dt,*local,exchange);
      time=dt>=remaining ? config.endTime : time+dt;
      minDt=std::min(minDt,dt); maxDt=std::max(maxDt,dt);
      if (++steps>1000000) throw std::runtime_error("MPI verification exceeded one million steps.");
    }
    ns::PrimitiveErrors error;
    mpiCollectiveTry(comm,"NS3D MPI error analysis",[&] { error=ns::errors(spatial,state,exact,time); });
    const double localVolume=error.volume;
    const double domainVolume=mpiAllReduceSum(localVolume,comm);
    for (int v=0; v<5; ++v) {
      error.rmsL2(v)=std::sqrt(mpiAllReduceSum(localVolume*error.rmsL2(v)*error.rmsL2(v),comm)/domainVolume);
      error.linf(v)=mpiAllReduceMax(error.linf(v),comm);
    }
    error.combinedRmsL2=std::sqrt(error.rmsL2.squaredNorm()/5.0);
    error.volume=domainVolume;
    double metricResidual=0;
    mpiCollectiveTry(comm,"NS3D geometry diagnostics",[&] {
      metricResidual=maxDiscreteMetricIdentityResidual3D(reference,*mesh);
    });
    metricResidual=mpiAllReduceMax(metricResidual,comm);
    const double jacobianMin=mpiAllReduceMin(mesh->jacobians().minCoeff(),comm);
    const double jacobianMax=mpiAllReduceMax(mesh->jacobians().maxCoeff(),comm);
    EulerState3D orders=EulerState3D::Constant(nan), linfOrders=orders;
    double order=nan, linfOrder=nan;
    if (previousK) {
      const double scale=std::log(static_cast<double>(k)/previousK);
      order=std::log(previous.combinedRmsL2/error.combinedRmsL2)/scale;
      linfOrder=std::log(previous.linf.maxCoeff()/error.linf.maxCoeff())/scale;
      for (int v=0; v<5; ++v) {
        orders(v)=std::log(previous.rmsL2(v)/error.rmsL2(v))/scale;
        linfOrders(v)=std::log(previous.linf(v)/error.linf(v))/scale;
      }
    }
    double rhoMin=std::numeric_limits<double>::infinity(), rhoMax=0;
    double pMin=std::numeric_limits<double>::infinity(), pMax=0;
    mpiCollectiveTry(comm,"NS3D MPI final diagnostics",[&] {
    for (int e=0; e<mesh->numElements(); ++e) for (int q=0; q<reference.numNodes(); ++q) {
      EulerState3D u;
      for (int v=0; v<5; ++v) u(v)=state.var(v)(q,e);
      const auto p=equation->conservativeToPrimitive(u);
      rhoMin=std::min(rhoMin,p(0)); rhoMax=std::max(rhoMax,p(0));
      pMin=std::min(pMin,p(4)); pMax=std::max(pMax,p(4));
    }
    });
    rhoMin=mpiAllReduceMin(rhoMin,comm); rhoMax=mpiAllReduceMax(rhoMax,comm);
    pMin=mpiAllReduceMin(pMin,comm); pMax=mpiAllReduceMax(pMax,comm);
    const double massChange=totalMass(spatial,state,comm)-initialMass;
    const double wall=mpiAllReduceMax(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count(),comm);
    const long long dofs=5LL*reference.numNodes()*k*k*k;
    mpiCollectiveTry(comm,"NS3D MPI result output",[&] {
    if (!mpi.isRoot()) return;
    std::cout << "Degree " << config.degree << ", MPI ranks = " << mpi.size() << ", Kx = " << k << ", Ky = " << k << ", Kz = " << k
        << ", time = " << std::fixed << std::setprecision(8) << time
        << std::scientific << std::setprecision(6) << ", rms_l2_error = " << error.combinedRmsL2
        << ", max_linf_error = " << error.linf.maxCoeff();
    if (previousK) std::cout << std::defaultfloat << ", order = " << order << ", linf_order = " << linfOrder;
    std::cout << ", expected = " << config.degree+1 << std::scientific << ", variable_l2 = "; printVariables(error.rmsL2);
    std::cout << ", variable_linf = "; printVariables(error.linf);
    if (previousK) {
      std::cout << std::defaultfloat << ", variable_orders = "; printVariables(orders);
      std::cout << ", variable_linf_orders = "; printVariables(linfOrders);
    }
    std::cout << ", dofs = " << dofs << std::scientific << ", mesh_size = " << 1.0/k
        << ", mass_change = " << massChange << ", rho_range = [" << rhoMin << ", " << rhoMax
        << "], pressure_range = [" << pMin << ", " << pMax << "], dt_hyperbolic = " << dtH
        << ", dt_parabolic = " << dtV << ", dt_range = [" << minDt << ", " << maxDt << "]"
        << ", metric_residual = " << metricResidual << ", jacobian_range = [" << jacobianMin << ", " << jacobianMax
        << "], analysis_volume = " << domainVolume
        << ", steps = " << steps << ", wall_time = " << std::fixed << std::setprecision(3) << wall << " s\n";
    std::cout << "Kx = " << k << ", Ky = " << k << ", Kz = " << k << ", steps = " << steps
        << "\n  primitive RMS L2 = " << std::scientific << std::setprecision(8) << error.combinedRmsL2 << ", max Linf = " << error.linf.maxCoeff();
    if (previousK) std::cout << std::defaultfloat << std::setprecision(8) << ", order(L2) = " << order << ", order(Linf) = " << linfOrder;
    std::cout << std::endl;
    if (csv.is_open()) {
      csv << config.degree << ',' << mpi.size() << ',' << k << ',' << k << ',' << k << ',' << dofs << ',' << std::setprecision(17)
          << 1.0/k << ',' << time << ',' << config.mu << ',' << config.prandtl << ',' << integrator->name() << ',' << config.volume
          << ',' << error.combinedRmsL2 << ',' << error.linf.maxCoeff() << ',' << order << ',' << linfOrder << ',' << config.degree+1;
      for (int v=0; v<5; ++v) csv << ',' << error.rmsL2(v) << ',' << error.linf(v) << ',' << orders(v) << ',' << linfOrders(v);
      csv << ',' << massChange << ',' << rhoMin << ',' << rhoMax << ',' << pMin << ',' << pMax << ',' << dtH << ',' << dtV
          << ',' << minDt << ',' << maxDt << ',' << steps << ',' << wall
          << ',' << config.geometry << ',' << (config.geometry=="cartesian" ? 1 : config.geometryDegree)
          << ',' << (config.geometry=="cartesian" ? 0 : config.warpAmplitude)
          << ',' << metricResidual << ',' << jacobianMin << ',' << jacobianMax << ',' << domainVolume << '\n';
      csv.flush();
      if (!csv) throw std::runtime_error("CSV write failed.");
    }
    });
    previous=error; previousK=k;
  }
  if (mpi.isRoot() && !config.csv.empty()) std::cout << "CSV          : " << config.csv << '\n';
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  const MPIEnvironment mpi(argc,argv);
  try {
    if (argc==2 && std::string(argv[1])=="--help") {
      if (mpi.isRoot()) std::cout << "Options: --degree=3 --meshes=10,20,40 --t-end=0.2 "
          << "--mu=0.01 --prandtl=0.72 --cfl=0.15 --cfl-parabolic=0.15 "
          << "--geometry=cartesian|curvilinear --geometry-degree=0 --warp-amplitude=0.04 "
          << "--integrator=rk4|ssprk3|ck2n54 --volume-form=standard|ranocha --csv=path\n";
      return 0;
    }
    Config config;
    mpiCollectiveTry(mpi.communicator(),"NS3D MPI options",[&] { config=parse(argc,argv); });
    return run(config,mpi);
  } catch (const std::exception& error) {
    if (mpi.isRoot()) std::cerr << "NS3D MPI verification error: " << error.what() << '\n';
    return 1;
  }
}

