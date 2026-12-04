#include "manufactured_solution_3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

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
  std::vector<int> meshes{2,4}; // Small serial verification, not MPI production defaults.
  double endTime=.01, cfl=.15, cflParabolic=.15, mu=.01, prandtl=.72;
  std::string integrator="rk4", volume="ranocha", csv;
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
  int previous=0;
  for (int k : config.meshes) {
    if (k<=previous) throw std::invalid_argument("Mesh sizes must be positive and strictly increasing.");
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
double totalMass(const DGHyperbolicParabolicOperator3D& spatial, const Field3D& state) {
  double mass=0;
  for (int e=0; e<spatial.numElements(); ++e) {
    mass+=(spatial.reference().weights().array()*spatial.mesh().jacobians().col(e).array()*
        state.var(0).col(e).array()).sum();
  }
  return mass;
}
void printVariables(const EulerState3D& values) {
  std::cout << '[';
  for (int v=0; v<5; ++v) std::cout << (v ? ", " : "") << names[v] << '=' << values(v);
  std::cout << ']';
}

int run(const Config& config) {
  const ns::ManufacturedSolution3D exact(1.4,config.mu,config.prandtl);
  auto integrator=makeIntegrator(config.integrator);
  std::cout << "DGSEM 3D Navier-Stokes manufactured-solution serial convergence study\n"
      << "Equation     : Euler3D + constant-viscosity NS diffusion + analytic source\n"
      << "Variables    : density, u, v, w and temperature vary; pressure = rho*T\n"
      << "Surface flux : Rusanov\nVolume form  : " << config.volume
      << "\nViscous form : BR1\nBoundary     : Periodic\nDomain       : [0,1]^3\n"
      << "Geometry     : Cartesian LGL hexahedra\nMPI ranks    : 1 (serial NS only)\n"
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
  std::ofstream csv;
  if (!config.csv.empty()) {
    const auto parent=std::filesystem::path(config.csv).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    csv.open(config.csv);
    if (!csv) throw std::runtime_error("Cannot open CSV: "+config.csv);
    csv << "degree,mpi_ranks,num_elements_x,num_elements_y,num_elements_z,dofs,mesh_size,time,mu,prandtl,integrator,volume_form,rms_l2_error,max_linf_error,observed_order,observed_linf_order,expected_order";
    for (const auto* name : names) csv << ',' << name << "_rms_l2_error," << name << "_linf_error," << name << "_l2_order," << name << "_linf_order";
    csv << ",mass_change,rho_min,rho_max,pressure_min,pressure_max,dt_hyperbolic,dt_parabolic,dt_min,dt_max,steps,wall_time\n";
  }
  ns::PrimitiveErrors previous;
  int previousK=0;
  const double nan=std::numeric_limits<double>::quiet_NaN();
  for (int k : config.meshes) {
    std::cout << "Starting degree " << config.degree << ", Kx = " << k << ", Ky = " << k << ", Kz = " << k << std::endl;
    const auto start=std::chrono::steady_clock::now();
    const OrthonormalLegendre3D reference(config.degree);
    auto mesh=std::make_shared<CartesianHexMesh3D>(0,1,0,1,0,1,k,k,k,reference,
        CartesianPeriodicFaces3D{true,true,true});
    auto equation=std::make_shared<EulerEquation3D>(1.4);
    std::shared_ptr<VolumeIntegral3D> volume=std::make_shared<StandardVolumeIntegral3D>();
    if (config.volume=="ranocha") volume=std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<EulerRanochaFlux3D>());
    DGSpatialOperator3D euler(reference,mesh,equation,std::make_shared<RusanovFlux3D>(),
        std::make_shared<HyperbolicBoundaryRegistry3D>(),volume,
        [&](const HyperbolicEquation3D&,const Eigen::VectorXd&,const Eigen::Vector3d& x,double t) { return exact.source(x,t); });
    auto br1=std::make_shared<BR1ParabolicOperator3D>(reference,mesh,
        std::make_shared<CompressibleNavierStokesDiffusion3D>(*equation,config.mu,config.prandtl));
    DGHyperbolicParabolicOperator3D spatial(euler,br1);
    DGHyperbolicParabolicSolver3D solver(spatial,integrator);
    auto state=euler.sample([&](double x,double y,double z) { return exact.conservative({x,y,z},0); });
    const double initialMass=totalMass(spatial,state);
    double time=0, minDt=std::numeric_limits<double>::infinity(), maxDt=0, dtH=0, dtV=0;
    long long steps=0;
    while (time<config.endTime) {
      dtH=solver.estimateHyperbolicDt(state,config.cfl);
      dtV=solver.estimateParabolicDt(state,config.cflParabolic);
      const double remaining=config.endTime-time;
      const double dt=std::min({dtH,dtV,remaining});
      solver.advanceOneStep(state,time,dt);
      time=dt>=remaining ? config.endTime : time+dt;
      minDt=std::min(minDt,dt); maxDt=std::max(maxDt,dt);
      if (++steps>1000000) throw std::runtime_error("Serial verification exceeded one million steps.");
    }
    const auto error=ns::errors(spatial,state,exact,time);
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
    for (int e=0; e<mesh->numElements(); ++e) for (int q=0; q<reference.numNodes(); ++q) {
      EulerState3D u;
      for (int v=0; v<5; ++v) u(v)=state.var(v)(q,e);
      const auto p=equation->conservativeToPrimitive(u);
      rhoMin=std::min(rhoMin,p(0)); rhoMax=std::max(rhoMax,p(0));
      pMin=std::min(pMin,p(4)); pMax=std::max(pMax,p(4));
    }
    const double massChange=totalMass(spatial,state)-initialMass;
    const double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    const long long dofs=5LL*reference.numNodes()*mesh->numElements();
    std::cout << "Degree " << config.degree << ", MPI ranks = 1, Kx = " << k << ", Ky = " << k << ", Kz = " << k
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
        << ", steps = " << steps << ", wall_time = " << std::fixed << std::setprecision(3) << wall << " s\n";
    std::cout << "Kx = " << k << ", Ky = " << k << ", Kz = " << k << ", steps = " << steps
        << "\n  primitive RMS L2 = " << std::scientific << std::setprecision(8) << error.combinedRmsL2 << ", max Linf = " << error.linf.maxCoeff();
    if (previousK) std::cout << std::defaultfloat << std::setprecision(8) << ", order(L2) = " << order << ", order(Linf) = " << linfOrder;
    std::cout << std::endl;
    if (csv.is_open()) {
      csv << config.degree << ",1," << k << ',' << k << ',' << k << ',' << dofs << ',' << std::setprecision(17)
          << 1.0/k << ',' << time << ',' << config.mu << ',' << config.prandtl << ',' << integrator->name() << ',' << config.volume
          << ',' << error.combinedRmsL2 << ',' << error.linf.maxCoeff() << ',' << order << ',' << linfOrder << ',' << config.degree+1;
      for (int v=0; v<5; ++v) csv << ',' << error.rmsL2(v) << ',' << error.linf(v) << ',' << orders(v) << ',' << linfOrders(v);
      csv << ',' << massChange << ',' << rhoMin << ',' << rhoMax << ',' << pMin << ',' << pMax << ',' << dtH << ',' << dtV
          << ',' << minDt << ',' << maxDt << ',' << steps << ',' << wall << '\n';
      csv.flush();
      if (!csv) throw std::runtime_error("CSV write failed.");
    }
    previous=error; previousK=k;
  }
  if (!config.csv.empty()) std::cout << "CSV          : " << config.csv << '\n';
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const MPIEnvironment mpi(argc,argv);
    if (mpi.size()!=1) throw std::invalid_argument("This NS verification is serial only; viscous MPI exchange is not implemented yet.");
    if (argc==2 && std::string(argv[1])=="--help") {
      std::cout << "Options: --degree=3 --meshes=2,4 --t-end=0.01 --mu=0.01 --prandtl=0.72 "
          << "--cfl=0.15 --cfl-parabolic=0.15 --integrator=rk4|ssprk3|ck2n54 "
          << "--volume-form=standard|ranocha --csv=path\n";
      return 0;
    }
    return run(parse(argc,argv));
  } catch (const std::exception& error) {
    std::cerr << "NS3D verification error: " << error.what() << '\n';
    return 1;
  }
}
