#include "imploding_shock_bubble_output_2d.hpp"

#include <chrono>
#include <iostream>

namespace ib = dgsem::examples::imploding_bubble_2d;

namespace {
struct Options {
  ib::Parameters p;
  int snapshots=12,logInterval=100;
  bool csv=true,vtk=false,help=false;
  std::filesystem::path output="docs/results/2d/navier_stokes/imploding_shock_bubble_mpi";
};
double number(const std::string& text,const std::string& key) {
  std::size_t n=0;const double value=std::stod(text,&n);
  if(n!=text.size()||!std::isfinite(value))throw std::invalid_argument(key+" requires a finite number.");
  return value;
}
int integer(const std::string& text,const std::string& key) {
  std::size_t n=0;const int value=std::stoi(text,&n);
  if(n!=text.size())throw std::invalid_argument(key+" requires an integer.");return value;
}
bool boolean(const std::string& text) {
  if(text=="true"||text=="1")return true;if(text=="false"||text=="0")return false;
  throw std::invalid_argument("Boolean options require true or false.");
}
Options parse(int argc,char** argv) {
  Options o;
  for(int i=1;i<argc;++i) {
    std::string key=argv[i],value;const auto equal=key.find('=');
    if(key=="--help"||key=="-h"){o.help=true;continue;}
    if(equal!=std::string::npos){value=key.substr(equal+1);key.resize(equal);}
    else {if(i+1>=argc)throw std::invalid_argument("Missing value for "+key);value=argv[++i];}
    if(key=="--degree")o.p.degree=integer(value,key);
    else if(key=="--nx")o.p.nx=integer(value,key);
    else if(key=="--ny")o.p.ny=integer(value,key);
    else if(key=="--mode")o.p.mode=integer(value,key);
    else if(key=="--angles")o.p.angles=integer(value,key);
    else if(key=="--radial-samples")o.p.radialSamples=integer(value,key);
    else if(key=="--snapshots")o.snapshots=integer(value,key);
    else if(key=="--log-interval")o.logInterval=integer(value,key);
    else if(key=="--half-width")o.p.halfWidth=number(value,key);
    else if(key=="--bubble-radius")o.p.bubbleRadius=number(value,key);
    else if(key=="--shock-radius")o.p.shockRadius=number(value,key);
    else if(key=="--amplitude")o.p.amplitude=number(value,key);
    else if(key=="--phase")o.p.phase=number(value,key);
    else if(key=="--interface-width")o.p.interfaceWidth=number(value,key);
    else if(key=="--analysis-radius")o.p.analysisRadius=number(value,key);
    else if(key=="--mach")o.p.mach=number(value,key);
    else if(key=="--pressure")o.p.pressure=number(value,key);
    else if(key=="--temperature")o.p.temperature=number(value,key);
    else if(key=="--t-end")o.p.endTime=number(value,key);
    else if(key=="--cfl")o.p.cfl=number(value,key);
    else if(key=="--cfl-parabolic")o.p.cflParabolic=number(value,key);
    else if(key=="--species-mean-repair-tol")o.p.meanRepairTolerance=number(value,key);
    else if(key=="--mu")o.p.mu=number(value,key);
    else if(key=="--prandtl")o.p.prandtl=number(value,key);
    else if(key=="--transport")o.p.transport=value;
    else if(key=="--csv")o.csv=boolean(value);
    else if(key=="--vtk")o.vtk=boolean(value);
    else if(key=="--output-dir")o.output=value;
    else throw std::invalid_argument("Unknown option: "+key);
  }
  if(!o.help) {
    o.p.validate();
    if(o.snapshots<1||o.snapshots>10000||o.logInterval<1||o.output.empty())
      throw std::invalid_argument("Require 1<=snapshots<=10000, log-interval>=1 and a nonempty output directory.");
  }
  return o;
}
void usage() {
  std::cout<<"DGSEM Cartesian 2D imploding-shock / perturbed air-helium bubble MPI\n"
    "Usage: dgsem2d_imploding_shock_bubble_mpi [--option value | --option=value]\n"
    "  --degree 3 --nx 128 --ny 128\n"
    "  --half-width 0.15 --bubble-radius 0.03 --shock-radius 0.045 [m]\n"
    "  --mode 8 --amplitude 0.0015 [m] --phase 0 [rad]\n"
    "  --interface-width 0.001 [m], XHe=0.5*(1-tanh((r-R(phi))/width))\n"
    "  --mach 1.3 --pressure 101300 [Pa] --temperature 293 [K]\n"
    "  --transport chapman-enskog | inviscid | constant\n"
    "  --mu 0.000018 [Pa s] --prandtl 0.72 (constant transport only)\n"
    "  --species-mean-repair-tol 0.0000001 (Chapman-Enskog only)\n"
    "  --t-end 0.00012 [s] --cfl 0.08 --cfl-parabolic 0.1\n"
    "  --analysis-radius 0.065 [m] --angles 128 --radial-samples 384\n"
    "  --snapshots 12 (equal time intervals, plus initial) --log-interval 100\n"
    "  --csv true --vtk false --output-dir PATH\n"
    "No automatic convergence decision. Fixed Cartesian grid; no coordinate source.\n";
}
void parameters(std::ostream& out,const Options& o,const ib::System& s,int ranks) {
  const auto& p=o.p;
  out<<std::setprecision(12)
    <<"DGSEM 2D imploding shock - perturbed air-helium bubble MPI\n"
    <<"Equation     : pressure-equilibrium Euler/NS, independent theta\n"
    <<"Coordinates  : Cartesian x-y; no geometric source terms\n"
    <<"Geometry     : concentric mean interface; R(phi)=Rb+a0*cos(m*phi+phase)\n"
    <<"Parameters   : repository-defined development case; not a paper reproduction\n"
    <<"MPI ranks    : "<<ranks<<"\nDegree       : "<<p.degree<<"\nMesh         : "<<p.nx<<" x "<<p.ny
    <<"\nDOFs         : "<<6LL*p.nx*p.ny*s.reference.numNodes()<<" (six variables)\n"
    <<"Domain [m]   : ["<<-p.halfWidth<<", "<<p.halfWidth<<"]^2\n"
    <<"h [m]        : "<<2*p.halfWidth/p.nx<<", "<<2*p.halfWidth/p.ny<<'\n'
    <<"Bubble R [m] : "<<p.bubbleRadius<<"\nShock R [m]  : "<<p.shockRadius
    <<"\nMode / a0    : "<<p.mode<<" / "<<p.amplitude<<" m; phase = "<<p.phase<<" rad\n"
    <<"Interface    : diffuse tanh; width parameter = "<<p.interfaceWidth<<" m; XHe 0.9-0.1 width = "<<2*std::atanh(.8)*p.interfaceWidth<<" m\n"
    <<"Mach         : "<<p.mach<<" at initial shock radius (not impact Mach)\n"
    <<"Upstream p,T : "<<p.pressure<<" Pa, "<<p.temperature<<" K\n"
    <<"Air gamma,R  : "<<p.gammaAir<<", "<<p.gasAir<<" J/(kg K)\n"
    <<"He gamma,R   : "<<p.gammaHe<<", "<<p.gasHe<<" J/(kg K)\n"
    <<"Air / He rho : "<<s.problem.airDensity()<<", "<<s.problem.heliumDensity()<<" kg/m^3\n"
    <<"Post rho,p,ur: "<<s.problem.postDensity()<<", "<<s.problem.postPressure()<<", "<<s.problem.postVelocity()<<'\n'
    <<"Shock speed  : "<<s.problem.shockSpeed()<<" m/s (initial RH estimate)\n"
    <<"Transport    : "<<p.transport<<"; theta viscous flux = 0\n"
    <<"Boundary     : characteristic radial post-shock reservoir; paired BR1 Dirichlet trace\n"
    <<"Boundary note: prescribed reservoir is not an exact evolving cylindrical reference\n"
    <<"Boundary scale [us]: "<<1.e6*(p.halfWidth-p.analysisRadius)/s.problem.boundaryAcousticSpeed()<<" (initial acoustic estimate only)\n"
    <<"Surface flux : pressure-equilibrium HLLC; Rusanov fallback\n"
    <<"Volume       : pressure-equilibrium split flux differencing / HG DG-FV\n"
    <<"HG           : density*pressure, alpha_max=1, alpha_min=0.001, MPI smoothing\n"
    <<"FV           : first-order subcell reconstruction\n"
    <<"Integrator   : SSPRK3; stage positivity; whole-step rollback and dt halving\n"
    <<"Mean repair  : "<<(p.transport=="chapman-enskog"?p.meanRepairTolerance:0.)<<" relative tolerance\n"
    <<"CFL h,p      : "<<p.cfl<<", "<<p.cflParabolic<<'\n'
    <<std::fixed<<std::setprecision(12)<<"Time span [s]: [0, "<<p.endTime<<"]\n"<<std::defaultfloat
    <<"Diagnostics  : outermost XHe=0.5 crossing, signed mode coefficient, amplitude, multiple crossings\n"
    <<"Sampling     : "<<p.angles<<" angles x "<<p.radialSamples<<" radial points, radius <= "<<p.analysisRadius<<" m\n"
    <<"Conservation : He mass per unit axial length; open-domain mass/energy changes are not errors\n"
    <<"CSV / VTK    : "<<o.csv<<" / "<<o.vtk<<"; initial + "<<(p.endTime>0?o.snapshots:0)<<" equal-time snapshots\n"
    <<"Output       : "<<o.output.string()<<"\n";
  if(p.transport=="constant")out<<"Constant mu,Pr: "<<p.mu<<", "<<p.prandtl<<"; no species diffusion\n";
  if(p.transport=="chapman-enskog")out<<"CE air eps,sigma,Pr: 78.6 K, 3.711 Angstrom, 0.71\nCE He eps,sigma,Pr : 10.2 K, 2.551 Angstrom, 2/3\n";
}
}

int main(int argc,char** argv) {
  dgsem::MPIEnvironment mpi(argc,argv);
  try {
    const Options options=parse(argc,argv);
    if(options.help){if(mpi.isRoot())usage();return 0;}
    ib::System system(options.p,mpi.communicator());auto state=system.initialState();
    ib::RaySampler sampler(system,state);
    dgsem::mpiCollectiveTry(mpi.communicator(),"implosion output directory",[&] {
      if(!mpi.isRoot())return;
      std::filesystem::create_directories(options.output);parameters(std::cout,options,system,mpi.size());std::cout<<std::flush;
      std::ofstream out(options.output/"run_parameters.txt");parameters(out,options,system,mpi.size());
      out.close();if(!out)throw std::runtime_error("Failed to write run_parameters.txt.");
    });
    std::ofstream history;
    dgsem::mpiCollectiveTry(mpi.communicator(),"implosion history header",[&] {
      if(mpi.isRoot()){history.open(options.output/"imploding_shock_bubble_2d_mpi_history.csv");ib::historyHeader(history);if(!history)throw std::runtime_error("Cannot open history.");}
    });
    const auto started=std::chrono::steady_clock::now();
    ib::Diagnostics initial;double time=0,dt=0,lastReport=-1;std::size_t steps=0,retries=0;
    std::vector<double> snapshotTimes;
    const auto report=[&](int snapshot) {
      const auto data=ib::nodalData(system,state);const auto rays=sampler.sample(data);const auto shape=sampler.interface(rays);
      const auto d=ib::analyze(system,state,data);
      if(time==0)initial=d;
      if(!(d.integrals(4)>0))throw std::runtime_error("No helium is resolved; increase the mesh resolution.");
      const double wall=dgsem::mpiAllReduceMax(std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count(),mpi.communicator());
      dgsem::mpiCollectiveTry(mpi.communicator(),"implosion history row",[&] {
        if(!mpi.isRoot()||time==lastReport)return;
        ib::historyRow(history,options.p,d,initial,shape,time,steps,dt,retries,wall);
        std::cout<<std::fixed<<std::setprecision(12)<<"time = "<<time<<std::setprecision(3)<<" s ("<<time*1.e6<<" us), steps = "<<steps<<std::scientific<<std::setprecision(6)
          <<", rho = ["<<d.minimum[0]<<", "<<d.maximum[0]<<"], p = ["<<d.minimum[1]<<", "<<d.maximum[1]<<"], T = ["<<d.minimum[2]<<", "<<d.maximum[2]<<"]\n"
          <<"  interface R = "<<shape.mean<<", signed a_m = "<<shape.cosine<<", |a_m| = "<<shape.amplitude
          <<", valid angles = "<<shape.valid<<'/'<<options.p.angles<<", multiple crossings = "<<shape.multiple
          <<", He mass change = "<<d.integrals(4)/initial.integrals(4)-1<<", closure_rel = "<<d.closure
          <<", alpha_max = "<<d.alphaMax<<", limited elements = "<<d.limited<<", mean redistribution = "<<d.redistributed
          <<", HLLC fallbacks = "<<d.fallback<<", retries = "<<retries<<", wall = "<<std::fixed<<std::setprecision(3)<<wall<<" s\n"<<std::flush;
      });
      lastReport=time;
      if(snapshot>=0) {
        ib::writeSnapshot(options.output,system,state,data,rays,shape,time,snapshot,mpi.rank(),mpi.size(),options.csv,options.vtk);
        snapshotTimes.push_back(time);
        dgsem::mpiCollectiveTry(mpi.communicator(),"implosion VTK time collection",[&] {
          if(!options.vtk||!mpi.isRoot())return;
          std::ofstream pvd(options.output/"imploding_bubble.pvd");
          pvd<<std::setprecision(17)<<"<?xml version=\"1.0\"?>\n<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\"><Collection>\n";
          for(std::size_t i=0;i<snapshotTimes.size();++i)
            pvd<<"<DataSet timestep=\""<<snapshotTimes[i]<<"\" group=\"\" part=\"0\" file=\""<<ib::snapshotStem(int(i))<<".pvtu\"/>\n";
          pvd<<"</Collection></VTKFile>\n";pvd.close();if(!pvd)throw std::runtime_error("Failed to write PVD collection.");
        });
      }
    };
    report(0);
    const int snapshots=options.p.endTime>0?options.snapshots:0;
    for(int frame=1;frame<=snapshots;++frame) {
      const double target=options.p.endTime*frame/options.snapshots;
      while(time<target) {
        dt=std::min(system.timeStep(state),target-time);
        if(!(dt>0)||!std::isfinite(dt)||time+dt==time)throw std::runtime_error("Time step is not finite and advancing.");
        retries+=system.advance(state,time,dt,steps+1);
        time=dt>=target-time?target:time+dt;++steps;
        if(steps%options.logInterval==0&&time<target)report(-1);
      }
      report(frame);
    }
    if(mpi.isRoot())std::cout<<"Completed Cartesian 2D implosion: "<<steps<<" steps, "<<retries<<" rejected attempts.\nHistory: "
      <<(options.output/"imploding_shock_bubble_2d_mpi_history.csv").string()<<'\n';
    return 0;
  } catch(const std::exception& error) {
    std::cerr<<"rank "<<mpi.rank()<<": "<<error.what()<<'\n';return 1;
  }
}
