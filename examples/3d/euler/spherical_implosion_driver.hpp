#pragma once
#include "spherical_implosion_output_3d.hpp"
#include "spherical_implosion_options.hpp"
#include "../navier_stokes/concentric_shock_bubble_3d.hpp"

#include <chrono>
#include <iostream>

namespace dgsem::examples::spherical_implosion::driver {
using namespace dgsem;
namespace si = dgsem::examples::spherical_implosion;
struct Config {
  int degree = 3, logInterval = 50, maxSteps = 1000000, rayPoints = 1025, snapshots = 4;
  std::vector<int> meshes{32};
  double repair=0;
  double half = .1016, end = -1, cfl = .08, cflV=.1, referenceStart=-1, core=.0127;
  std::string initialization="reference";
  bool vtk = false, vtkInitial = true, vtkSnapshots = false, fullFV = false;
  si::BubblePerturbationOptions perturbation;
  std::filesystem::path reference = "docs/results/3d/euler/spherical_implosion_mpi/reference/reference_1d.csv";
  std::filesystem::path output = "docs/results/3d/euler/spherical_implosion_mpi";
};
inline Config parse(const std::map<std::string,std::string>& args,bool concentric) {
  Config c;
  if(concentric) {
    c.output="docs/results/3d/navier_stokes/concentric_shock_bubble_mpi";
    c.reference=c.output/"reference/reference_1d.csv";c.repair=1e-7;c.snapshots=16;
  }
  for (const auto& [key,value] : args) {
    if (key == "degree") c.degree = si::integer(value);
    else if (key == "meshes") c.meshes = si::meshList(value);
    else if (key == "half-width") c.half = si::real(value);
    else if (key == "t-end") c.end = si::real(value);
    else if(key=="reference-start")c.referenceStart=si::real(value);
    else if(key=="initialization")c.initialization=value;
    else if(key=="core-radius")c.core=si::real(value);
    else if(key=="cfl-parabolic")c.cflV=si::real(value);
    else if (key == "species-mean-repair-tol") c.repair=si::real(value);
    else if (key == "cfl") c.cfl = si::real(value);
    else if (key == "log-interval") c.logInterval = si::integer(value);
    else if (key == "max-steps") c.maxSteps = si::integer(value);
    else if (key == "ray-points") c.rayPoints = si::integer(value);
    else if (key == "snapshot-intervals") c.snapshots = si::integer(value);
    else if (key == "vtk") c.vtk = si::boolean(value);
    else if (key == "vtk-initial") c.vtkInitial = si::boolean(value);
    else if (key == "vtk-snapshots") c.vtkSnapshots = si::boolean(value);
    else if (key == "interface-perturbation") c.perturbation.enabled=si::boolean(value);
    else if (key == "perturbation-degree") c.perturbation.degree=si::integer(value);
    else if (key == "perturbation-amplitude") c.perturbation.amplitude=si::real(value);
    else if (key == "perturbation-seed") c.perturbation.seed=si::integer(value);
    else if (key == "perturbation-projection-depth") c.perturbation.projectionDepth=si::integer(value);
    else if (key == "volume-mode") {
      if (value != "hybrid" && value != "full-fv") throw std::invalid_argument("Volume mode: hybrid or full-fv.");
      c.fullFV = value == "full-fv";
    }
    else if (key == "reference") c.reference = value;
    else if (key == "output-dir") c.output = value;
    else throw std::invalid_argument("Unknown implosion option: --" + key);
  }
  c.perturbation.validate();
  if(c.perturbation.enabled) {
    if(!concentric)throw std::invalid_argument("Interface perturbation requires the concentric bubble executable.");
    if((args.count("initialization") && c.initialization!="rh") ||
       (args.count("reference-start") && c.referenceStart!=0))
      throw std::invalid_argument("Interface perturbation requires --initialization=rh and --reference-start=0; a pre-evolved radial state would erase or mis-time the perturbation.");
    c.initialization="rh";c.referenceStart=0;
  }
  if (c.degree < 1 || c.degree > 12 || c.cfl <= 0 || c.cfl > 1 || c.half <= 0 ||
      (args.count("t-end") && c.end <= 0) || c.maxSteps < 1 || c.logInterval < 0 ||
      c.rayPoints < 17 || c.rayPoints > 16385 || c.snapshots < 1 || c.snapshots > 1000 || c.output.empty() || c.repair<0 || c.repair>1e-3)
    throw std::invalid_argument("Invalid mesh/degree/CFL/time/output sampling options.");
  if((args.count("reference-start") && c.referenceStart<0) || c.core<=0 || c.core>=c.half || c.cflV<=0 || c.cflV>.2 ||
     (c.initialization!="reference" && c.initialization!="rh"))throw std::invalid_argument("Invalid reference start, initialization, core or parabolic CFL.");
  for (std::size_t i = 0; i < c.meshes.size(); ++i)
    if (c.meshes[i] < 2 || c.meshes[i] > 1024 || (i && c.meshes[i] <= c.meshes[i-1]))
      throw std::invalid_argument("Meshes must be strictly increasing, each in [2,1024].");
  return c;
}
inline std::string description(const Config& c, const si::Problem& problem, const MPIEnvironment& mpi) {
  const auto& p=problem.parameters();const auto pre=problem.physics().upstream(),post=problem.physics().downstream();
  std::ostringstream out;
  out << std::setprecision(12) << (p.problem=="concentric-bubble"?"DGSEM 3D concentric spherical imploding shock / helium bubble MPI\n":"DGSEM 3D spherical imploding shock MPI / no bubble\n")
      << "Background   : Ponchaut et al., JFM (2006), DOI 10.1017/S0022112006000590\n"
      << "Case         : custom finite-Mach spherical IVP; not a reproduction of a paper parameter set\n"
      << "Reference    : independent spherical shell FV / MUSCL-"<<(problem.reference().version==1?"HLL":"HLLC")<<" / SSPRK3, two radial grids\n"
      << "Problem      : "<<p.problem<<"\n"
      << "Reference CSV: " << c.reference << '\n'
      << "Reference role: "<<(problem.perturbed()?"unperturbed radial boundary/background only; not an accuracy reference for the perturbed 3D flow":"unperturbed radial numerical verification")<<'\n'
      << "Equation     : seven-variable pressure-equilibrium Euler/NS; independent theta\n"
      << "Transport    : "<<p.transport<<"; same transport closure and independent-theta thermodynamics as reference\n"
      << "Boundary     : reference-driven characteristic farfield"<<(problem.viscous()?" + paired BR1":" (inviscid)")<<" on all six faces\n"
      << "Geometry     : Cartesian hexahedra; full cube [-" << c.half << ", " << c.half << "]^3 m; center=(0,0,0)\n"
      << "Reference t=0: inward, radius=" << p.shockRadius << " m; Mach=" << p.mach << "; speed=" << problem.physics().shockSpeed() << " m/s\n"
      << "Start front  : reference radius="<<problem.reference().shockRadiusAt(c.referenceStart)<<" m at time="<<si::decimal(c.referenceStart)<<" s\n"
      << "Upstream t=0 : rho=" << pre(0) << ", p=" << p.pressure << ", T=" << p.temperature << ", u_r=0\n"
      << "Downstream t=0: rho=" << post(0) << ", p=" << post(2) << ", u_r=" << post(1) << "; spherical background evolves\n"
      << "Gamma / R    : " << p.gamma << " / " << p.gasConstant << '\n'
      << "Initialization: "<<c.initialization<<"; physical reference start="<<si::decimal(c.referenceStart)<<" s; "<<(p.problem=="concentric-bubble"?"concentric helium bubble":"no bubble")<<"\n"
      << "Mixture      : Y_He="<<p.heliumFraction<<", gamma_He="<<p.gammaHelium<<", R_He="<<p.gasConstantHelium<<"\n"
      << "Core radius  : "<<c.core<<" m; finite-radius pressure/energy diagnostics\n"
      << "Volume form  : " << (c.fullFV ? "full-fv" : "HG DG/FV") << ", pressure-equilibrium split DG; first-order FV subcells\n"
      << "Surface / FV : HLLC; HG rho*p, alpha_max=1, alpha_min=0.001, MPI smoothing\n"
      << "Integrator   : SSPRK3; stage positivity; binary conservative mean repair tolerance="<<c.repair<<"; full-step retry\n"
      << "Degree       : " << c.degree << "\nMPI ranks    : " << mpi.size() << "\nMeshes       : ";
  for (int k : c.meshes) out << k << ' ';
  out << "\nTime span [s]: ["<<si::decimal(c.referenceStart)<<", " << si::decimal(c.end) << "]"<<"\nCFL h/p      : " << c.cfl<<" / "<<c.cflV
      << (problem.perturbed()?"\nBackground RMS: LGL differences from the unperturbed radial flow; *_rms_error and radius_error CSV fields are NaN\n":"\nError norm   : LGL quadrature RMS in inscribed sphere; rho / u_r / p versus numerical reference\n")
      << "Shock radius : maximum compressive pressure gradient on 26 rays; a resolution-dependent proxy\n"
      << "Budgets      : instantaneous integral(RHS)+outward numerical flux; raw mass/energy changes also reported\n"
      << "Output       : history, initial/intermediate/final ray and shell CSV; optional VTU/PVTU=" << c.vtk << '\n'
      << "Order check  : none; nonsmooth shock comparison, no prescribed N+1 order or pass/fail\n";
  if(p.problem=="concentric-bubble")out<<"Bubble       : center=(0,0,0), initial radius="<<p.bubbleRadius
    <<" m; pure He inside, pure air outside; sharp initial partition, cut-subcell volume projection\n"
    <<(problem.perturbed()?"Projection   : angularly perturbed cut-subcell fractions at t=0; theta never reset\n":
       "Projection   : symmetric sphere fractions at t=0; 3x3x3 conservative subcell quadrature for pre-evolved reference; theta never reset\n")
    <<"Bubble logs  : X_He=0.5 radius/spread, X=0.9..0.1 width, He mass/rate balance/centroid, T peak coordinates/state, closure and repair mass\n"
    <<"Wave logs    : separate incident-air, transmitted-He and outward compressive candidates; zero/valid-ray counts mark absence; rarefactions remain in radial profiles\n";
  if(p.problem=="concentric-bubble") {
    const auto& perturbation=problem.perturbation();const auto& option=perturbation.options();
    out<<"Interface perturbation: "<<(option.enabled?"on":"off")<<"; effective="<<problem.perturbed()<<'\n';
    if(option.enabled)out<<"Perturbation : real spherical harmonics, even degree="<<option.degree<<", seed="<<option.seed
      <<", relative angular RMS="<<option.amplitude<<", volume scale="<<perturbation.volumeScale()<<'\n'
      <<"Radius bounds: ["<<perturbation.minimumRadiusBound()<<", "<<perturbation.maximumRadiusBound()<<"] m; volume-equivalent Rb unchanged\n"
      <<"Symmetry     : R(-n)=R(n); no l=1 displacement; not Pullin's l0=40 abs(Gaussian spectrum)\n"
      <<"Perturbed projection: adaptive cut-subcell octree depth="<<option.projectionDepth<<" with terminal 2x2x2 quadrature\n"
      <<"Spread role  : 26-direction physical interface deformation plus discretization; not a spherical-symmetry error\n";
  }
  return out.str();
}

inline void run(const Config& c, int k, const si::Problem& problem, const MPIEnvironment& mpi) {
  const auto comm = mpi.communicator(); const OrthonormalLegendre3D ref(c.degree);
  std::unique_ptr<StaticLocalMesh3D> local;
  mpiCollectiveTry(comm,"implosion local Cartesian mesh",[&] {
    if (1LL*k*k*k < mpi.size()) throw std::invalid_argument("More MPI ranks than elements.");
    local = std::make_unique<StaticLocalMesh3D>(buildStaticLocalCartesianMesh3D(-c.half,c.half,-c.half,c.half,-c.half,c.half,
        k,k,k,ref,StaticElementPartition3D(k,k,k,mpi.rank(),mpi.size())));
  });
  const MPIInterfaceExchangeCache3D exchange(*local,ref,comm);
  si::System system; Field3D u;
  mpiCollectiveTry(comm,"implosion operators and initial state",[&] {
    system = si::makeSystem(ref,*local,problem,c.fullFV);
    if(problem.parameters().problem=="concentric-bubble")u=si::sampleConcentricBubble(problem,ref,local->mesh());
    else u = system.spatial->sample([&](double x,double y,double z) -> Eigen::VectorXd { return problem.initial({x,y,z}); });
  });
  auto hook = std::make_shared<PressureEquilibriumPositivityHook3D>(0,1e-12,1e-12,1e-12,c.repair);
  hook->applyWithMPI(*system.spatial,u,comm);
  std::unique_ptr<DGSolver3D> inviscid;
  std::unique_ptr<DGHyperbolicParabolicSolver3D> viscous;
  mpiCollectiveTry(comm,"implosion time integrator",[&] {
    if(system.coupled)viscous=std::make_unique<DGHyperbolicParabolicSolver3D>(*system.coupled,
      std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>(),hook);
    else inviscid=std::make_unique<DGSolver3D>(*system.spatial,std::make_shared<SSPRK3Integrator3D>(),hook);
  });
  const bool concentric=problem.parameters().problem=="concentric-bubble";
  const std::string stem=concentric?"concentric_bubble":"implosion";
  const std::string historyName=concentric?"concentric_shock_bubble_3d_mpi_history.csv":"spherical_implosion_3d_mpi_history.csv";
  const auto directory = c.output / ("k"+std::to_string(k)); std::ofstream history,bubbleHistory;
  mpiCollectiveTry(comm,"implosion output setup",[&] {
    if (!mpi.isRoot()) return;
    std::filesystem::create_directories(directory);
    history.open(directory / historyName);
    if(concentric) {
      bubbleHistory.open(directory/"concentric_bubble_diagnostics.csv");
      if(!bubbleHistory)throw std::runtime_error("Could not create bubble diagnostics.");
      bubbleHistory<<"sample,time,steps,interface_valid_rays,interface_radius,interface_min,interface_max,interface_width,reference_interface_valid,reference_interface_radius,reference_interface_width,incident_valid_rays,incident_radius,incident_mach,reference_incident_radius,reference_incident_mach,transmitted_valid_rays,transmitted_radius,reference_transmitted_radius,outward_valid_rays,outward_shock_radius,reference_outward_shock_radius,mole_fraction_volume,equivalent_radius,reference_mole_fraction_volume,helium_mass,initial_helium_mass,analytic_t0_helium_mass,reference_helium_mass,reference_helium_mass_same_quadrature,helium_mass_change,helium_rate,helium_outward_flux,helium_rate_balance,air_rate_balance,helium_center_x,helium_center_y,helium_center_z,helium_radius_rms,Y_He_min,Y_He_max,theta_min,theta_max,temperature_max,temperature_peak_x,temperature_peak_y,temperature_peak_z,temperature_peak_density,temperature_peak_pressure,temperature_peak_Y_He,temperature_peak_theta,temperature_peak_alpha,species_mean_repaired,species_mean_compensated,species_mean_repair_max,species_mean_repair_relative_max,species_mass_redistributed,interface_perturbation,interface_half_range,interface_relative_spread\n"<<std::setprecision(17);
    }
    std::ofstream parameters(directory / "run_parameters.txt");
    if (!history || !parameters) throw std::runtime_error("Could not create implosion output.");
    parameters << description(c,problem,mpi) << "Current mesh : " << k << "^3\n";
    parameters.flush(); if (!parameters) throw std::runtime_error("Could not write implosion parameters.");
    if(problem.perturbed())si::writePerturbationGeometry(directory,problem);
    history << "sample,time,steps,degree,mpi_ranks,num_elements_x,num_elements_y,num_elements_z,dofs,mesh_size,dt,rejected_attempts,shock_radius,reference_shock_radius,radius_error,radius_min,radius_max,radius_spread,shock_speed_secant,reference_speed_secant,radius_over_h,density_rms_error,radial_velocity_rms_error,pressure_rms_error,tangential_rms,tangential_max,rho_min,rho_max,pressure_min,pressure_max,temperature_min,temperature_max,alpha_mean,alpha_max,active_fraction,closure_relative_linf,helium_partial_density_max,mass_change,energy_change,mass_rate,outward_mass_flux,mass_rate_balance,energy_rate,outward_energy_flux,energy_rate_balance,positivity_limited,positivity_failed,hllc_fallbacks,wall_time,elapsed_time,dt_hyperbolic,dt_parabolic,Y_He_rms_error,theta_rms_error,temperature_rms_error,mass_air_change,mass_helium_change,inward_radius,outward_radius,reference_inward_radius,reference_outward_radius,core_radius,core_quadrature_volume,core_nodes,core_pressure_mean,core_total_energy,core_internal_energy,reference_core_pressure_mean,reference_core_total_energy,core_pressure_peak_time_so_far,reference_core_pressure_peak_time_so_far,transport,interface_perturbation,density_background_rms_difference,radial_velocity_background_rms_difference,pressure_background_rms_difference,Y_He_background_rms_difference,theta_background_rms_difference,temperature_background_rms_difference,shock_radius_background_difference\n" << std::setprecision(17);
    std::cout << "Starting degree " << c.degree << ", Kx = " << k << ", Ky = " << k << ", Kz = " << k
        << ", MPI ranks = " << mpi.size() << ", dofs = " << 7LL*ref.numNodes()*k*k*k
        << ", mesh_size = " << 2*c.half/k << '\n' << std::flush;
  });
  const auto start = std::chrono::steady_clock::now();
  double time=c.referenceStart,dt=0,dtH=0,dtV=0,previousTime=c.referenceStart,previousRadius=0,previousReference=0;
  double corePeak=0,corePeakTime=c.referenceStart,referenceCorePeak=0,referenceCorePeakTime=c.referenceStart;
  long long steps = 0, rejected = 0; si::Budget initial = si::Budget::Zero();
  const double h = 2*c.half/k;
  const auto report = [&](const char* sample, int snapshot) {
    const auto alpha = si::blending(system,u,*local,exchange);
    const auto d = si::analyze(problem,system,u,time,alpha,*local,exchange);
    const auto error=[&](double value){return problem.perturbed()?std::numeric_limits<double>::quiet_NaN():value;};
    const auto rays = si::sampleRays(problem,u,ref,*local,k,c.rayPoints,mpi);
    const auto bubble=concentric?si::analyzeBubble(problem,u,alpha,ref,*local,rays,d,time,mpi):si::BubbleDiagnostics3D{};
    const double rs = problem.reference().shockRadiusAt(time);
    const double speed = time > previousTime ? (rays.mean-previousRadius)/(time-previousTime) : problem.physics().shockSpeed();
    const double referenceSpeed = time > previousTime ? (rs-previousReference)/(time-previousTime) : problem.physics().shockSpeed();
    previousTime = time; previousRadius = rays.mean; previousReference = rs;
    if (steps == 0) initial = d.integral;
    const si::Budget change = d.integral-initial, balance = d.rate+d.outward;
    if(d.corePressure>corePeak){corePeak=d.corePressure;corePeakTime=time;}
    if(d.referenceCorePressure>referenceCorePeak){referenceCorePeak=d.referenceCorePressure;referenceCorePeakTime=time;}
    const double inward=problem.reference().interpolateTime(problem.reference().inwardRadii,time);
    const double outward=problem.reference().interpolateTime(problem.reference().outwardRadii,time);
    const auto positivity = hook->globalCumulativeStatistics(comm);
    const double fallbacks = mpiAllReduceSum(system.flux->fallbackCount(),comm);
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    mpiCollectiveTry(comm,"implosion history write",[&] {
      if (!mpi.isRoot()) return;
      std::cout << sample << ": time = " << si::decimal(time) << ", steps = " << steps
          << std::scientific << std::setprecision(6) << ", shock_radius = " << rays.mean << ", reference_radius = " << rs
          << (problem.perturbed()?", radius_background_difference = ":", radius_error = ") << rays.mean-rs << ", radius_spread = " << rays.maximum-rays.minimum
          << ", shock_speed_secant = " << speed << ", reference_speed_secant = " << referenceSpeed
          << ", radius_over_h = " << rays.mean/h
          << (problem.perturbed()?", rho_background_rms = ":", rho_rms = ") << d.rms(0)
          << (problem.perturbed()?", ur_background_rms = ":", ur_rms = ") << d.rms(1)
          << (problem.perturbed()?", p_background_rms = ":", p_rms = ") << d.rms(2)
          << ", tangential_max = " << d.tangentialMax << ", rho_range = [" << d.minimum(0) << ", " << d.maximum(0)
          << "], pressure_range = [" << d.minimum(1) << ", " << d.maximum(1) << "], temperature_range = [" << d.minimum(2) << ", " << d.maximum(2)
          << "], mass_change = " << change(4)+change(5) << ", energy_change = " << change(3)
          << ", mass_rate_balance = " << balance(4)+balance(5) << ", energy_rate_balance = " << balance(3)
          << ", inward_radius = "<<rays.inwardMean<<", outward_radius = "<<rays.outwardMean
          << ", core_pressure = "<<d.corePressure<<", reference_core_pressure = "<<d.referenceCorePressure
          << ", core_energy = "<<d.coreEnergy<<", core_peak_time = "<<si::decimal(corePeakTime)
          <<", reference_core_peak_time = "<<si::decimal(referenceCorePeakTime)
          <<(problem.perturbed()?", Y_He_background_rms = ":", Y_He_rms = ")<<d.yRms
          <<(problem.perturbed()?", theta_background_rms = ":", theta_rms = ")<<d.thetaRms
          << ", alpha_max = " << d.alphaMax << ", active_fraction = " << d.activeFraction
          << ", closure = " << d.closureMax << ", positivity_limited = " << positivity.limitedElements
          << ", positivity_failed = " << positivity.failedElements << ", retries = " << rejected << ", hllc_fallbacks = " << fallbacks
          << ", wall_time = " << std::fixed << std::setprecision(3) << wall << " s\n" << std::defaultfloat << std::flush;
      history << sample << ',' << si::decimal(time) << ',' << steps << ',' << c.degree << ',' << mpi.size()
          << ',' << k << ',' << k << ',' << k << ',' << 7LL*ref.numNodes()*k*k*k << ',' << h << ',' << dt << ',' << rejected
          << ',' << rays.mean << ',' << rs << ',' << error(rays.mean-rs) << ',' << rays.minimum << ',' << rays.maximum << ',' << rays.maximum-rays.minimum
          << ',' << speed << ',' << referenceSpeed << ',' << rays.mean/h;
      for (int v = 0; v < 3; ++v) history << ',' << error(d.rms(v));
      history << ',' << d.tangentialRms << ',' << d.tangentialMax;
      for (int v = 0; v < 3; ++v) history << ',' << d.minimum(v) << ',' << d.maximum(v);
      history << ',' << d.alphaMean << ',' << d.alphaMax << ',' << d.activeFraction << ',' << d.closureMax << ',' << d.heliumMax
          << ',' << change(4)+change(5) << ',' << change(3) << ',' << d.rate(4)+d.rate(5) << ',' << d.outward(4)+d.outward(5) << ',' << balance(4)+balance(5)
          << ',' << d.rate(3) << ',' << d.outward(3) << ',' << balance(3) << ',' << positivity.limitedElements << ',' << positivity.failedElements
          << ',' << fallbacks << ',' << wall << ','<<time-c.referenceStart<<','<<dtH<<','<<(std::isfinite(dtV)?dtV:0)
          <<','<<error(d.yRms)<<','<<error(d.thetaRms)<<','<<error(d.temperatureRms)<<','<<change(4)<<','<<change(5)
          <<','<<rays.inwardMean<<','<<rays.outwardMean<<','<<inward<<','<<outward<<','<<c.core<<','<<d.coreVolume<<','<<d.coreNodes
          <<','<<d.corePressure<<','<<d.coreEnergy<<','<<d.coreInternal<<','<<d.referenceCorePressure<<','<<d.referenceCoreEnergy<<','<<corePeakTime<<','<<referenceCorePeakTime<<','<<problem.parameters().transport
          <<','<<problem.perturbed()<<','<<d.rms(0)<<','<<d.rms(1)<<','<<d.rms(2)<<','<<d.yRms<<','<<d.thetaRms<<','<<d.temperatureRms<<','<<rays.mean-rs<<'\n';
      if(concentric) {
        const auto& b=bubble;const auto& rb=b.referenceProfile;
        std::cout<<"Bubble: time = "<<si::decimal(time)<<std::scientific<<std::setprecision(6)
          <<", interface_radius = "<<b.interfaceRadius<<", reference_interface_radius = "<<rb.radius
          <<", interface_spread = "<<b.interfaceMax-b.interfaceMin<<", interface_width = "<<b.interfaceWidth
          <<", physical_perturbation = "<<problem.perturbed()<<", interface_half_range = "<<.5*(b.interfaceMax-b.interfaceMin)
          <<", interface_valid_rays = "<<b.validRays<<", incident_radius = "<<b.incident<<", incident_mach = "<<b.incidentMach
          <<", transmitted_radius = "<<b.transmitted<<", outward_shock_radius = "<<b.outward
          <<", helium_mass = "<<d.integral(5)<<", initial_helium_mass = "<<initial(5)
          <<", reference_helium_mass = "<<b.referenceHeliumMass<<", helium_rate_balance = "<<balance(5)
          <<", Y_He_range = ["<<b.yMin<<", "<<b.yMax<<"], theta_range = ["<<b.thetaMin<<", "<<b.thetaMax
          <<"], temperature_peak_xyz = ["<<b.temperaturePeak.transpose()<<"], temperature_peak_Y_He = "<<b.peakY
          <<", species_mean_repaired = "<<positivity.meanRepairedElements<<", species_mass_redistributed = "<<positivity.redistributedSpeciesMass
          <<std::defaultfloat<<'\n'<<std::flush;
        bubbleHistory<<sample<<','<<si::decimal(time)<<','<<steps<<','<<b.validRays<<','<<b.interfaceRadius<<','<<b.interfaceMin<<','<<b.interfaceMax
          <<','<<b.interfaceWidth<<','<<rb.hasInterface<<','<<rb.radius<<','<<rb.width<<','<<b.incidentRays<<','<<b.incident<<','<<b.incidentMach
          <<','<<rb.incident<<','<<rb.incidentMach<<','<<b.transmittedRays<<','<<b.transmitted<<','<<rb.transmitted<<','<<b.outwardRays<<','<<b.outward<<','<<rb.outward
          <<','<<b.volume<<','<<std::cbrt(3*b.volume/(4*si::pi))<<','<<b.referenceVolume
          <<','<<d.integral(5)<<','<<initial(5)<<','<<si::analyticHeliumMass(problem.parameters())<<','<<b.referenceHeliumMass<<','<<b.referenceHeliumSameQuadrature
          <<','<<change(5)<<','<<d.rate(5)<<','<<d.outward(5)<<','<<balance(5)<<','<<balance(4);
        for(int v=0;v<3;++v)bubbleHistory<<','<<b.heliumCenter(v);
        bubbleHistory<<','<<b.heliumRadiusRms<<','<<b.yMin<<','<<b.yMax<<','<<b.thetaMin<<','<<b.thetaMax<<','<<d.maximum(2);
        for(int v=0;v<3;++v)bubbleHistory<<','<<b.temperaturePeak(v);
        bubbleHistory<<','<<b.peakRho<<','<<b.peakPressure<<','<<b.peakY<<','<<b.peakTheta<<','<<b.peakAlpha
          <<','<<positivity.meanRepairedElements<<','<<positivity.meanCompensatedElements<<','<<positivity.maximumMeanRepair
          <<','<<positivity.maximumRelativeMeanRepair<<','<<positivity.redistributedSpeciesMass<<','<<problem.perturbed()
          <<','<<.5*(b.interfaceMax-b.interfaceMin)<<','<<(b.interfaceRadius>0?(b.interfaceMax-b.interfaceMin)/b.interfaceRadius:0)<<'\n';
        bubbleHistory.flush();if(!bubbleHistory)throw std::runtime_error("Could not write concentric bubble diagnostics.");
      }
      history.flush(); if (!history) throw std::runtime_error("Could not write implosion history.");
    });
    if (snapshot >= 0) {
      std::ostringstream name; name << stem<<"_" << std::setfill('0') << std::setw(4) << snapshot;
      si::writeRays(directory/(name.str()+"_rays.csv"),problem,rays,time,mpi);
      si::writeShells(directory/(name.str()+"_shells.csv"),problem,u,ref,*local,std::max(8,2*k),time,mpi);
      if (c.vtk && (snapshot == 0 ? c.vtkInitial : snapshot == c.snapshots || c.vtkSnapshots))
        si::writeVtk(directory,name.str(),problem,u,alpha,ref,*local,time,mpi);
    }
  };
  report("Initial",0);
  for (int snapshot = 1; snapshot <= c.snapshots; ++snapshot) {
    const double target=snapshot==c.snapshots?c.end:c.referenceStart+(c.end-c.referenceStart)*snapshot/c.snapshots;
    while (time < target) {
      if (steps >= c.maxSteps) throw std::runtime_error("Implosion maximum steps exceeded before final time.");
      dtH=system.spatial->estimateGlobalHyperbolicDt(u,c.cfl,comm);
      dtV=viscous?viscous->estimateGlobalParabolicDt(u,c.cflV,comm):std::numeric_limits<double>::infinity();
      const double requested=std::min({target-time,dtH,dtV});
      if (!std::isfinite(requested) || requested <= 0 || time+requested == time) throw std::runtime_error("Invalid implosion time step.");
      if(viscous) {
        const auto result=viscous->advanceOneStepWithMPIInterfaceFacesAndRetry(u,time,requested,*local,exchange);
        dt=result.acceptedTimeStep;rejected+=result.rejectedAttempts;
      } else {
        const auto result=inviscid->advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(u,time,requested,*local,exchange);
        dt=result.acceptedTimeStep;rejected+=result.rejectedAttempts;
      }
      time = dt >= target-time ? target : time+dt; ++steps;
      if (time < target && c.logInterval > 0 && steps % c.logInterval == 0) report("Progress",-1);
    }
    report(snapshot == c.snapshots ? "Final" : "Snapshot",snapshot);
  }
  if (mpi.isRoot()) std::cout << "History CSV: " << directory/historyName << '\n';
}
} // namespace

namespace dgsem::examples::spherical_implosion::driver {
inline int runExample(int argc, char** argv,bool concentric=false) {
  const dgsem::MPIEnvironment mpi(argc,argv);
  try {
    const auto args = si::options(argc,argv);
    if (args.count("help")) {
      if (mpi.isRoot()) std::cout << (concentric?"Concentric spherical shock / bubble MPI\n":"Spherical imploding shock MPI (no bubble)\n")
          << "--reference=PATH --degree=3 --meshes=32 (or 32,64) --half-width=0.1016\n"
          << "--t-end=SECONDS (absolute reference time) --reference-start=SECONDS --initialization=reference|rh\n"
          << "--cfl=0.08 --cfl-parabolic=0.1 --volume-mode=hybrid|full-fv --core-radius=0.0127\n"
          << "--log-interval=50 --max-steps=1000000 --ray-points=1025 --snapshot-intervals="<<(concentric?16:4)<<'\n'
          << "--vtk=false --vtk-initial=true --vtk-snapshots=false --species-mean-repair-tol=VALUE --output-dir=PATH\n";
      if(mpi.isRoot()&&concentric)std::cout<<"--interface-perturbation=false --perturbation-degree=4 --perturbation-amplitude=0.03\n"
        <<"--perturbation-seed=42 --perturbation-projection-depth=3\n"
        <<"Perturbation on: forces default initialization=rh/start=0; explicit incompatible starts are rejected.\n";
      return 0;
    }
    Config c = parse(args,concentric);
    auto table = std::make_shared<si::Reference>(si::readReferenceWithMPI(c.reference,mpi));
    if((table->parameters.problem=="concentric-bubble")!=concentric)
      throw std::invalid_argument("Reference case mismatch: bubble and background executables require their own reference files.");
    if (c.end < 0) c.end = table->parameters.endTime;
    if (c.end > table->times.back()) throw std::invalid_argument("3D end time exceeds radial reference coverage.");
    if(c.referenceStart<0)c.referenceStart=c.initialization=="rh"?0:std::min(.00001,c.end*.1);
    if(c.referenceStart>=c.end || c.referenceStart<0 || (c.initialization=="rh" && c.referenceStart!=0))
      throw std::invalid_argument("Require reference start < final reference time; RH initialization requires start=0.");
    const si::Problem problem(table,c.half,c.initialization=="reference"?c.referenceStart:-1,c.core,c.perturbation);
    if (mpi.isRoot()) std::cout << description(c,problem,mpi) << std::flush;
    for (int k : c.meshes) run(c,k,problem,mpi);
    return 0;
  } catch (const std::exception& error) {
    if (mpi.isRoot()) std::cerr << "Spherical implosion error: " << error.what() << '\n';
    return 1;
  }
}

} // namespace dgsem::examples::spherical_implosion::driver
