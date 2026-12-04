#include "planar_shock_bubble_output_3d.hpp"

#include <chrono>
#include <iostream>
#include <map>

namespace {
using namespace dgsem;
namespace bubble = dgsem::examples::planar_shock_bubble;
namespace fs = std::filesystem;

struct Config {
  bubble::Parameters physical;
  bubble::Scheme scheme;
  std::array<int, 3> elements{{64, 32, 32}};
  int degree = 3, logInterval = 100, maxSteps = 1000000;
  int sliceNx = 513, sliceNr = 257, linePoints = 2001;
  double end = 0, tauEnd = 25, cfl = .08, cflV = .1, repair = 1e-7;
  double pressureFloor = 1e-12, densityFloor = 1e-12, thetaFloor = 1e-12;
  bool vtk = true, vtkInitial = true, vtkSnapshots = false, slices = true, profiles = true;
  std::string integrator = "ssprk3";
  std::string output = "docs/results/3d/navier_stokes/planar_shock_bubble_mpi";
  std::vector<double> times;
  HyperbolicParabolicStepRetryOptions3D retry;
  VtuOutputOptions3D vtkOptions;
  Config() { vtkOptions.format = VtuDataFormat3D::kAppendedRaw; }
};

int integer(const std::string& s) {
  std::size_t used = 0; const int n = std::stoi(s, &used);
  if (used != s.size()) throw std::invalid_argument("Expected an integer: " + s);
  return n;
}
double real(const std::string& s) {
  std::size_t used = 0; const double x = std::stod(s, &used);
  if (used != s.size() || !std::isfinite(x)) throw std::invalid_argument("Expected a finite number: " + s);
  return x;
}
bool boolean(const std::string& s) {
  if (s == "true") return true;
  if (s == "false") return false;
  throw std::invalid_argument("Expected true/false: " + s);
}
std::vector<double> list(const std::string& s) {
  if (s == "none") return {};
  if (s.empty() || s.front() == ',' || s.back() == ',') throw std::invalid_argument("Expected comma-separated numbers or none.");
  std::istringstream in(s); std::string item; std::vector<double> result;
  while (std::getline(in, item, ',')) result.push_back(real(item));
  return result;
}
Eigen::Vector3d vector3(const std::string& s) {
  const auto values = list(s);
  if (values.size() != 3) throw std::invalid_argument("Expected three comma-separated coordinates.");
  return {values[0], values[1], values[2]};
}

Config parse(int argc, char** argv) {
  Config c; std::map<std::string, std::string> args;
  for (int a = 1; a < argc; ++a) {
    const std::string s(argv[a]); const auto pos = s.find('=');
    if (s.rfind("--", 0) != 0 || pos == std::string::npos ||
        !args.emplace(s.substr(2, pos - 2), s.substr(pos + 1)).second)
      throw std::invalid_argument("Use each --key=value once: " + s);
  }
  for (const auto& [key, value] : args) {
    if (key == "degree") c.degree = integer(value);
    else if (key == "elements-x") c.elements[0] = integer(value);
    else if (key == "elements-y") c.elements[1] = integer(value);
    else if (key == "elements-z") c.elements[2] = integer(value);
    else if (key == "box-min") c.physical.minimum = vector3(value);
    else if (key == "box-max") c.physical.maximum = vector3(value);
    else if (key == "bubble-center") c.physical.center = vector3(value);
    else if (key == "bubble-radius") c.physical.radius = real(value);
    else if (key == "shock-position") c.physical.shockPosition = real(value);
    else if (key == "mach") c.physical.mach = real(value);
    else if (key == "pressure") c.physical.pressure = real(value);
    else if (key == "temperature") c.physical.temperature = real(value);
    else if (key == "gamma-air") c.physical.gammaAir = real(value);
    else if (key == "gamma-helium") c.physical.gammaHelium = real(value);
    else if (key == "molar-mass-air") c.physical.molarAir = real(value);
    else if (key == "molar-mass-helium") c.physical.molarHelium = real(value);
    else if (key == "reference-speed") c.physical.referenceSpeed = real(value);
    else if (key == "interface-samples") c.physical.interfaceSamples = integer(value);
    else if (key == "transport") c.physical.transport = value;
    else if (key == "boundary") c.physical.boundary = value;
    else if (key == "mode") c.scheme.mode = value;
    else if (key == "volume-form") c.scheme.form = value;
    else if (key == "surface-flux") c.scheme.surface = value;
    else if (key == "fv-flux") c.scheme.fv = value;
    else if (key == "alpha-max") c.scheme.alphaMax = real(value);
    else if (key == "alpha-min") c.scheme.alphaMin = real(value);
    else if (key == "alpha-smooth") c.scheme.smooth = boolean(value);
    else if (key == "theta-speed") {
      if (value != "arithmetic" && value != "hllc-contact") throw std::invalid_argument("Theta speed: arithmetic or hllc-contact.");
      c.physical.thetaSpeed = value == "arithmetic" ? PressureEquilibriumThetaInterfaceSpeed3D::kArithmeticMean :
          PressureEquilibriumThetaInterfaceSpeed3D::kHLLCContact;
    }
    else if (key == "integrator") c.integrator = value;
    else if (key == "cfl") c.cfl = real(value);
    else if (key == "cfl-parabolic") c.cflV = real(value);
    else if (key == "t-end") c.end = real(value);
    else if (key == "tau-end") c.tauEnd = real(value);
    else if (key == "snapshot-times" || key == "snapshot-taus") continue;
    else if (key == "max-steps") c.maxSteps = integer(value);
    else if (key == "log-interval") c.logInterval = integer(value);
    else if (key == "retry-attempts") c.retry.maximumAttempts = integer(value);
    else if (key == "retry-factor") c.retry.reductionFactor = real(value);
    else if (key == "minimum-dt") c.retry.minimumTimeStep = real(value);
    else if (key == "species-mean-repair-tol") c.repair = real(value);
    else if (key == "pressure-floor") c.pressureFloor = real(value);
    else if (key == "density-floor") c.densityFloor = real(value);
    else if (key == "theta-floor") c.thetaFloor = real(value);
    else if (key == "output-dir") c.output = value;
    else if (key == "vtk") c.vtk = boolean(value);
    else if (key == "vtk-initial") c.vtkInitial = boolean(value);
    else if (key == "vtk-snapshots") c.vtkSnapshots = boolean(value);
    else if (key == "vtk-subcells") c.vtkOptions.subcellsPerDirection = integer(value);
    else if (key == "vtk-compression") {
      if (value != "none" && value != "zlib") throw std::invalid_argument("VTK compression: none or zlib.");
      c.vtkOptions.compression = value == "none" ? VtuCompression3D::kNone : VtuCompression3D::kZlib;
    }
    else if (key == "slices") c.slices = boolean(value);
    else if (key == "profiles") c.profiles = boolean(value);
    else if (key == "slice-nx") c.sliceNx = integer(value);
    else if (key == "slice-nr") c.sliceNr = integer(value);
    else if (key == "line-points") c.linePoints = integer(value);
    else throw std::invalid_argument("Unknown bubble option: --" + key);
  }
  c.physical.validate(); c.scheme.validate();
  const bubble::Problem problem(c.physical);
  if (args.count("t-end") && args.count("tau-end")) throw std::invalid_argument("Choose t-end OR tau-end.");
  if (!args.count("t-end")) c.end = problem.physicalTime(c.tauEnd);
  if (c.degree < 1 || c.degree > 32 || c.elements[0] < 1 || c.elements[1] < 1 || c.elements[2] < 1 ||
      c.elements[0] > std::numeric_limits<int>::max() / c.elements[1] / c.elements[2] ||
      !std::isfinite(c.end) || c.end < 0 || c.tauEnd < 0 || c.maxSteps < 1 || c.logInterval < 0 ||
      c.cfl <= 0 || c.cflV <= 0 || c.repair < 0 || c.pressureFloor <= 0 || c.densityFloor <= 0 || c.thetaFloor <= 0 ||
      c.retry.maximumAttempts < 1 || c.retry.reductionFactor <= 0 || c.retry.reductionFactor >= 1 || c.retry.minimumTimeStep <= 0 ||
      c.sliceNx < 2 || c.sliceNr < 2 || c.sliceNx > std::numeric_limits<int>::max() / c.sliceNr || c.linePoints < 2 ||
      c.vtkOptions.subcellsPerDirection < 0 || c.output.empty())
    throw std::invalid_argument("Invalid degree, mesh, sampling, time, CFL, floors, retry or output parameters.");
  if (c.integrator != "ssprk3" && c.integrator != "rk4" && c.integrator != "ck2n54")
    throw std::invalid_argument("Integrator: ssprk3, rk4 or ck2n54.");
  if (!c.vtk) {
    if ((args.count("vtk-initial") && c.vtkInitial) || (args.count("vtk-snapshots") && c.vtkSnapshots))
      throw std::invalid_argument("vtk-initial/vtk-snapshots require vtk=true.");
    c.vtkInitial = c.vtkSnapshots = false;
  }
  if (c.vtk && c.vtkOptions.compression == VtuCompression3D::kZlib && !vtuZlibCompressionAvailable3D())
    throw std::invalid_argument("This build has no VTK zlib support; use vtk-compression=none.");
  if (args.count("snapshot-times") && args.count("snapshot-taus"))
    throw std::invalid_argument("Choose snapshot-times OR snapshot-taus.");
  const bool explicitTimes = args.count("snapshot-times") || args.count("snapshot-taus");
  if (args.count("snapshot-times")) c.times = list(args.at("snapshot-times"));
  else {
    const auto taus = args.count("snapshot-taus") ? list(args.at("snapshot-taus")) :
        std::vector<double>{1.4, 2.6, 5.2, 9.9, 15, 24.9};
    for (double tau : taus) c.times.push_back(problem.physicalTime(tau));
  }
  if (!explicitTimes) c.times.erase(std::remove_if(c.times.begin(), c.times.end(),
      [&](double t) { return !std::isfinite(t) || t <= 0 || t >= c.end; }), c.times.end());
  std::sort(c.times.begin(), c.times.end());
  for (std::size_t i = 0; i < c.times.size(); ++i)
    if (!std::isfinite(c.times[i]) || c.times[i] <= 0 || c.times[i] >= c.end || (i && c.times[i] == c.times[i - 1]))
      throw std::invalid_argument("Snapshots must be distinct and strictly inside (0,t-end); initial/final are automatic.");
  return c;
}

constexpr std::array<const char*, 6> budgetNames{{"momentum_x", "momentum_y", "momentum_z", "energy", "mass_air", "mass_helium"}};
void historyHeader(std::ostream& out) {
  out << "sample,time,time_since_impact,tau,steps,degree,mpi_ranks,num_elements_x,num_elements_y,num_elements_z,dofs,hx,hy,hz,dt_hyperbolic,dt_parabolic,dt_accepted,rejected_attempts";
  for (auto name : bubble::plotNames) out << ',' << name << "_min," << name << "_max";
  out << ",alpha_mean,active_fraction,max_speed,closure_relative_linf,closure_relative_rms,helium_center_x,helium_center_y,helium_center_z,weighted_species_volume,weighted_species_volume_ratio,compression_ratio,has_XHe_half_contour";
  for (auto prefix : {"bubble_min", "bubble_max"}) for (auto axis : {"x", "y", "z"}) out << ',' << prefix << '_' << axis;
  for (auto prefix : {"integral", "change", "rate", "net_outward_flux", "rate_balance", "relative_rate_balance"})
    for (auto name : budgetNames) out << ',' << prefix << '_' << name;
  out << ",positivity_limited,positivity_failed,species_mean_repaired,species_mean_compensated,species_mean_repair_max,species_mean_repair_relative_max,species_mass_redistributed,hllc_fallbacks,snapshot_index,transport,boundary,wall_time"
      << ",hot_element,hot_node,hot_x,hot_y,hot_z,hot_u,hot_v,hot_w,hot_rho,hot_pressure,hot_Y_He,hot_alpha,hot_temperature_rhs\n";
}

std::string description(const Config& c, const bubble::Problem& problem, const MPIEnvironment& mpi) {
  const auto& p = c.physical; const auto& eq = problem.equation();
  const auto widths = (p.maximum - p.minimum).eval();
  const auto post = problem.shocked();
  std::ostringstream s; s << std::setprecision(12);
  s << "DGSEM 3D planar shock / spherical helium bubble MPI\n"
    << "Reference    : Niederhaus et al., JFM 594 (2008), 85-124, scenario 3 / Figure 7\n"
    << "DOI          : 10.1017/S0022112007008749\n"
    << "Equation     : pressure-equilibrium seven-variable model; independent theta\n"
    << "Transport    : " << p.transport << (p.transport == "inviscid" ? "; hyperbolic-only RK; BR1 gradients only at reports/output" : "; full BR1 stress, conduction, species diffusion and diffusion enthalpy") << '\n'
    << "Geometry     : full sphere; fixed Cartesian hexahedra; no AMR\n"
    << "Box minimum  : " << p.minimum.transpose() << " m\nBox maximum  : " << p.maximum.transpose() << " m\n"
    << "Bubble center: " << p.center.transpose() << " m\nBubble radius: " << p.radius << " m\n"
    << "Shock        : +x, initial x=" << p.shockPosition << " m; Mach=" << p.mach << "; speed=" << problem.shockSpeed() << " m/s\n"
    << "Initial p/T  : " << p.pressure << " Pa / " << p.temperature << " K (Section 4.3, not Table 2 caption)\n"
    << "Gas gammas   : " << p.gammaAir << ", " << p.gammaHelium << "\nMolar masses : " << p.molarAir << ", " << p.molarHelium << " g/mol\n"
    << "Gas constants: " << p.gasConstants().transpose() << " J/(kg K)\n"
    << "Initial rho  : air=" << eq.density(problem.air()) << ", helium=" << eq.density(problem.helium()) << " kg/m^3\n"
    << "Postshock air: rho=" << eq.density(post) << ", p=" << eq.pressure(post) << ", T=" << eq.temperature(post) << ", u=" << eq.velocityX(post) << '\n'
    << "Interface    : geometric volume fraction in LGL-weight FV subcells; " << p.interfaceSamples << "^3 samples per cut subcell; pure 0/1 plateaus\n"
    << "Boundary     : " << p.boundary << " on all six faces; no periodic/wall/symmetry faces\n"
    << "Characteristic reference: moving pure-air incident shock, when selected\n"
    << "Degree       : " << c.degree << "\nMPI ranks    : " << mpi.size()
    << "\nMesh         : " << c.elements[0] << " x " << c.elements[1] << " x " << c.elements[2]
    << "\nDOFs         : " << 7LL * std::pow(c.degree + 1, 3) * c.elements[0] * c.elements[1] * c.elements[2]
    << "\nCell widths  : " << widths.x() / c.elements[0] << ", " << widths.y() / c.elements[1] << ", " << widths.z() / c.elements[2] << " m\n"
    << "Volume       : " << c.scheme.mode << " / " << c.scheme.form << "; first-order FV subcells\n"
    << "Surface/FV   : " << c.scheme.surface << " / " << c.scheme.fv << '\n'
    << "HG           : rho*p; alpha_max=" << c.scheme.alphaMax << ", alpha_min=" << c.scheme.alphaMin << ", MPI smoothing=" << c.scheme.smooth << '\n'
    << "Theta speed  : " << (p.thetaSpeed == PressureEquilibriumThetaInterfaceSpeed3D::kHLLCContact ? "hllc-contact" : "arithmetic") << '\n'
    << "Integrator   : " << c.integrator << "; stage positivity + full-step retry\n"
    << "CFLs         : " << c.cfl << " / " << c.cflV << " (parabolic inactive in inviscid mode)\n"
    << "Floors       : partial_density=0, rho=" << c.densityFloor << ", pressure=" << c.pressureFloor << ", theta=" << c.thetaFloor << '\n'
    << "Mean repair  : " << c.repair << "; binary conservative transfer + MPI mass compensation\n"
    << "Retry        : attempts=" << c.retry.maximumAttempts << ", factor=" << c.retry.reductionFactor << ", minimum_dt=" << c.retry.minimumTimeStep << '\n'
    << "Impact time  : " << bubble::decimal(problem.impactTime()) << " s; nominal undisturbed upstream pole\n"
    << "Reference Wt : " << p.referenceSpeed << " m/s; normalization only (update explicitly for another physical scenario)\n"
    << "Time scaling : tau=(time-impact_time)*reference_speed/radius\n"
    << "Time span    : [0, " << bubble::decimal(c.end) << "] s; final tau=" << problem.tau(c.end) << '\n'
    << "Snapshots [s]: ";
  for (double t : c.times) s << bubble::decimal(t) << ' ';
  s << "\nVTK          : " << c.vtk << "; initial=" << c.vtkInitial << "; intermediate=" << c.vtkSnapshots
    << "; appended binary; compression=" << vtuCompressionName3D(c.vtkOptions.compression)
    << "; subcells=" << c.vtkOptions.subcellsPerDirection << '\n'
    << "CSV slices   : " << c.slices << "; " << c.sliceNx << " x " << c.sliceNr << "; radial angles 0/90/30 degrees from +y toward +z\n"
    << "CSV line     : " << c.profiles << "; " << c.linePoints << " points on bubble-center x axis\n"
    << "Sampling     : piecewise trilinear derived LGL fields; positive-side DG trace\n"
    << "Bubble volume: integral(X_He), mole-fraction proxy, not an independently evolved VOF\n"
    << "Bubble bounds: nodal X_He>=0.5 extent; has_XHe_half_contour flags an absent contour\n"
    << "Budgets      : instantaneous integral(RHS)+outward numerical flux; open-domain raw changes also reported\n"
    << "Diagnostics  : observational output; no convergence/order/pass-fail criterion\n"
    << "Log/max steps: " << c.logInterval << " / " << c.maxSteps << '\n';
  if (p.transport == "chapman-enskog")
    s << "CE data      : air epsilon/k=78.6 K, sigma=3.711 A, Pr=0.71; He 10.2 K, 2.551 A, 2/3; molar masses above\n";
  return s.str();
}

int run(const Config& c, const MPIEnvironment& mpi) {
  const auto comm = mpi.communicator(); const bubble::Problem problem(c.physical);
  const auto& eq = problem.equation(); const OrthonormalLegendre3D ref(c.degree);
  const auto& p = c.physical; std::unique_ptr<StaticLocalMesh3D> local;
  mpiCollectiveTry(comm, "bubble local mesh", [&] {
    if (1LL * c.elements[0] * c.elements[1] * c.elements[2] < mpi.size())
      throw std::invalid_argument("More MPI ranks than elements.");
    local = std::make_unique<StaticLocalMesh3D>(buildStaticLocalCartesianMesh3D(
        p.minimum.x(), p.maximum.x(), p.minimum.y(), p.maximum.y(), p.minimum.z(), p.maximum.z(),
        c.elements[0], c.elements[1], c.elements[2], ref,
        StaticElementPartition3D(c.elements[0], c.elements[1], c.elements[2], mpi.rank(), mpi.size())));
  });
  const MPIInterfaceExchangeCache3D exchange(*local, ref, comm);
  bubble::System system; Field3D u;
  mpiCollectiveTry(comm, "bubble initial state and operators", [&] {
    system = bubble::makeSystem(ref, *local, problem, c.scheme);
    u = bubble::sample(problem, ref, local->mesh());
  });
  auto hook = std::make_shared<PressureEquilibriumPositivityHook3D>(0, c.pressureFloor, c.thetaFloor, c.densityFloor, c.repair);
  hook->applyWithMPI(*system.hyperbolic, u, comm);
  std::unique_ptr<DGSolver3D> inviscid;
  std::unique_ptr<DGHyperbolicParabolicSolver3D> viscous;
  mpiCollectiveTry(comm, "bubble integrator", [&] {
    if (system.coupled) {
      std::shared_ptr<HyperbolicParabolicTimeIntegrator3D> method;
      if (c.integrator == "rk4") method = std::make_shared<RK4HyperbolicParabolicIntegrator3D>();
      else if (c.integrator == "ck2n54") method = std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>();
      else method = std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>();
      viscous = std::make_unique<DGHyperbolicParabolicSolver3D>(*system.coupled, method, hook);
    } else {
      std::shared_ptr<HyperbolicTimeIntegrator3D> method;
      if (c.integrator == "rk4") method = std::make_shared<RK4Integrator3D>();
      else if (c.integrator == "ck2n54") method = std::make_shared<CarpenterKennedy2N54Integrator3D>();
      else method = std::make_shared<SSPRK3Integrator3D>();
      inviscid = std::make_unique<DGSolver3D>(*system.hyperbolic, method, hook);
    }
  });
  const fs::path directory(c.output); std::ofstream history, manifest;
  mpiCollectiveTry(comm, "bubble output setup", [&] {
    if (!mpi.isRoot()) return;
    fs::create_directories(directory);
    history.open(directory / "planar_shock_bubble_3d_mpi_history.csv");
    manifest.open(directory / "shock_bubble_samples.csv");
    std::ofstream parameters(directory / "run_parameters.txt");
    if (!history || !manifest || !parameters) throw std::runtime_error("Cannot create bubble output files.");
    const auto text = description(c, problem, mpi); parameters << text; parameters.flush();
    if (!parameters) throw std::runtime_error("Cannot write bubble run parameters.");
    std::cout << text << "Starting degree " << c.degree << ", Kx = " << c.elements[0]
        << ", Ky = " << c.elements[1] << ", Kz = " << c.elements[2] << '\n' << std::flush;
    historyHeader(history);
    manifest << "index,sample,time,time_since_impact,tau,stem,vtk_written,slices_written,profile_written\n";
  });
  const auto start = std::chrono::steady_clock::now();
  bubble::Budget initial = bubble::Budget::Zero(); double initialVolume = 0;
  double time = 0, dtH = 0, dtV = 0, dt = 0; int steps = 0, snapshotIndex = 0;
  long long rejected = 0; std::size_t next = 0;
  const auto report = [&](const char* sample, bool snapshot, bool initialSample) {
    const auto alpha = bubble::blending(system, u, *local, exchange);
    const auto gradient = system.br1->computeGradientWithMPIInterfaceFaces(u, time, *local, exchange);
    const auto d = bubble::analyze(problem, system, u, time, gradient, alpha, *local, exchange);
    if (initialSample) { initial = d.integral; initialVolume = d.speciesVolume; }
    if (!(initialVolume > 0) || !(d.speciesVolume > 0) || !(d.integral(5) > 0))
      throw std::runtime_error("No resolved helium bubble volume/mass; increase mesh or initialization sampling.");
    const auto limits = hook->globalCumulativeStatistics(comm);
    const bubble::Budget change = d.integral - initial;
    const double wall = mpiAllReduceMax(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), comm);
    mpiCollectiveTry(comm, "bubble history", [&] {
      if (!mpi.isRoot()) return;
      const auto& hot = d.temperaturePeak;
      std::cout << sample << ": time = " << bubble::decimal(time) << ", tau = " << std::fixed << std::setprecision(6) << problem.tau(time)
          << ", steps = " << steps << std::scientific << std::setprecision(6)
          << ", rho_range = [" << d.minimum(0) << ", " << d.maximum(0) << "], pressure_range = [" << d.minimum(4) << ", " << d.maximum(4)
          << "], temperature_range = [" << d.minimum(5) << ", " << d.maximum(5) << "], Y_He_range = [" << d.minimum(6) << ", " << d.maximum(6)
          << "], theta_min = " << d.minimum(8) << ", max_speed = " << d.maxSpeed << ", vorticity_max = " << d.maximum(17)
          << ", hot_xyz = [" << hot.coordinate.transpose() << "], hot_cell/node = " << hot.globalElement << '/' << hot.node
          << ", hot_rho = " << hot.density << ", hot_pressure = " << hot.pressure
          << ", hot_velocity = [" << hot.velocity.transpose() << "], hot_Y_He = " << hot.heliumMassFraction
          << ", hot_alpha = " << hot.alpha << ", hot_temperature_rhs = " << hot.rhsTemperatureRate
          << ", helium_mass = " << d.integral(5) << ", helium_mass_change = " << change(5)
          << ", helium_center = [" << d.heliumCenter.transpose() << "], volume_ratio = " << d.speciesVolume / initialVolume
          << ", alpha_max = " << d.maximum(13) << ", active_fraction = " << d.activeFraction
          << ", closure_relative_linf = " << d.closureLinf << ", closure_relative_rms = " << d.closureRms
          << ", relative_rate_balance_linf = " << d.relativeBalance.cwiseAbs().maxCoeff()
          << ", positivity_limited = " << limits.limitedElements << ", positivity_failed = " << limits.failedElements
          << ", species_mean_repaired = " << limits.meanRepairedElements << ", species_mass_redistributed = " << limits.redistributedSpeciesMass
          << ", hllc_fallbacks = " << d.fallbackCount << ", rejected_attempts = " << rejected
          << ", dt_accepted = " << dt << ", wall_time = " << std::fixed << std::setprecision(3) << wall << " s\n" << std::flush;
      if (initialSample)
        std::cout << "Initial geometry: weighted_volume = " << std::scientific << std::setprecision(8) << initialVolume
            << ", analytic_sphere_volume = " << problem.analyticVolume()
            << ", relative_volume_difference = " << initialVolume / problem.analyticVolume() - 1 << '\n';
      history << sample << ',' << bubble::decimal(time) << ',' << bubble::decimal(time - problem.impactTime()) << ','
          << std::setprecision(17) << problem.tau(time) << ',' << steps << ',' << c.degree << ',' << mpi.size();
      for (int n : c.elements) history << ',' << n;
      history << ',' << 7LL * ref.numNodes() * c.elements[0] * c.elements[1] * c.elements[2];
      for (int a = 0; a < 3; ++a) history << ',' << (p.maximum(a) - p.minimum(a)) / c.elements[a];
      history << ',' << dtH << ',' << dtV << ',' << dt << ',' << rejected;
      for (int a = 0; a < bubble::kPlotVariables; ++a) history << ',' << d.minimum(a) << ',' << d.maximum(a);
      history << ',' << d.alphaMean << ',' << d.activeFraction << ',' << d.maxSpeed << ',' << d.closureLinf << ',' << d.closureRms;
      for (int a = 0; a < 3; ++a) history << ',' << d.heliumCenter(a);
      history << ',' << d.speciesVolume << ',' << d.speciesVolume / initialVolume << ',' << initialVolume / d.speciesVolume << ',' << d.hasBubbleContour;
      for (const auto* x : {&d.bubbleMinimum, &d.bubbleMaximum}) for (int a = 0; a < 3; ++a) history << ',' << (*x)(a);
      for (const auto* b : {&d.integral, &change, &d.rate, &d.outward, &d.balance, &d.relativeBalance})
        for (int a = 0; a < 6; ++a) history << ',' << (*b)(a);
      history << ',' << limits.limitedElements << ',' << limits.failedElements << ',' << limits.meanRepairedElements << ','
          << limits.meanCompensatedElements << ',' << limits.maximumMeanRepair << ',' << limits.maximumRelativeMeanRepair << ','
          << limits.redistributedSpeciesMass << ',' << d.fallbackCount << ',' << (snapshot ? snapshotIndex : -1) << ','
          << p.transport << ',' << p.boundary << ',' << wall << ',' << hot.globalElement << ',' << hot.node;
      for (int i = 0; i < 3; ++i) history << ',' << hot.coordinate(i);
      for (int i = 0; i < 3; ++i) history << ',' << hot.velocity(i);
      history << ',' << hot.density << ',' << hot.pressure << ',' << hot.heliumMassFraction
          << ',' << hot.alpha << ',' << hot.rhsTemperatureRate << '\n';
      history.flush(); if (!history) throw std::runtime_error("Bubble history write failed.");
    });
    if (!snapshot) return;
    std::ostringstream name;
    if (initialSample) name << "shock_bubble_initial";
    else if (std::string(sample) == "Final") name << "shock_bubble_final";
    else name << "shock_bubble_sample_" << std::setw(4) << std::setfill('0') << snapshotIndex;
    const auto stem = name.str();
    const bool saveVtk = c.vtk && (initialSample ? c.vtkInitial : std::string(sample) == "Final" || c.vtkSnapshots);
    if (saveVtk || c.slices || c.profiles) {
      Field3D fields;
      mpiCollectiveTry(comm, "bubble plotting fields", [&] { fields = bubble::plotField(problem, u, gradient, alpha); });
      if (c.profiles) bubble::writeSampledCsv(directory / (stem + "_axis.csv"), problem, ref, *local, fields,
          c.elements, c.linePoints, 1, 0, time, mpi);
      if (c.slices) {
        const std::array<std::pair<const char*, double>, 3> planes{{{"xy", 0}, {"xz", 90}, {"rotated30", 30}}};
        for (const auto& [label, angle] : planes)
          bubble::writeSampledCsv(directory / (stem + "_" + label + ".csv"), problem, ref, *local, fields,
              c.elements, c.sliceNx, c.sliceNr, angle, time, mpi);
      }
      if (saveVtk) bubble::writeVtk(directory, stem, ref, *local, fields, time, c.vtkOptions, mpi);
    }
    mpiCollectiveTry(comm, "bubble sample manifest", [&] {
      if (!mpi.isRoot()) return;
      manifest << snapshotIndex << ',' << sample << ',' << bubble::decimal(time) << ','
          << bubble::decimal(time - problem.impactTime()) << ',' << std::setprecision(17) << problem.tau(time)
          << ',' << stem << ',' << saveVtk << ',' << c.slices << ',' << c.profiles << '\n';
      manifest.flush(); if (!manifest) throw std::runtime_error("Bubble manifest write failed.");
    });
    ++snapshotIndex;
  };
  report("Initial", true, true);
  while (time < c.end) {
    if (steps >= c.maxSteps) throw std::runtime_error("Maximum steps reached before bubble final time.");
    dtH = inviscid ? inviscid->estimateGlobalHyperbolicDt(u, c.cfl, comm) : viscous->estimateGlobalHyperbolicDt(u, c.cfl, comm);
    dtV = viscous ? viscous->estimateGlobalParabolicDt(u, c.cflV, comm) : 0;
    const double target = next < c.times.size() ? c.times[next] : c.end;
    const double remaining = target - time;
    const double requested = std::min(dtH, viscous ? std::min(dtV, remaining) : remaining);
    if (!std::isfinite(requested) || requested <= 0) throw std::runtime_error("Invalid bubble time step.");
    if (inviscid) {
      const HyperbolicStepRetryOptions3D retry{c.retry.maximumAttempts, c.retry.reductionFactor, c.retry.minimumTimeStep};
      const auto result = inviscid->advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(u, time, requested, *local, exchange, retry);
      dt = result.acceptedTimeStep; rejected += result.rejectedAttempts;
    } else {
      const auto result = viscous->advanceOneStepWithMPIInterfaceFacesAndRetry(u, time, requested, *local, exchange, c.retry);
      dt = result.acceptedTimeStep; rejected += result.rejectedAttempts;
    }
    if (time + dt == time) throw std::runtime_error("Accepted bubble time step cannot advance time.");
    time = dt >= remaining ? target : time + dt; ++steps;
    if (next < c.times.size() && time == target) { ++next; report("Snapshot", true, false); }
    else if (time < c.end && c.logInterval && steps % c.logInterval == 0) report("Progress", false, false);
  }
  report("Final", true, false);
  if (mpi.isRoot()) std::cout << "CSV: " << directory / "planar_shock_bubble_3d_mpi_history.csv"
      << "\nSamples: " << directory / "shock_bubble_samples.csv" << '\n';
  return 0;
}

void help() {
  std::cout << "Planar shock / full spherical helium bubble, Niederhaus et al., JFM 594 (2008), scenario 3\n"
      << "--degree=3 --elements-x=64 --elements-y=32 --elements-z=32\n"
      << "--box-min=0,-0.1016,-0.1016 --box-max=0.4064,0.1016,0.1016\n"
      << "--bubble-center=0.075,0,0 --bubble-radius=0.0254 --shock-position=0.02\n"
      << "--mach=1.68 --pressure=101300 --temperature=293 --gamma-air=1.399 --gamma-helium=1.667\n"
      << "--molar-mass-air=28.967 --molar-mass-helium=4.003 (g/mol); R derived using universal gas constant\n"
      << "--reference-speed=1344 (m/s, time normalization only) --interface-samples=10\n"
      << "--transport=inviscid|chapman-enskog --boundary=characteristic|extrapolate\n"
      << "--mode=hybrid|full-fv|dg --volume-form=split|standard --surface-flux=hllc|rusanov --fv-flux=hllc|rusanov\n"
      << "--theta-speed=hllc-contact|arithmetic --alpha-max=1 --alpha-min=0.001 --alpha-smooth=true\n"
      << "--integrator=ssprk3|rk4|ck2n54 --cfl=0.08 --cfl-parabolic=0.1\n"
      << "--tau-end=25 OR --t-end=seconds; tau zero is nominal first impact, not simulation start\n"
      << "--snapshot-taus=1.4,2.6,5.2,9.9,15,24.9 OR --snapshot-times=seconds,...; none disables intermediates\n"
      << "Default paper snapshots beyond an explicitly shortened end time are omitted; explicit lists must lie inside the run\n"
      << "--vtk=true --vtk-initial=true --vtk-snapshots=false --vtk-subcells=0 --vtk-compression=none|zlib\n"
      << "--slices=true --slice-nx=513 --slice-nr=257 --profiles=true --line-points=2001\n"
      << "--log-interval=100 --max-steps=1000000 --species-mean-repair-tol=0.0000001\n"
      << "--pressure-floor=1e-12 --density-floor=1e-12 --theta-floor=1e-12\n"
      << "--retry-attempts=8 --retry-factor=0.5 --minimum-dt=1e-14 --output-dir=...\n"
      << "Default end time is about 0.000523836082 s. No checkpoint or scheduler script.\n";
}
}  // namespace

int main(int argc, char** argv) {
  const dgsem::MPIEnvironment mpi(argc, argv);
  try {
    if (argc == 2 && std::string(argv[1]) == "--help") { if (mpi.isRoot()) help(); return 0; }
    return run(parse(argc, argv), mpi);
  } catch (const std::exception& e) {
    std::cerr << "Rank " << mpi.rank() << ": planar shock/bubble error: " << e.what() << '\n';
    return 1;
  }
}
