#include "air_helium_shock_interface_3d.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <vector>

namespace {
using namespace dgsem;
namespace shock = dgsem::examples::air_helium_shock;
namespace fs = std::filesystem;

struct Config {
  shock::Parameters physical;
  shock::Scheme scheme;
  int degree = 3, normalElements = 80, transverseElements = 8;
  int logInterval = 100, maxSteps = 1000000;
  double end = 0.000008, cfl = 0.08, cflV = 0.1;
  double meanRepairTolerance = 1e-7;
  std::string integrator = "ssprk3";
  std::string output = "docs/results/3d/navier_stokes/air_helium_shock_interface_mpi";
  bool vtk = false, vtkInitial = false;
  std::vector<double> profileTimes;
  HyperbolicParabolicStepRetryOptions3D retry;
  std::array<int, 3> dimensions() const {
    std::array<int, 3> n{{transverseElements, transverseElements, transverseElements}};
    n[physical.axis] = normalElements; return n;
  }
};
int integer(const std::string& s) {
  std::size_t used = 0; const int value = std::stoi(s, &used);
  if (used != s.size()) throw std::invalid_argument("Invalid integer: " + s);
  return value;
}
double real(const std::string& s) {
  std::size_t used = 0; const double value = std::stod(s, &used);
  if (used != s.size() || !std::isfinite(value)) throw std::invalid_argument("Invalid finite number: " + s);
  return value;
}
bool boolean(const std::string& s) {
  if (s == "true") return true;
  if (s == "false") return false;
  throw std::invalid_argument("Expected true/false: " + s);
}
std::string decimal(double x) {
  std::ostringstream out; out << std::fixed << std::setprecision(17) << x;
  auto result = out.str();
  while (result.back() == '0') result.pop_back();
  if (result.back() == '.') result += '0';
  return result;
}
Config parse(int argc, char** argv) {
  Config c; std::map<std::string, std::string> args;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i]; const auto eq = a.find('=');
    if (a.rfind("--", 0) != 0 || eq == std::string::npos ||
        !args.emplace(a.substr(2, eq - 2), a.substr(eq + 1)).second)
      throw std::invalid_argument("Use each --key=value once: " + a);
  }
  if (args.count("elements")) c.normalElements = c.transverseElements = integer(args.at("elements"));
  for (const auto& [key, value] : args) {
    if (key == "elements") continue;
    if (key == "degree") c.degree = integer(value);
    else if (key == "normal-elements") c.normalElements = integer(value);
    else if (key == "transverse-elements") c.transverseElements = integer(value);
    else if (key == "direction") {
      if (value != "x" && value != "y" && value != "z") throw std::invalid_argument("Direction: x/y/z.");
      c.physical.axis = value == "x" ? 0 : value == "y" ? 1 : 2;
    }
    else if (key == "problem") c.physical.problem = value;
    else if (key == "transport") c.physical.transport = value;
    else if (key == "length") c.physical.length = real(value);
    else if (key == "pressure") c.physical.pressure = real(value);
    else if (key == "temperature") c.physical.temperature = real(value);
    else if (key == "mach") c.physical.mach = real(value);
    else if (key == "shock-position") c.physical.shockPosition = real(value);
    else if (key == "interface-position") c.physical.interfacePosition = real(value);
    else if (key == "interface-width") c.physical.interfaceWidth = real(value);
    else if (key == "y-left") c.physical.yLeft = real(value);
    else if (key == "y-right") c.physical.yRight = real(value);
    else if (key == "mu") c.physical.mu = real(value);
    else if (key == "kappa") c.physical.kappa = real(value);
    else if (key == "diffusivity") c.physical.diffusivity = real(value);
    else if (key == "mode") c.scheme.mode = value;
    else if (key == "volume-form") c.scheme.form = value;
    else if (key == "surface-flux") c.scheme.surface = value;
    else if (key == "fv-flux") c.scheme.fv = value;
    else if (key == "alpha-max") c.scheme.alphaMax = real(value);
    else if (key == "alpha-min") c.scheme.alphaMin = real(value);
    else if (key == "alpha-smooth") c.scheme.smooth = boolean(value);
    else if (key == "theta-speed") {
      if (value != "arithmetic" && value != "hllc-contact") throw std::invalid_argument("Theta speed: arithmetic/hllc-contact.");
      c.physical.thetaSpeed = value == "arithmetic" ? PressureEquilibriumThetaInterfaceSpeed3D::kArithmeticMean :
          PressureEquilibriumThetaInterfaceSpeed3D::kHLLCContact;
    }
    else if (key == "integrator") c.integrator = value;
    else if (key == "cfl") c.cfl = real(value);
    else if (key == "cfl-parabolic") c.cflV = real(value);
    else if (key == "t-end") c.end = real(value);
    else if (key == "profile-times") {
      if (value.empty() || value.front() == ',' || value.back() == ',')
        throw std::invalid_argument("Profile times must be a nonempty comma-separated list.");
      std::istringstream list(value); std::string item;
      while (std::getline(list, item, ',')) c.profileTimes.push_back(real(item));
    }
    else if (key == "max-steps") c.maxSteps = integer(value);
    else if (key == "log-interval") c.logInterval = integer(value);
    else if (key == "retry-attempts") c.retry.maximumAttempts = integer(value);
    else if (key == "retry-factor") c.retry.reductionFactor = real(value);
    else if (key == "minimum-dt") c.retry.minimumTimeStep = real(value);
    else if (key == "species-mean-repair-tol") c.meanRepairTolerance = real(value);
    else if (key == "output-dir") c.output = value;
    else if (key == "vtk") c.vtk = boolean(value);
    else if (key == "vtk-initial") c.vtkInitial = boolean(value);
    else throw std::invalid_argument("Unknown shock/interface option: --" + key);
  }
  c.physical.validate(); c.scheme.validate();
  if (c.degree < 1 || c.degree > 1289 || c.normalElements < 1 || c.transverseElements < 1 ||
      c.normalElements > std::numeric_limits<int>::max() / c.transverseElements / c.transverseElements ||
      c.maxSteps < 1 || c.logInterval < 0 || c.end < 0 || c.cfl <= 0 || c.cflV <= 0 ||
      c.retry.maximumAttempts < 1 || c.retry.reductionFactor <= 0 || c.retry.reductionFactor >= 1 ||
      c.retry.minimumTimeStep <= 0 || c.meanRepairTolerance < 0 || c.output.empty() || (c.vtkInitial && !c.vtk))
    throw std::invalid_argument("Invalid degree/mesh/time/CFL/retry/output; vtk-initial requires vtk=true.");
  if (c.integrator != "ssprk3" && c.integrator != "rk4" && c.integrator != "ck2n54")
    throw std::invalid_argument("Integrator: ssprk3/rk4/ck2n54.");
  std::sort(c.profileTimes.begin(), c.profileTimes.end());
  for (std::size_t i = 0; i < c.profileTimes.size(); ++i)
    if (c.profileTimes[i] <= 0 || c.profileTimes[i] >= c.end ||
        (i > 0 && c.profileTimes[i] == c.profileTimes[i - 1]))
      throw std::invalid_argument("Profile times must be distinct and strictly inside (0,t-end); initial/final profiles are automatic.");
  return c;
}
std::shared_ptr<HyperbolicParabolicTimeIntegrator3D> method(const Config& c) {
  if (c.integrator == "rk4") return std::make_shared<RK4HyperbolicParabolicIntegrator3D>();
  if (c.integrator == "ck2n54") return std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>();
  return std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>();
}
constexpr std::array<const char*, 6> budgetNames{{"momentum_x", "momentum_y", "momentum_z", "energy", "mass_air", "mass_helium"}};
constexpr std::array<const char*, 9> boundNames{{"rho", "pressure", "temperature", "Y_He", "theta", "mu", "kappa", "D_He", "normal_velocity"}};
void historyHeader(std::ostream& out) {
  out << "sample,time,steps,degree,mpi_ranks,num_elements_x,num_elements_y,num_elements_z,dofs,mesh_size_normal,dt_hyperbolic,dt_parabolic,dt_accepted,rejected_attempts,positivity_limited,positivity_failed";
  for (auto name : boundNames) out << ',' << name << "_min," << name << "_max";
  out << ",alpha_max,alpha_mean,active_fraction,closure_relative_linf,species_flux_sum_linf,theta_viscous_flux_linf,J_He_rhs_normal_linf,fourier_rhs_normal_linf,diffusion_enthalpy_rhs_normal_linf,transverse_velocity_linf,integral_mixing_width";
  for (auto prefix : {"integral", "change", "rate", "net_outward_flux", "rate_balance", "relative_rate_balance"})
    for (auto name : budgetNames) out << ',' << prefix << '_' << name;
  out << ",wall_time,problem,transport,direction,mode,volume_form,surface_flux,fv_flux,integrator,length,initial_pressure,initial_temperature,incident_mach,shock_position,interface_position,interface_half_width,Y_He_left,Y_He_right,constant_mu,constant_kappa,constant_diffusivity,theta_speed,alpha_limit,alpha_cutoff,alpha_smooth,cfl,cfl_parabolic,species_mean_repair_tol,species_mean_repaired_elements,species_mean_compensated_elements,species_mean_repair_max,species_mean_repair_relative_max,species_mass_redistributed";
  out << ",closure_relative_mean_abs,closure_relative_rms,closure_peak_position,temperature_peak_position,temperature_initial_max,temperature_excess_above_initial_max,pressure_ambient_deviation_linf,Y_He_initial_range_violation_linf,profile_index\n";
}

// Transverse quadrature means AT the normal LGL nodes: no interpolation through
// a shock, no inadmissible overshoot introduced by the plotting routine. Both DG
// traces at a normal element face are retained as separate (cell,node) rows.
void writeProfile(const fs::path& file, const Config& c, const shock::Problem& problem,
    const StaticLocalMesh3D& local, const OrthonormalLegendre3D& ref, const Field3D& u,
    const ParabolicGradient3D& gradient, const Eigen::VectorXd& alpha, double time,
    const MPIEnvironment& mpi) {
  const auto dims = c.dimensions(); const int axis = c.physical.axis, n = ref.numNodes1D();
  Eigen::MatrixXd data;
  mpiCollectiveTry(mpi.communicator(), "shock profile allocation", [&] {
    const long long count = 25LL * n * c.normalElements;
    if (count > std::numeric_limits<int>::max()) throw std::invalid_argument("Profile exceeds MPI count range.");
    data = Eigen::MatrixXd::Zero(25, n * c.normalElements);
  });
  mpiCollectiveTry(mpi.communicator(), "shock nodal plane profile", [&] {
    const double areaScale = c.physical.length * c.physical.length /
        (4. * c.transverseElements * c.transverseElements);
    for (int e = 0; e < u.numElements(); ++e) {
      const int g = local.globalElement(e);
      const std::array<int, 3> cell{{g % dims[0], (g / dims[0]) % dims[1], g / (dims[0] * dims[1])}};
      for (int q = 0; q < ref.numNodes(); ++q) {
        const std::array<int, 3> node{{q % n, (q / n) % n, q / (n * n)}};
        const int slot = cell[axis] * n + node[axis];
        const double weight = areaScale * ref.weights()(q) / ref.weights1D()(node[axis]);
        const auto v = shock::plotValues(problem, shock::stateAt(u, q, e),
            shock::stateAt(gradient.dWdx(), q, e), shock::stateAt(gradient.dWdy(), q, e),
            shock::stateAt(gradient.dWdz(), q, e), alpha(e));
        data.col(slot).head(24) += weight * v; data(24, slot) += weight;
      }
    }
  });
#if DGSEM_USE_MPI
  Eigen::MatrixXd sum;
  mpiCollectiveTry(mpi.communicator(), "shock profile reduction allocation", [&] { sum.resize(data.rows(), data.cols()); });
  if (MPI_Allreduce(data.data(), sum.data(), static_cast<int>(data.size()), MPI_DOUBLE, MPI_SUM,
      mpi.communicator()) != MPI_SUCCESS) throw std::runtime_error("Shock profile MPI reduction failed.");
  data = std::move(sum);
#endif
  mpiCollectiveTry(mpi.communicator(), "shock profile CSV", [&] {
    if (!mpi.isRoot()) return;
    std::ofstream out(file); if (!out) throw std::runtime_error("Cannot create shock profile.");
    out << "# time=" << decimal(time) << "; transverse quadrature means; duplicate face coordinates are separate DG traces\n";
    out << "normal_cell,lgl_node,s,normal_fraction";
    for (auto name : shock::plotNames) out << ',' << name;
    out << '\n' << std::setprecision(17);
    for (int cell = 0; cell < c.normalElements; ++cell) for (int q = 0; q < n; ++q) {
      const int slot = cell * n + q;
      const double fraction = (cell + 0.5 * (ref.nodes1D()(q) + 1)) / c.normalElements;
      const double area = data(24, slot), expected = c.physical.length * c.physical.length;
      if (!std::isfinite(area) || std::abs(area - expected) > 1e-11 * expected)
        throw std::runtime_error("Missing/duplicate transverse profile coverage.");
      out << cell << ',' << q << ',' << fraction * c.physical.length << ',' << fraction;
      for (int v = 0; v < 24; ++v) out << ',' << data(v, slot) / area;
      out << '\n';
    }
    out.flush(); if (!out) throw std::runtime_error("Shock profile write failed.");
  });
}
void writeVtk(const fs::path& directory, const std::string& stem, const shock::Problem& problem,
    const OrthonormalLegendre3D& ref, const StaticLocalMesh3D& local, const Field3D& u,
    const ParabolicGradient3D& gradient, const Eigen::VectorXd& alpha, double time, const MPIEnvironment& mpi) {
  Field3D fields;
  mpiCollectiveTry(mpi.communicator(), "shock VTK fields", [&] {
    fields = Field3D(24, ref.numNodes(), u.numElements());
    for (int e = 0; e < u.numElements(); ++e) for (int q = 0; q < ref.numNodes(); ++q) {
      const auto values = shock::plotValues(problem, shock::stateAt(u, q, e), shock::stateAt(gradient.dWdx(), q, e),
          shock::stateAt(gradient.dWdy(), q, e), shock::stateAt(gradient.dWdz(), q, e), alpha(e));
      for (int v = 0; v < 24; ++v) fields.var(v)(q, e) = values(v);
    }
  });
  VtuOutputOptions3D options; options.format = VtuDataFormat3D::kAppendedRaw;
  const std::vector<std::string> names(shock::plotNames.begin(), shock::plotNames.end());
  writeMPIFieldSolutionVtu3D(directory, stem, ref, local.mesh(), local, fields, names, time, options, mpi.communicator());
}

int run(const Config& c, const MPIEnvironment& mpi) {
  const auto comm = mpi.communicator(); const auto dims = c.dimensions();
  const shock::Problem problem(c.physical); const auto& eq = problem.equation();
  const OrthonormalLegendre3D ref(c.degree);
  std::unique_ptr<StaticLocalMesh3D> local;
  mpiCollectiveTry(comm, "shock local mesh", [&] {
    if (1LL * dims[0] * dims[1] * dims[2] < mpi.size()) throw std::invalid_argument("More MPI ranks than elements.");
    const double l = c.physical.length;
    local = std::make_unique<StaticLocalMesh3D>(buildStaticLocalCartesianMesh3D(0, l, 0, l, 0, l,
        dims[0], dims[1], dims[2], ref, StaticElementPartition3D(dims[0], dims[1], dims[2], mpi.rank(), mpi.size()),
        shock::periodicFaces(c.physical.axis)));
  });
  const MPIInterfaceExchangeCache3D exchange(*local, ref, comm);
  shock::System system; Field3D u;
  mpiCollectiveTry(comm, "shock NS setup", [&] {
    system = shock::makeSystem(ref, *local, problem, c.scheme);
    u = shock::sample(problem, ref, local->mesh());
  });
  auto hook = std::make_shared<PressureEquilibriumPositivityHook3D>(0, 1e-12, 1e-12, 1e-12, c.meanRepairTolerance);
  hook->applyWithMPI(system.spatial->hyperbolicOperator(), u, comm);
  DGHyperbolicParabolicSolver3D solver(*system.spatial, method(c), hook);
  const char direction = "xyz"[c.physical.axis];
  const fs::path output = fs::path(c.output) / c.physical.problem / c.physical.transport / std::string(1, direction);
  std::ofstream csv;
  mpiCollectiveTry(comm, "shock output setup", [&] {
    if (!mpi.isRoot()) return;
    fs::create_directories(output); csv.open(output / "air_helium_shock_interface_3d_mpi_history.csv");
    if (!csv) throw std::runtime_error("Cannot open shock/interface CSV.");
    historyHeader(csv);
    const auto downstream = problem.shockedState();
    std::cout << "DGSEM 3D air-helium shock/material-interface Navier-Stokes MPI verification\n"
        << "Problem      : " << c.physical.problem << " (controlled implementation benchmark)\n"
        << "Equation     : pressure-equilibrium seven-variable NS; independent theta, zero theta viscous flux\n"
        << "Geometry     : Cartesian [0, " << c.physical.length << "]^3; normal direction " << direction << '\n'
        << "Boundary     : fixed upstream reservoir + natural extrapolated outlet; transverse periodic\n"
        << "Transport    : " << c.physical.transport << "; stress, Fourier, species diffusion and diffusion enthalpy\n"
        << "Gas gamma/R  : (1.4, 5/3) / (287, 2077) in SI units\n"
        << "Initial p/T  : " << c.physical.pressure << " Pa / " << c.physical.temperature << " K\n"
        << "Incident setup: " << (problem.hasIncidentShock() ? "active" : "disabled") << '\n'
        << "Material layer: " << (problem.hasMaterialLayer() ? "active" : "disabled (uniform composition)") << '\n'
        << "Y_He plateaus: " << problem.initialHelium(0) << " / " << problem.initialHelium(1) << '\n';
    if (problem.hasIncidentShock()) {
      std::cout << "Incident Mach: " << c.physical.mach << "; speed = " << problem.shockSpeed() << " m/s\n"
          << "Postshock gas: rho = " << eq.density(downstream) << ", p = " << eq.pressure(downstream)
          << ", T = " << eq.temperature(downstream) << ", u_n = " << eq.velocity(downstream).dot(c.physical.normal()) << '\n';
    }
    std::cout
        << "Positions/L  : shock = " << c.physical.shockPosition << ", interface = " << c.physical.interfacePosition
        << ", interface half-width = " << c.physical.interfaceWidth << " (inactive features are unused)\n"
        << "Impact time  : ";
    if (problem.hasIncidentShock() && problem.hasMaterialLayer())
      std::cout << decimal(problem.nominalImpactTime()) << " s (incident-speed estimate to layer center)\n";
    else std::cout << "not applicable (no shock/material-layer interaction)\n";
    std::cout
        << "Degree       : " << c.degree << "\nMPI ranks    : " << mpi.size()
        << "\nMesh         : " << dims[0] << " x " << dims[1] << " x " << dims[2]
        << "\nDOFs         : " << 7LL * ref.numNodes() * dims[0] * dims[1] * dims[2]
        << "\nVolume       : " << c.scheme.mode << " / " << c.scheme.form << "; first-order FV subcells"
        << "\nSurface/FV   : " << c.scheme.surface << " / " << c.scheme.fv
        << "\nHG           : rho*p; alpha_max=" << c.scheme.alphaMax << ", alpha_min=" << c.scheme.alphaMin << ", MPI smoothing=" << c.scheme.smooth
        << "\nBR1          : full physical transport, independent of HG alpha"
        << "\nIntegrator   : " << c.integrator << "; seven-variable stage positivity and full-step retry"
        << "\nMean repair  : binary conservative transfer + MPI mass compensation; relative tolerance = " << c.meanRepairTolerance
        << "\nTime span    : [0, " << decimal(c.end) << "] s\nCFLs         : " << c.cfl << " / " << c.cflV
        << "\nRate balance : integral(RHS) + net outward numerical (advective-viscous) flux; instantaneous"
        << "\nDiagnostics  : closure mean/RMS/peak position; temperature peak position/excess above initial max"
        << "\nInitial Tmax : " << problem.initialMaximumTemperature() << " K; excess is a diagnostic, not an exact-solution error"
        << "\nProfile      : transverse quadrature means at normal LGL nodes; both DG face traces retained"
        << "\nProfile times: ";
    if (c.profileTimes.empty()) std::cout << "initial/final only";
    else {
      for (std::size_t i = 0; i < c.profileTimes.size(); ++i)
        std::cout << (i ? ", " : "") << decimal(c.profileTimes[i]);
      std::cout << " s; extra CSV only, time steps end at these times";
    }
    std::cout
        << "\nVTK output   : " << (c.vtk ? (c.vtkInitial ? "initial and final binary VTU/PVTU" : "final binary VTU/PVTU") : "disabled")
        << "\nStarting degree " << c.degree << ", Kx = " << dims[0] << ", Ky = " << dims[1] << ", Kz = " << dims[2] << '\n' << std::flush;
  });
  const auto start = std::chrono::steady_clock::now();
  double time = 0, dtH = 0, dtV = 0, dt = 0; int steps = 0; long long rejected = 0;
  std::size_t nextProfile = 0;
  shock::Budget initial = shock::Budget::Zero();
  const auto report = [&](const char* sample, bool saveProfile, const std::string& extraStem = "") {
    const auto alpha = shock::blending(system, u, *local, exchange);
    const auto gradient = system.br1->computeGradientWithMPIInterfaceFaces(u, time, *local, exchange);
    const auto d = shock::analyze(problem, system, u, time, gradient, alpha, *local, exchange);
    if (steps == 0) initial = d.integral;
    const auto limits = hook->globalCumulativeStatistics(comm);
    const double initialTmax = problem.initialMaximumTemperature();
    const double temperatureExcess = std::max(0., d.maximum(2) - initialTmax);
    const auto profileIndex = extraStem.empty() ? 0 : nextProfile;
    const double wall = mpiAllReduceMax(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), comm);
    mpiCollectiveTry(comm, "shock history write", [&] {
      if (!mpi.isRoot()) return;
      std::cout << sample << ": time = " << decimal(time) << ", steps = " << steps << std::scientific << std::setprecision(6)
          << ", rho_range = [" << d.minimum(0) << ", " << d.maximum(0) << "], pressure_range = [" << d.minimum(1) << ", " << d.maximum(1)
          << "], temperature_range = [" << d.minimum(2) << ", " << d.maximum(2) << "], Y_He_range = [" << d.minimum(3) << ", " << d.maximum(3)
          << "], normal_velocity_range = [" << d.minimum(8) << ", " << d.maximum(8) << "], theta_min = " << d.minimum(4) << ", alpha_max = " << d.alphaMax << ", alpha_mean = " << d.alphaMean << ", active_fraction = " << d.activeFraction
          << ", species_mass_change = [" << d.integral(4) - initial(4) << ", " << d.integral(5) - initial(5)
          << "], energy_change = " << d.integral(3) - initial(3) << ", relative_rate_balance_linf = " << d.relativeBalance.cwiseAbs().maxCoeff()
          << ", closure_relative_linf = " << d.closureRelative << ", J_He_linf = " << d.jHe << ", fourier_linf = " << d.heat << ", diffusion_enthalpy_linf = " << d.enthalpy
          << ", closure_relative_mean_abs = " << d.closureMeanAbsolute << ", closure_relative_rms = " << d.closureRms
          << ", closure_peak_position = " << d.closurePeakPosition << ", temperature_peak_position = " << d.temperaturePeakPosition
          << ", temperature_excess_above_initial_max = " << temperatureExcess
          << ", pressure_ambient_deviation_linf = " << d.pressureAmbientDeviation
          << ", Y_He_initial_range_violation_linf = " << d.initialSpeciesRangeViolation
          << ", species_flux_sum_linf = " << d.speciesFluxSum << ", theta_viscous_flux_linf = " << d.thetaFlux
          << ", transverse_velocity_linf = " << d.transverseVelocity << ", dt_hyperbolic = " << dtH << ", dt_parabolic = " << dtV << ", dt_accepted = " << dt
          << ", positivity_limited = " << limits.limitedElements << ", positivity_failed = " << limits.failedElements << ", rejected_attempts = " << rejected
          << ", species_mean_repaired = " << limits.meanRepairedElements
          << ", species_mean_compensated = " << limits.meanCompensatedElements
          << ", species_mean_repair_max = " << limits.maximumMeanRepair
          << ", species_mean_repair_relative_max = " << limits.maximumRelativeMeanRepair
          << ", species_mass_redistributed = " << limits.redistributedSpeciesMass
          << ", profile_index = " << profileIndex
          << ", wall_time = " << std::fixed << std::setprecision(3) << wall << " s\n" << std::flush;
      csv << sample << ',' << decimal(time) << ',' << steps << ',' << c.degree << ',' << mpi.size();
      for (int n : dims) csv << ',' << n;
      csv << ',' << 7LL * ref.numNodes() * dims[0] * dims[1] * dims[2] << ',' << std::setprecision(17)
          << c.physical.length / c.normalElements << ',' << dtH << ',' << dtV << ',' << dt << ',' << rejected << ',' << limits.limitedElements << ',' << limits.failedElements;
      for (int v = 0; v < 9; ++v) csv << ',' << d.minimum(v) << ',' << d.maximum(v);
      csv << ',' << d.alphaMax << ',' << d.alphaMean << ',' << d.activeFraction << ',' << d.closureRelative << ',' << d.speciesFluxSum << ',' << d.thetaFlux
          << ',' << d.jHe << ',' << d.heat << ',' << d.enthalpy << ',' << d.transverseVelocity << ',' << d.mixingWidth;
      const shock::Budget change = d.integral - initial;
      for (const auto* b : {&d.integral, &change, &d.rate, &d.netOut, &d.balance, &d.relativeBalance})
        for (int v = 0; v < 6; ++v) csv << ',' << (*b)(v);
      csv << ',' << wall << ',' << c.physical.problem << ',' << c.physical.transport << ',' << direction << ',' << c.scheme.mode << ',' << c.scheme.form
          << ',' << c.scheme.surface << ',' << c.scheme.fv << ',' << c.integrator << ',' << c.physical.length << ',' << c.physical.pressure << ',' << c.physical.temperature
          << ',' << c.physical.mach << ',' << c.physical.shockPosition << ',' << c.physical.interfacePosition << ',' << c.physical.interfaceWidth
          << ',' << problem.initialHelium(0) << ',' << problem.initialHelium(1)
          << ',' << c.physical.mu << ',' << c.physical.kappa << ',' << c.physical.diffusivity << ','
          << (c.physical.thetaSpeed == PressureEquilibriumThetaInterfaceSpeed3D::kHLLCContact ? "hllc-contact" : "arithmetic")
          << ',' << c.scheme.alphaMax << ',' << c.scheme.alphaMin << ',' << c.scheme.smooth << ',' << c.cfl << ',' << c.cflV
          << ',' << c.meanRepairTolerance << ',' << limits.meanRepairedElements << ',' << limits.meanCompensatedElements
          << ',' << limits.maximumMeanRepair << ',' << limits.maximumRelativeMeanRepair << ',' << limits.redistributedSpeciesMass
          << ',' << d.closureMeanAbsolute << ',' << d.closureRms << ',' << d.closurePeakPosition << ',' << d.temperaturePeakPosition
          << ',' << initialTmax << ',' << temperatureExcess << ',' << d.pressureAmbientDeviation << ',' << d.initialSpeciesRangeViolation
          << ',' << profileIndex << '\n';
      csv.flush(); if (!csv) throw std::runtime_error("Shock history write failed.");
    });
    if (saveProfile) {
      const bool first = std::string(sample) == "Initial";
      const std::string stem = extraStem.empty() ? (first ? "shock_interface_initial" : "shock_interface_final") : extraStem;
      writeProfile(output / (stem + "_profile.csv"), c, problem, *local, ref, u, gradient, alpha, time, mpi);
      if (extraStem.empty() && c.vtk && (!first || c.vtkInitial))
        writeVtk(output, stem, problem, ref, *local, u, gradient, alpha, time, mpi);
    }
  };
  report("Initial", true);
  while (time < c.end) {
    if (steps >= c.maxSteps) throw std::runtime_error("Maximum steps reached before shock/interface final time.");
    dtH = solver.estimateGlobalHyperbolicDt(u, c.cfl, comm);
    dtV = solver.estimateGlobalParabolicDt(u, c.cflV, comm);
    const double target = nextProfile < c.profileTimes.size() ? c.profileTimes[nextProfile] : c.end;
    const double remaining = target - time;
    dt = std::min({dtH, dtV, remaining});
    const auto step = solver.advanceOneStepWithMPIInterfaceFacesAndRetry(u, time, dt, *local, exchange, c.retry);
    dt = step.acceptedTimeStep; rejected += step.rejectedAttempts;
    if (time + dt == time) throw std::runtime_error("Accepted shock time step cannot advance time.");
    time = dt >= remaining ? target : time + dt; ++steps;
    if (nextProfile < c.profileTimes.size() && time == target) {
      ++nextProfile;
      std::ostringstream stem; stem << "shock_interface_sample_" << std::setfill('0') << std::setw(4) << nextProfile;
      report("Profile", true, stem.str());
    } else if (time < c.end && c.logInterval > 0 && steps % c.logInterval == 0) report("Progress", false);
  }
  report("Final", true);
  if (mpi.isRoot()) std::cout << "CSV: " << output / "air_helium_shock_interface_3d_mpi_history.csv" << '\n';
  return 0;
}
void help() {
  std::cout << "Air-helium planar shock/interface seven-variable NS MPI benchmark\n"
      << "--problem=shock-interface|shock|shock-mixture|contact|uniform --direction=x|y|z\n"
      << "shock-mixture: single shock at uniform Y_He=y-left, matching the shock-interface upstream mixture; shock retains pure air\n"
      << "--degree=3 --normal-elements=80 --transverse-elements=8 [--elements=K]\n"
      << "--length=0.01 --pressure=101325 --temperature=300 --mach=1.5\n"
      << "--shock-position=0.2 --interface-position=0.5 --interface-width=0.02 (fractions of length; width is half-width; zero is sharp)\n"
      << "--y-left=0.02 --y-right=0.98 (pure 0/1 also allowed; BR1 diffusion may require conservative mean repair)\n"
      << "--transport=chapman-enskog|constant|inviscid --mu=0.0000185 --kappa=0.03 --diffusivity=0.0000714\n"
      << "--mode=hybrid|full-fv|dg --volume-form=split|standard --surface-flux=hllc|rusanov --fv-flux=hllc|rusanov\n"
      << "--theta-speed=hllc-contact|arithmetic --alpha-max=1 --alpha-min=0.001 --alpha-smooth=true\n"
      << "--integrator=ssprk3|rk4|ck2n54 --t-end=0.000008 --cfl=0.08 --cfl-parabolic=0.1\n"
      << "--profile-times=0.0000002,0.000001,0.000004 (optional extra CSV times in seconds, strictly between 0 and t-end)\n"
      << "--retry-attempts=8 --retry-factor=0.5 --minimum-dt=0.00000000000001\n"
      << "--species-mean-repair-tol=0.0000001 (zero disables; binary mass-conservative repair of small mean undershoots)\n"
      << "--log-interval=100 --max-steps=1000000 --vtk=false --vtk-initial=false --output-dir=...\n";
}
}  // namespace

int main(int argc, char** argv) {
  const dgsem::MPIEnvironment mpi(argc, argv);
  try {
    if (argc == 2 && std::string(argv[1]) == "--help") { if (mpi.isRoot()) help(); return 0; }
    return run(parse(argc, argv), mpi);
  } catch (const std::exception& e) {
    std::cerr << "Rank " << mpi.rank() << ": air-helium shock/interface error: " << e.what() << '\n';
    return 1;
  }
}
