#include "taylor_green_vortex_problem.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kLength = dgsem::examples::kTaylorGreenLength3D;
constexpr double kGamma = dgsem::examples::kTaylorGreenGamma3D;

struct Configuration {
  int elementsX = 64, elementsY = 64, elementsZ = 64;
  int degree = 3, analysisInterval = 100, vtkInterval = 0;
  double endTime = 5.0, cfl = 0.15;
  double densityFloor = 1.0e-12, pressureFloor = 1.0e-12;
  double alphaMax = 0.5, alphaMin = 0.001;
  bool alphaSmooth = true, writeVtk = true;
  bool initialVtk = true, finalVtk = true, showHelp = false;
  std::string volumeMode = "dg";
  std::string surfaceFlux = "ranocha-rusanov";
  std::string lowOrderFlux = "rusanov", reconstruction = "first-order";
  std::string integrator = "ck54";
  std::vector<double> vtkTimes{3.0, 5.0};
  dgsem::VtuOutputOptions3D vtkOptions;
  dgsem::HyperbolicStepRetryOptions3D retry;
  std::filesystem::path outputDirectory = "docs/results/3d/euler/taylor_green_vortex_mpi";
  std::filesystem::path csvPath;
};

int integer(const std::string& text, const char* option) {
  std::size_t consumed = 0;
  const int value = std::stoi(text, &consumed);
  if (consumed != text.size()) throw std::invalid_argument(std::string(option) + " requires an integer.");
  return value;
}

double number(const std::string& text, const char* option) {
  std::size_t consumed = 0;
  const double value = std::stod(text, &consumed);
  if (consumed != text.size() || !std::isfinite(value))
    throw std::invalid_argument(std::string(option) + " requires a finite number.");
  return value;
}

std::vector<std::string> split(const std::string& text, const char* option) {
  std::vector<std::string> values;
  std::size_t begin = 0;
  while (begin <= text.size()) {
    const auto end = text.find(',', begin);
    const auto value = text.substr(begin, end == std::string::npos ? end : end - begin);
    if (value.empty()) throw std::invalid_argument(std::string(option) + " contains an empty entry.");
    values.push_back(value);
    if (end == std::string::npos) break;
    begin = end + 1;
  }
  return values;
}

void usage(const char* executable) {
  std::cout << "Usage: " << executable << " [options]\n"
    << "Shu et al. (2005) nearly incompressible inviscid TGV, periodic Euler3D.\n"
    << "  --elements K                 Set Kx=Ky=Kz (default 64)\n"
    << "  --elements-x/y/z K           Directional element counts (default 64)\n"
    << "  --degree N                   LGL polynomial degree (default 3, range 2..12)\n"
    << "  --t-end T                    Final physical time (default 5)\n"
    << "  --cfl C                      Global hyperbolic CFL (default 0.15)\n"
    << "  --surface-flux NAME          ranocha-rusanov (default), rusanov, hllc\n"
    << "  --volume-mode NAME           dg (default), hybrid, full-fv\n"
    << "  --low-order-flux NAME        rusanov (default) or hllc\n"
    << "  --reconstruction NAME        first-order (default), muscl-minmod, muscl-mc\n"
    << "  --alpha-max/min X            HG parameters (default 0.5 / 0.001)\n"
    << "  --no-alpha-smoothing         Disable HG neighbor smoothing\n"
    << "  --integrator NAME            ck54 (default) or ssprk54, both order 4\n"
    << "  --density-floor X            Stage positivity floor (default 1e-12)\n"
    << "  --pressure-floor X           Stage positivity floor (default 1e-12)\n"
    << "  --max-retries N              Maximum attempts including first (default 8)\n"
    << "  --retry-factor X             Time-step reduction factor (default 0.5)\n"
    << "  --minimum-dt X               Retry lower bound (default 1e-14)\n"
    << "  --analysis-interval N        Log/history interval (default 100 steps)\n"
    << "  --vtk-times LIST             Additional physical snapshot times (default 3,5)\n"
    << "  --vtk-interval N             Additional step interval (default 0)\n"
    << "  --vtk-format NAME            binary (default) or ascii\n"
    << "  --vtk-compression NAME       none (default) or zlib\n"
    << "  --vtk-subcells N             0=native LGL (default); positive=uniform\n"
    << "  --vtk-fields LIST            Comma-separated point fields\n"
    << "  --no-initial-vtk             Disable initial snapshot\n"
    << "  --no-final-vtk               Disable final snapshot, even if in vtk-times\n"
    << "  --no-vtk                     Disable all VTU/PVTU, retain history CSV\n"
    << "  --output-dir PATH            Result directory\n"
    << "  --csv PATH                   Override history CSV path\n"
    << "  --help                       Show this message\n";
}

Configuration parse(int argc, char** argv) {
  Configuration c;
  c.vtkOptions.format = dgsem::VtuDataFormat3D::kAppendedRaw;
  for (int index = 1; index < argc; ++index) {
    const std::string option = argv[index];
    const auto value = [&]() -> std::string {
      if (index + 1 >= argc) throw std::invalid_argument(option + " requires a value.");
      return argv[++index];
    };
    if (option == "--help") { c.showHelp = true; return c; }
    else if (option == "--elements") c.elementsX = c.elementsY = c.elementsZ = integer(value(), "--elements");
    else if (option == "--elements-x") c.elementsX = integer(value(), "--elements-x");
    else if (option == "--elements-y") c.elementsY = integer(value(), "--elements-y");
    else if (option == "--elements-z") c.elementsZ = integer(value(), "--elements-z");
    else if (option == "--degree") c.degree = integer(value(), "--degree");
    else if (option == "--t-end") c.endTime = number(value(), "--t-end");
    else if (option == "--cfl") c.cfl = number(value(), "--cfl");
    else if (option == "--surface-flux") c.surfaceFlux = value();
    else if (option == "--volume-mode") c.volumeMode = value();
    else if (option == "--low-order-flux") c.lowOrderFlux = value();
    else if (option == "--reconstruction") c.reconstruction = value();
    else if (option == "--integrator") c.integrator = value();
    else if (option == "--alpha-max") c.alphaMax = number(value(), "--alpha-max");
    else if (option == "--alpha-min") c.alphaMin = number(value(), "--alpha-min");
    else if (option == "--no-alpha-smoothing") c.alphaSmooth = false;
    else if (option == "--density-floor") c.densityFloor = number(value(), "--density-floor");
    else if (option == "--pressure-floor") c.pressureFloor = number(value(), "--pressure-floor");
    else if (option == "--max-retries") c.retry.maximumAttempts = integer(value(), "--max-retries");
    else if (option == "--retry-factor") c.retry.reductionFactor = number(value(), "--retry-factor");
    else if (option == "--minimum-dt") c.retry.minimumTimeStep = number(value(), "--minimum-dt");
    else if (option == "--analysis-interval") c.analysisInterval = integer(value(), "--analysis-interval");
    else if (option == "--vtk-interval") c.vtkInterval = integer(value(), "--vtk-interval");
    else if (option == "--vtk-times") {
      c.vtkTimes.clear();
      for (const auto& token : split(value(), "--vtk-times"))
        c.vtkTimes.push_back(number(token, "--vtk-times"));
    } else if (option == "--vtk-fields") c.vtkOptions.selectedVariables = split(value(), "--vtk-fields");
    else if (option == "--vtk-subcells") c.vtkOptions.subcellsPerDirection = integer(value(), "--vtk-subcells");
    else if (option == "--vtk-format") {
      const auto format = value();
      if (format == "binary") c.vtkOptions.format = dgsem::VtuDataFormat3D::kAppendedRaw;
      else if (format == "ascii") c.vtkOptions.format = dgsem::VtuDataFormat3D::kAscii;
      else throw std::invalid_argument("--vtk-format must be binary or ascii.");
    } else if (option == "--vtk-compression") {
      const auto compression = value();
      if (compression == "none") c.vtkOptions.compression = dgsem::VtuCompression3D::kNone;
      else if (compression == "zlib") c.vtkOptions.compression = dgsem::VtuCompression3D::kZlib;
      else throw std::invalid_argument("--vtk-compression must be none or zlib.");
    } else if (option == "--no-initial-vtk") c.initialVtk = false;
    else if (option == "--no-final-vtk") c.finalVtk = false;
    else if (option == "--no-vtk") c.writeVtk = false;
    else if (option == "--output-dir") c.outputDirectory = value();
    else if (option == "--csv") c.csvPath = value();
    else throw std::invalid_argument("Unknown option: " + option);
  }
  if (c.elementsX < 2 || c.elementsY < 2 || c.elementsZ < 2 ||
      c.degree < 2 || c.degree > 12 || !(c.endTime > 0.0) || !(c.cfl > 0.0) ||
      c.analysisInterval < 1 || c.vtkInterval < 0 ||
      c.vtkOptions.subcellsPerDirection < 0 || c.vtkOptions.subcellsPerDirection > 64 ||
      !(c.densityFloor > 0.0 && c.densityFloor < 1.0) ||
      !(c.pressureFloor > 0.0 && c.pressureFloor < 99.5) ||
      !(c.alphaMax > 0.0 && c.alphaMax <= 1.0) ||
      !(c.alphaMin >= 0.0 && c.alphaMin < 1.0) ||
      c.retry.maximumAttempts < 1 || !(c.retry.reductionFactor > 0.0 && c.retry.reductionFactor < 1.0) ||
      !(c.retry.minimumTimeStep > 0.0))
    throw std::invalid_argument("Invalid TGV mesh/time/limiter/output configuration.");
  if (c.surfaceFlux != "ranocha-rusanov" && c.surfaceFlux != "rusanov" && c.surfaceFlux != "hllc")
    throw std::invalid_argument("--surface-flux must be ranocha-rusanov, rusanov, or hllc.");
  if (c.volumeMode != "dg" && c.volumeMode != "hybrid" && c.volumeMode != "full-fv")
    throw std::invalid_argument("--volume-mode must be dg, hybrid, or full-fv.");
  if (c.lowOrderFlux != "rusanov" && c.lowOrderFlux != "hllc")
    throw std::invalid_argument("--low-order-flux must be rusanov or hllc.");
  if (c.reconstruction != "first-order" && c.reconstruction != "muscl-minmod" && c.reconstruction != "muscl-mc")
    throw std::invalid_argument("--reconstruction must be first-order, muscl-minmod, or muscl-mc.");
  if (c.integrator != "ck54" && c.integrator != "ssprk54")
    throw std::invalid_argument("--integrator must be ck54 or ssprk54.");
  if (c.vtkOptions.compression == dgsem::VtuCompression3D::kZlib &&
      (c.vtkOptions.format != dgsem::VtuDataFormat3D::kAppendedRaw || !dgsem::vtuZlibCompressionAvailable3D()))
    throw std::invalid_argument("zlib requires binary VTK and a zlib-enabled build.");
  std::sort(c.vtkTimes.begin(), c.vtkTimes.end());
  if (c.vtkTimes.size() > 10000 ||
      std::any_of(c.vtkTimes.begin(), c.vtkTimes.end(), [](double t) { return !(t > 0.0); }) ||
      std::adjacent_find(c.vtkTimes.begin(), c.vtkTimes.end()) != c.vtkTimes.end())
    throw std::invalid_argument("--vtk-times must contain distinct positive finite times.");
  if (c.csvPath.empty()) c.csvPath = c.outputDirectory / "taylor_green_3d_mpi_history.csv";
  return c;
}

std::shared_ptr<dgsem::HyperbolicNumericalFlux3D> makeFlux(const std::string& name) {
  if (name == "hllc") return std::make_shared<dgsem::HLLCFlux3D>();
  if (name == "rusanov") return std::make_shared<dgsem::RusanovFlux3D>();
  return std::make_shared<dgsem::EulerRanochaRusanovFlux3D>();
}

dgsem::SubcellFiniteVolumeReconstruction3D reconstruction(const Configuration& c) {
  if (c.reconstruction == "muscl-minmod")
    return dgsem::SubcellFiniteVolumeReconstruction3D::kMUSCLMinmodPrimitiveInner;
  if (c.reconstruction == "muscl-mc")
    return dgsem::SubcellFiniteVolumeReconstruction3D::kMUSCLMonotonizedCentralPrimitiveInner;
  return dgsem::SubcellFiniteVolumeReconstruction3D::kFirstOrder;
}

dgsem::EulerState3D nodalState(const dgsem::Field3D& state, int node, int element) {
  dgsem::EulerState3D value;
  for (int variable = 0; variable < 5; ++variable)
    value(variable) = state.var(variable)(node, element);
  return value;
}

struct Diagnostics {
  std::array<double, 5> totals{};
  double kinetic = 0.0, enstrophy = 0.0, divergenceRms = 0.0;
  double rhoMin = std::numeric_limits<double>::infinity(), rhoMax = 0.0;
  double pMin = std::numeric_limits<double>::infinity(), pMax = 0.0;
  double speedMax = 0.0, machMax = 0.0, vorticityMax = 0.0;
};

Diagnostics analyze(const dgsem::OrthonormalLegendre3D& reference,
    const dgsem::Mesh3D& mesh, const dgsem::EulerEquation3D& equation,
    const dgsem::Field3D& state, const dgsem::Field3D& derivatives,
    MPI_Comm communicator) {
  Diagnostics local;
  double divergenceSquared = 0.0, volume = 0.0;
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const auto conservative = nodalState(state, node, element);
      const double rho = equation.density(conservative);
      const double p = equation.pressure(conservative);
      const double speed = equation.velocity(conservative).norm();
      const double mach = speed / equation.soundSpeed(conservative);
      const Eigen::Vector3d omega(derivatives.var(0)(node, element),
          derivatives.var(1)(node, element), derivatives.var(2)(node, element));
      const double divergence = derivatives.var(3)(node, element);
      if (!(rho > 0.0) || !(p > 0.0) || !conservative.allFinite() ||
          !omega.allFinite() || !std::isfinite(divergence) || !std::isfinite(mach))
        throw std::runtime_error("TGV diagnostics found a nonfinite or nonpositive state.");
      const double weight = reference.weights()(node) * mesh.jacobians()(node, element);
      volume += weight;
      for (int variable = 0; variable < 5; ++variable)
        local.totals[variable] += weight * conservative(variable);
      local.kinetic += weight * 0.5 * rho * speed * speed;
      local.enstrophy += weight * 0.5 * omega.squaredNorm();
      divergenceSquared += weight * divergence * divergence;
      local.rhoMin = std::min(local.rhoMin, rho);
      local.rhoMax = std::max(local.rhoMax, rho);
      local.pMin = std::min(local.pMin, p);
      local.pMax = std::max(local.pMax, p);
      local.speedMax = std::max(local.speedMax, speed);
      local.machMax = std::max(local.machMax, mach);
      local.vorticityMax = std::max(local.vorticityMax, omega.norm());
    }
  }
  Diagnostics global;
  for (int variable = 0; variable < 5; ++variable)
    global.totals[variable] = dgsem::mpiAllReduceSum(local.totals[variable], communicator);
  global.kinetic = dgsem::mpiAllReduceSum(local.kinetic, communicator);
  global.enstrophy = dgsem::mpiAllReduceSum(local.enstrophy, communicator);
  global.divergenceRms = std::sqrt(dgsem::mpiAllReduceSum(divergenceSquared, communicator) /
      dgsem::mpiAllReduceSum(volume, communicator));
  global.rhoMin = dgsem::mpiAllReduceMin(local.rhoMin, communicator);
  global.rhoMax = dgsem::mpiAllReduceMax(local.rhoMax, communicator);
  global.pMin = dgsem::mpiAllReduceMin(local.pMin, communicator);
  global.pMax = dgsem::mpiAllReduceMax(local.pMax, communicator);
  global.speedMax = dgsem::mpiAllReduceMax(local.speedMax, communicator);
  global.machMax = dgsem::mpiAllReduceMax(local.machMax, communicator);
  global.vorticityMax = dgsem::mpiAllReduceMax(local.vorticityMax, communicator);
  return global;
}

std::string snapshotName(long long step) {
  std::ostringstream name;
  name << "taylor_green_3d_step_" << std::setw(8) << std::setfill('0') << step;
  return name.str();
}

void snapshot(const Configuration& c, long long step, double time,
    const dgsem::OrthonormalLegendre3D& reference, const dgsem::StaticLocalMesh3D& mesh,
    const dgsem::EulerEquation3D& equation, const dgsem::Field3D& state,
    const dgsem::Field3D& derivatives, const Eigen::VectorXd& alpha,
    const dgsem::MPIEnvironment& mpi) {
  dgsem::Field3D output(14, state.numNodesPerElement(), state.numElements());
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const auto conservative = nodalState(state, node, element);
      const auto primitive = equation.conservativeToPrimitive(conservative);
      for (int variable = 0; variable < 5; ++variable)
        output.var(variable)(node, element) = primitive(variable);
      const double speed = equation.velocity(conservative).norm();
      output.var(5)(node, element) = speed / equation.soundSpeed(conservative);
      output.var(6)(node, element) = 0.5 * primitive(0) * speed * speed;
      double omegaSquared = 0.0;
      for (int axis = 0; axis < 3; ++axis) {
        const double value = derivatives.var(axis)(node, element);
        output.var(7 + axis)(node, element) = value;
        omegaSquared += value * value;
      }
      output.var(10)(node, element) = std::sqrt(omegaSquared);
      output.var(11)(node, element) = 0.5 * omegaSquared;
      output.var(12)(node, element) = derivatives.var(3)(node, element);
      output.var(13)(node, element) = alpha(element);
    }
  }
  dgsem::writeMPIFieldSolutionVtu3D(c.outputDirectory, snapshotName(step), reference,
      mesh.mesh(), mesh, output,
      {"density", "velocity_x", "velocity_y", "velocity_z", "pressure", "mach",
       "kinetic_energy_density", "vorticity_x", "vorticity_y", "vorticity_z",
       "vorticity_magnitude", "enstrophy_density", "velocity_divergence", "shock_indicator_alpha"},
      time, c.vtkOptions, mpi.communicator());
  if (mpi.isRoot()) std::cout << "PVTU         : "
      << dgsem::mpiPvtuPath3D(c.outputDirectory, snapshotName(step)) << '\n' << std::flush;
}

void csvHeader(std::ostream& out) {
  out << "step,time,dt,wall_time_seconds,kinetic_energy,kinetic_energy_ratio,"
    "enstrophy,enstrophy_ratio,vorticity_max,divergence_rms,"
    "minimum_density,maximum_density,minimum_pressure,maximum_pressure,maximum_velocity,maximum_mach,"
    "total_mass,total_momentum_x,total_momentum_y,total_momentum_z,total_energy,"
    "mass_change,momentum_x_change,momentum_y_change,momentum_z_change,energy_change,"
    "alpha_min,alpha_max,alpha_mean,troubled_elements,total_elements,troubled_fraction,"
    "rejected_steps,limiter_stage_calls,limited_elements,density_limited_elements,"
    "pressure_limited_elements,positivity_failed_elements,stage_rho_min_before,"
    "stage_p_min_before,stage_rho_min_after,stage_p_min_after\n";
}

void report(std::ostream& csv, long long step, double time, double dt, double wallTime,
    const Diagnostics& d, const Diagnostics& initial,
    const dgsem::HennemannGassnerIndicatorStats3D& indicator,
    const dgsem::EulerPositivityStatistics3D& positivity, long long rejected) {
  csv << step << ',' << std::fixed << std::setprecision(12) << time
      << ',' << std::scientific << std::setprecision(16) << dt << ',' << wallTime
      << ',' << d.kinetic << ',' << d.kinetic / initial.kinetic
      << ',' << d.enstrophy << ',' << d.enstrophy / initial.enstrophy
      << ',' << d.vorticityMax << ',' << d.divergenceRms
      << ',' << d.rhoMin << ',' << d.rhoMax << ',' << d.pMin << ',' << d.pMax
      << ',' << d.speedMax << ',' << d.machMax;
  for (double total : d.totals) csv << ',' << total;
  for (int variable = 0; variable < 5; ++variable)
    csv << ',' << d.totals[variable] - initial.totals[variable];
  csv << ',' << indicator.minAlpha << ',' << indicator.maxAlpha << ',' << indicator.meanAlpha
      << ',' << indicator.activeElements << ',' << indicator.totalElements << ',' << indicator.activeFraction
      << ',' << rejected << ',' << positivity.stageApplications << ',' << positivity.limitedElements
      << ',' << positivity.densityLimitedElements << ',' << positivity.pressureLimitedElements
      << ',' << positivity.failedElements << ',' << positivity.minimumDensityBefore
      << ',' << positivity.minimumPressureBefore << ',' << positivity.minimumDensityAfter
      << ',' << positivity.minimumPressureAfter << '\n';
  csv.flush();
  if (!csv) throw std::runtime_error("Failed writing TGV history CSV.");
  std::cout << "Step " << step << ", time = " << std::fixed << std::setprecision(9) << time
      << ", dt = " << std::scientific << std::setprecision(6) << dt
      << ", kinetic_energy = " << d.kinetic << ", K/K0 = " << d.kinetic / initial.kinetic
      << ", enstrophy = " << d.enstrophy << ", Omega/Omega0 = " << d.enstrophy / initial.enstrophy
      << ", vorticity_max = " << d.vorticityMax << ", divergence_rms = " << d.divergenceRms
      << ", rho_range = [" << d.rhoMin << ", " << d.rhoMax << "]"
      << ", pressure_range = [" << d.pMin << ", " << d.pMax << "]"
      << ", max_velocity = " << d.speedMax << ", max_mach = " << d.machMax
      << ", mass_change = " << d.totals[0] - initial.totals[0]
      << ", momentum_change = [" << d.totals[1] - initial.totals[1] << ", "
      << d.totals[2] - initial.totals[2] << ", " << d.totals[3] - initial.totals[3] << "]"
      << ", energy_change = " << d.totals[4] - initial.totals[4]
      << ", alpha_range = [" << indicator.minAlpha << ", " << indicator.maxAlpha << "]"
      << ", alpha_mean = " << indicator.meanAlpha << ", troubled_elements = "
      << indicator.activeElements << "/" << indicator.totalElements
      << ", limited_elements = " << positivity.limitedElements << ", rejected_steps = " << rejected
      << ", wall_time = " << std::fixed << std::setprecision(3) << wallTime << " s\n" << std::flush;
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  try {
    const Configuration c = parse(argc, argv);
    if (c.showHelp) { if (mpi.isRoot()) usage(argv[0]); return 0; }
    const int elements = dgsem::CartesianHexMeshGenerator3D::numElements(c.elementsX, c.elementsY, c.elementsZ);
    if (elements < mpi.size()) throw std::invalid_argument("TGV requires at least one element per MPI rank.");
    const dgsem::OrthonormalLegendre3D reference(c.degree);
    const dgsem::StaticElementPartition3D partition(c.elementsX, c.elementsY, c.elementsZ, mpi.rank(), mpi.size());
    if (partition.localNumElements() < 1) throw std::invalid_argument("TGV process topology leaves an empty rank.");
    const auto mesh = dgsem::buildStaticLocalCartesianMesh3D(0.0, kLength, 0.0, kLength, 0.0, kLength,
        c.elementsX, c.elementsY, c.elementsZ, reference, partition, {true, true, true});
    const dgsem::MPIInterfaceExchangeCache3D exchange(mesh, reference, mpi.communicator());
    auto equation = std::make_shared<dgsem::EulerEquation3D>(kGamma);
    auto surface = makeFlux(c.surfaceFlux);
    auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
    const dgsem::HennemannGassnerShockIndicator3D indicator(c.alphaMax, c.alphaMin, c.alphaSmooth,
        dgsem::HennemannGassnerVariable3D::kDensityPressure);
    std::shared_ptr<dgsem::VolumeIntegral3D> volume =
        std::make_shared<dgsem::FluxDifferencingVolumeIntegral3D>(std::make_shared<dgsem::EulerRanochaFlux3D>());
    if (c.volumeMode != "dg") {
      volume = std::make_shared<dgsem::VolumeIntegralShockCapturingHG3D>(indicator, volume,
          makeFlux(c.lowOrderFlux), nullptr, reconstruction(c), c.volumeMode == "hybrid"
              ? dgsem::HybridVolumeMode3D::kIndicatorBlend : dgsem::HybridVolumeMode3D::kFullFiniteVolume);
    }
    dgsem::DGSpatialOperator3D spatial(reference, mesh.meshPtr(), equation, surface, boundary, volume);
    std::shared_ptr<dgsem::HyperbolicTimeIntegrator3D> integrator =
        std::make_shared<dgsem::CarpenterKennedy2N54Integrator3D>();
    if (c.integrator == "ssprk54") integrator = std::make_shared<dgsem::SSPRK54Integrator3D>();
    auto positivity = std::make_shared<dgsem::EulerPositivityPreservingHook3D>(c.densityFloor, c.pressureFloor);
    dgsem::DGSolver3D solver(spatial, integrator, positivity);
    auto state = spatial.sample([&](double x, double y, double z) {
      return dgsem::examples::taylorGreenInitialState3D(*equation, x, y, z);
    });
    auto derivatives = dgsem::examples::taylorGreenVelocityDerivatives3D(reference, mesh.mesh(), *equation, state);
    const Diagnostics initial = analyze(reference, mesh.mesh(), *equation, state, derivatives, mpi.communicator());
    if (!(initial.kinetic > 0.0) || !(initial.enstrophy > 0.0))
      throw std::runtime_error("TGV initial velocity is under-resolved: increase mesh or degree.");
    const double metricResidual = dgsem::mpiAllReduceMax(
        dgsem::maxDiscreteMetricIdentityResidual3D(reference, mesh.mesh()), mpi.communicator());
    const double minJ = dgsem::mpiAllReduceMin(mesh.mesh().jacobians().minCoeff(), mpi.communicator());
    const double maxJ = dgsem::mpiAllReduceMax(mesh.mesh().jacobians().maxCoeff(), mpi.communicator());
    std::vector<double> scheduled;
    if (c.writeVtk) for (double t : c.vtkTimes) if (t < c.endTime) scheduled.push_back(t);
    std::ofstream csv;
    if (mpi.isRoot()) {
      if (!c.csvPath.parent_path().empty()) std::filesystem::create_directories(c.csvPath.parent_path());
      csv.open(c.csvPath);
      if (!csv) throw std::runtime_error("Cannot open TGV history CSV: " + c.csvPath.string());
      csvHeader(csv);
      const double pi3 = std::pow(dgsem::examples::kTaylorGreenPi3D, 3);
      const auto processGrid = partition.processGrid();
      std::cout << "DGSEM 3D inviscid Taylor-Green vortex MPI nonlinear evolution\n"
        << "Reference    : Shu et al., JSC 24 (2005), Eqs. (13)-(17), Figures 1-3\n"
        << "Equation     : Euler3D, gamma = 1.4; NO physical viscosity\n"
        << "Initial state: rho = 1, p0 = 100, U0 = 1; includes pressure offset -2/16\n"
        << "Method note  : DGSEM, not Fourier F-EF-16; no Fourier filter\n"
        << "Geometry     : Cartesian LGL hexes on [0,2*pi]^3\n"
        << "Boundary     : Periodic in all three directions\n"
        << "Degree       : " << c.degree << "\nMesh         : " << c.elementsX << " x " << c.elementsY
        << " x " << c.elementsZ << " = " << elements << " elements\nDOFs         : "
        << static_cast<long long>(elements) * reference.numNodes() * 5 << " (five conservative variables)\n"
        << "MPI ranks    : " << mpi.size() << "\nMPI topology : " << processGrid[0] << " x "
        << processGrid[1] << " x " << processGrid[2] << "\nSurface flux : " << surface->name()
        << "\nVolume mode  : " << c.volumeMode << "\nVolume       : " << volume->name()
        << "\nIntegrator   : " << integrator->name() << " (order 4)\nCFL          : " << c.cfl
        << "\nTime span    : [0, " << std::fixed << std::setprecision(9) << c.endTime
        << "]\nInitial mass : discrete = " << std::defaultfloat << std::setprecision(12) << initial.totals[0]
        << ", continuous = " << 8.0 * pi3 << "\nInitial energy: discrete = " << initial.totals[4]
        << ", continuous = " << (8.0 * (100.0 - 0.125) / (kGamma - 1.0) + 1.0) * pi3
        << "\nInitial K    : discrete = " << initial.kinetic << ", continuous = " << pi3
        << "\nInitial Omega: broken-DG = " << initial.enstrophy << ", continuous = " << 3.0 * pi3
        << "\nDiagnostics  : K=integral(rho*|u|^2/2), Omega=integral(|curl u|^2/2), ratios to DISCRETE initial values\n"
        << "Derivatives  : element-local broken DG velocity derivatives, no face-jump contribution\n"
        << "Conservation : periodic mass/momentum/TOTAL energy; kinetic energy can exchange pressure work\n"
        << "Analysis     : every " << c.analysisInterval << " steps plus initial/final and VTK times\n"
        << "Positivity   : stage-wise scaling, rho_floor = " << c.densityFloor << ", p_floor = "
        << c.pressureFloor << "; max attempts = " << c.retry.maximumAttempts
        << ", reduction factor = " << c.retry.reductionFactor << ", minimum dt = " << c.retry.minimumTimeStep
        << "\nJacobian     : [" << minJ << ", " << maxJ << "], metric residual = " << metricResidual
        << "\nVTK output   : " << (c.writeVtk ? "enabled" : "disabled")
        << ", initial = " << (c.initialVtk && c.writeVtk) << ", final = " << (c.finalVtk && c.writeVtk)
        << ", step interval = " << c.vtkInterval << "\nVTK times    :";
      std::cout << std::fixed << std::setprecision(9);
      for (double t : scheduled) std::cout << ' ' << t;
      if (c.writeVtk && c.finalVtk) std::cout << ' ' << c.endTime << " (final)";
      std::cout << std::defaultfloat
        << "\nOrder output : none; no analytic evolving TGV solution or automatic physical pass/fail\n"
        << "CSV          : " << c.csvPath << "\nOutput dir   : " << c.outputDirectory << '\n' << std::flush;
    }
    const auto start = std::chrono::steady_clock::now();
    long long step = 0, rejected = 0;
    std::size_t nextSnapshot = 0;
    double time = 0.0, lastDt = 0.0;
    const auto emit = [&](bool writeSnapshot) {
      derivatives = dgsem::examples::taylorGreenVelocityDerivatives3D(reference, mesh.mesh(), *equation, state);
      const auto d = analyze(reference, mesh.mesh(), *equation, state, derivatives, mpi.communicator());
      Eigen::VectorXd alpha = Eigen::VectorXd::Zero(state.numElements());
      if (c.volumeMode == "hybrid")
        alpha = indicator.computeAlphaWithMPIInterfaceFaces(reference, mesh.mesh(), *equation, state, mesh, exchange);
      else if (c.volumeMode == "full-fv") alpha.setOnes();
      const auto stats = c.volumeMode == "full-fv"
          ? dgsem::HennemannGassnerShockIndicator3D(1.0).summarizeGlobal(alpha, mpi.communicator())
          : indicator.summarizeGlobal(alpha, mpi.communicator());
      auto limiter = positivity->globalCumulativeStatistics(mpi.communicator());
      if (limiter.stageApplications == 0) {
        limiter.minimumDensityBefore = limiter.minimumDensityAfter = d.rhoMin;
        limiter.minimumPressureBefore = limiter.minimumPressureAfter = d.pMin;
      }
      const double wallTime = dgsem::mpiAllReduceMax(
          std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), mpi.communicator());
      if (mpi.isRoot()) report(csv, step, time, lastDt, wallTime, d, initial, stats, limiter, rejected);
      if (writeSnapshot) snapshot(c, step, time, reference, mesh, *equation, state, derivatives, alpha, mpi);
    };
    emit(c.writeVtk && c.initialVtk);
    while (time < c.endTime) {
      const double stop = nextSnapshot < scheduled.size() ? scheduled[nextSnapshot] : c.endTime;
      const double requested = std::min(solver.estimateGlobalHyperbolicDt(state, c.cfl, mpi.communicator()), stop - time);
      if (!(requested > 0.0) || !std::isfinite(requested)) throw std::runtime_error("Unusable TGV time step.");
      const auto result = solver.advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(
          state, time, requested, mesh, exchange, c.retry);
      lastDt = result.acceptedTimeStep;
      rejected += result.rejectedAttempts;
      time += lastDt;
      ++step;
      // Snap to a requested physical output time only when floating-point
      // addition reaches it within roundoff; no time interpolation of the state.
      const double tolerance = 16.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(stop));
      const bool atStop = std::abs(time - stop) <= tolerance;
      if (atStop) time = stop;
      const bool final = !(time < c.endTime);
      const bool scheduledOutput = atStop && nextSnapshot < scheduled.size();
      if (scheduledOutput) ++nextSnapshot;
      const bool intervalOutput = c.writeVtk && c.vtkInterval > 0 && step % c.vtkInterval == 0;
      const bool output = final ? c.writeVtk && c.finalVtk : scheduledOutput || intervalOutput;
      if (final || scheduledOutput || intervalOutput || step % c.analysisInterval == 0) emit(output);
    }
    if (mpi.isRoot()) std::cout << "Taylor-Green evolution complete\nFinal time   : " << std::fixed
        << std::setprecision(12) << time << "\nSteps        : " << step << "\nRejected     : "
        << rejected << "\nCSV          : " << c.csvPath << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[rank " << mpi.rank() << "] " << error.what() << std::endl;
#if DGSEM_USE_MPI
    MPI_Abort(mpi.communicator(), 1);
#endif
    return 1;
  }
}
