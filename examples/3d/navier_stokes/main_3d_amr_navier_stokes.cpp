#include "dgsem3d.hpp"
#include "pressure_equilibrium_ns_verification_3d.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>

namespace {
using namespace dgsem;
struct Config {
  int degree = 3, maxSteps = 100000;
  std::vector<int> meshes{2, 4};
  double end = .001, cfl = .04, cflViscous = .2;
  bool vtk = false;
  std::string problem = "mms", mode = "dg", integrator = "rk4";
  std::filesystem::path output = "amr_navier_stokes_3d";
};
int integer(const std::string& v) {
  std::size_t p = 0;
  int x = std::stoi(v, &p);
  if (p != v.size())
    throw std::invalid_argument("Invalid integer");
  return x;
}
double real(const std::string& v) {
  std::size_t p = 0;
  double x = std::stod(v, &p);
  if (p != v.size() || !std::isfinite(x))
    throw std::invalid_argument("Invalid real");
  return x;
}
Config parse(int argc, char** argv) {
  Config c;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto equal = arg.find('=');
    if (equal == std::string::npos)
      throw std::invalid_argument("Use --key=value or --help");
    const auto key = arg.substr(0, equal), v = arg.substr(equal + 1);
    if (key == "--degree")
      c.degree = integer(v);
    else if (key == "--meshes") {
      c.meshes.clear();
      std::stringstream ss(v);
      std::string item;
      while (std::getline(ss, item, ','))
        c.meshes.push_back(integer(item));
    } else if (key == "--t-end")
      c.end = real(v);
    else if (key == "--cfl")
      c.cfl = real(v);
    else if (key == "--cfl-viscous")
      c.cflViscous = real(v);
    else if (key == "--max-steps")
      c.maxSteps = integer(v);
    else if (key == "--problem")
      c.problem = v;
    else if (key == "--mode")
      c.mode = v;
    else if (key == "--integrator")
      c.integrator = v;
    else if (key == "--output")
      c.output = v;
    else if (key == "--vtk" && (v == "0" || v == "1"))
      c.vtk = v == "1";
    else
      throw std::invalid_argument("Unknown option: " + key);
  }
  if (c.degree < 1 || c.degree > 6 || c.meshes.empty() || c.maxSteps < 1 ||
      c.end < 0 || c.cfl <= 0 || c.cflViscous <= 0 || c.output.empty() ||
      (c.problem != "mms" && c.problem != "diffusion" && c.problem != "wall") ||
      (c.mode != "dg" && c.mode != "hybrid" && c.mode != "fv") ||
      (c.integrator != "rk4" && c.integrator != "ssprk3"))
    throw std::invalid_argument(
        "Invalid serial AMR NS verification configuration");
  int previous = 0;
  for (int k : c.meshes) {
    if (k < 2 || k > 16 || (k & (k - 1)) || k <= previous)
      throw std::invalid_argument(
          "Meshes must be increasing powers of two in [2,16]");
    previous = k;
  }
  return c;
}
Eigen::VectorXd node(const AdaptiveField3D& u, int q, int e) {
  Eigen::VectorXd v(u.numVars());
  for (int k = 0; k < u.numVars(); ++k)
    v(k) = u.var(k)(q, e);
  return v;
}
} // namespace
int main(int argc, char** argv) {
  try {
    for (int i = 1; i < argc; ++i)
      if (std::string(argv[i]) == "--help") {
        std::cout
            << "Serial fixed-leaf AMR Navier-Stokes verification\n"
            << "--problem=mms|diffusion|wall --mode=dg|hybrid|fv "
               "--integrator=rk4|ssprk3\n"
            << "--degree=3 --meshes=2,4 --t-end=0.001 --cfl=0.04 "
               "--cfl-viscous=0.2\n"
            << "--max-steps=100000 --vtk=0 --output=amr_navier_stokes_3d\n";
        return 0;
      }
    const auto c = parse(argc, argv);
    const OrthonormalLegendre3D ref(c.degree);
    const bool wall = c.problem == "wall";
    const int orderTime = c.integrator == "rk4" ? 4 : 3;
    const int expectedOrder = c.mode == "fv" ? 1 : c.degree + 1;
    auto solution = std::make_shared<examples::pe_ns3d::VerificationSolution3D>(
        wall ? "uniform" : c.problem);
    auto euler = std::make_shared<EulerEquation3D>(1.4);
    std::shared_ptr<HyperbolicEquation3D> equation =
        wall ? std::shared_ptr<HyperbolicEquation3D>(euler)
             : std::make_shared<
                   PressureEquilibriumMulticomponentEulerEquation3D>(
                   solution->equation());
    std::shared_ptr<CompressibleViscousDiffusionModel3D> diffusion =
        wall ? std::shared_ptr<CompressibleViscousDiffusionModel3D>(
                   std::make_shared<CompressibleNavierStokesDiffusion3D>(
                       *euler, .01, .72))
             : solution->diffusion();
    auto exact = [=](const Eigen::Vector3d& x, double t) -> Eigen::VectorXd {
      if (wall)
        return euler->primitiveToConservative(1 / (1 + .5 * x.y()), 0, 0, 0, 1);
      return solution->conservative(x, t);
    };
    std::shared_ptr<HyperbolicNumericalFlux3D> flux =
        wall ? std::shared_ptr<HyperbolicNumericalFlux3D>(
                   std::make_shared<HLLCFlux3D>())
             : std::make_shared<PressureEquilibriumHLLCFlux3D>();
    std::shared_ptr<VolumeIntegral3D> high =
        wall ? std::shared_ptr<VolumeIntegral3D>(
                   std::make_shared<FluxDifferencingVolumeIntegral3D>(
                       std::make_shared<EulerRanochaFlux3D>()))
             : std::make_shared<FluxDifferencingVolumeIntegral3D>(
                   std::make_shared<PressureEquilibriumSplitVolumeFlux3D>());
    std::shared_ptr<VolumeIntegral3D> volume = high;
    if (c.mode != "dg")
      volume = std::make_shared<VolumeIntegralShockCapturingHG3D>(
          HennemannGassnerShockIndicator3D(.5, .001, true), high, flux, high,
          SubcellFiniteVolumeReconstruction3D::kFirstOrder,
          c.mode == "fv" ? HybridVolumeMode3D::kFullFiniteVolume
                         : HybridVolumeMode3D::kIndicatorBlend);
    if (!wall)
      volume = std::make_shared<PressureEquilibriumVolumeIntegral3D>(
          volume, PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit);
    auto hyperBoundary = std::make_shared<HyperbolicBoundaryRegistry3D>();
    auto parabolicBoundary = std::make_shared<ParabolicBoundaryRegistry3D>();
    if (wall) {
      auto slip = std::make_shared<SlipWallEulerBoundary3D>();
      hyperBoundary->registerBoundary("bottom", slip);
      hyperBoundary->registerBoundary("top", slip);
      parabolicBoundary->registerBoundary(
          "bottom",
          std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(1));
      parabolicBoundary->registerBoundary(
          "top",
          std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(1.5));
    }
    SourceTermFunction3D source;
    if (!wall)
      source = [=](const HyperbolicEquation3D&, const Eigen::VectorXd&,
                   const Eigen::Vector3d& x,
                   double t) { return solution->source(x, t); };
    std::filesystem::create_directories(c.output);
    std::ofstream csv(c.output / "convergence.csv");
    csv.exceptions(std::ios::badbit | std::ios::failbit);
    csv << "degree,mpi_ranks,num_elements_x,num_elements_y,num_elements_z,leaf_"
           "elements,mortars,dofs,mesh_size,h_min,rms_l2_error,max_linf_error,"
           "observed_order,expected_order,mass_change,energy_change,parabolic_"
           "budget_error,rho_min,rho_max,pressure_min,pressure_max,temperature_"
           "min,temperature_"
           "max,temperature_linf_error_nodes,alpha_max,limited_elements,"
           "rejected_attempts,time,steps,dt_hyperbolic,dt_parabolic,wall_"
           "time\n";
    std::cout
        << "DGSEM 3D AMR Navier-Stokes verification\nProblem      : "
        << c.problem << "\nEquation     : " << equation->name()
        << "\nViscous model: " << diffusion->name()
        << "\nVolume       : " << volume->name()
        << "\nSurface flux : " << flux->name() << "\nBoundary     : "
        << (wall ? "periodic x/z, no-slip isothermal y walls" : "periodic")
        << "\nIntegrator   : " << c.integrator
        << "\nMPI ranks    : 1 (serial fixed leaf snapshots)\nDegree       : "
        << c.degree
        << "\nError norm   : overintegrated conservative combined RMS L2; "
           "analysis degree 2N+3"
        << "\nRanges/T Linf: solution LGL nodes\nOrder output : observed; "
           "expected N+1 for DG, 1 for first-order FV; no automatic pass/fail"
        << "\nConservation : changes include physical/source contributions; "
           "viscous budget is integral(rhs_v)-boundary_flux"
        << "\nTime span    : [0, " << std::fixed << std::setprecision(8)
        << c.end << "]\n";
    double previousError = 0, previousH = 0;
    for (int k : c.meshes) {
      std::cout << "Starting degree " << c.degree << ", Kx = " << k
                << ", Ky = " << k << ", Kz = " << k << '\n';
      const CartesianHexMesh3D roots(0, 1, 0, 1, 0, 1, 1, 1, 1, ref,
                                     {true, !wall, true});
      OctForest3D forest(1);
      int level = 0;
      while ((1 << level) < k)
        ++level;
      forest.refineUniformly(level);
      std::vector<CellId3D> requests;
      for (const auto& cell : forest.leafCells()) {
        const auto x = logicalLocation3D(cell);
        if (x.x < static_cast<unsigned>(k / 2) &&
            x.y < static_cast<unsigned>(k / 2) &&
            x.z < static_cast<unsigned>(k / 2))
          requests.push_back(cell);
      }
      const OctForestConnectivityBuilder3D builder(roots.topology());
      builder.refineBalanced(forest, requests, level + 1);
      auto h = std::make_shared<AdaptiveDGSpatialOperator3D>(
          ref, buildAdaptiveLeafGeometry3D(roots, forest, ref),
          builder.build(forest), equation, flux, hyperBoundary, volume, source);
      auto p = std::make_shared<AdaptiveBR1ParabolicOperator3D>(
          h, diffusion, parabolicBoundary);
      AdaptiveHyperbolicParabolicOperator3D ns(h, p);
      auto u = h->sample(
          [&](double x, double y, double z) { return exact({x, y, z}, 0); });
      const Eigen::VectorXd initial = h->integral(u);
      const NoOpAdaptiveStageHook3D noop{};
      AdaptivePressureEquilibriumPositivityHook3D positivity;
      const AdaptiveHyperbolicStageHook3D& hook =
          wall ? static_cast<const AdaptiveHyperbolicStageHook3D&>(noop)
               : positivity;
      const auto directory = c.output / ("k" + std::to_string(k));
      if (c.vtk) {
        std::filesystem::create_directories(directory);
        writeAdaptiveMeshVtu3D(directory / "initial.vtu", h->geometry(), ref,
                               &u, 0, 0, 0);
      }
      double time = 0, lastH = 0, lastV = 0;
      int steps = 0, rejected = 0;
      const double effectiveCfl =
          c.cfl * std::pow(k, -std::max(0., double(c.degree + 2 - orderTime) /
                                                orderTime));
      lastH = ns.estimateHyperbolicDt(u, effectiveCfl);
      lastV = ns.estimateParabolicDt(u, c.cflViscous);
      const auto start = std::chrono::steady_clock::now();
      while (time < c.end) {
        if (steps >= c.maxSteps)
          throw std::runtime_error("Maximum steps reached before final time");
        lastH = ns.estimateHyperbolicDt(u, effectiveCfl);
        lastV = ns.estimateParabolicDt(u, c.cflViscous);
        double dt = std::min({lastH, lastV, c.end - time});
        if (c.integrator == "rk4")
          u = AdaptiveRK4Integrator3D().advance(ns, u, time, dt, hook);
        else {
          auto accepted = advanceAdaptiveSSPRK3WithRetry(ns, u, time, dt, hook);
          dt = accepted.dt;
          rejected += accepted.rejectedAttempts;
          u = std::move(accepted.state);
        }
        time += dt;
        ++steps;
      }
      const auto error = h->errorNorms(u, [&](double x, double y, double z) {
        return exact({x, y, z}, time);
      });
      const double rms = error.rmsL2.norm() / std::sqrt(u.numVars()),
                   linf = error.linf.maxCoeff(), mesh = 1. / k;
      const double observed =
          previousError > 0 && rms > 0
              ? std::log(previousError / rms) / std::log(previousH / mesh)
              : std::numeric_limits<double>::quiet_NaN();
      const Eigen::VectorXd change = h->integral(u) - initial;
      AdaptiveParabolicStatistics3D stats;
      const auto rhsV = p->computeParabolicRHS(u, time, &stats);
      const double budget = (h->integral(rhsV) - stats.boundaryFluxIntegral)
                                .cwiseAbs()
                                .maxCoeff();
      double rhoMin = 1e300, rhoMax = 0, pmin = 1e300, pmax = 0, tmin = 1e300,
             tmax = 0, tError = 0;
      const auto& g = h->geometry().elements();
      for (int e = 0; e < u.numElements(); ++e)
        for (int q = 0; q < ref.numNodes(); ++q) {
          const auto v = node(u, q, e),
                     analytic = exact({g.x(q, e), g.y(q, e), g.z(q, e)}, time);
          double pressure, temperature, tExact;
          if (wall) {
            pressure = euler->pressure(v);
            temperature = pressure / v(0);
            tExact = 1 + .5 * g.y(q, e);
          } else {
            pressure = solution->equation().pressure(v);
            temperature = solution->equation().temperature(v);
            tExact = solution->equation().temperature(analytic);
          }
          const double rho = wall ? v(0) : solution->equation().density(v);
          rhoMin = std::min(rhoMin, rho);
          rhoMax = std::max(rhoMax, rho);
          pmin = std::min(pmin, pressure);
          pmax = std::max(pmax, pressure);
          tmin = std::min(tmin, temperature);
          tmax = std::max(tmax, temperature);
          tError = std::max(tError, std::abs(temperature - tExact));
        }
      const auto alpha = h->computeBlendingWeights(u);
      const double massChange = wall ? change(0) : change(4) + change(5),
                   energyChange = change(wall ? 4 : 3);
      const auto dofs =
          std::uint64_t(u.numElements()) * ref.numNodes() * u.numVars();
      const double seconds = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
      std::cout << "Degree " << c.degree << ", MPI ranks = 1, Kx = " << k
                << ", Ky = " << k << ", Kz = " << k << ", time = " << std::fixed
                << std::setprecision(8) << time << std::scientific
                << std::setprecision(6) << ", rms_l2_error = " << rms
                << ", max_linf_error = " << linf;
      if (std::isfinite(observed))
        std::cout << ", order = " << std::defaultfloat << std::setprecision(6)
                  << observed;
      std::cout << ", expected = " << expectedOrder
                << ", leaf_elements = " << u.numElements()
                << ", mortars = " << h->connectivity().mortars.size()
                << ", dofs = " << dofs << std::scientific
                << ", mesh_size = " << mesh << ", mass_change = " << massChange
                << ", energy_change = " << energyChange
                << ", parabolic_budget_error = " << budget << ", rho_range = ["
                << rhoMin << ", " << rhoMax << "], pressure_range = [" << pmin
                << ", " << pmax << "], temperature_range = [" << tmin << ", "
                << tmax << "], temperature_linf_error_nodes = " << tError
                << ", alpha_max = " << alpha.maxCoeff()
                << ", limited_elements = "
                << positivity.cumulativeStatistics().limitedElements
                << ", rejected_attempts = " << rejected
                << ", dt_hyperbolic = " << lastH << ", dt_parabolic = " << lastV
                << ", steps = " << steps << ", wall_time = " << std::fixed
                << std::setprecision(3) << seconds << " s\n";
      csv << c.degree << ",1," << k << ',' << k << ',' << k << ','
          << u.numElements() << ',' << h->connectivity().mortars.size() << ','
          << dofs << std::scientific << std::setprecision(16) << ',' << mesh
          << ',' << mesh / 2 << ',' << rms << ',' << linf << ',';
      if (std::isfinite(observed))
        csv << observed;
      csv << ',' << expectedOrder << ',' << massChange << ',' << energyChange
          << ',' << budget << ',' << rhoMin << ',' << rhoMax << ',' << pmin
          << ',' << pmax << ',' << tmin << ',' << tmax << ',' << tError << ','
          << alpha.maxCoeff() << ','
          << positivity.cumulativeStatistics().limitedElements << ','
          << rejected << ',' << std::fixed << std::setprecision(12) << time
          << ',' << steps << std::scientific << ',' << lastH << ',' << lastV
          << ',' << seconds << '\n';
      csv.flush();
      if (c.vtk)
        writeAdaptiveMeshVtu3D(directory / "final.vtu", h->geometry(), ref, &u,
                               0, 0, time);
      previousError = rms;
      previousH = mesh;
    }
    std::cout << "CSV: " << c.output / "convergence.csv" << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
