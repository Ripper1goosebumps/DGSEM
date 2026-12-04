#include "dgsem3d.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

namespace {
using namespace dgsem;
using Equation = PressureEquilibriumMulticomponentEulerEquation3D;
struct Config {
  int degree = 3, baseLevel = 1, maxSteps = 100000, logInterval = 10;
  double end = .005, cfl = .04;
  std::string problem = "contact", mode = "hybrid", form = "split",
              flux = "hllc";
  std::filesystem::path output = "amr_pressure_equilibrium_3d";
  bool vtk = false;
};
int integer(const std::string& v) {
  std::size_t n = 0;
  int x = std::stoi(v, &n);
  if (n != v.size())
    throw std::invalid_argument("Invalid integer.");
  return x;
}
double real(const std::string& v) {
  std::size_t n = 0;
  double x = std::stod(v, &n);
  if (n != v.size() || !std::isfinite(x))
    throw std::invalid_argument("Invalid real number.");
  return x;
}
Config parse(int argc, char** argv) {
  Config c;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto equal = arg.find('=');
    if (equal == std::string::npos)
      throw std::invalid_argument("Use --key=value or --help.");
    const auto key = arg.substr(0, equal), v = arg.substr(equal + 1);
    if (key == "--degree")
      c.degree = integer(v);
    else if (key == "--base-level")
      c.baseLevel = integer(v);
    else if (key == "--max-steps")
      c.maxSteps = integer(v);
    else if (key == "--log-interval")
      c.logInterval = integer(v);
    else if (key == "--t-end")
      c.end = real(v);
    else if (key == "--cfl")
      c.cfl = real(v);
    else if (key == "--problem")
      c.problem = v;
    else if (key == "--mode")
      c.mode = v;
    else if (key == "--volume")
      c.form = v;
    else if (key == "--flux")
      c.flux = v;
    else if (key == "--output")
      c.output = v;
    else if (key == "--vtk" && (v == "0" || v == "1"))
      c.vtk = v == "1";
    else
      throw std::invalid_argument("Unknown option: " + key);
  }
  if (c.degree < 1 || c.degree > 6 || c.baseLevel < 1 || c.baseLevel > 3 ||
      c.maxSteps < 1 || c.logInterval < 1 || c.end < 0 || c.cfl <= 0 ||
      c.output.empty() ||
      (c.problem != "contact" && c.problem != "sharp-contact" &&
       c.problem != "shock") ||
      (c.mode != "dg" && c.mode != "hybrid" && c.mode != "fv") ||
      (c.form != "standard" && c.form != "split") ||
      (c.flux != "hllc" && c.flux != "rusanov"))
    throw std::invalid_argument(
        "Invalid small serial AMR pressure-equilibrium configuration.");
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
        std::cout << "Serial nonconforming pressure-equilibrium verification "
                     "(fixed leaf mesh)\n"
                  << "--problem=contact|sharp-contact|shock "
                     "--mode=dg|hybrid|fv --volume=standard|split\n"
                  << "--flux=hllc|rusanov --degree=3 --base-level=1 "
                     "--t-end=0.005 --cfl=0.04\n"
                  << "--max-steps=100000 --log-interval=10 --vtk=0 "
                     "--output=amr_pressure_equilibrium_3d\n";
        return 0;
      }
    const auto c = parse(argc, argv);
    const OrthonormalLegendre3D ref(c.degree);
    const CartesianHexMesh3D roots(0, 1, 0, 1, 0, 1, 1, 1, 1, ref,
                                   {true, true, true});
    OctForest3D forest(1);
    forest.refineUniformly(c.baseLevel);
    const OctForestConnectivityBuilder3D builder(roots.topology());
    builder.refineBalanced(forest, {forest.leafCells().front()},
                           c.baseLevel + 1);
    auto eq = std::make_shared<Equation>(Eigen::Vector2d(1.4, 5. / 3),
                                         Eigen::Vector2d(1, 2077. / 287));
    std::shared_ptr<HyperbolicNumericalFlux3D> flux =
        std::make_shared<PressureEquilibriumHLLCFlux3D>();
    if (c.flux == "rusanov")
      flux = std::make_shared<PressureEquilibriumRusanovFlux3D>();
    std::shared_ptr<VolumeIntegral3D> high =
        std::make_shared<StandardVolumeIntegral3D>();
    if (c.form == "split")
      high = std::make_shared<FluxDifferencingVolumeIntegral3D>(
          std::make_shared<PressureEquilibriumSplitVolumeFlux3D>());
    std::shared_ptr<VolumeIntegral3D> conservative = high;
    if (c.mode != "dg")
      conservative = std::make_shared<VolumeIntegralShockCapturingHG3D>(
          HennemannGassnerShockIndicator3D(.5, .001, true), high, flux, high,
          SubcellFiniteVolumeReconstruction3D::kFirstOrder,
          c.mode == "fv" ? HybridVolumeMode3D::kFullFiniteVolume
                         : HybridVolumeMode3D::kIndicatorBlend);
    auto volume = std::make_shared<PressureEquilibriumVolumeIntegral3D>(
        conservative,
        c.form == "split"
            ? PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit
            : PressureEquilibriumThetaVolumeForm3D::kStandardAdvective);
    AdaptiveDGSpatialOperator3D spatial(
        ref, buildAdaptiveLeafGeometry3D(roots, forest, ref),
        builder.build(forest), eq, flux,
        std::make_shared<HyperbolicBoundaryRegistry3D>(), volume);
    const Eigen::Vector3d speed = c.problem == "shock"
                                      ? Eigen::Vector3d::Zero().eval()
                                      : Eigen::Vector3d(.4, -.3, .2);
    auto u = spatial.sample([&](double x, double y, double z) {
      const double phi =
          c.problem == "contact"
              ? .5 + .4 * std::sin(6.283185307179586 * (x + y + z))
              : (x < .5 ? 0. : 1.);
      const double p = c.problem == "shock" && x < .35 ? 1.3 : 1.;
      return eq->primitiveToConservative(
          speed.x(), speed.y(), speed.z(), p,
          Eigen::Vector2d(1 - phi, phi / (2077. / 287)));
    });
    AdaptivePressureEquilibriumPositivityHook3D hook;
    hook.apply(spatial, u);
    const Eigen::VectorXd initial = spatial.integral(u);
    std::filesystem::create_directories(c.output);
    std::ofstream csv(c.output / "history.csv");
    csv.exceptions(std::ios::badbit | std::ios::failbit);
    csv << "time,step,dt,degree,mpi_ranks,leaf_elements,mortars,dofs,rho_min,"
           "partial_density_min,pressure_min,pressure_max,temperature_min,"
           "temperature_max,theta_min,pressure_error_linf,velocity_error_linf,"
           "temperature_error_linf,closure_error_linf,mass_change,air_mass_"
           "change,helium_mass_change,energy_change,alpha_max,alpha_mean,"
           "active_blended_elements,limited_elements,limited_mortar_patches,"
           "rejected_attempts\n";
    std::cout
        << "DGSEM 3D AMR pressure-equilibrium verification\n"
        << "Equation     : momentum/energy/partial densities + independent "
           "theta\n"
        << "Problem      : " << c.problem
        << "\nVolume       : " << volume->name()
        << "\nSurface flux : " << flux->name()
        << "\nIntegrator   : SSPRK3 with stage positivity / typed retries"
        << "\nMPI ranks    : 1 (serial fixed leaf snapshot)\nDegree       : "
        << c.degree << "\nLeaf elements: " << spatial.numElements()
        << "\nMortars      : " << spatial.connectivity().mortars.size()
        << "\nBoundary     : periodic\nTime span    : [0, " << std::fixed
        << std::setprecision(8) << c.end << "]\n";
    int step = 0, rejected = 0;
    double time = 0, dt = 0;
    auto report = [&] {
      double rho = 1e300, partial = 1e300, pmin = 1e300, pmax = 0, tmin = 1e300,
             tmax = 0, theta = 1e300, pError = 0, uError = 0, tError = 0,
             closure = 0;
      for (int e = 0; e < u.numElements(); ++e)
        for (int q = 0; q < ref.numNodes(); ++q) {
          const auto v = node(u, q, e);
          const double p = eq->pressure(v), t = eq->temperature(v);
          rho = std::min(rho, eq->density(v));
          partial = std::min(partial, v.segment(4, 2).minCoeff());
          pmin = std::min(pmin, p);
          pmax = std::max(pmax, p);
          tmin = std::min(tmin, t);
          tmax = std::max(tmax, t);
          theta = std::min(theta, v(6));
          pError = std::max(pError, std::abs(p - 1));
          uError = std::max(uError, (eq->velocity(v) - speed).norm());
          tError = std::max(tError, std::abs(t - 1));
          closure = std::max(closure, std::abs(eq->pressureClosureMismatch(v)));
        }
      const Eigen::VectorXd change = spatial.integral(u) - initial;
      AdaptiveRHSStatistics3D stats;
      spatial.computeRHS(u, time, &stats);
      std::cout << "Time = " << std::fixed << std::setprecision(8) << time
                << ", step = " << step << std::scientific
                << std::setprecision(6) << ", dt = " << dt
                << ", rho_min = " << rho
                << ", partial_density_min = " << partial
                << ", pressure_range = [" << pmin << ", " << pmax
                << "], temperature_range = [" << tmin << ", " << tmax << "]";
      if (c.problem != "shock")
        std::cout << ", pressure_error = " << pError
                  << ", velocity_error = " << uError
                  << ", temperature_error = " << tError;
      std::cout << ", closure_error = " << closure
                << ", mass_change = " << change(4) + change(5)
                << ", energy_change = " << change(3)
                << ", alpha_max = " << stats.alphaMax
                << ", active_blended_elements = " << stats.activeBlendedElements
                << ", limited_elements = "
                << hook.cumulativeStatistics().limitedElements
                << ", rejected_attempts = " << rejected << '\n';
      csv << std::fixed << std::setprecision(12) << time << ',' << step
          << std::scientific << std::setprecision(16) << ',' << dt << ','
          << c.degree << ",1," << u.numElements() << ','
          << spatial.connectivity().mortars.size() << ','
          << std::uint64_t(u.numElements()) * ref.numNodes() * 7 << ',' << rho
          << ',' << partial << ',' << pmin << ',' << pmax << ',' << tmin << ','
          << tmax << ',' << theta << ',';
      if (c.problem != "shock")
        csv << pError;
      csv << ',';
      if (c.problem != "shock")
        csv << uError;
      csv << ',';
      if (c.problem != "shock")
        csv << tError;
      csv << ',' << closure << ',' << change(4) + change(5) << ',' << change(4)
          << ',' << change(5) << ',' << change(3) << ',' << stats.alphaMax
          << ',' << stats.alphaMean << ',' << stats.activeBlendedElements << ','
          << hook.cumulativeStatistics().limitedElements << ','
          << stats.limitedPressureEquilibriumMortarPatches << ',' << rejected
          << '\n';
      csv.flush();
    };
    report();
    if (c.vtk)
      writeAdaptiveMeshVtu3D(c.output / "initial.vtu", spatial.geometry(), ref,
                             &u, 0, 0, 0);
    const auto start = std::chrono::steady_clock::now();
    while (time < c.end) {
      if (step >= c.maxSteps)
        throw std::runtime_error(
            "Maximum steps reached before requested final time.");
      dt = std::min(spatial.estimateHyperbolicDt(u, c.cfl), c.end - time);
      auto accepted =
          advanceAdaptiveSSPRK3WithRetry(spatial, u, time, dt, hook);
      dt = accepted.dt;
      rejected += accepted.rejectedAttempts;
      u = std::move(accepted.state);
      time += dt;
      ++step;
      if (step % c.logInterval == 0 || time >= c.end)
        report();
    }
    if (c.vtk)
      writeAdaptiveMeshVtu3D(c.output / "final.vtu", spatial.geometry(), ref,
                             &u, 0, 0, time);
    std::cout << "Wall time [s]: " << std::fixed << std::setprecision(3)
              << std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - start)
                     .count()
              << "\nCSV: " << c.output / "history.csv" << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
