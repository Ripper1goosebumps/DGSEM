#include "dgsem/time/3d/adaptive_time_integrator_3d.hpp"
#include "dgsem/core/3d/hexa/cartesian_hex_mesh_3d.hpp"
#include "dgsem/equations/3d/euler_3d.hpp"
#include "dgsem/io/3d/adaptive_mesh_vtu_output_3d.hpp"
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
constexpr double pi = 3.14159265358979323846;
const Eigen::Vector3d velocity(.7, -.4, .2);
struct Config {
  int degree = 3, maxSteps = 100000;
  std::vector<int> meshes{2, 4};
  double end = .05, cfl = .08;
  bool vtk = false;
  std::string problem = "advection", volume = "standard";
  std::filesystem::path output = "amr_hyperbolic_3d";
};
int integer(const std::string& s) {
  std::size_t end = 0;
  int value = std::stoi(s, &end);
  if (end != s.size())
    throw std::invalid_argument("Invalid integer.");
  return value;
}
double real(const std::string& s) {
  std::size_t end = 0;
  double value = std::stod(s, &end);
  if (end != s.size() || !std::isfinite(value))
    throw std::invalid_argument("Invalid real number.");
  return value;
}
Config parse(int argc, char** argv) {
  Config c;
  for (int a = 1; a < argc; ++a) {
    const std::string arg = argv[a];
    const auto split = arg.find('=');
    if (split == std::string::npos)
      throw std::invalid_argument(
          "Expected --key=value; use --help for options.");
    const auto key = arg.substr(0, split), value = arg.substr(split + 1);
    if (key == "--degree")
      c.degree = integer(value);
    else if (key == "--meshes") {
      c.meshes.clear();
      std::stringstream stream(value);
      std::string item;
      while (std::getline(stream, item, ','))
        c.meshes.push_back(integer(item));
    } else if (key == "--t-end")
      c.end = real(value);
    else if (key == "--cfl")
      c.cfl = real(value);
    else if (key == "--max-steps")
      c.maxSteps = integer(value);
    else if (key == "--problem")
      c.problem = value;
    else if (key == "--volume")
      c.volume = value;
    else if (key == "--output")
      c.output = value;
    else if (key == "--vtk" && (value == "0" || value == "1"))
      c.vtk = value == "1";
    else
      throw std::invalid_argument("Unknown option: " + key);
  }
  if (c.degree < 1 || c.degree > 8 || c.meshes.empty() || c.end < 0 ||
      c.cfl <= 0 || c.maxSteps < 1 || c.output.empty() ||
      (c.problem != "advection" && c.problem != "entropy") ||
      (c.volume != "standard" && c.volume != "central" &&
       c.volume != "ranocha") ||
      (c.problem == "advection" && c.volume == "ranocha"))
    throw std::invalid_argument("Invalid AMR verification configuration.");
  int previous = 0;
  for (int k : c.meshes) {
    if (k < 2 || k > 64 || (k & (k - 1)) || k <= previous)
      throw std::invalid_argument(
          "Meshes must be increasing powers of two in [2,64] for this serial "
          "verification driver.");
    previous = k;
  }
  return c;
}
Eigen::VectorXd exact(const Config& c, const dgsem::EulerEquation3D& euler,
                      double x, double y, double z, double time) {
  const double wave =
      1 + .1 * std::sin(2 * pi * (x + y + z - velocity.sum() * time));
  if (c.problem == "entropy")
    return euler.primitiveToConservative(wave, velocity.x(), velocity.y(),
                                         velocity.z(), 1);
  Eigen::VectorXd result(1);
  result(0) = wave;
  return result;
}
} // namespace
int main(int argc, char** argv) {
  try {
    for (int a = 1; a < argc; ++a)
      if (std::string(argv[a]) == "--help") {
        std::cout
            << "Fixed nonconforming octree convergence verification (serial)\n"
            << "--problem=advection|entropy --volume=standard|central|ranocha "
               "--degree=3\n"
            << "--meshes=2,4 --t-end=0.05 --cfl=0.08 --max-steps=100000 "
               "--vtk=0 --output=amr_hyperbolic_3d\n";
        return 0;
      }
    using namespace dgsem;
    const auto c = parse(argc, argv);
    const OrthonormalLegendre3D ref(c.degree);
    auto euler = std::make_shared<EulerEquation3D>(1.4);
    std::shared_ptr<HyperbolicEquation3D> equation =
        c.problem == "entropy"
            ? std::shared_ptr<HyperbolicEquation3D>(euler)
            : std::shared_ptr<HyperbolicEquation3D>(
                  std::make_shared<LinearAdvectionEquation3D>(velocity));
    std::shared_ptr<VolumeIntegral3D> volume =
        std::make_shared<StandardVolumeIntegral3D>();
    if (c.volume != "standard")
      volume = std::make_shared<FluxDifferencingVolumeIntegral3D>(
          c.volume == "ranocha" ? std::shared_ptr<VolumeFlux3D>(
                                      std::make_shared<EulerRanochaFlux3D>())
                                : std::shared_ptr<VolumeFlux3D>(
                                      std::make_shared<CentralVolumeFlux3D>()));
    std::filesystem::create_directories(c.output);
    const auto csvPath =
        c.output / (c.problem + "_" + c.volume + "_convergence.csv");
    std::ofstream csv;
    csv.exceptions(std::ios::failbit | std::ios::badbit);
    csv.open(csvPath);
    csv << "degree,mpi_ranks,num_elements_x,num_elements_y,num_elements_z,leaf_"
           "elements,dofs,mesh_size,h_min,rms_l2_error,linf_error,observed_"
           "order,linf_order,expected_order,mass_change,energy_change,time,"
           "steps,wall_time\n"
        << std::scientific << std::setprecision(17);
    std::cout
        << "DGSEM 3D native-octree fixed-mesh hyperbolic convergence study\n"
        << "Equation     : " << equation->name()
        << "\nExecution    : serial, MPI ranks = 1\n"
        << "Volume form  : " << volume->name() << "\nSurface flux : Rusanov\n"
        << "Boundary     : periodic; domain [0,1]^3\n"
        << "Refinement   : lower logical octant has one additional level; "
           "fixed during RK4\n"
        << "Integrator   : classical RK4 (order 4)\nVelocity     : (0.7, -0.4, "
           "0.2)\n"
        << "Time span    : [0, " << std::fixed << std::setprecision(8) << c.end
        << "]\n"
        << std::defaultfloat << "Degree       : " << c.degree
        << "\nBase meshes  : ";
    for (std::size_t i = 0; i < c.meshes.size(); ++i)
      std::cout << (i ? "," : "") << c.meshes[i];
    std::cout << "\nBase CFL     : " << c.cfl
              << "\nCFL scaling  : CFL_eff = base_CFL * K^(-max(0,(N-2)/4))\n"
              << "Error norm   : " << (c.problem == "entropy" ? "density " : "")
              << "sqrt(integral(error^2)/volume), pointwise sampled Linf; "
                 "analysis degree 2N+3\n"
              << "Order output : observed L2/Linf orders and expected N+1; no "
                 "automatic convergence decision\n"
              << "VTK output   : "
              << (c.vtk ? "final leaf hexahedra with conservative cell means"
                        : "disabled")
              << '\n';
    double previousError = 0, previousLinf = 0, previousH = 0;
    for (int k : c.meshes) {
      std::cout << "Starting degree " << c.degree << ", base Kx = " << k
                << ", Ky = " << k << ", Kz = " << k << std::endl;
      const auto started = std::chrono::steady_clock::now();
      const CartesianHexMesh3D roots(0, 1, 0, 1, 0, 1, 1, 1, 1, ref,
                                     {true, true, true});
      int level = 0;
      for (int n = k; n > 1; n /= 2)
        ++level;
      OctForest3D forest(1);
      forest.refineUniformly(level);
      std::vector<CellId3D> requests;
      for (const auto& id : forest.leafCells()) {
        const auto p = logicalLocation3D(id);
        if (p.x < static_cast<unsigned>(k / 2) &&
            p.y < static_cast<unsigned>(k / 2) &&
            p.z < static_cast<unsigned>(k / 2))
          requests.push_back(id);
      }
      const OctForestConnectivityBuilder3D builder(roots.topology());
      builder.refineBalanced(forest, requests, level + 1);
      AdaptiveDGSpatialOperator3D spatial(
          ref, buildAdaptiveLeafGeometry3D(roots, forest, ref),
          builder.build(forest), equation, std::make_shared<RusanovFlux3D>(),
          std::make_shared<HyperbolicBoundaryRegistry3D>(), volume);
      auto state = spatial.sample([&](double x, double y, double z) {
        return exact(c, *euler, x, y, z, 0);
      });
      const auto initial = spatial.integral(state);
      double time = 0;
      int steps = 0;
      const double cfl =
          c.cfl * std::pow(k, -std::max(0., (c.degree - 2) / 4.));
      AdaptiveRK4Integrator3D rk;
      while (time < c.end) {
        if (steps >= c.maxSteps)
          throw std::runtime_error("Maximum steps exceeded.");
        const double dt =
            std::min(c.end - time, spatial.estimateHyperbolicDt(state, cfl));
        state = rk.advance(spatial, state, time, dt);
        time += dt;
        ++steps;
      }
      const auto errors =
          spatial.errorNorms(state, [&](double x, double y, double z) {
            return exact(c, *euler, x, y, z, time);
          });
      const Eigen::VectorXd change = spatial.integral(state) - initial;
      const double h = 1. / k, error = errors.rmsL2(0), linf = errors.linf(0);
      const double order =
          previousError > 0 && error > 0
              ? std::log(previousError / error) / std::log(previousH / h)
              : std::numeric_limits<double>::quiet_NaN();
      const double linfOrder =
          previousLinf > 0 && linf > 0
              ? std::log(previousLinf / linf) / std::log(previousH / h)
              : std::numeric_limits<double>::quiet_NaN();
      if (c.vtk)
        writeAdaptiveMeshVtu3D(c.output / (c.problem + "_" + c.volume + "_p" +
                                           std::to_string(c.degree) + "_k" +
                                           std::to_string(k) + "_final.vtu"),
                               spatial.geometry(), ref, &state, 0, 0, time);
      const double wall = std::chrono::duration<double>(
                              std::chrono::steady_clock::now() - started)
                              .count();
      const std::uint64_t dofs =
          static_cast<std::uint64_t>(spatial.numElements()) * ref.numNodes() *
          equation->numVars();
      std::cout << std::scientific << std::setprecision(6) << "Degree "
                << c.degree << ", MPI ranks = 1, base Kx = " << k
                << ", Ky = " << k << ", Kz = " << k
                << ", leaf_elements = " << spatial.numElements()
                << ", mortars = " << spatial.connectivity().mortars.size()
                << ", rms_l2_error = " << error << ", linf_error = " << linf;
      if (std::isfinite(order))
        std::cout << std::defaultfloat << std::setprecision(6)
                  << ", order = " << order << ", linf_order = " << linfOrder;
      std::cout << ", expected = " << c.degree + 1 << ", dofs = " << dofs
                << std::scientific << ", mesh_size = " << h
                << ", h_min = " << .5 * h << ", mass_change = " << change(0);
      if (c.problem == "entropy")
        std::cout << ", energy_change = " << change(4);
      std::cout << std::fixed << std::setprecision(8) << ", time = " << time
                << ", steps = " << steps << std::setprecision(3)
                << ", wall_time = " << wall << " s\n";
      csv << c.degree << ",1," << k << ',' << k << ',' << k << ','
          << spatial.numElements() << ',' << dofs << ',' << h << ',' << .5 * h
          << ',' << error << ',' << linf << ',';
      if (std::isfinite(order))
        csv << order;
      csv << ',';
      if (std::isfinite(linfOrder))
        csv << linfOrder;
      csv << ',' << c.degree + 1 << ',' << change(0) << ','
          << (c.problem == "entropy" ? change(4) : 0.) << ',' << time << ','
          << steps << ',' << wall << '\n';
      csv.flush();
      previousError = error;
      previousLinf = linf;
      previousH = h;
    }
    std::cout << "CSV: " << csvPath << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
