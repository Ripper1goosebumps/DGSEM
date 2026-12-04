#include "dgsem3d.hpp"
#include "dgsem/core/3d/amr/adaptive_mpi_collective_guard_3d.hpp"
#include "../navier_stokes/pressure_equilibrium_ns_verification_3d.hpp"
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
#ifndef DGSEM_DYNAMIC_AMR_DEMO
#define DGSEM_DYNAMIC_AMR_DEMO 0
#endif
#ifndef DGSEM_SMOOTH_AMR_STUDY
#define DGSEM_SMOOTH_AMR_STUDY 0
#endif
struct Config {
  int degree = 3, maxSteps = 100000,
      repartitionStep = DGSEM_SMOOTH_AMR_STUDY ? 0 : 1;
  std::vector<int> meshes = DGSEM_SMOOTH_AMR_STUDY ? std::vector<int>{8, 16, 32}
                                                   : std::vector<int>{2, 4};
  double end = DGSEM_SMOOTH_AMR_STUDY ? .5 : .001, cfl = .04, cflV = .2;
  std::string problem = DGSEM_SMOOTH_AMR_STUDY ? "advection" : "contact",
              mode = DGSEM_SMOOTH_AMR_STUDY ? "dg" : "hybrid",
              integrator = "rk4", weight = "uniform";
  std::filesystem::path output = "native_amr_3d_mpi";
  bool vtk = false;
  int amrInterval =
          DGSEM_SMOOTH_AMR_STUDY ? 1 : (DGSEM_DYNAMIC_AMR_DEMO ? 2 : 0),
      extraLevels = DGSEM_SMOOTH_AMR_STUDY ? 1 : 2,
      coarseningDelay = DGSEM_SMOOTH_AMR_STUDY ? 1 : 2;
  double refineThreshold = .15, coarsenThreshold = .05;
  std::uint64_t maxLeaves = 1000000;
  bool amrVtk = false;
  bool amrRepartition = true;
  std::uint64_t maxLocalLeaves = 0;
  std::string amrIndicator =
      DGSEM_SMOOTH_AMR_STUDY ? "moving-box" : "variation";
  std::string meshPath = DGSEM_SMOOTH_AMR_STUDY ? "all" : "legacy";
  double dtScale = 1, motionPeriod = 1, motionCfl = .25, amrTimeInterval = 0;
};
int integer(const std::string& s) {
  std::size_t p = 0;
  int v = std::stoi(s, &p);
  if (p != s.size())
    throw std::invalid_argument("Invalid integer");
  return v;
}
double real(const std::string& s) {
  std::size_t p = 0;
  double v = std::stod(s, &p);
  if (p != s.size() || !std::isfinite(v))
    throw std::invalid_argument("Invalid real");
  return v;
}
Config parse(int argc, char** argv) {
  Config c;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto split = a.find('=');
    if (split == std::string::npos)
      throw std::invalid_argument("Use --key=value or --help");
    auto key = a.substr(0, split), value = a.substr(split + 1);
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
    else if (key == "--cfl-viscous")
      c.cflV = real(value);
    else if (key == "--max-steps")
      c.maxSteps = integer(value);
    else if (key == "--repartition-step")
      c.repartitionStep = integer(value);
    else if (key == "--partition-weight")
      c.weight = value;
    else if (key == "--mesh-path")
      c.meshPath = value;
    else if (key == "--dt-scale")
      c.dtScale = real(value);
    else if (key == "--amr-motion-period")
      c.motionPeriod = real(value);
    else if (key == "--amr-motion-cfl")
      c.motionCfl = real(value);
    else if (key == "--amr-time-interval")
      c.amrTimeInterval = real(value);
    else if (key == "--amr-interval")
      c.amrInterval = integer(value);
    else if (key == "--amr-extra-levels")
      c.extraLevels = integer(value);
    else if (key == "--amr-coarsening-delay")
      c.coarseningDelay = integer(value);
    else if (key == "--amr-refine-threshold")
      c.refineThreshold = real(value);
    else if (key == "--amr-coarsen-threshold")
      c.coarsenThreshold = real(value);
    else if (key == "--amr-indicator")
      c.amrIndicator = value;
    else if (key == "--amr-max-leaves") {
      int v = integer(value);
      if (v < 1)
        throw std::invalid_argument("Positive AMR leaf budget required");
      c.maxLeaves = static_cast<std::uint64_t>(v);
    } else if (key == "--amr-vtk" && (value == "0" || value == "1"))
      c.amrVtk = value == "1";
    else if (key == "--amr-repartition" && (value == "0" || value == "1"))
      c.amrRepartition = value == "1";
    else if (key == "--amr-max-local-leaves") {
      int v = integer(value);
      if (v < 0)
        throw std::invalid_argument(
            "Nonnegative local AMR leaf budget required");
      c.maxLocalLeaves = static_cast<std::uint64_t>(v);
    } else if (key == "--problem")
      c.problem = value;
    else if (key == "--mode")
      c.mode = value;
    else if (key == "--integrator")
      c.integrator = value;
    else if (key == "--output")
      c.output = value;
    else if (key == "--vtk" && (value == "0" || value == "1"))
      c.vtk = value == "1";
    else
      throw std::invalid_argument("Unknown option: " + key);
  }
  if (c.degree < 1 || c.degree > 6 || c.meshes.empty() || c.end < 0 ||
      c.cfl <= 0 || c.cflV <= 0 || c.maxSteps < 1 || c.repartitionStep < 0 ||
      c.output.empty() ||
      (c.problem != "advection" && c.problem != "contact" &&
       c.problem != "ns-mms" && c.problem != "ns-diffusion") ||
      (c.mode != "dg" && c.mode != "hybrid" && c.mode != "fv") ||
      (c.integrator != "rk4" && c.integrator != "ssprk3") ||
      (c.weight != "uniform" && c.weight != "indicator"))
    throw std::invalid_argument("Invalid native AMR MPI configuration");
  if (c.amrInterval < 0 || c.extraLevels < 1 || c.extraLevels > 4 ||
      c.coarseningDelay < 1 || c.coarsenThreshold < 0 ||
      c.refineThreshold < c.coarsenThreshold ||
      (c.amrIndicator != "variation" && c.amrIndicator != "hg" &&
       c.amrIndicator != "cycle" &&
       !(DGSEM_SMOOTH_AMR_STUDY && c.amrIndicator == "moving-box")))
    throw std::invalid_argument("Invalid dynamic AMR options");
  if (c.amrInterval && c.weight != "uniform")
    throw std::invalid_argument(
        "Dynamic demo uses uniform repartition weights; standalone migration "
        "supports arbitrary positive weights");
  if (c.problem == "advection" && c.mode == "hybrid")
    throw std::invalid_argument("Scalar advection requires --mode=dg or "
                                "--mode=fv; the HG sensor is for Euler states");
  if (DGSEM_DYNAMIC_AMR_DEMO && c.output == "native_amr_3d_mpi")
    c.output = "dynamic_amr_3d_mpi";
  if (DGSEM_SMOOTH_AMR_STUDY && c.output == "native_amr_3d_mpi")
    c.output = "amr_smooth_convergence_3d_mpi";
  if (c.dtScale <= 0 || c.dtScale > 1 || c.motionPeriod <= 0 ||
      c.motionCfl <= 0 || c.motionCfl > 1 || c.amrTimeInterval < 0 ||
      (c.meshPath != "all" && c.meshPath != "uniform" &&
       c.meshPath != "fixed" && c.meshPath != "dynamic" &&
       c.meshPath != "legacy"))
    throw std::invalid_argument("Invalid smooth AMR mesh/time options");
  if ((!DGSEM_SMOOTH_AMR_STUDY && c.meshPath != "legacy") ||
      (DGSEM_SMOOTH_AMR_STUDY && c.meshPath == "legacy"))
    throw std::invalid_argument("Explicit mesh-path selection belongs to "
                                "dgsem3d_amr_smooth_convergence_mpi");
  if (DGSEM_SMOOTH_AMR_STUDY &&
      (c.amrInterval != 1 || c.end <= 0 || c.amrIndicator != "moving-box"))
    throw std::invalid_argument(
        "Smooth study uses --amr-indicator=moving-box, --amr-interval=1 and a "
        "positive final time; use --amr-time-interval for physical scheduling");
  int previous = 0;
  for (int k : c.meshes) {
    if (k < 2 || k > 128 || (k & (k - 1)) || k <= previous)
      throw std::invalid_argument(
          "Meshes must be increasing powers of two in [2,128]");
    previous = k;
  }
  return c;
}
struct System {
  std::shared_ptr<DistributedAdaptiveDGSpatialOperator3D> h;
  std::shared_ptr<DistributedAdaptiveBR1ParabolicOperator3D> p;
  std::unique_ptr<DistributedAdaptiveHyperbolicParabolicOperator3D> ns;
};
Eigen::VectorXd node(const AdaptiveField3D& u, int q, int e) {
  Eigen::VectorXd v(u.numVars());
  for (int k = 0; k < u.numVars(); ++k)
    v(k) = u.var(k)(q, e);
  return v;
}
// A translating periodic box gives geometrically similar refinement families
// for all K, independently of dt or numerical solution errors. All descendants
// of a base cell share its tag, so coarsening is a complete-family decision.
bool movingBox(const CellId3D& id, int baseLevel, double time, double period) {
  auto base = id;
  while (base.level() > baseLevel)
    base = *base.parent();
  const auto p = logicalLocation3D(base);
  const int n = 1 << base.level();
  const int coord[3] = {static_cast<int>(p.x), static_cast<int>(p.y),
                        static_cast<int>(p.z)};
  for (int d = 0; d < 3; ++d) {
    const double shift = std::fmod((d == 1 ? -1. : 1.) * time / period, 1.);
    int first = static_cast<int>(std::ceil(shift * n - .5));
    first = (first % n + n) % n;
    if ((coord[d] - first + n) % n >= n / 2)
      return false;
  }
  return true;
}
double order(double oldError, double error, double oldH, double h) {
  if (oldError <= 0 || error <= 0 || oldH <= h ||
      std::max(oldError, error) < 1e-12)
    return std::numeric_limits<double>::quiet_NaN();
  return std::log(oldError / error) / std::log(oldH / h);
}
} // namespace
int main(int argc, char** argv) {
  MPIEnvironment mpi(argc, argv);
  const auto comm = mpi.communicator();
  try {
    for (int i = 1; i < argc; ++i)
      if (std::string(argv[i]) == "--help") {
        if (mpi.isRoot())
          std::cout << "Native owner-local octree DGSEM MPI "
                       "verification\n--problem=advection|contact|ns-mms|ns-"
                       "diffusion --degree=3 --meshes=2,4\n--mode=dg|hybrid|fv "
                       "--integrator=rk4|ssprk3 --t-end=0.001 --cfl=0.04 "
                       "--cfl-viscous=0.2\n--repartition-step=1 (0 disables) "
                       "--partition-weight=uniform|indicator\n--max-steps="
                       "100000 --vtk=0 --output=native_amr_3d_mpi\n";
        if (mpi.isRoot())
          std::cout
              << "--amr-interval=" << (DGSEM_DYNAMIC_AMR_DEMO ? 2 : 0)
              << " --amr-extra-levels=2 --amr-coarsening-delay=2\n"
                 "--amr-indicator=variation|hg|cycle "
                 "--amr-refine-threshold=0.15 "
                 "--amr-coarsen-threshold=0.05\n--amr-max-leaves=1000000 "
                 "--amr-max-local-leaves=0 --amr-vtk=0 --amr-repartition=1\n"
                 "cycle is an artificial regression driver; variation uses "
                 "owned nodal ranges.\n";
        if (mpi.isRoot() && DGSEM_SMOOTH_AMR_STUDY)
          std::cout << "Smooth study defaults: --problem=advection --mode=dg "
                       "--meshes=8,16,32 --t-end=0.5\n"
                       "--mesh-path=all|uniform|fixed|dynamic --dt-scale=1\n"
                       "--amr-motion-period=1 --amr-motion-cfl=0.25 "
                       "--amr-time-interval=0 (automatic)\n"
                       "Dynamic study uses a controlled translating box and "
                       "physical-time events.\n";
        return 0;
      }
    Config c;
    adaptiveMPICollectiveTry3D(comm, "AMR MPI options",
                               [&] { c = parse(argc, argv); });
    const Config requested = c;
    const std::vector<std::string> paths =
        c.meshPath == "all"
            ? std::vector<std::string>{"uniform", "fixed", "dynamic"}
            : std::vector<std::string>{c.meshPath};
    for (const auto& path : paths) {
      c = requested;
      c.meshPath = path;
      if (DGSEM_SMOOTH_AMR_STUDY) {
        c.output = requested.output / path;
        if (path != "dynamic")
          c.amrInterval = 0;
      }
      const bool scalar = c.problem == "advection",
                 viscous = c.problem.rfind("ns-", 0) == 0;
      const OrthonormalLegendre3D ref(c.degree);
      const CartesianHexMesh3D roots(0, 1, 0, 1, 0, 1, 1, 1, 1, ref,
                                     {true, true, true});
      auto solution =
          std::make_shared<examples::pe_ns3d::VerificationSolution3D>(
              c.problem == "ns-diffusion" ? "diffusion" : "mms");
      auto pe =
          std::make_shared<PressureEquilibriumMulticomponentEulerEquation3D>(
              viscous ? solution->equation()
                      : PressureEquilibriumMulticomponentEulerEquation3D(
                            Eigen::Vector2d(1.4, 5. / 3),
                            Eigen::Vector2d(1, 2077. / 287)));
      std::shared_ptr<HyperbolicEquation3D> equation =
          scalar ? std::shared_ptr<HyperbolicEquation3D>(
                       std::make_shared<LinearAdvectionEquation3D>(
                           Eigen::Vector3d(.4, -.3, .2)))
                 : pe;
      std::shared_ptr<HyperbolicNumericalFlux3D> flux =
          scalar ? std::shared_ptr<HyperbolicNumericalFlux3D>(
                       std::make_shared<RusanovFlux3D>())
                 : std::make_shared<PressureEquilibriumHLLCFlux3D>();
      std::shared_ptr<VolumeIntegral3D>
          high = scalar ? std::shared_ptr<VolumeIntegral3D>(
                              std::make_shared<StandardVolumeIntegral3D>())
                        : std::make_shared<FluxDifferencingVolumeIntegral3D>(
                              std::make_shared<
                                  PressureEquilibriumSplitVolumeFlux3D>()),
          volume = high;
      if (c.mode != "dg")
        volume = std::make_shared<VolumeIntegralShockCapturingHG3D>(
            HennemannGassnerShockIndicator3D(.5, .001, true), high, flux, high,
            SubcellFiniteVolumeReconstruction3D::kFirstOrder,
            c.mode == "fv" ? HybridVolumeMode3D::kFullFiniteVolume
                           : HybridVolumeMode3D::kIndicatorBlend);
      if (!scalar)
        volume = std::make_shared<PressureEquilibriumVolumeIntegral3D>(
            volume,
            PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit);
      SourceTermFunction3D source;
      if (viscous)
        source = [=](const HyperbolicEquation3D&, const Eigen::VectorXd&,
                     const Eigen::Vector3d& x,
                     double t) { return solution->source(x, t); };
      auto exact = [=](double x, double y, double z,
                       double t) -> Eigen::VectorXd {
        if (viscous)
          return solution->conservative({x, y, z}, t);
        const double phase = 6.283185307179586 * (x + y + z - .3 * t);
        if (scalar)
          return Eigen::VectorXd::Constant(1, 1 + .1 * std::sin(phase));
        double phi = .5 + .4 * std::sin(phase);
        return pe->primitiveToConservative(
            .4, -.3, .2, 1, Eigen::Vector2d(1 - phi, phi / (2077. / 287)));
      };
      auto makeFromForest = [&](DistributedLocalLeafForest3D f) {
        System s;
        s.h = std::make_shared<DistributedAdaptiveDGSpatialOperator3D>(
            ref, roots, std::move(f), equation, flux,
            std::make_shared<HyperbolicBoundaryRegistry3D>(), volume, source,
            comm);
        if (viscous) {
          s.p = std::make_shared<DistributedAdaptiveBR1ParabolicOperator3D>(
              s.h, solution->diffusion());
          s.ns = std::make_unique<
              DistributedAdaptiveHyperbolicParabolicOperator3D>(s.p);
        }
        return s;
      };
      auto make = [&](const std::vector<CellId3D>& owned) {
        return makeFromForest(
            discoverDistributedOctForest3D(roots.topology(), owned, comm));
      };
      std::ofstream csv, history, variableCsv;
      adaptiveMPICollectiveTry3D(comm, "AMR MPI result directory", [&] {
        if (mpi.isRoot()) {
          std::filesystem::create_directories(c.output);
          csv.exceptions(std::ios::badbit | std::ios::failbit);
          csv.open(c.output / "convergence.csv");
          csv << "degree,mpi_ranks,num_elements_x,num_elements_y,num_elements_"
                 "z,"
                 "leaf_elements,mortars,dofs,mesh_size,h_min,rms_l2_error,max_"
                 "linf_error,observed_order,expected_order,mass_change,energy_"
                 "change,parabolic_budget_error,rho_min,rho_max,pressure_min,"
                 "pressure_max,temperature_min,temperature_max,max_local_"
                 "leaves,"
                 "empty_ranks,load_imbalance,remote_face_messages_sum,limited_"
                 "elements,rejected_attempts,repartitions,time,steps,wall_time";
          if (c.amrInterval || DGSEM_SMOOTH_AMR_STUDY)
            csv << ",amr_cycles,mesh_revision,refined_parents,balance_refined_"
                   "parents,coarsened_parents,amr_integral_change_max";
          if (DGSEM_SMOOTH_AMR_STUDY)
            csv << ",problem,mesh_path,base_mesh_size,initial_rms_l2_error,"
                   "initial_max_linf_error,mean_leaf_elements,peak_leaf_"
                   "elements,minimum_leaf_elements,amr_time_interval,dt_scale,"
                   "dt_min,dt_max,observed_linf_order";
          csv << '\n';
          if (DGSEM_SMOOTH_AMR_STUDY) {
            variableCsv.exceptions(std::ios::badbit | std::ios::failbit);
            variableCsv.open(c.output / "variable_errors.csv");
            variableCsv << "degree,mpi_ranks,problem,mesh_path,num_elements_x,"
                           "num_elements_y,num_elements_z,base_mesh_size,h_max,"
                           "h_min,variable,rms_l2_error,linf_error,l2_order,"
                           "linf_order,expected_order,initial_rms_l2_error,"
                           "initial_linf_error,time\n";
          }
          if (c.amrInterval) {
            history.exceptions(std::ios::badbit | std::ios::failbit);
            history.open(c.output / "amr_history.csv");
            history
                << "degree,base_mesh,step,time,old_leaves,new_leaves,"
                   "requested_refined_parents,balance_refined_parents,"
                   "coarsened_parents,incomplete_families,balance_vetoed_"
                   "families,balance_iterations,limited_refined_families,"
                   "limited_coarsened_parents,minimum_scaling,migrated_cells,"
                   "mesh_revision,integral_change_max\n";
          }
        }
      });
      if (mpi.isRoot())
        std::cout
            << "DGSEM 3D native adaptive-octree MPI verification\nProblem      "
               ": "
            << c.problem << "\nEquation     : " << equation->name()
            << "\nVolume       : " << volume->name()
            << "\nSurface flux : " << flux->name()
            << "\nMPI ranks    : " << mpi.size()
            << "\nDegree       : " << c.degree
            << "\nMesh path    : " << c.meshPath
            << "\nMesh         : owned + face ghosts + topology-only halos; no "
               "global solution directory\nBoundary     : periodic\nIntegrator "
               "  "
               ": "
            << c.integrator << "\nViscous      : "
            << (viscous ? "BR1, two communication phases" : "disabled")
            << "\nAdaptation   : "
            << (c.amrInterval
                    ? "runtime refine/coarsen + face 2:1 closure + repartition"
                    : "fixed leaf set; optional ownership repartition only")
            << "\nAMR interval : " << c.amrInterval
            << ", indicator = " << c.amrIndicator
            << ", extra levels = " << c.extraLevels
            << ", coarsening delay = " << c.coarseningDelay
            << "\nTime control : dt_scale = " << c.dtScale
            << ", CFL = " << c.cfl << ", viscous CFL = " << c.cflV
            << "\nAMR motion   : period = " << c.motionPeriod
            << ", motion CFL = " << c.motionCfl
            << "\nError norm   : overintegrated conservative combined RMS "
               "L2, analysis degree 2N+3\nOrder output : observed and "
               "theoretical; no automatic convergence decision\nTime span    : "
               "[0, "
            << std::fixed << std::setprecision(8) << c.end << "]\n";
      double previous = 0, previousH = 0, previousMax = 0;
      Eigen::VectorXd previousL2, previousLinf;
      const std::vector<std::string> variables =
          scalar ? std::vector<std::string>{"q"}
                 : std::vector<std::string>{"rho",     "u",     "v",    "w",
                                            "p",       "T",     "Y_He", "theta",
                                            "rho_air", "rho_He"};
      std::function<Eigen::VectorXd(const Eigen::VectorXd&)> observable =
          [&](const Eigen::VectorXd& q) -> Eigen::VectorXd {
        if (scalar)
          return q;
        Eigen::VectorXd out(10);
        out << pe->density(q), pe->velocity(q), pe->pressure(q),
            pe->temperature(q), pe->massFractions(q)(1), pe->theta(q), q(4),
            q(5);
        return out;
      };
      for (int k : c.meshes) {
        if (mpi.isRoot())
          std::cout << "Starting degree " << c.degree << ", Kx = " << k
                    << ", Ky = " << k << ", Kz = " << k << '\n';
        int level = 0;
        while ((1 << level) < k)
          ++level;
        auto base = uniformDistributedLeaves3D(1, level, comm);
        std::vector<CellId3D> leaves;
        adaptiveMPICollectiveTry3D(
            comm, "AMR MPI initial local refinement", [&] {
              for (const auto& id : base) {
                const auto p = logicalLocation3D(id);
                if (!DGSEM_SMOOTH_AMR_STUDY &&
                    p.x < static_cast<unsigned>(k / 2) &&
                    p.y < static_cast<unsigned>(k / 2) &&
                    p.z < static_cast<unsigned>(k / 2))
                  for (int child = 0; child < 8; ++child)
                    leaves.push_back(id.child(static_cast<OctChild3D>(child)));
                else
                  leaves.push_back(id);
              }
            });
        auto system = make(leaves);
        auto u = system.h->sample(
            [&](double x, double y, double z) { return exact(x, y, z, 0); });
        if (DGSEM_SMOOTH_AMR_STUDY && path != "uniform") {
          for (int pass = 0; pass <= c.extraLevels + CellId3D::kMaxLevel;
               ++pass) {
            std::vector<AMRDecision3D> decisions(u.numElements(),
                                                 AMRDecision3D::kKeep);
            double count = 0;
            for (int e = 0; e < u.numElements(); ++e)
              if (movingBox(u.layout().cell(e), level, 0, c.motionPeriod) &&
                  u.layout().cell(e).level() < level + c.extraLevels) {
                decisions[e] = AMRDecision3D::kRefine;
                ++count;
              }
            if (mpiAllReduceSum(count, comm) == 0)
              break;
            DistributedAMROptions3D options;
            options.minimumLevel = level;
            options.maximumLevel = level + c.extraLevels;
            options.maximumGlobalLeaves = c.maxLeaves;
            options.maximumLocalLeaves = c.maxLocalLeaves;
            options.repartition = c.amrRepartition;
            auto candidate = adaptDistributedField3D(
                ref, roots, system.h->forest(), u, decisions, options,
                scalar ? nullptr : pe.get(), comm);
            auto replacement = makeFromForest(std::move(candidate.forest));
            system = std::move(replacement);
            // Initial adaptation defines the initial grid. Resample the
            // analytic initial state instead of inheriting a coarse-grid
            // interpolant.
            u = system.h->sample([&](double x, double y, double z) {
              return exact(x, y, z, 0);
            });
          }
        }
        AdaptiveErrorNorms3D initialErrors, initialVariables;
        if (DGSEM_SMOOTH_AMR_STUDY) {
          initialErrors =
              system.h->errorNorms(u, [&](double x, double y, double z) {
                return exact(x, y, z, 0);
              });
          initialVariables = system.h->transformedErrorNorms(
              u,
              [&](double x, double y, double z) { return exact(x, y, z, 0); },
              observable, variables.size());
        }
        const Eigen::VectorXd initial = system.h->integral(u);
        DistributedAdaptivePressureEquilibriumPositivityHook3D positive;
        const NoOpDistributedAdaptiveStageHook3D noop{};
        const DistributedAdaptiveStageHook3D& hook =
            scalar ? static_cast<const DistributedAdaptiveStageHook3D&>(noop)
                   : positive;
        const auto directory = c.output / ("k" + std::to_string(k));
        if (c.vtk)
          writeDistributedAdaptiveVtu3D(directory / "initial.pvtu", *system.h,
                                        u, 0, 0);
        double time = 0;
        int steps = 0, rejected = 0, repartitions = 0;
        std::uint64_t revision = 0, amrCycles = 0, refinedTotal = 0,
                      balanceTotal = 0, coarsenedTotal = 0;
        double transferChangeMax = 0;
        double leafTime = 0, dtMin = std::numeric_limits<double>::infinity(),
               dtMax = 0;
        std::uint64_t peakLeaves = system.h->forest().numGlobalLeaves(),
                      minimumLeaves = peakLeaves;
        const double amrPeriod = c.amrTimeInterval > 0
                                     ? c.amrTimeInterval
                                     : c.motionCfl * c.motionPeriod / k;
        adaptiveMPICollectiveTry3D(comm, "Smooth AMR event interval", [&] {
          if (DGSEM_SMOOTH_AMR_STUDY &&
              (!std::isfinite(amrPeriod) ||
               amrPeriod <= 64 * std::numeric_limits<double>::epsilon() *
                                std::max(1., c.end)))
            throw std::invalid_argument(
                "Physical AMR interval is too small or nonfinite");
        });
        double nextAMR = amrPeriod;
        ConsecutiveAMRCoarseningDelay3D delay(c.coarseningDelay);
        ThreeLevelAMRControllerConfig3D controllerConfig;
        controllerConfig.baseLevel = level;
        controllerConfig.mediumLevel = level + 1;
        controllerConfig.maximumLevel = level + c.extraLevels;
        controllerConfig.mediumThreshold = c.coarsenThreshold;
        controllerConfig.maximumThreshold = c.refineThreshold;
        controllerConfig.mediumCoarseningThreshold = .8 * c.coarsenThreshold;
        controllerConfig.maximumCoarseningThreshold = .8 * c.refineThreshold;
        const ThreeLevelAMRController3D controller(controllerConfig);
        const int timeOrder = c.integrator == "rk4" ? 4 : 3;
        const double cfl =
            c.cfl * std::pow(k, -std::max(0., double(c.degree + 2 - timeOrder) /
                                                  timeOrder));
        const auto start = std::chrono::steady_clock::now();
        while (time < c.end) {
          if (steps >= c.maxSteps)
            throw std::runtime_error(
                "Maximum MPI steps reached before final time");
          double dt = std::min(
              c.end - time,
              c.dtScale * (viscous ? system.ns->estimateHyperbolicParabolicDt(
                                         u, cfl, c.cflV)
                                   : system.h->estimateHyperbolicDt(u, cfl)));
          if (DGSEM_SMOOTH_AMR_STUDY)
            dt = std::min(dt, c.dtScale * std::min(amrPeriod, c.end));
          if (DGSEM_SMOOTH_AMR_STUDY && c.amrInterval)
            dt = std::min(dt, nextAMR - time);
          const auto leavesForStep = system.h->forest().numGlobalLeaves();
          if (c.integrator == "rk4")
            u = viscous ? DistributedAdaptiveRK4Integrator3D().advance(
                              *system.ns, u, time, dt, hook)
                        : DistributedAdaptiveRK4Integrator3D().advance(
                              *system.h, u, time, dt, hook);
          else {
            auto accepted = viscous ? advanceDistributedAdaptiveSSPRK3WithRetry(
                                          *system.ns, u, time, dt, hook)
                                    : advanceDistributedAdaptiveSSPRK3WithRetry(
                                          *system.h, u, time, dt, hook);
            dt = accepted.dt;
            rejected += accepted.rejectedAttempts;
            u = std::move(accepted.state);
          }
          time += dt;
          leafTime += dt * leavesForStep;
          dtMin = std::min(dtMin, dt);
          dtMax = std::max(dtMax, dt);
          const double timeTolerance =
              64 * std::numeric_limits<double>::epsilon() * std::max(1., c.end);
          const bool atEvent = DGSEM_SMOOTH_AMR_STUDY && c.amrInterval &&
                               std::abs(time - nextAMR) <= timeTolerance;
          if (atEvent)
            time = nextAMR;
          ++steps;
          if (c.amrInterval &&
              (DGSEM_SMOOTH_AMR_STUDY ? atEvent : steps % c.amrInterval == 0) &&
              time < c.end - timeTolerance) {
            Eigen::VectorXd indicator(u.numElements());
            auto historyCandidate = delay;
            std::vector<AMRDecision3D> decisions;
            adaptiveMPICollectiveTry3D(
                comm, "Dynamic AMR indicator/controller", [&] {
                  if (DGSEM_SMOOTH_AMR_STUDY || c.amrIndicator != "hg")
                    for (int e = 0; e < u.numElements(); ++e) {
                      if (DGSEM_SMOOTH_AMR_STUDY)
                        indicator(e) = movingBox(u.layout().cell(e), level,
                                                 time, c.motionPeriod)
                                           ? 1.
                                           : 0.;
                      else if (c.amrIndicator == "cycle") {
                        auto p = logicalLocation3D(u.layout().cell(e));
                        double n = std::ldexp(1., p.level);
                        bool high =
                            p.x >= n / 2 && p.y >= n / 2 && p.z >= n / 2;
                        bool low = p.x < n / 2 && p.y < n / 2 && p.z < n / 2;
                        indicator(e) = ((amrCycles % 2 == 0 && high) ||
                                        (amrCycles % 2 == 1 && low))
                                           ? 1.
                                           : 0.;
                      } else {
                        double lo = std::numeric_limits<double>::infinity(),
                               hi = -lo;
                        for (int q = 0; q < ref.numNodes(); ++q) {
                          double v = scalar ? u.var(0)(q, e)
                                            : pe->density(node(u, q, e));
                          lo = std::min(lo, v);
                          hi = std::max(hi, v);
                        }
                        indicator(e) =
                            (hi - lo) /
                            std::max({std::abs(lo), std::abs(hi), 1e-14});
                      }
                    }
                });
            if (!DGSEM_SMOOTH_AMR_STUDY && c.amrIndicator == "hg")
              indicator = system.h->computeBlendingWeights(u);
            adaptiveMPICollectiveTry3D(
                comm, "Dynamic AMR coarsening delay", [&] {
                  if (DGSEM_SMOOTH_AMR_STUDY) {
                    decisions.resize(u.numElements());
                    for (int e = 0; e < u.numElements(); ++e) {
                      int target =
                              level + (indicator(e) > 0 ? c.extraLevels : 0),
                          current = u.layout().cell(e).level();
                      decisions[e] = current < target ? AMRDecision3D::kRefine
                                     : current > target
                                         ? AMRDecision3D::kCoarsen
                                         : AMRDecision3D::kKeep;
                    }
                    decisions = historyCandidate.filter(u.layout(), decisions);
                  } else
                    decisions = historyCandidate.filter(
                        u.layout(),
                        controller.decisions(u.layout(), indicator));
                });
            const Eigen::VectorXd before = system.h->integral(u);
            DistributedAMROptions3D options;
            options.minimumLevel = level;
            options.maximumLevel = level + c.extraLevels;
            options.maximumGlobalLeaves = c.maxLeaves;
            options.maximumLocalLeaves = c.maxLocalLeaves;
            options.repartition = c.amrRepartition;
            auto candidate = adaptDistributedField3D(
                ref, roots, system.h->forest(), u, decisions, options,
                scalar ? nullptr : pe.get(), comm);
            historyCandidate.redistribute(candidate.state.layout(), comm);
            const auto stats = candidate.statistics;
            if (stats.meshChanged() || stats.migratedCells) {
              auto replacement = makeFromForest(std::move(candidate.forest));
              u = std::move(candidate.state);
              system = std::move(replacement);
              ++revision;
            }
            delay = std::move(historyCandidate);
            ++amrCycles;
            nextAMR = (amrCycles + 1) * amrPeriod;
            repartitions += stats.migratedCells > 0;
            refinedTotal += stats.requestedRefinedParents;
            balanceTotal += stats.balanceRefinedParents;
            coarsenedTotal += stats.coarsenedParents;
            peakLeaves = std::max(peakLeaves, stats.newLeaves);
            minimumLeaves = std::min(minimumLeaves, stats.newLeaves);
            const double transferChange =
                (system.h->integral(u) - before).cwiseAbs().maxCoeff();
            transferChangeMax = std::max(transferChangeMax, transferChange);
            adaptiveMPICollectiveTry3D(comm, "Dynamic AMR cycle log", [&] {
              if (!mpi.isRoot())
                return;
              std::cout << "Adapted time = " << std::fixed
                        << std::setprecision(8) << time
                        << ", leaves = " << stats.oldLeaves << " -> "
                        << stats.newLeaves
                        << ", refined = " << stats.requestedRefinedParents
                        << ", balance_refined = " << stats.balanceRefinedParents
                        << ", coarsened = " << stats.coarsenedParents
                        << ", revision = " << revision
                        << ", transfer_integral_change = " << std::scientific
                        << transferChange << '\n';
              history << c.degree << ',' << k << ',' << steps << ','
                      << std::fixed << std::setprecision(12) << time << ','
                      << stats.oldLeaves << ',' << stats.newLeaves << ','
                      << stats.requestedRefinedParents << ','
                      << stats.balanceRefinedParents << ','
                      << stats.coarsenedParents << ','
                      << stats.incompleteCoarseningFamilies << ','
                      << stats.balanceVetoedFamilies << ','
                      << stats.balanceIterations << ','
                      << stats.limitedRefinedFamilies << ','
                      << stats.limitedCoarsenedParents << ',' << std::scientific
                      << std::setprecision(16) << stats.minimumScaling << ','
                      << stats.migratedCells << ',' << revision << ','
                      << transferChange << '\n';
              history.flush();
            });
            if (c.vtk && c.amrVtk)
              writeDistributedAdaptiveVtu3D(
                  directory / ("adapt_" + std::to_string(amrCycles) + ".pvtu"),
                  *system.h, u, time, revision);
          } else if (!c.amrInterval && c.repartitionStep > 0 &&
                     steps == c.repartitionStep) {
            double before = mpiAllReduceMax(u.numElements(), comm);
            auto alpha = system.h->computeBlendingWeights(u);
            std::vector<std::uint64_t> weights(u.numElements(), 1);
            if (c.weight == "indicator")
              for (int e = 0; e < u.numElements(); ++e)
                weights[e] += alpha(e) > 0;
            auto partition =
                weightedMortonPartition3D(u.layout(), weights, comm);
            auto migrated = migrateAdaptiveField3D(u, partition, comm);
            auto replacement = make(migrated.layout().leafCells());
            u = std::move(migrated);
            system = std::move(replacement);
            ++repartitions;
            ++revision;
            const double after = mpiAllReduceMax(u.numElements(), comm),
                         mean = double(system.h->forest().numGlobalLeaves()) /
                                mpi.size();
            if (mpi.isRoot())
              std::cout << "Repartitioned time = " << std::fixed
                        << std::setprecision(8) << time
                        << ", max/mean leaf load = " << std::setprecision(4)
                        << before / mean << " -> " << after / mean << '\n';
          }
        }
        const auto errors =
            system.h->errorNorms(u, [&](double x, double y, double z) {
              return exact(x, y, z, time);
            });
        AdaptiveErrorNorms3D variableErrors;
        if (DGSEM_SMOOTH_AMR_STUDY)
          variableErrors = system.h->transformedErrorNorms(
              u,
              [&](double x, double y, double z) {
                return exact(x, y, z, time);
              },
              observable, static_cast<int>(variables.size()));
        int localMaxLevel = 0, localMinLevel = CellId3D::kMaxLevel;
        for (const auto& id : u.layout().leafCells()) {
          localMaxLevel = std::max(localMaxLevel, id.level());
          localMinLevel = std::min(localMinLevel, id.level());
        }
        const double hmin = std::ldexp(1., -static_cast<int>(mpiAllReduceMax(
                                               localMaxLevel, comm))),
                     h = std::ldexp(1., -static_cast<int>(mpiAllReduceMin(
                                            localMinLevel, comm)));
        const double rms = errors.rmsL2.norm() / std::sqrt(u.numVars()),
                     linf = errors.linf.maxCoeff(),
                     orderH = DGSEM_SMOOTH_AMR_STUDY ? 1. / k : h,
                     observed = previous > 0 && rms > 0 && orderH != previousH
                                    ? std::log(previous / rms) /
                                          std::log(previousH / orderH)
                                    : std::numeric_limits<double>::quiet_NaN();
        const double observedLinf = order(previousMax, linf, previousH, orderH);
        const Eigen::VectorXd change = system.h->integral(u) - initial;
        const double mass = scalar ? change(0) : change(4) + change(5),
                     energy = scalar ? 0 : change(3);
        double budget = 0;
        if (viscous) {
          AdaptiveParabolicStatistics3D stats;
          auto rhs = system.p->computeParabolicRHS(u, time, &stats);
          std::vector<double> local(stats.boundaryFluxIntegral.data(),
                                    stats.boundaryFluxIntegral.data() +
                                        stats.boundaryFluxIntegral.size());
          const auto boundary = amr_mpi3d::reduceVector(local, comm);
          budget =
              (system.h->integral(rhs) - Eigen::Map<const Eigen::VectorXd>(
                                             boundary.data(), boundary.size()))
                  .cwiseAbs()
                  .maxCoeff();
        }
        double minRho = 1e300, maxRho = 0, minP = 1e300, maxP = 0, minT = 1e300,
               maxT = 0;
        std::uint64_t localMortars = 0;
        adaptiveMPICollectiveTry3D(comm, "AMR MPI physical diagnostics", [&] {
          if (!scalar)
            for (int e = 0; e < u.numElements(); ++e)
              for (int q = 0; q < ref.numNodes(); ++q) {
                auto v = node(u, q, e);
                double rho = pe->density(v), p = pe->pressure(v),
                       t = pe->temperature(v);
                minRho = std::min(minRho, rho);
                maxRho = std::max(maxRho, rho);
                minP = std::min(minP, p);
                maxP = std::max(maxP, p);
                minT = std::min(minT, t);
                maxT = std::max(maxT, t);
              }
          const auto connections =
              OctForestConnectivityBuilder3D(roots.topology())
                  .buildLocal(system.h->forest().knownLayout(),
                              [&](const CellId3D& id) {
                                return system.h->forest().owns(id);
                              });
          for (const auto& m : connections.mortars)
            localMortars += system.h->forest().owns(m.coarse.cell);
        });
        minRho = mpiAllReduceMin(minRho, comm);
        maxRho = mpiAllReduceMax(maxRho, comm);
        minP = mpiAllReduceMin(minP, comm);
        maxP = mpiAllReduceMax(maxP, comm);
        minT = mpiAllReduceMin(minT, comm);
        maxT = mpiAllReduceMax(maxT, comm);
        const double maxLocal = mpiAllReduceMax(u.numElements(), comm),
                     empty =
                         mpiAllReduceSum(u.numElements() == 0 ? 1. : 0., comm),
                     remote =
                         mpiAllReduceSum(system.h->numFaceMessages(), comm),
                     mortars = mpiAllReduceSum(localMortars, comm),
                     limited = mpiAllReduceSum(
                         positive.cumulativeStatistics().limitedElements, comm),
                     seconds = mpiAllReduceMax(
                         std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - start)
                             .count(),
                         comm);
        const auto total = system.h->forest().numGlobalLeaves(),
                   dofs = total * ref.numNodes() * u.numVars();
        const double imbalance = maxLocal / (double(total) / mpi.size());
        int expected = c.mode == "fv" ? 1 : c.degree + 1;
        adaptiveMPICollectiveTry3D(comm, "AMR MPI convergence log/CSV", [&] {
          if (!mpi.isRoot())
            return;
          std::cout << "Degree " << c.degree << ", MPI ranks = " << mpi.size()
                    << ", Kx = " << k << ", Ky = " << k << ", Kz = " << k
                    << ", time = " << std::fixed << std::setprecision(8) << time
                    << std::scientific << std::setprecision(6)
                    << ", rms_l2_error = " << rms
                    << ", max_linf_error = " << linf;
          if (std::isfinite(observed))
            std::cout << ", order = " << std::defaultfloat << observed;
          if (DGSEM_SMOOTH_AMR_STUDY && std::isfinite(observedLinf))
            std::cout << ", linf_order = " << observedLinf;
          std::cout << ", expected = " << expected
                    << ", leaf_elements = " << total
                    << ", mortars = " << static_cast<std::uint64_t>(mortars)
                    << ", dofs = " << dofs << std::scientific
                    << ", mass_change = " << mass
                    << ", energy_change = " << energy
                    << ", parabolic_budget_error = " << budget;
          if (!scalar)
            std::cout << ", rho_range = [" << minRho << ", " << maxRho
                      << "], pressure_range = [" << minP << ", " << maxP
                      << "], temperature_range = [" << minT << ", " << maxT
                      << ']';
          std::cout << ", max_local_leaves = "
                    << static_cast<std::uint64_t>(maxLocal)
                    << ", empty_ranks = " << static_cast<int>(empty)
                    << ", load_imbalance = " << imbalance
                    << ", repartitions = " << repartitions
                    << ", amr_cycles = " << amrCycles
                    << ", mesh_revision = " << revision << ", steps = " << steps
                    << ", wall_time = " << std::fixed << std::setprecision(3)
                    << seconds << " s\n";
          if (DGSEM_SMOOTH_AMR_STUDY) {
            std::cout << "  Variable RMS L2 / sampled Linf (expected L2 order "
                      << expected << "):\n";
            for (int v = 0; v < static_cast<int>(variables.size()); ++v) {
              const double l2Order =
                               previousL2.size()
                                   ? order(previousL2(v),
                                           variableErrors.rmsL2(v), previousH,
                                           orderH)
                                   : std::numeric_limits<double>::quiet_NaN(),
                           linfOrder =
                               previousLinf.size()
                                   ? order(previousLinf(v),
                                           variableErrors.linf(v), previousH,
                                           orderH)
                                   : std::numeric_limits<double>::quiet_NaN();
              std::cout << "    " << variables[v]
                        << ": error = " << std::scientific
                        << std::setprecision(8) << variableErrors.rmsL2(v)
                        << ", Linf = " << variableErrors.linf(v);
              if (std::isfinite(l2Order))
                std::cout << ", order(L2) = " << std::defaultfloat << l2Order;
              if (std::isfinite(linfOrder))
                std::cout << ", order(Linf) = " << std::defaultfloat
                          << linfOrder;
              std::cout << ", expected = " << expected << '\n';
              variableCsv << c.degree << ',' << mpi.size() << ',' << c.problem
                          << ',' << path << ',' << k << ',' << k << ',' << k
                          << std::scientific << std::setprecision(16) << ','
                          << 1. / k << ',' << h << ',' << hmin << ','
                          << variables[v] << ',' << variableErrors.rmsL2(v)
                          << ',' << variableErrors.linf(v) << ',';
              if (std::isfinite(l2Order))
                variableCsv << l2Order;
              variableCsv << ',';
              if (std::isfinite(linfOrder))
                variableCsv << linfOrder;
              variableCsv << ',' << expected << ',' << initialVariables.rmsL2(v)
                          << ',' << initialVariables.linf(v) << ','
                          << std::fixed << std::setprecision(12) << time
                          << '\n';
            }
            variableCsv.flush();
          }
          csv << c.degree << ',' << mpi.size() << ',' << k << ',' << k << ','
              << k << ',' << total << ',' << static_cast<std::uint64_t>(mortars)
              << ',' << dofs << std::scientific << std::setprecision(16) << ','
              << h << ',' << hmin << ',' << rms << ',' << linf << ',';
          if (std::isfinite(observed))
            csv << observed;
          csv << ',' << expected << ',' << mass << ',' << energy << ','
              << budget << ',';
          if (!scalar)
            csv << minRho;
          csv << ',';
          if (!scalar)
            csv << maxRho;
          csv << ',';
          if (!scalar)
            csv << minP;
          csv << ',';
          if (!scalar)
            csv << maxP;
          csv << ',';
          if (!scalar)
            csv << minT;
          csv << ',';
          if (!scalar)
            csv << maxT;
          csv << ',' << static_cast<std::uint64_t>(maxLocal) << ','
              << static_cast<int>(empty) << ',' << imbalance << ',' << remote
              << ',' << limited << ',' << rejected << ',' << repartitions << ','
              << std::fixed << std::setprecision(12) << time << ',' << steps
              << std::scientific << ',' << seconds;
          if (c.amrInterval || DGSEM_SMOOTH_AMR_STUDY)
            csv << ',' << amrCycles << ',' << revision << ',' << refinedTotal
                << ',' << balanceTotal << ',' << coarsenedTotal << ','
                << transferChangeMax;
          if (DGSEM_SMOOTH_AMR_STUDY) {
            csv << ',' << c.problem << ',' << path << ',' << 1. / k << ','
                << initialErrors.rmsL2.norm() / std::sqrt(u.numVars()) << ','
                << initialErrors.linf.maxCoeff() << ',' << leafTime / time
                << ',' << peakLeaves << ',' << minimumLeaves << ','
                << (c.amrInterval ? amrPeriod : 0) << ',' << c.dtScale << ','
                << dtMin << ',' << dtMax << ',';
            if (std::isfinite(observedLinf))
              csv << observedLinf;
          }
          csv << '\n';
          csv.flush();
        });
        if (c.vtk)
          writeDistributedAdaptiveVtu3D(directory / "final.pvtu", *system.h, u,
                                        time, revision);
        previous = rms;
        previousH = orderH;
        previousMax = linf;
        if (DGSEM_SMOOTH_AMR_STUDY) {
          previousL2 = variableErrors.rmsL2;
          previousLinf = variableErrors.linf;
        }
      }
      if (mpi.isRoot())
        std::cout << "CSV: " << c.output / "convergence.csv" << '\n';
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "rank " << mpi.rank() << ": " << e.what() << '\n';
    return 1;
  }
}
