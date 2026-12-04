#include "coarse_fine_crossing_3d.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace {
using namespace dgsem;
using namespace dgsem::examples::amr_crossing3d;
struct Config {
  Parameters physical;
  std::vector<int> meshes{16, 32, 64};
  int degree = 3, transverse = 2, outputs = 20, maxSteps = 1000000,
      profilePoints = 0, amrEvents = 0;
  double transverseLength = .25, end = 0, cfl = .08, amplitude = .0625,
         fineLow = .375, fineHigh = .625, exclude = 0;
  std::string path = "all", mode = "hybrid", flux = "hllc",
              sampling = "subcell";
  std::filesystem::path output = "amr_crossing_3d_mpi";
  std::uint64_t maxLeaves = 1000000;
  bool vtk = false, repartition = true, startGiven = false, finishGiven = false;
};
int integer(const std::string& value) {
  std::size_t used = 0;
  int out = std::stoi(value, &used);
  if (used != value.size())
    throw std::invalid_argument("Invalid integer option");
  return out;
}
double real(const std::string& value) {
  std::size_t used = 0;
  double out = std::stod(value, &used);
  if (used != value.size() || !std::isfinite(out))
    throw std::invalid_argument("Invalid real option");
  return out;
}
Config parse(int argc, char** argv) {
  Config c;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto split = arg.find('=');
    if (split == std::string::npos)
      throw std::invalid_argument("Use --key=value or --help");
    const auto key = arg.substr(0, split), value = arg.substr(split + 1);
    if (key == "--problem")
      c.physical.problem = value;
    else if (key == "--axis") {
      if (value != "x" && value != "y" && value != "z")
        throw std::invalid_argument("axis=x|y|z");
      c.physical.axis = value[0] - 'x';
    } else if (key == "--direction") {
      if (value != "forward" && value != "reverse")
        throw std::invalid_argument("direction=forward|reverse");
      c.physical.direction = value == "forward" ? 1 : -1;
    } else if (key == "--wave-start") {
      c.physical.start = real(value);
      c.startGiven = true;
    } else if (key == "--wave-finish") {
      c.physical.finish = real(value);
      c.finishGiven = true;
    } else if (key == "--mach")
      c.physical.mach = real(value);
    else if (key == "--helium-fraction")
      c.physical.heliumFraction = real(value);
    else if (key == "--contact-speed")
      c.physical.contactSpeed = real(value);
    else if (key == "--interface-width")
      c.physical.interfaceWidth = real(value);
    else if (key == "--degree")
      c.degree = integer(value);
    else if (key == "--transverse-elements")
      c.transverse = integer(value);
    else if (key == "--transverse-length")
      c.transverseLength = real(value);
    else if (key == "--outputs")
      c.outputs = integer(value);
    else if (key == "--max-steps")
      c.maxSteps = integer(value);
    else if (key == "--profile-points")
      c.profilePoints = integer(value);
    else if (key == "--amr-events")
      c.amrEvents = integer(value);
    else if (key == "--amr-amplitude")
      c.amplitude = real(value);
    else if (key == "--fine-low")
      c.fineLow = real(value);
    else if (key == "--fine-high")
      c.fineHigh = real(value);
    else if (key == "--exclude-width")
      c.exclude = real(value);
    else if (key == "--t-end")
      c.end = real(value);
    else if (key == "--cfl")
      c.cfl = real(value);
    else if (key == "--mesh-path")
      c.path = value;
    else if (key == "--mode")
      c.mode = value;
    else if (key == "--flux")
      c.flux = value;
    else if (key == "--profile-sampling")
      c.sampling = value;
    else if (key == "--output")
      c.output = value;
    else if (key == "--vtk" && (value == "0" || value == "1"))
      c.vtk = value == "1";
    else if (key == "--repartition" && (value == "0" || value == "1"))
      c.repartition = value == "1";
    else if (key == "--max-leaves") {
      int n = integer(value);
      if (n < 1)
        throw std::invalid_argument("Positive max-leaves required");
      c.maxLeaves = n;
    } else if (key == "--meshes") {
      c.meshes.clear();
      std::stringstream s(value);
      std::string part;
      while (std::getline(s, part, ','))
        c.meshes.push_back(integer(part));
    } else
      throw std::invalid_argument("Unknown crossing option: " + key);
  }
  if (!c.startGiven)
    c.physical.start = c.physical.direction > 0 ? .2 : .8;
  if (!c.finishGiven)
    c.physical.finish = c.physical.direction > 0 ? .8 : .2;
  c.physical.validate();
  if (c.degree < 1 || c.degree > 6 || c.transverse < 1 || c.transverse > 4 ||
      c.transverseLength <= 0 || c.outputs < 1 || c.maxSteps < 1 ||
      c.profilePoints < 0 || (c.profilePoints > 0 && c.profilePoints < 32) ||
      c.profilePoints > 65536 || c.amrEvents < 0 || c.amrEvents > 100000 ||
      c.amplitude < 0 || c.amplitude > .25 || c.fineLow < 0 || c.fineHigh > 1 ||
      c.fineLow >= c.fineHigh || c.exclude < 0 || c.end < 0 || c.cfl <= 0 ||
      c.meshes.empty() || c.output.empty() ||
      (c.path != "all" && c.path != "uniform" && c.path != "uniform-fine" &&
       c.path != "fixed" && c.path != "dynamic") ||
      (c.mode != "dg" && c.mode != "hybrid" && c.mode != "fv") ||
      (c.flux != "hllc" && c.flux != "rusanov") ||
      (c.sampling != "subcell" && c.sampling != "polynomial"))
    throw std::invalid_argument("Invalid crossing configuration");
  int previous = 0;
  for (int k : c.meshes) {
    if (k < 4 || k > 128 || (k & (k - 1)) || k <= previous)
      throw std::invalid_argument(
          "Crossing meshes: increasing powers of two in [4,128]");
    previous = k;
  }
  return c;
}
double rootCenter(const Mesh3D& roots, const CellId3D& id, int axis) {
  const auto& s = axis == 0 ? roots.x() : axis == 1 ? roots.y() : roots.z();
  return .5 * (s.col(id.rootId()).minCoeff() + s.col(id.rootId()).maxCoeff());
}
std::vector<AMRDecision3D> decisions(const AdaptiveField3D& u,
                                     const Mesh3D& roots, const Config& c,
                                     double time, double end) {
  const double shift = c.amplitude * std::sin(2 * std::acos(-1.) * time / end);
  std::vector<AMRDecision3D> result(u.numElements(), AMRDecision3D::kKeep);
  for (int e = 0; e < u.numElements(); ++e) {
    const auto id = u.layout().cell(e);
    const double s = rootCenter(roots, id, c.physical.axis);
    int target = s >= c.fineLow + shift && s < c.fineHigh + shift ? 1 : 0;
    result[e] = id.level() < target   ? AMRDecision3D::kRefine
                : id.level() > target ? AMRDecision3D::kCoarsen
                                      : AMRDecision3D::kKeep;
  }
  return result;
}
struct Diagnostics {
  double rhoMin = 1e300, partialMin = 1e300, pMin = 1e300, pMax = 0,
         tMin = 1e300, tMax = 0, thetaMin = 1e300;
  double pError = 0, tError = 0, uError = 0, transverseVelocity = 0,
         closure = 0, alphaMax = 0, alphaMean = 0, active = 0;
  double l1Rho = 0, l1Y = 0, tracked = std::numeric_limits<double>::quiet_NaN(),
         width = std::numeric_limits<double>::quiet_NaN();
  double behindP = 0, aheadP = 0, backward = 0, pSpan = 0, ySpan = 0,
         invalid = 0;
  int behindSamples = 0, aheadSamples = 0;
};
Diagnostics diagnose(const DistributedAdaptiveDGSpatialOperator3D& op,
                     const AdaptiveField3D& u, const Problem& problem,
                     const Profile& line, double time, double exclude) {
  const auto& eq = problem.equation();
  Diagnostics d;
  const auto alpha = op.computeBlendingWeights(u);
  adaptiveMPICollectiveTry3D(
      op.communicator(), "Crossing nodal diagnostics", [&] {
        double alphaSum = 0;
        for (int e = 0; e < u.numElements(); ++e) {
          d.alphaMax = std::max(d.alphaMax, alpha(e));
          alphaSum += alpha(e);
          d.active += alpha(e) > 0;
          for (int q = 0; q < u.numNodesPerElement(); ++q) {
            auto v = node(u, q, e);
            const auto velocity = eq.velocity(v);
            double p = eq.pressure(v), T = eq.temperature(v);
            d.rhoMin = std::min(d.rhoMin, eq.density(v));
            d.partialMin = std::min(d.partialMin, v.segment(4, 2).minCoeff());
            d.pMin = std::min(d.pMin, p);
            d.pMax = std::max(d.pMax, p);
            d.tMin = std::min(d.tMin, T);
            d.tMax = std::max(d.tMax, T);
            d.thetaMin = std::min(d.thetaMin, v(6));
            for (int a = 0; a < 3; ++a)
              if (a != problem.parameters().axis)
                d.transverseVelocity =
                    std::max(d.transverseVelocity, std::abs(velocity(a)));
            d.closure =
                std::max(d.closure, std::abs(eq.pressureClosureMismatch(v)));
            if (problem.parameters().problem == "contact") {
              d.pError = std::max(d.pError, std::abs(p - 1));
              d.tError = std::max(d.tError, std::abs(T - 1));
              d.uError = std::max(
                  d.uError, (velocity - eq.velocity(problem.behind())).norm());
            }
          }
        }
        d.alphaMean = alphaSum;
      });
  std::vector<double> minimum{d.rhoMin, d.partialMin, d.pMin, d.tMin,
                              d.thetaMin};
  for (double& x : minimum)
    x = -x;
  minimum = amr_mpi3d::reduceVector(minimum, op.communicator(), true);
  d.rhoMin = -minimum[0];
  d.partialMin = -minimum[1];
  d.pMin = -minimum[2];
  d.tMin = -minimum[3];
  d.thetaMin = -minimum[4];
  auto maximum =
      amr_mpi3d::reduceVector({d.pMax, d.tMax, d.pError, d.tError, d.uError,
                               d.transverseVelocity, d.closure, d.alphaMax},
                              op.communicator(), true);
  d.pMax = maximum[0];
  d.tMax = maximum[1];
  d.pError = maximum[2];
  d.tError = maximum[3];
  d.uError = maximum[4];
  d.transverseVelocity = maximum[5];
  d.closure = maximum[6];
  d.alphaMax = maximum[7];
  auto sums =
      amr_mpi3d::reduceVector({d.alphaMean, d.active}, op.communicator());
  d.alphaMean = sums[0] / op.forest().numGlobalLeaves();
  d.active = sums[1];
  int n = line.values.cols(), axis = problem.parameters().axis;
  const double pos = problem.position(time);
  const double pb = eq.pressure(problem.behind()),
               pa = eq.pressure(problem.ahead()),
               rhoB = eq.density(problem.behind()),
               cB = eq.soundSpeed(problem.behind());
  std::vector<double> marker(n);
  for (int i = 0; i < n; ++i) {
    double s = (i + .5) / n;
    auto exact = problem.exact(s, time);
    d.l1Rho += std::abs(line.values(0, i) - eq.density(exact)) / n;
    d.l1Y += std::abs(line.values(4, i) - eq.massFractions(exact)(1)) / n;
    d.pSpan = std::max(d.pSpan, line.span(1, i));
    d.ySpan = std::max(d.ySpan, line.span(4, i));
    d.invalid = std::max(d.invalid, line.values(15, i));
    double distance = problem.parameters().direction * (s - pos);
    if (distance < -exclude) {
      ++d.behindSamples;
      d.behindP = std::max(d.behindP, std::abs(line.values(1, i) - pb));
      double du = problem.parameters().direction *
                  (line.values(3, i) - eq.velocity(problem.behind())(axis));
      d.backward = std::max(
          d.backward, .5 * std::abs(line.values(1, i) - pb - rhoB * cB * du) /
                          std::max(1e-14, std::abs(pb - pa)));
    }
    if (distance > exclude) {
      ++d.aheadSamples;
      d.aheadP = std::max(d.aheadP, std::abs(line.values(1, i) - pa));
    }
    if (problem.parameters().problem == "contact") {
      const double rhoAir = line.values(12, i), rhoHe = line.values(13, i);
      marker[i] = 1 - rhoHe * eq.gasConstants()(1) /
                          (rhoAir * eq.gasConstants()(0) +
                           rhoHe * eq.gasConstants()(1));
    } else
      marker[i] = (line.values(1, i) - pa) / (pb - pa);
  }
  auto location = [&](double threshold) {
    double result = std::numeric_limits<double>::quiet_NaN(), best = 1e300;
    for (int i = 0; i + 1 < n; ++i) {
      const double a = marker[i] - threshold, b = marker[i + 1] - threshold;
      bool monotone = problem.parameters().direction > 0 ? (a >= 0 && b <= 0)
                                                         : (a <= 0 && b >= 0);
      if (monotone && a != b) {
        double x = (i + .5 + a / (a - b)) / n;
        if (std::abs(x - pos) < best) {
          result = x;
          best = std::abs(x - pos);
        }
      }
    }
    return result;
  };
  d.tracked = location(.5);
  double low = location(.1), high = location(.9);
  if (std::isfinite(low) && std::isfinite(high))
    d.width = std::abs(high - low);
  return d;
}
void number(std::ostream& out, double value) {
  if (std::isfinite(value))
    out << value;
}
} // namespace

int main(int argc, char** argv) {
  MPIEnvironment mpi(argc, argv);
  const auto comm = mpi.communicator();
  try {
    for (int i = 1; i < argc; ++i)
      if (std::string(argv[i]) == "--help") {
        if (mpi.isRoot())
          std::cout << "3D pressure-equilibrium coarse/fine crossing MPI "
                       "verification\n"
                       "--problem=contact|shock "
                       "--mesh-path=all|uniform|uniform-fine|fixed|dynamic\n"
                       "--degree=3 --meshes=16,32,64 --axis=x|y|z "
                       "--direction=forward|reverse\n"
                       "--wave-start=0.2 --wave-finish=0.8 (reversed defaults "
                       "for reverse) --t-end=0 (automatic)\n"
                       "--mach=1.5 --helium-fraction=0.5 --contact-speed=1 "
                       "--interface-width=0\n"
                       "--mode=dg|hybrid|fv --flux=hllc|rusanov --cfl=0.08\n"
                       "--fine-low=0.375 --fine-high=0.625 "
                       "--amr-amplitude=0.0625 --amr-events=0 (2*K)\n"
                       "--transverse-elements=2 --transverse-length=0.25 "
                       "--profile-points=0 (max(1024,64*K))\n"
                       "--profile-sampling=subcell|polynomial "
                       "--exclude-width=0 (2/K) --outputs=20\n"
                       "--max-steps=1000000 --max-leaves=1000000 "
                       "--repartition=1 --vtk=0 --output=amr_crossing_3d_mpi\n";
        return 0;
      }
    Config c;
    adaptiveMPICollectiveTry3D(comm, "Crossing options",
                               [&] { c = parse(argc, argv); });
    auto problem = std::make_shared<Problem>(c.physical);
    const auto& eq = problem->equation();
    const int axis = c.physical.axis;
    const double end = c.end > 0 ? c.end : problem->finalTime(),
                 area = c.transverseLength * c.transverseLength;
    if (problem->position(end) <= 0 || problem->position(end) >= 1)
      throw std::invalid_argument(
          "Wave leaves the domain before requested end time");
    std::shared_ptr<HyperbolicNumericalFlux3D> flux =
        c.flux == "hllc"
            ? std::shared_ptr<HyperbolicNumericalFlux3D>(
                  std::make_shared<PressureEquilibriumHLLCFlux3D>())
            : std::make_shared<PressureEquilibriumRusanovFlux3D>();
    auto low = std::make_shared<PressureEquilibriumRusanovFlux3D>();
    auto high = std::make_shared<FluxDifferencingVolumeIntegral3D>(
        std::make_shared<PressureEquilibriumSplitVolumeFlux3D>());
    std::shared_ptr<VolumeIntegral3D> conservative = high;
    if (c.mode != "dg")
      conservative = std::make_shared<VolumeIntegralShockCapturingHG3D>(
          HennemannGassnerShockIndicator3D(.5, .001, true), high, low, high,
          SubcellFiniteVolumeReconstruction3D::kFirstOrder,
          c.mode == "fv" ? HybridVolumeMode3D::kFullFiniteVolume
                         : HybridVolumeMode3D::kIndicatorBlend);
    auto volume = std::make_shared<PressureEquilibriumVolumeIntegral3D>(
        conservative,
        PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit);
    auto boundary = boundaries(problem);
    const std::vector<std::string> paths =
        c.path == "all"
            ? std::vector<std::string>{"uniform", "fixed", "dynamic"}
            : std::vector<std::string>{c.path};
    for (const auto& path : paths)
      for (int k : c.meshes) {
        OrthonormalLegendre3D ref(c.degree);
        std::array<int, 3> counts{{c.transverse, c.transverse, c.transverse}};
        counts[axis] = k;
        std::array<double, 3> lengths{
            {c.transverseLength, c.transverseLength, c.transverseLength}};
        lengths[axis] = 1;
        std::array<bool, 3> periodic{{true, true, true}};
        periodic[axis] = false;
        CartesianHexMesh3D roots(0, lengths[0], 0, lengths[1], 0, lengths[2],
                                 counts[0], counts[1], counts[2], ref,
                                 {periodic[0], periodic[1], periodic[2]});
        auto ids = uniformDistributedLeaves3D(roots.numElements(), 0, comm);
        if (path != "uniform") {
          std::vector<CellId3D> refined;
          adaptiveMPICollectiveTry3D(comm, "Crossing initial leaf IDs", [&] {
            for (auto id : ids) {
              double s = rootCenter(roots, id, axis);
              if (path == "uniform-fine" || (s >= c.fineLow && s < c.fineHigh))
                for (int child = 0; child < 8; ++child)
                  refined.push_back(id.child(static_cast<OctChild3D>(child)));
              else
                refined.push_back(id);
            }
          });
          ids = std::move(refined);
        }
        auto forest =
            discoverDistributedOctForest3D(roots.topology(), ids, comm);
        if (forest.numGlobalLeaves() > c.maxLeaves)
          throw std::invalid_argument("Initial mesh exceeds --max-leaves");
        auto initialOperator =
            std::make_shared<DistributedAdaptiveDGSpatialOperator3D>(
                ref, roots, std::move(forest), std::make_shared<Equation>(eq),
                flux, boundary, volume, SourceTermFunction3D{}, comm);
        auto initial = initialState(*initialOperator, *problem);
        DistributedAdaptivePressureEquilibriumPositivityHook3D positive;
        positive.apply(*initialOperator, initial);
        DistributedAdaptiveDiscretization3D recipe{
            ref, &roots, std::make_shared<Equation>(eq), flux};
        recipe.boundary = boundary;
        recipe.volume = volume;
        // Release the bootstrap operator before constructing the persistent
        // runtime.
        initialOperator.reset();
        DistributedAdaptiveRuntime3D runtime(recipe, std::move(initial), comm);
        const auto initialIntegral =
            runtime.hyperbolic().integral(runtime.state());
        Eigen::VectorXd boundaryIntegral = Eigen::VectorXd::Zero(7);
        double transferMax = 0, time = 0;
        int steps = 0, rejected = 0, reportIndex = 0, amrIndex = 0,
            crossingCount = 0;
        std::uint64_t refinedTotal = 0, coarsenedTotal = 0, balanceTotal = 0,
                      migratedTotal = 0;
        const int samples = c.profilePoints ? c.profilePoints
                                            : std::max(1024, 64 * k),
                  events = c.amrEvents ? c.amrEvents : 2 * k;
        const double interval = end / events,
                     exclude = c.exclude > 0 ? c.exclude : 2. / k,
                     tolerance = 1e-12 * std::max(1., end);
        double nextAMR = path == "dynamic"
                             ? interval
                             : std::numeric_limits<double>::infinity(),
               nextOutput = end / c.outputs;
        auto crossing =
            nextCrossing(runtime.hyperbolic(), roots, *problem, time);
        auto directory =
            c.output / c.physical.problem / path / ("k" + std::to_string(k));
        std::ofstream history, profiles, eventFile;
        adaptiveMPICollectiveTry3D(comm, "Crossing output directory", [&] {
          if (!mpi.isRoot())
            return;
          std::filesystem::create_directories(directory);
          for (auto* f : {&history, &profiles, &eventFile})
            f->exceptions(std::ios::badbit | std::ios::failbit);
          history.open(directory / "history.csv");
          profiles.open(directory / "profiles.csv");
          eventFile.open(directory / "events.csv");
          history
              << "time,step,phase,dt,degree,mpi_ranks,base_elements,leaf_"
                 "elements,"
                 "dofs,mesh_revision,exact_position,tracked_position,position_"
                 "error,mass_position,mass_position_error,transition_width,"
                 "profile_l1_rho,profile_l1_Y,pressure_error_linf,temperature_"
                 "error_linf,velocity_error_linf,rho_min,partial_density_min,"
                 "pressure_min,pressure_max,temperature_min,temperature_max,"
                 "theta_min,closure_linf,transverse_velocity_linf,profile_"
                 "pressure_span,profile_Y_span,offnode_invalid_fraction,far_"
                 "behind_pressure_error,far_ahead_pressure_error,backward_"
                 "acoustic_indicator,behind_samples,ahead_samples,mass_change,"
                 "air_mass_change,helium_mass_change,energy_change,mass_budget_"
                 "error,air_budget_error,helium_budget_error,energy_budget_"
                 "error,transfer_change_max,alpha_max,alpha_mean,active_"
                 "blended_elements,stage_limited_elements,rejected_attempts,"
                 "refined_parents,coarsened_parents,balance_refined_parents,"
                 "migrated_cells,crossings,momentum_x_change,momentum_y_change,"
                 "momentum_z_change,momentum_x_budget_error,momentum_y_budget_"
                 "error,"
                 "momentum_z_budget_error\n";
          profiles << "time,phase,mesh_revision,s,rho,p,T,u_normal,Y_He,theta,"
                      "alpha,level,exact_"
                      "rho,exact_p,exact_T,exact_u_normal,exact_Y_He,exact_"
                      "theta,pressure_transverse_span,Y_transverse_span,"
                      "invalid_sample_fraction\n";
          eventFile << "time,kind,exact_position,interface_position,from_level,"
                       "to_level,mesh_revision,old_leaves,new_leaves,refined_"
                       "parents,coarsened_parents,balance_refined_parents,"
                       "migrated_cells,transfer_integral_change_max\n";
        });
        if (mpi.isRoot())
          std::cout
              << std::defaultfloat << std::setprecision(9)
              << "DGSEM 3D coarse/fine crossing MPI verification\nProblem      "
                 ": "
              << c.physical.problem << "\nMesh path    : " << path
              << "\nMPI ranks    : " << mpi.size()
              << "\nDegree       : " << c.degree
              << "\nAxis/direction: " << char('x' + axis) << '/'
              << c.physical.direction << "\nBase elements: " << k << " x "
              << c.transverse << " x " << c.transverse
              << " (axis permutation applied)\n"
              << "Transport    : inviscid, independent theta\nBoundary     : "
                 "exact analytic end states, transverse periodic\n"
              << "Volume       : " << volume->name()
              << "\nSurface/FV flux: " << flux->name() << '/' << low->name()
              << "\nIntegrator   : SSPRK3, stage positivity, typed "
                 "retries\nProfile      : "
              << c.sampling << ", points = " << samples << "\nReference    : "
              << (c.physical.problem == "contact"
                      ? "exact translated material contact"
                      : "finite-strength Rankine-Hugoniot travelling shock")
              << "\nWave speed   : " << problem->speed()
              << "\nThermodynamics: gamma_air = 1.4, gamma_He = 5/3, R_air = "
                 "1, R_He = 2077/287"
              << "\nAhead state  : rho = " << eq.density(problem->ahead())
              << ", p = " << eq.pressure(problem->ahead())
              << ", T = " << eq.temperature(problem->ahead())
              << ", u_normal = " << eq.velocity(problem->ahead())(axis)
              << ", Y_He = " << eq.massFractions(problem->ahead())(1)
              << "\nBehind state : rho = " << eq.density(problem->behind())
              << ", p = " << eq.pressure(problem->behind())
              << ", T = " << eq.temperature(problem->behind())
              << ", u_normal = " << eq.velocity(problem->behind())(axis)
              << ", Y_He = " << eq.massFractions(problem->behind())(1)
              << "\nMach         : "
              << (c.physical.problem == "shock" ? c.physical.mach : 0)
              << " (shock only)\nInterface width: " << c.physical.interfaceWidth
              << "\nFine slab    : [" << c.fineLow << ", " << c.fineHigh
              << "] (root-center tags), level 0/1"
              << "\nDynamic shift: amplitude = " << c.amplitude
              << ", events = " << events << "\nBase CFL     : " << c.cfl
              << "\nWave start/end: " << c.physical.start << ", "
              << problem->position(end) << "\nTime span    : [0, " << std::fixed
              << std::setprecision(8) << end << "]\n";
        auto report = [&](double dt, const char* phase) {
          const auto& op = runtime.hyperbolic();
          const auto& u = runtime.state();
          auto line = profile(op, u, eq, axis, samples, area,
                              c.sampling == "polynomial");
          auto d = diagnose(op, u, *problem, line, time, exclude);
          auto integral = op.integral(u);
          Eigen::VectorXd change = integral - initialIntegral,
                          budget = change + boundaryIntegral;
          const int positionComponent =
              c.physical.problem == "contact" ? 5 : -1;
          const double aheadValue = positionComponent < 0
                                        ? eq.density(problem->ahead())
                                        : problem->ahead()(positionComponent),
                       behindValue = positionComponent < 0
                                         ? eq.density(problem->behind())
                                         : problem->behind()(positionComponent),
                       total = positionComponent < 0
                                   ? integral(4) + integral(5)
                                   : integral(positionComponent);
          const double behindLength = (total / area - aheadValue) /
                                      (behindValue - aheadValue),
                       massPosition = c.physical.direction > 0
                                          ? behindLength
                                          : 1 - behindLength;
          const auto limited = mpiAllReduceSum(
              positive.cumulativeStatistics().limitedElements, comm);
          adaptiveMPICollectiveTry3D(comm, "Crossing report", [&] {
            if (!mpi.isRoot())
              return;
            std::cout << "Time = " << std::fixed << std::setprecision(8) << time
                      << ", phase = " << phase << ", step = " << steps
                      << ", position = ";
            number(std::cout, d.tracked);
            std::cout << ", exact = " << problem->position(time)
                      << std::scientific << std::setprecision(6)
                      << ", mass_position_error = "
                      << massPosition - problem->position(time)
                      << ", rho_L1 = " << d.l1Rho << ", Y_L1 = " << d.l1Y;
            if (c.physical.problem == "contact")
              std::cout << ", p_error = " << d.pError
                        << ", T_error = " << d.tError
                        << ", u_error = " << d.uError;
            std::cout << ", p_range = [" << d.pMin << ',' << d.pMax
                      << "], T_range = [" << d.tMin << ',' << d.tMax
                      << "], mass_budget = " << budget(4) + budget(5)
                      << ", energy_budget = " << budget(3)
                      << ", leaves = " << op.forest().numGlobalLeaves()
                      << ", revision = " << runtime.meshRevision()
                      << ", alpha_max = " << d.alphaMax
                      << ", rejected = " << rejected << '\n';
            history << std::fixed << std::setprecision(12) << time << ','
                    << steps << ',' << phase << std::scientific
                    << std::setprecision(16) << ',' << dt << ',' << c.degree
                    << ',' << mpi.size() << ',' << k << ','
                    << op.forest().numGlobalLeaves() << ','
                    << op.forest().numGlobalLeaves() * ref.numNodes() * 7 << ','
                    << runtime.meshRevision() << ',' << problem->position(time)
                    << ',';
            number(history, d.tracked);
            history << ',';
            number(history, d.tracked - problem->position(time));
            history << ',' << massPosition << ','
                    << massPosition - problem->position(time) << ',';
            number(history, d.width);
            history << ',' << d.l1Rho << ',' << d.l1Y << ',';
            if (c.physical.problem == "contact")
              history << d.pError;
            history << ',';
            if (c.physical.problem == "contact")
              history << d.tError;
            history << ',';
            if (c.physical.problem == "contact")
              history << d.uError;
            history << ',' << d.rhoMin << ',' << d.partialMin << ',' << d.pMin
                    << ',' << d.pMax << ',' << d.tMin << ',' << d.tMax << ','
                    << d.thetaMin << ',' << d.closure << ','
                    << d.transverseVelocity << ',' << d.pSpan << ',' << d.ySpan
                    << ',' << d.invalid << ',';
            if (d.behindSamples)
              history << d.behindP;
            history << ',';
            if (d.aheadSamples)
              history << d.aheadP;
            history << ',';
            if (c.physical.problem == "shock" && d.behindSamples)
              history << d.backward;
            history << ',' << d.behindSamples << ',' << d.aheadSamples << ','
                    << change(4) + change(5) << ',' << change(4) << ','
                    << change(5) << ',' << change(3) << ','
                    << budget(4) + budget(5) << ',' << budget(4) << ','
                    << budget(5) << ',' << budget(3) << ',' << transferMax
                    << ',' << d.alphaMax << ',' << d.alphaMean << ','
                    << d.active << ',' << limited << ',' << rejected << ','
                    << refinedTotal << ',' << coarsenedTotal << ','
                    << balanceTotal << ',' << migratedTotal << ','
                    << crossingCount;
            for (int v = 0; v < 3; ++v)
              history << ',' << change(v);
            for (int v = 0; v < 3; ++v)
              history << ',' << budget(v);
            history << '\n';
            for (int i = 0; i < samples; ++i) {
              double s = (i + .5) / samples;
              auto exact = problem->exact(s, time);
              profiles << std::fixed << std::setprecision(12) << time << ','
                       << phase << ',' << runtime.meshRevision()
                       << std::scientific << std::setprecision(16) << ',' << s;
              for (int v = 0; v < 8; ++v)
                profiles << ',' << line.values(v, i);
              profiles << ',' << eq.density(exact) << ',' << eq.pressure(exact)
                       << ',' << eq.temperature(exact) << ','
                       << eq.velocity(exact)(axis) << ','
                       << eq.massFractions(exact)(1) << ',' << eq.theta(exact)
                       << ',' << line.span(1, i) << ',' << line.span(4, i)
                       << ',' << line.values(15, i) << '\n';
            }
            history.flush();
            profiles.flush();
          });
        };
        report(0, "initial");
        if (c.vtk)
          writeDistributedAdaptiveVtu3D(directory / "initial.pvtu",
                                        runtime.hyperbolic(), runtime.state(),
                                        0, 0);
        const auto started = std::chrono::steady_clock::now();
        double lastDt = 0;
        while (time < end - tolerance) {
          if (steps >= c.maxSteps)
            throw std::runtime_error(
                "Maximum crossing steps reached before final time");
          const double target =
              std::min({end, nextAMR, nextOutput, crossing.time});
          double dt =
              std::min(target - time, runtime.hyperbolic().estimateHyperbolicDt(
                                          runtime.state(), c.cfl));
          auto accepted = advance(runtime.hyperbolic(), runtime.state(),
                                  positive, *boundary, *flux, axis, time, dt);
          lastDt = accepted.dt;
          rejected += accepted.rejected;
          boundaryIntegral += accepted.boundaryIntegral;
          runtime.acceptState(std::move(accepted.state));
          time += lastDt;
          ++steps;
          if (std::abs(time - target) <= tolerance)
            time = target;
          bool crossed = std::isfinite(crossing.time) &&
                         std::abs(time - crossing.time) <= tolerance;
          if (crossed) {
            ++crossingCount;
            adaptiveMPICollectiveTry3D(comm, "Crossing event output", [&] {
              if (!mpi.isRoot())
                return;
              eventFile << std::fixed << std::setprecision(12) << time
                        << ",reference_crossing," << problem->position(time)
                        << ',' << crossing.position << ',' << crossing.from
                        << ',' << crossing.to << ',' << runtime.meshRevision()
                        << ','
                        << runtime.hyperbolic().forest().numGlobalLeaves()
                        << ','
                        << runtime.hyperbolic().forest().numGlobalLeaves()
                        << ",0,0,0,0,0\n";
              eventFile.flush();
              std::cout << "Reference crossed time = " << std::fixed
                        << std::setprecision(8) << time
                        << ", face = " << crossing.position << ", level "
                        << crossing.from << " -> " << crossing.to << '\n';
            });
          }
          bool adapted = false;
          if (std::abs(time - nextAMR) <= tolerance && time < end - tolerance) {
            report(lastDt, "pre-adapt");
            auto before = runtime.hyperbolic().integral(runtime.state());
            auto request = decisions(runtime.state(), roots, c, time, end);
            DistributedAMROptions3D options;
            options.maximumLevel = 1;
            options.repartition = c.repartition;
            options.maximumGlobalLeaves = c.maxLeaves;
            auto stats = runtime.adapt(request, options);
            const Eigen::VectorXd delta =
                runtime.hyperbolic().integral(runtime.state()) - before;
            transferMax = std::max(transferMax, delta.cwiseAbs().maxCoeff());
            refinedTotal += stats.requestedRefinedParents;
            coarsenedTotal += stats.coarsenedParents;
            balanceTotal += stats.balanceRefinedParents;
            migratedTotal += stats.migratedCells;
            ++amrIndex;
            nextAMR = (amrIndex + 1) * interval;
            adapted = stats.meshChanged() || stats.migratedCells > 0;
            adaptiveMPICollectiveTry3D(comm, "Crossing AMR event output", [&] {
              if (!mpi.isRoot())
                return;
              eventFile << std::fixed << std::setprecision(12) << time
                        << ",mesh_update," << problem->position(time) << ",,,,"
                        << runtime.meshRevision() << ',' << stats.oldLeaves
                        << ',' << stats.newLeaves << ','
                        << stats.requestedRefinedParents << ','
                        << stats.coarsenedParents << ','
                        << stats.balanceRefinedParents << ','
                        << stats.migratedCells << std::scientific
                        << std::setprecision(16) << ','
                        << delta.cwiseAbs().maxCoeff() << '\n';
              eventFile.flush();
              std::cout << "Adapted time = " << std::fixed
                        << std::setprecision(8) << time
                        << ", leaves = " << stats.oldLeaves << " -> "
                        << stats.newLeaves
                        << ", refined = " << stats.requestedRefinedParents
                        << ", coarsened = " << stats.coarsenedParents
                        << ", revision = " << runtime.meshRevision() << '\n';
            });
          }
          if (crossed || adapted)
            crossing =
                nextCrossing(runtime.hyperbolic(), roots, *problem, time);
          bool output = std::abs(time - nextOutput) <= tolerance;
          if (output) {
            ++reportIndex;
            nextOutput = (reportIndex + 1) * end / c.outputs;
          }
          if (crossed || adapted || output || time >= end - tolerance) {
            report(lastDt, adapted                   ? "post-adapt"
                           : crossed                 ? "reference-crossing"
                           : time >= end - tolerance ? "final"
                                                     : "scheduled");
            if (c.vtk && (crossed || adapted))
              writeDistributedAdaptiveVtu3D(
                  directory / ("event_step_" + std::to_string(steps) + ".pvtu"),
                  runtime.hyperbolic(), runtime.state(), time,
                  runtime.meshRevision());
          }
        }
        if (c.vtk)
          writeDistributedAdaptiveVtu3D(directory / "final.pvtu",
                                        runtime.hyperbolic(), runtime.state(),
                                        time, runtime.meshRevision());
        const double seconds =
            mpiAllReduceMax(std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - started)
                                .count(),
                            comm);
        if (mpi.isRoot())
          std::cout << "Completed problem = " << c.physical.problem
                    << ", path = " << path << ", K = " << k
                    << ", time = " << std::fixed << std::setprecision(8) << time
                    << ", crossings = " << crossingCount
                    << ", steps = " << steps << ", rejected = " << rejected
                    << ", wall_time = " << std::setprecision(3) << seconds
                    << " s\nCSV directory: " << directory << '\n';
      }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "rank " << mpi.rank() << ": " << e.what() << '\n';
    return 1;
  }
}
