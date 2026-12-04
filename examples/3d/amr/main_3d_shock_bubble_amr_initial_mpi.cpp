#include "dgsem3d.hpp"
#include "dgsem/core/3d/amr/adaptive_mpi_collective_guard_3d.hpp"
#include "../navier_stokes/planar_shock_bubble_3d.hpp"
#include "../navier_stokes/pullin_air_helium_implosion_3d.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace {
using namespace dgsem;
struct Config {
  std::string problem = "planar", indicator = "combined";
  std::filesystem::path output = "shock_bubble_amr_initial_mpi";
  std::array<int, 3> elements{{16, 8, 8}};
  int degree = 3, levels = 2, interfaceLevel = -1, shockLevel = -1,
      projectionDepth = 3;
  int dominant = 40, backgroundIntervals = 2048, geometryBuffer = 1;
  double amplitude = .03;
  bool elementsGiven = false, perturbation = true, vtk = true,
       repartition = true;
  std::uint64_t maxLeaves = 1000000;
  ShockBubbleAMRIndicatorConfig3D sensor;
};
int integer(const std::string& s) {
  std::size_t n;
  int v = std::stoi(s, &n);
  if (n != s.size())
    throw std::invalid_argument("Invalid integer");
  return v;
}
double real(const std::string& s) {
  std::size_t n;
  double v = std::stod(s, &n);
  if (n != s.size() || !std::isfinite(v))
    throw std::invalid_argument("Invalid number");
  return v;
}
bool boolean(const std::string& s) {
  if (s != "0" && s != "1")
    throw std::invalid_argument("Boolean: 0 or 1");
  return s == "1";
}
Config parse(int argc, char** argv) {
  Config c;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const auto equal = a.find('=');
    if (equal == std::string::npos)
      throw std::invalid_argument("Options use --key=value");
    const auto key = a.substr(0, equal), v = a.substr(equal + 1);
    if (key == "--problem")
      c.problem = v;
    else if (key == "--output")
      c.output = v;
    else if (key == "--degree")
      c.degree = integer(v);
    else if (key == "--levels")
      c.levels = integer(v);
    else if (key == "--interface-level")
      c.interfaceLevel = integer(v);
    else if (key == "--shock-level")
      c.shockLevel = integer(v);
    else if (key == "--geometry-buffer")
      c.geometryBuffer = integer(v);
    else if (key == "--buffer-layers")
      c.sensor.bufferLayers = integer(v);
    else if (key == "--buffer-decay")
      c.sensor.bufferDecay = real(v);
    else if (key == "--material-scale")
      c.sensor.materialScale = real(v);
    else if (key == "--pressure-scale")
      c.sensor.pressureScale = real(v);
    else if (key == "--density-scale")
      c.sensor.densityScale = real(v);
    else if (key == "--compression-scale")
      c.sensor.compressionScale = real(v);
    else if (key == "--vorticity-scale")
      c.sensor.vorticityScale = real(v);
    else if (key == "--hg-scale")
      c.sensor.hgScale = real(v);
    else if (key == "--use-density")
      c.sensor.density = boolean(v);
    else if (key == "--indicator")
      c.indicator = v;
    else if (key == "--vtk")
      c.vtk = boolean(v);
    else if (key == "--repartition")
      c.repartition = boolean(v);
    else if (key == "--perturbation")
      c.perturbation = boolean(v);
    else if (key == "--dominant-degree")
      c.dominant = integer(v);
    else if (key == "--relative-amplitude")
      c.amplitude = real(v);
    else if (key == "--projection-depth")
      c.projectionDepth = integer(v);
    else if (key == "--background-intervals")
      c.backgroundIntervals = integer(v);
    else if (key == "--max-leaves") {
      int n = integer(v);
      if (n < 1)
        throw std::invalid_argument("Positive leaf budget required");
      c.maxLeaves = n;
    } else if (key == "--base-elements") {
      std::stringstream s(v);
      std::string p;
      int d = 0;
      while (std::getline(s, p, ',')) {
        if (d == 3)
          throw std::invalid_argument("Three element counts required");
        c.elements[d++] = integer(p);
      }
      if (d != 3)
        throw std::invalid_argument("Three element counts required");
      c.elementsGiven = true;
    } else
      throw std::invalid_argument("Unknown initial AMR option: " + key);
  }
  if (c.problem == "pullin" && !c.elementsGiven)
    c.elements = {{8, 8, 8}};
  if (c.interfaceLevel < 0)
    c.interfaceLevel = c.levels;
  if (c.shockLevel < 0)
    c.shockLevel = c.levels;
  if ((c.problem != "planar" && c.problem != "pullin") ||
      (c.indicator != "combined" && c.indicator != "geometry") ||
      c.degree < 1 || c.degree > 6 || c.levels < 0 || c.levels > 4 ||
      c.interfaceLevel < 0 || c.interfaceLevel > c.levels || c.shockLevel < 0 ||
      c.shockLevel > c.levels || c.geometryBuffer < 0 || c.geometryBuffer > 4 ||
      c.projectionDepth < 0 || c.projectionDepth > 6 || c.dominant < 2 ||
      c.dominant > 64 || c.amplitude < 0 || c.amplitude > .1 ||
      c.backgroundIntervals < 64 || c.backgroundIntervals > 16384 ||
      c.output.empty())
    throw std::invalid_argument("Invalid initial AMR configuration");
  std::uint64_t roots = 1;
  for (int n : c.elements) {
    if (n < 1 || n > 128)
      throw std::invalid_argument("Base counts 1..128");
    roots *= n;
  }
  if (roots > c.maxLeaves)
    throw std::invalid_argument("Base mesh exceeds leaf budget");
  c.sensor.validate();
  return c;
}
Eigen::VectorXd node(const AdaptiveField3D& u, int q, int e) {
  Eigen::VectorXd v(7);
  for (int a = 0; a < 7; ++a)
    v(a) = u.var(a)(q, e);
  return v;
}
} // namespace
int main(int argc, char** argv) {
  using namespace dgsem;
  MPIEnvironment mpi(argc, argv);
  const auto comm = mpi.communicator();
  try {
    for (int i = 1; i < argc; ++i)
      if (std::string(argv[i]) == "--help") {
        if (mpi.isRoot())
          std::cout << "Shock-bubble AMR indicators and t=0 initialization "
                       "only; no time evolution\n"
                       "--problem=planar|pullin --base-elements=16,8,8 "
                       "(pullin:8,8,8) --degree=3 --levels=2\n"
                       "--interface-level=2 --shock-level=2 "
                       "--geometry-buffer=1 --indicator=combined|geometry\n"
                       "--material-scale=0.1 --pressure-scale=0.1 "
                       "--density-scale=0.2 --use-density=0\n"
                       "--compression-scale=0.1 --vorticity-scale=0.1 "
                       "--hg-scale=0.25 --buffer-layers=1 --buffer-decay=0.5\n"
                       "--perturbation=1 --dominant-degree=40 "
                       "--relative-amplitude=0.03 --projection-depth=3\n"
                       "--background-intervals=2048 --max-leaves=1000000 "
                       "--repartition=1 --vtk=1 "
                       "--output=shock_bubble_amr_initial_mpi\n";
        return 0;
      }
    Config c;
    adaptiveMPICollectiveTry3D(comm, "Initial AMR options",
                               [&] { c = parse(argc, argv); });
    auto started = std::chrono::steady_clock::now();
    ShockBubblePointInitializer3D point;
    ShockBubbleMeanInitializer3D average;
    ShockBubbleInitialGeometry3D geometry;
    geometry.interfaceLevel = c.interfaceLevel;
    geometry.shockLevel = c.shockLevel;
    std::shared_ptr<PressureEquilibriumMulticomponentEulerEquation3D> eq;
    Eigen::Vector3d low, high;
    double heliumReference = 0, upstreamP = 0, upstreamT = 0;
    std::shared_ptr<examples::planar_shock_bubble::Problem> planar;
    std::shared_ptr<examples::pullin_implosion::Problem> pullin;
    adaptiveMPICollectiveTry3D(comm, "Initial AMR planar physics", [&] {
      if (c.problem != "planar")
        return;
      planar = std::make_shared<examples::planar_shock_bubble::Problem>(
          examples::planar_shock_bubble::Parameters{});
      const auto& p = planar->parameters();
      low = p.minimum;
      high = p.maximum;
      upstreamP = p.pressure;
      upstreamT = p.temperature;
      eq = std::make_shared<PressureEquilibriumMulticomponentEulerEquation3D>(
          planar->equation());
      geometry.bubbleCenter = p.center;
      geometry.bubbleRadiusMinimum = geometry.bubbleRadiusMaximum = p.radius;
      geometry.shockPosition = p.shockPosition;
      heliumReference = planar->helium()(5) * planar->analyticVolume();
      point = [planar](const Eigen::Vector3d& x,
                       const CartesianCellBounds3D& b) -> Eigen::VectorXd {
        const double shock = planar->parameters().shockPosition;
        const double tolerance =
            64 * std::numeric_limits<double>::epsilon() *
            std::max({1., std::abs(shock), std::abs(x.x())});
        const bool behind = std::abs(x.x() - shock) <= tolerance
                                ? .5 * (b.low.x() + b.high.x()) < shock
                                : x.x() < shock;
        if (behind)
          return planar->shocked();
        return (x - planar->parameters().center).norm() <
                       planar->parameters().radius
                   ? planar->helium()
                   : planar->air();
      };
      average = [planar](const CartesianCellBounds3D& b) -> Eigen::VectorXd {
        const double shocked =
            std::clamp((planar->parameters().shockPosition - b.low.x()) /
                           (b.high.x() - b.low.x()),
                       0., 1.);
        const double bubble =
            std::min(1 - shocked, planar->sphereFraction(b.low, b.high));
        return shocked * planar->shocked() + bubble * planar->helium() +
               (1 - shocked - bubble) * planar->air();
      };
    });
    if (c.problem == "pullin") {
      examples::pullin_implosion::Parameters p;
      p.endTime = 0;
      p.transport = "inviscid";
      p.perturbation = c.perturbation;
      p.dominantDegree = c.dominant;
      p.relativeAmplitude = c.amplitude;
      p.projectionDepth = c.projectionDepth;
      p.backgroundOptions.intervals = c.backgroundIntervals;
      p.backgroundOptions.tableIntervals = std::min(512, c.backgroundIntervals);
      p.backgroundOptions.timeIntervals = 2;
      auto background =
          examples::pullin_implosion::prepareBackgroundWithMPI(p, mpi);
      adaptiveMPICollectiveTry3D(
          comm, "Initial AMR finite-strength implosion physics", [&] {
            pullin = std::make_shared<examples::pullin_implosion::Problem>(
                p, background);
            eq = std::make_shared<
                PressureEquilibriumMulticomponentEulerEquation3D>(
                pullin->equation());
            low = Eigen::Vector3d::Constant(-p.halfWidth);
            high = -low;
            upstreamP = p.pressure;
            upstreamT = p.temperature;
            geometry.bubbleRadiusMinimum =
                pullin->interface().minimumRadiusBound();
            geometry.bubbleRadiusMaximum =
                pullin->interface().maximumRadiusBound();
            geometry.interfaceHalfWidth = 6 * p.radius * p.thicknessRatio;
            geometry.sphericalShock = true;
            geometry.shockRadius = p.radius * p.shockRatio;
            point = [pullin](const Eigen::Vector3d& x,
                             const CartesianCellBounds3D&) -> Eigen::VectorXd {
              return pullin->initial(x);
            };
            average =
                [pullin](const CartesianCellBounds3D& b) -> Eigen::VectorXd {
              return examples::pullin_implosion::averageInitial(
                  *pullin, b.low, b.high, pullin->parameters().projectionDepth);
            };
          });
    }
    OrthonormalLegendre3D ref(c.degree);
    CartesianHexMesh3D roots(low.x(), high.x(), low.y(), high.y(), low.z(),
                             high.z(), c.elements[0], c.elements[1],
                             c.elements[2], ref);
    auto forest = discoverDistributedOctForest3D(
        roots.topology(),
        uniformDistributedLeaves3D(roots.numElements(), 0, comm), comm);
    auto flux = std::make_shared<PressureEquilibriumHLLCFlux3D>();
    auto boundary = std::make_shared<HyperbolicBoundaryRegistry3D>();
    for (const char* name : {"left", "right", "bottom", "top", "back", "front"})
      boundary->registerBoundary(
          name, std::make_shared<PressureEquilibriumExtrapolateBoundary3D>());
    auto split = std::make_shared<FluxDifferencingVolumeIntegral3D>(
        std::make_shared<PressureEquilibriumSplitVolumeFlux3D>());
    auto hg = std::make_shared<VolumeIntegralShockCapturingHG3D>(
        HennemannGassnerShockIndicator3D(.5, .001, true), split,
        std::make_shared<PressureEquilibriumRusanovFlux3D>(), split);
    auto volume = std::make_shared<PressureEquilibriumVolumeIntegral3D>(
        hg, PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit);
    auto op = std::make_unique<DistributedAdaptiveDGSpatialOperator3D>(
        ref, roots, std::move(forest), eq, flux, boundary, volume,
        SourceTermFunction3D{}, comm);
    ShockBubbleInitialSamplingAudit3D first;
    auto initial = sampleShockBubbleInitial3D(*op, point, average, &first);
    DistributedAdaptiveDiscretization3D recipe{ref, &roots, eq, flux};
    recipe.boundary = boundary;
    recipe.volume = volume;
    op.reset();
    DistributedAdaptiveRuntime3D runtime(recipe, std::move(initial), comm);
    ShockBubbleInitialAMRConfig3D options;
    options.controller = {
        0, c.levels > 1 ? c.levels - 1 : 0, c.levels, .25, 1, .125, .5};
    options.indicator = c.sensor;
    options.geometryBufferLayers = c.geometryBuffer;
    options.adaptation.maximumGlobalLeaves = c.maxLeaves;
    options.adaptation.repartition = c.repartition;
    if (c.indicator == "geometry")
      options.indicator.material = options.indicator.pressure =
          options.indicator.density = options.indicator.compression =
              options.indicator.vorticity = options.indicator.hg = false;
    const auto directory = c.output / c.problem;
    std::ofstream history;
    adaptiveMPICollectiveTry3D(comm, "Initial AMR log", [&] {
      if (!mpi.isRoot())
        return;
      std::filesystem::create_directories(directory);
      history.exceptions(std::ios::failbit | std::ios::badbit);
      history.open(directory / "initial_amr_history.csv");
      history
          << "time,pass,mesh_revision,old_leaves,new_leaves,refined_parents,"
             "balance_refined_parents,migrated_cells,transfer_integral_change_"
             "max,resample_integral_change_max,projection_relative_mean_"
             "residual,minimum_scaling,limited_elements,helium_mass,analytic_"
             "helium_mass,helium_mass_relative_error\n";
      std::cout << "Shock-bubble MPI combined indicators and INITIAL "
                   "refinement\nProblem      : "
                << c.problem
                << "\nTime         : 0 (initialization only)\nMPI ranks    : "
                << mpi.size() << "\nDegree       : " << c.degree
                << "\nBase elements: " << c.elements[0] << 'x' << c.elements[1]
                << 'x' << c.elements[2] << "\nExtra levels : " << c.levels
                << "\nInterface/shock levels: " << c.interfaceLevel << '/'
                << c.shockLevel << "\nIndicator    : " << c.indicator
                << " (material/pressure/compression/vorticity/HG, max "
                   "combination)\nBuffer layers: "
                << c.sensor.bufferLayers << ", decay = " << c.sensor.bufferDecay
                << "\nGeometry buffer: " << c.geometryBuffer
                << "\nInitial projection: all seven variables fitted to "
                   "independent cell means; only-refine/resample\n";
      const double nominalH =
          (high - low)
              .cwiseQuotient(
                  Eigen::Vector3d(c.elements[0], c.elements[1], c.elements[2]) *
                  std::pow(2, c.interfaceLevel))
              .maxCoeff();
      std::cout
          << "Domain min/max: (" << low.transpose() << ") / ("
          << high.transpose() << ")\nBubble radius bounds: ["
          << geometry.bubbleRadiusMinimum << ',' << geometry.bubbleRadiusMaximum
          << "], interface padding = " << geometry.interfaceHalfWidth
          << "\nInitial shock: "
          << (geometry.sphericalShock ? "sphere, radius = " : "plane, x = ")
          << (geometry.sphericalShock ? geometry.shockRadius
                                      : geometry.shockPosition)
          << "\nIndicator scales (material/p/rho/compression/vorticity/HG): "
          << c.sensor.materialScale << '/' << c.sensor.pressureScale << '/'
          << c.sensor.densityScale << '/' << c.sensor.compressionScale << '/'
          << c.sensor.vorticityScale << '/' << c.sensor.hgScale
          << "\nNominal interface max cell width: " << nominalH
          << "\nNominal cells across bubble diameter: "
          << 2 * geometry.bubbleRadiusMaximum / nominalH << '\n';
      if (pullin && c.perturbation)
        std::cout << "Nominal cells per l0 wavelength: "
                  << 2 * std::acos(-1.) * geometry.bubbleRadiusMaximum /
                         (c.dominant * nominalH)
                  << " (not a resolution certificate)\n";
      if (pullin)
        std::cout << "Background   : independent Ponchaut finite-strength t=0, "
                     "Mach = "
                  << pullin->initialMach()
                  << "\nPerturbation : " << c.perturbation
                  << ", l0 = " << c.dominant << ", amplitude = " << c.amplitude
                  << '\n';
    });
    if (c.vtk)
      writeDistributedAdaptiveVtu3D(directory / "coarse_initial.pvtu",
                                    runtime.hyperbolic(), runtime.state(), 0,
                                    runtime.meshRevision());
    auto observer = [&](const ShockBubbleInitialAMRPass3D& pass) {
      if (!mpi.isRoot())
        return;
      const auto& s = pass.adaptation;
      std::cout << "Initial AMR pass " << pass.pass
                << ", leaves = " << s.oldLeaves << " -> " << s.newLeaves
                << ", refined = " << s.requestedRefinedParents
                << ", balance = " << s.balanceRefinedParents
                << ", migrated = " << s.migratedCells << std::scientific
                << std::setprecision(6) << ", transfer_change = "
                << pass.transferredIntegralChange.cwiseAbs().maxCoeff()
                << ", resample_change = "
                << pass.resampledIntegralChange.cwiseAbs().maxCoeff()
                << ", mean_residual = " << pass.sampling.relativeMeanResidual
                << '\n';
      history << "0.00000000," << pass.pass << ',' << pass.revision << ','
              << s.oldLeaves << ',' << s.newLeaves << ','
              << s.requestedRefinedParents << ',' << s.balanceRefinedParents
              << ',' << s.migratedCells << std::scientific
              << std::setprecision(16) << ','
              << pass.transferredIntegralChange.cwiseAbs().maxCoeff() << ','
              << pass.resampledIntegralChange.cwiseAbs().maxCoeff() << ','
              << pass.sampling.relativeMeanResidual << ','
              << pass.sampling.minimumScaling << ','
              << pass.sampling.limitedElements << ','
              << pass.sampling.targetIntegral(5) << ',';
      if (heliumReference > 0)
        history << heliumReference;
      history << ',';
      if (heliumReference > 0)
        history << (pass.sampling.targetIntegral(5) - heliumReference) /
                       heliumReference;
      history << '\n';
      history.flush();
    };
    ShockBubbleInitialAMRPass3D coarse;
    coarse.sampling = first;
    coarse.adaptation.oldLeaves = coarse.adaptation.newLeaves =
        runtime.hyperbolic().forest().numGlobalLeaves();
    coarse.transferredIntegralChange = coarse.resampledIntegralChange =
        Eigen::VectorXd::Zero(7);
    adaptiveMPICollectiveTry3D(comm, "Initial AMR coarse audit",
                               [&] { observer(coarse); });
    auto initialized = initializeShockBubbleAMR3D(
        runtime, roots, geometry, point, average, options, observer);
    const auto& final = runtime.hyperbolic();
    const auto& u = runtime.state();
    const auto signals =
        computeShockBubbleAMRIndicators3D(final, roots.topology(), u, c.sensor);
    std::map<std::string, Eigen::VectorXd> fields{
        {"eta_material", signals.material},
        {"eta_pressure", signals.pressure},
        {"eta_density", signals.density},
        {"eta_compression", signals.compression},
        {"eta_vorticity", signals.vorticity},
        {"eta_hg", signals.hg},
        {"eta_combined", signals.combined},
        {"eta_buffered", signals.buffered}};
    for (const auto* name : {"rho", "pressure", "temperature", "Y_He", "X_He",
                             "theta", "geometric_target_level"})
      fields[name] = Eigen::VectorXd::Zero(u.numElements());
    double pMin = 1e300, pMax = 0, tMin = 1e300, tMax = 0, rhoMin = 1e300,
           unshockedP = 0, unshockedT = 0;
    std::uint64_t under = 0, unshockedNodes = 0;
    std::vector<std::uint64_t> levels(c.levels + 1, 0);
    Eigen::VectorXd maxima = Eigen::VectorXd::Zero(8);
    adaptiveMPICollectiveTry3D(comm, "Initial AMR final diagnostics", [&] {
      std::ofstream cells;
      std::ostringstream suffix;
      suffix << std::setw(6) << std::setfill('0') << mpi.rank();
      cells.exceptions(std::ios::badbit | std::ios::failbit);
      cells.open(directory / ("cells_rank" + suffix.str() + ".csv"));
      cells << "root_id,morton_path,level,owner,x_min,x_max,y_min,y_max,z_min,"
               "z_max";
      for (const auto& [name, v] : fields)
        cells << ',' << name;
      cells << '\n' << std::setprecision(17);
      const auto& g = final.localGeometry().elements();
      for (int e = 0; e < u.numElements(); ++e) {
        const auto b = adaptiveCartesianCellBounds3D(final, e);
        const auto id = u.layout().cell(e);
        const int target = geometry.targetLevel(b);
        ++levels[id.level()];
        under += id.level() < target;
        const int k = final.localKnownIndex(e);
        const Eigen::ArrayXd weights =
            ref.weights().array() * g.jacobian.col(k).array();
        for (int q = 0; q < ref.numNodes(); ++q) {
          const auto v = node(u, q, e);
          const double rho = eq->density(v), p = eq->pressure(v),
                       T = eq->temperature(v), w = weights(q) / weights.sum();
          fields["rho"](e) += w * rho;
          fields["pressure"](e) += w * p;
          fields["temperature"](e) += w * T;
          fields["Y_He"](e) += w * v(5) / rho;
          fields["X_He"](e) +=
              w * v(5) * eq->gasConstants()(1) /
              (v(4) * eq->gasConstants()(0) + v(5) * eq->gasConstants()(1));
          fields["theta"](e) += w * v(6);
          pMin = std::min(pMin, p);
          pMax = std::max(pMax, p);
          tMin = std::min(tMin, T);
          tMax = std::max(tMax, T);
          rhoMin = std::min(rhoMin, rho);
          const bool untouched =
              c.problem == "planar"
                  ? b.low.x() > geometry.shockPosition
                  : b.low.cwiseAbs().cwiseMax(b.high.cwiseAbs()).norm() <
                        geometry.shockRadius;
          if (untouched) {
            ++unshockedNodes;
            unshockedP =
                std::max(unshockedP, std::abs(p - upstreamP) / upstreamP);
            unshockedT =
                std::max(unshockedT, std::abs(T - upstreamT) / upstreamT);
          }
        }
        fields["geometric_target_level"](e) = target;
        cells << id.rootId() << ',' << id.mortonPath() << ',' << id.level()
              << ',' << mpi.rank() << ',' << b.low.x() << ',' << b.high.x()
              << ',' << b.low.y() << ',' << b.high.y() << ',' << b.low.z()
              << ',' << b.high.z();
        for (const auto& [name, v] : fields)
          cells << ',' << v(e);
        cells << '\n';
      }
    });
    for (auto& n : levels)
      n = mpiAllReduceSum(n, comm);
    under = mpiAllReduceSum(under, comm);
    unshockedNodes = mpiAllReduceSum(unshockedNodes, comm);
    pMin = mpiAllReduceMin(pMin, comm);
    pMax = mpiAllReduceMax(pMax, comm);
    tMin = mpiAllReduceMin(tMin, comm);
    tMax = mpiAllReduceMax(tMax, comm);
    rhoMin = mpiAllReduceMin(rhoMin, comm);
    unshockedP = mpiAllReduceMax(unshockedP, comm);
    unshockedT = mpiAllReduceMax(unshockedT, comm);
    int channel = 0;
    for (const auto* v :
         {&signals.material, &signals.pressure, &signals.density,
          &signals.compression, &signals.vorticity, &signals.hg,
          &signals.combined, &signals.buffered})
      maxima(channel++) = mpiAllReduceMax(v->size() ? v->maxCoeff() : 0., comm);
    if (c.vtk)
      writeDistributedAdaptiveVtu3D(directory / "initial_amr.pvtu", final, u, 0,
                                    runtime.meshRevision(), fields);
    const auto seconds =
        mpiAllReduceMax(std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - started)
                            .count(),
                        comm);
    adaptiveMPICollectiveTry3D(comm, "Initial AMR final summary", [&] {
      if (!mpi.isRoot())
        return;
      std::ofstream summary;
      summary.exceptions(std::ios::badbit | std::ios::failbit);
      summary.open(directory / "initial_amr_summary.csv");
      summary << "problem,time,degree,mpi_ranks,base_elements_x,base_elements_"
                 "y,base_elements_z,passes,leaves,dofs,unmet_geometry_targets,"
                 "rho_min,p_min,p_max,T_min,T_max,unshocked_nodes,unshocked_p_"
                 "relative_error,unshocked_T_relative_error,helium_mass,"
                 "analytic_helium_mass,helium_mass_relative_error,eta_material_"
                 "max,eta_pressure_max,eta_density_max,eta_compression_max,eta_"
                 "vorticity_max,eta_hg_max,eta_combined_max,eta_buffered_max\n";
      summary << std::setprecision(17) << c.problem << ",0.00000000,"
              << c.degree << ',' << mpi.size() << ',' << c.elements[0] << ','
              << c.elements[1] << ',' << c.elements[2] << ','
              << initialized.passes << ',' << final.forest().numGlobalLeaves()
              << ',' << final.forest().numGlobalLeaves() * ref.numNodes() * 7
              << ',' << under << ',' << rhoMin << ',' << pMin << ',' << pMax
              << ',' << tMin << ',' << tMax << ',' << unshockedNodes << ',';
      if (unshockedNodes)
        summary << unshockedP;
      summary << ',';
      if (unshockedNodes)
        summary << unshockedT;
      summary << ',' << initialized.baselineIntegral(5) << ',';
      if (heliumReference > 0)
        summary << heliumReference;
      summary << ',';
      if (heliumReference > 0)
        summary << (initialized.baselineIntegral(5) - heliumReference) /
                       heliumReference;
      for (int i = 0; i < 8; ++i)
        summary << ',' << maxima(i);
      summary << '\n';
    });
    if (mpi.isRoot()) {
      std::cout << "Initial AMR settled: passes = " << initialized.passes
                << ", leaves = " << final.forest().numGlobalLeaves()
                << ", dofs = "
                << final.forest().numGlobalLeaves() * ref.numNodes() * 7
                << ", underresolved_geometry = " << under << "\nLevel counts :";
      for (std::size_t l = 0; l < levels.size(); ++l)
        std::cout << ' ' << l << ':' << levels[l];
      std::cout << "\nrho_min = " << rhoMin << ", p_range = [" << pMin << ','
                << pMax << "], T_range = [" << tMin << ',' << tMax
                << "], unshocked_nodes = " << unshockedNodes
                << ", unshocked_p_relative_error = ";
      if (unshockedNodes)
        std::cout << unshockedP;
      std::cout << ", unshocked_T_relative_error = ";
      if (unshockedNodes)
        std::cout << unshockedT;
      std::cout << "\nBaseline helium mass = "
                << initialized.baselineIntegral(5) << '\n';
      std::cout << "Completed initialization at time = 0.00000000, wall_time = "
                << std::fixed << std::setprecision(3) << seconds
                << " s\nOutput directory: " << directory << '\n';
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "rank " << mpi.rank() << ": " << e.what() << '\n';
    return 1;
  }
}
