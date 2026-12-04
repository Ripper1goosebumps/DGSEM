#include "adaptive_pullin_air_helium_implosion_3d.hpp"
#include <chrono>
#include <iostream>
#include <map>

namespace {
using namespace dgsem;
namespace model = dgsem::examples::adaptive_pullin;
namespace physical = dgsem::examples::pullin_implosion;
struct Config {
  physical::Parameters physical;
  std::array<int, 3> base{{8, 8, 8}};
  int degree = 3, levels = 2, geometryBuffer = 1, coarseningDelay = 2,
      logInterval = 50, maxSteps = 1000000;
  int polar = 128, azimuthal = 256, rayPoints = 513;
  double cfl = .08, cflV = .1, repair = 1e-7, motion = .5, interval = 0,
         csvInterval = .000001, vtkInterval = .00001;
  bool initialRefine = true, repartition = true, vtk = true, vtkInitial = true,
       vtkSnapshots = true, fullFV = false, initialOnly = false,
       amrDiagnostics = false;
  std::string
      path = "dynamic",
      output =
          "docs/results/3d/navier_stokes/pullin_air_helium_implosion_amr_mpi";
  ShockBubbleAMRIndicatorConfig3D sensor;
  AdaptivePressureEquilibriumFloors3D floors;
  AdaptivePositivityRetryOptions3D retry;
  DistributedAMROptions3D adaptation;
  VtuOutputOptions3D vtkOptions;
  std::vector<double> snapshots;
  std::map<double, int> eventFlags;
  Config() {
    adaptation.maximumGlobalLeaves = 1000000;
    vtkOptions.format = VtuDataFormat3D::kAppendedRaw;
  }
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
  if (s == "true" || s == "1")
    return true;
  if (s == "false" || s == "0")
    return false;
  throw std::invalid_argument("Expected true/false");
}
std::vector<std::string> strings(const std::string& s) {
  if (s.empty() || s.front() == ',' || s.back() == ',')
    throw std::invalid_argument("Invalid list");
  std::vector<std::string> v;
  std::stringstream in(s);
  std::string a;
  while (std::getline(in, a, ','))
    v.push_back(a);
  return v;
}
Config parse(int argc, char** argv) {
  Config c;
  std::map<std::string, std::string> args;
  for (int i = 1; i < argc; ++i) {
    std::string s = argv[i];
    auto eq = s.find('=');
    if (s.rfind("--", 0) != 0 || eq == std::string::npos ||
        !args.emplace(s.substr(2, eq - 2), s.substr(eq + 1)).second)
      throw std::invalid_argument("Use each --key=value once");
  }
  for (const auto& [k, v] : args) {
    if (k == "degree")
      c.degree = integer(v);
    else if (k == "base-elements") {
      auto a = strings(v);
      if (a.size() != 3)
        throw std::invalid_argument("Three base counts required");
      for (int d = 0; d < 3; ++d)
        c.base[d] = integer(a[d]);
    } else if (k == "levels")
      c.levels = integer(v);
    else if (k == "mesh-path")
      c.path = v;
    else if (k == "initial-refine")
      c.initialRefine = boolean(v);
    else if (k == "geometry-buffer")
      c.geometryBuffer = integer(v);
    else if (k == "amr-repartition")
      c.repartition = boolean(v);
    else if (k == "amr-coarsening-delay")
      c.coarseningDelay = integer(v);
    else if (k == "amr-motion-cfl")
      c.motion = real(v);
    else if (k == "amr-time-interval")
      c.interval = real(v);
    else if (k == "amr-diagnostics")
      c.amrDiagnostics = boolean(v);
    else if (k == "amr-max-leaves" || k == "amr-max-local-leaves") {
      std::size_t n;
      auto value = std::stoull(v, &n);
      if (n != v.size() || v.front() == '-')
        throw std::invalid_argument("Invalid budget");
      if (k == "amr-max-leaves")
        c.adaptation.maximumGlobalLeaves = value;
      else
        c.adaptation.maximumLocalLeaves = value;
    } else if (k == "buffer-layers")
      c.sensor.bufferLayers = integer(v);
    else if (k == "buffer-decay")
      c.sensor.bufferDecay = real(v);
    else if (k == "material-scale")
      c.sensor.materialScale = real(v);
    else if (k == "pressure-scale")
      c.sensor.pressureScale = real(v);
    else if (k == "density-scale")
      c.sensor.densityScale = real(v);
    else if (k == "use-density")
      c.sensor.density = boolean(v);
    else if (k == "compression-scale")
      c.sensor.compressionScale = real(v);
    else if (k == "vorticity-scale")
      c.sensor.vorticityScale = real(v);
    else if (k == "hg-scale")
      c.sensor.hgScale = real(v);
    else if (k == "bubble-radius")
      c.physical.radius = real(v);
    else if (k == "shock-radius-ratio")
      c.physical.shockRatio = real(v);
    else if (k == "half-width")
      c.physical.halfWidth = real(v);
    else if (k == "background")
      c.physical.background = v;
    else if (k == "background-intervals")
      c.physical.backgroundOptions.intervals = integer(v);
    else if (k == "background-table-intervals")
      c.physical.backgroundOptions.tableIntervals = integer(v);
    else if (k == "background-time-intervals")
      c.physical.backgroundOptions.timeIntervals = integer(v);
    else if (k == "background-launch-mach")
      c.physical.backgroundOptions.launchMach = real(v);
    else if (k == "background-xi-max")
      c.physical.backgroundOptions.maximumXi = real(v);
    else if (k == "background-cfl")
      c.physical.backgroundOptions.cfl = real(v);
    else if (k == "impact-mach")
      c.physical.impactMach = real(v);
    else if (k == "pressure")
      c.physical.pressure = real(v);
    else if (k == "temperature")
      c.physical.temperature = real(v);
    else if (k == "gamma-air")
      c.physical.gammaAir = real(v);
    else if (k == "gamma-helium")
      c.physical.gammaHelium = real(v);
    else if (k == "molar-mass-air")
      c.physical.molarAir = real(v);
    else if (k == "molar-mass-helium")
      c.physical.molarHelium = real(v);
    else if (k == "transport")
      c.physical.transport = v;
    else if (k == "t-end")
      c.physical.endTime = real(v);
    else if (k == "interface-perturbation")
      c.physical.perturbation = boolean(v);
    else if (k == "perturbation-degree")
      c.physical.dominantDegree = integer(v);
    else if (k == "perturbation-amplitude")
      c.physical.relativeAmplitude = real(v);
    else if (k == "perturbation-seed")
      c.physical.seed = integer(v);
    else if (k == "interface-thickness-ratio")
      c.physical.thicknessRatio = real(v);
    else if (k == "projection-depth")
      c.physical.projectionDepth = integer(v);
    else if (k == "perturbation-normalization")
      c.physical.normalization = v;
    else if (k == "initialization") {
      if (v != "conservative-nodal")
        throw std::invalid_argument(
            "AMR requires conservative-nodal initialization; legacy-dual "
            "remains in fixed example");
    } else if (k == "initial-only")
      c.initialOnly = boolean(v);
    else if (k == "mode") {
      if (v != "hybrid" && v != "full-fv")
        throw std::invalid_argument("Mode: hybrid|full-fv");
      c.fullFV = v == "full-fv";
    } else if (k == "cfl")
      c.cfl = real(v);
    else if (k == "cfl-parabolic")
      c.cflV = real(v);
    else if (k == "species-mean-repair-tol")
      c.repair = real(v);
    else if (k == "retry-attempts")
      c.retry.maximumRetries = integer(v);
    else if (k == "retry-factor")
      c.retry.reductionFactor = real(v);
    else if (k == "minimum-dt")
      c.retry.minimumDt = real(v);
    else if (k == "pressure-floor")
      c.floors.pressure = real(v);
    else if (k == "density-floor")
      c.floors.density = real(v);
    else if (k == "theta-floor")
      c.floors.theta = real(v);
    else if (k == "log-interval")
      c.logInterval = integer(v);
    else if (k == "max-steps")
      c.maxSteps = integer(v);
    else if (k == "angular-polar")
      c.polar = integer(v);
    else if (k == "angular-azimuthal")
      c.azimuthal = integer(v);
    else if (k == "ray-points")
      c.rayPoints = integer(v);
    else if (k == "csv-interval")
      c.csvInterval = real(v);
    else if (k == "vtk-interval")
      c.vtkInterval = real(v);
    else if (k == "vtk")
      c.vtk = boolean(v);
    else if (k == "vtk-initial")
      c.vtkInitial = boolean(v);
    else if (k == "vtk-snapshots")
      c.vtkSnapshots = boolean(v);
    else if (k == "vtk-subcells")
      c.vtkOptions.subcellsPerDirection = integer(v);
    else if (k == "vtk-format") {
      if (v != "ascii" && v != "binary")
        throw std::invalid_argument("VTK: ascii|binary");
      c.vtkOptions.format = v == "ascii" ? VtuDataFormat3D::kAscii
                                         : VtuDataFormat3D::kAppendedRaw;
    } else if (k == "vtk-compression") {
      if (v != "none" && v != "zlib")
        throw std::invalid_argument("Compression: none|zlib");
      c.vtkOptions.compression =
          v == "zlib" ? VtuCompression3D::kZlib : VtuCompression3D::kNone;
    } else if (k == "vtk-variables")
      c.vtkOptions.selectedVariables = strings(v);
    else if (k == "output-dir")
      c.output = v;
    else
      throw std::invalid_argument("Unknown Pullin AMR option: --" + k);
  }
  if (c.initialOnly)
    c.physical.endTime = 0;
  c.physical.validate();
  c.sensor.validate();
  if (c.degree < 1 || c.degree > 6 || c.levels < 0 || c.levels > 6 ||
      c.geometryBuffer < 0 || c.geometryBuffer > 8 || c.coarseningDelay < 1 ||
      c.motion <= 0 || c.motion > 1 || c.interval < 0 || c.cfl <= 0 ||
      c.cfl > 1 || c.cflV <= 0 || c.cflV > 1 || c.repair < 0 ||
      c.repair > 1e-3 || c.maxSteps < 1 || c.logInterval < 0 ||
      c.retry.maximumRetries < 0 || c.retry.reductionFactor <= 0 ||
      c.retry.reductionFactor >= 1 || c.retry.minimumDt <= 0 ||
      c.floors.pressure <= 0 || c.floors.density <= 0 || c.floors.theta <= 0 ||
      c.polar < 2 || c.polar > 512 || c.azimuthal < 4 || c.azimuthal > 1024 ||
      c.rayPoints < 17 || c.rayPoints > 16385 || c.csvInterval < 0 ||
      c.vtkInterval < 0 || c.vtkOptions.subcellsPerDirection < 0 ||
      c.vtkOptions.subcellsPerDirection > 64 || c.output.empty() ||
      (c.path != "dynamic" && c.path != "fixed" && c.path != "uniform"))
    throw std::invalid_argument("Invalid Pullin AMR setting");
  std::uint64_t roots = 1;
  for (int n : c.base) {
    if (n < 1 || n > 128)
      throw std::invalid_argument("Base counts: 1..128");
    roots *= n;
  }
  if (c.adaptation.maximumGlobalLeaves &&
      roots * (c.path == "uniform" ? (1ULL << (3 * c.levels)) : 1ULL) >
          c.adaptation.maximumGlobalLeaves)
    throw std::invalid_argument("Initial leaf budget exceeded");
  if (c.vtkOptions.compression == VtuCompression3D::kZlib &&
      (c.vtkOptions.format != VtuDataFormat3D::kAppendedRaw ||
       !vtuZlibCompressionAvailable3D()))
    throw std::invalid_argument("Zlib needs supported binary VTK build");
  const double tol = 64 * std::numeric_limits<double>::epsilon() *
                     std::max(c.physical.endTime, 1e-12);
  auto event = [&](double t, int flag) {
    auto it = c.eventFlags.lower_bound(t - tol);
    if (it != c.eventFlags.end() && std::abs(it->first - t) <= tol)
      it->second |= flag;
    else
      c.eventFlags[t] |= flag;
  };
  for (auto setting : std::array<std::pair<double, int>, 2>{
           {{c.csvInterval, 1}, {c.vtkInterval, 2}}})
    if (setting.first > 0) {
      if (c.physical.endTime / setting.first > 10000)
        throw std::invalid_argument("Too many output events");
      for (int i = 1; i * setting.first < c.physical.endTime - tol; ++i)
        event(i * setting.first, setting.second);
    }
  for (const auto& e : c.eventFlags)
    c.snapshots.push_back(e.first);
  c.adaptation.minimumLevel = 0;
  c.adaptation.maximumLevel = c.levels;
  c.adaptation.repartition = c.repartition;
  c.adaptation.floors = c.floors;
  return c;
}
void optional(std::ostream& out, double v) {
  if (std::isfinite(v))
    out << v;
}
constexpr std::array<const char*, 6> conserved{{"momentum_x", "momentum_y",
                                                "momentum_z", "energy",
                                                "mass_air", "mass_helium"}};
} // namespace
int main(int argc, char** argv) {
  using namespace dgsem;
  MPIEnvironment mpi(argc, argv);
  const auto comm = mpi.communicator();
  try {
    for (int i = 1; i < argc; ++i)
      if (std::string(argv[i]) == "--help") {
        if (mpi.isRoot())
          std::cout
              << "Pullin air-helium implosion AMR MPI (independently generated "
                 "background, Cartesian equations)\n"
                 "--degree=3 --base-elements=8,8,8 --levels=2 "
                 "--mesh-path=dynamic|fixed|uniform\n"
                 "--background=ponchaut|chisnell "
                 "--transport=chapman-enskog|inviscid --t-end=0.00004\n"
                 "--interface-perturbation=true --perturbation-degree=40 "
                 "--perturbation-amplitude=0.03 --perturbation-seed=42\n"
                 "--perturbation-normalization=unit-power|legacy-integral "
                 "--interface-thickness-ratio=0.002 --projection-depth=3 "
                 "--initial-only=false\n"
                 "--background-intervals=2048 --background-table-intervals=512 "
                 "--background-time-intervals=128\n"
                 "--background-launch-mach=1.005 --background-xi-max=32 "
                 "--background-cfl=0.3\n"
                 "--bubble-radius=0.0254 --half-width=0.0508 "
                 "--shock-radius-ratio=1.1 --impact-mach=1.222\n"
                 "--pressure=101300 --temperature=293 --gamma-air=1.4 "
                 "--gamma-helium=1.6666666666666667\n"
                 "--molar-mass-air=28.967 --molar-mass-helium=4.003 "
                 "--mode=hybrid|full-fv\n"
                 "--initial-refine=true --geometry-buffer=1 "
                 "--amr-repartition=true --amr-motion-cfl=0.5 "
                 "--amr-time-interval=0\n"
                 "--amr-coarsening-delay=2 --amr-max-leaves=1000000 "
                 "--amr-max-local-leaves=0 --amr-diagnostics=false\n"
                 "--material-scale=0.1 --pressure-scale=0.1 "
                 "--density-scale=0.2 --use-density=false\n"
                 "--compression-scale=0.1 --vorticity-scale=0.1 "
                 "--hg-scale=0.25 --buffer-layers=1 --buffer-decay=0.5\n"
                 "--cfl=0.08 --cfl-parabolic=0.1 "
                 "--species-mean-repair-tol=0.0000001 --retry-attempts=8 "
                 "--retry-factor=0.5 --minimum-dt=0.00000000000001\n"
                 "--log-interval=50 --max-steps=1000000 --angular-polar=128 "
                 "--angular-azimuthal=256 --ray-points=513\n"
                 "--csv-interval=0.000001 --vtk-interval=0.00001 --vtk=true "
                 "--vtk-initial=true --vtk-snapshots=true\n"
                 "--vtk-format=binary|ascii --vtk-compression=none|zlib "
                 "--vtk-subcells=0 --vtk-variables=names,... "
                 "--output-dir=path\n";
        return 0;
      }
    Config c;
    adaptiveMPICollectiveTry3D(comm, "Pullin AMR options",
                               [&] { c = parse(argc, argv); });
    const auto started = std::chrono::steady_clock::now();
    auto wall = [&] {
      return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                           started)
          .count();
    };
    // Prepare exactly this run's full time window; no data files from old runs.
    auto background = physical::prepareBackgroundWithMPI(c.physical, mpi);
    std::shared_ptr<physical::Problem> problem;
    adaptiveMPICollectiveTry3D(comm, "Pullin AMR physics", [&] {
      problem = std::make_shared<physical::Problem>(c.physical, background);
    });
    const auto& p = c.physical;
    const bool viscous = p.transport != "inviscid";
    OrthonormalLegendre3D ref(c.degree);
    CartesianHexMesh3D roots(-p.halfWidth, p.halfWidth, -p.halfWidth,
                             p.halfWidth, -p.halfWidth, p.halfWidth, c.base[0],
                             c.base[1], c.base[2], ref);
    auto setup = model::discretization(ref, roots, problem, c.fullFV);
    auto forest = discoverDistributedOctForest3D(
        roots.topology(),
        uniformDistributedLeaves3D(roots.numElements(),
                                   c.path == "uniform" ? c.levels : 0, comm),
        comm);
    auto op = std::make_unique<DistributedAdaptiveDGSpatialOperator3D>(
        ref, roots, std::move(forest), setup.recipe.equation, setup.flux,
        setup.boundary, setup.recipe.volume, SourceTermFunction3D{}, comm);
    ShockBubbleInitialSamplingAudit3D audit;
    auto seed = model::sampleInitial(*op, *problem, &audit);
    op.reset();
    DistributedAdaptiveRuntime3D runtime(setup.recipe, std::move(seed), comm);
    DistributedAdaptivePressureEquilibriumPositivityHook3D positive(c.floors,
                                                                    c.repair);
    const std::filesystem::path directory = c.output;
    std::ofstream history, amrHistory, initialHistory, manifest;
    auto description = [&] {
      std::ostringstream out;
      out << std::setprecision(17)
          << "DGSEM 3D Pullin air-helium implosion adaptive MPI\n"
          << "Reference    : Lombardini, Pullin & Meiron, JFM 748 (2014), "
             "85-112; flow-inspired air/helium NS extension\n"
          << "Equation     : Cartesian seven-variable pressure equilibrium; "
             "independent theta, no explicit LES model\n"
          << "Background   : " << p.background
          << "; generated independently for the FULL run on rank 0, in-memory "
             "MPI broadcast; no old files, no exact NS reference\n"
          << "Boundary     : radial background characteristic farfield + "
             "matched BR1 on all six cube faces, evaluated at each stage time\n"
          << "Domain [m]   : [-" << p.halfWidth << "," << p.halfWidth
          << "]^3\nBubble R [m] : " << p.radius
          << "\nShock ratio  : " << p.shockRatio
          << "\nNominal impact Mach: " << p.impactMach
          << "\nInitial Mach : " << problem->initialMach()
          << "\nImpact time [s]: "
          << physical::decimal(problem->nominalImpactTime())
          << "\nPressure/T   : " << p.pressure << " / " << p.temperature
          << "\nGamma air/He : " << p.gammaAir << " / " << p.gammaHelium
          << "\nMolar air/He : " << p.molarAir << " / " << p.molarHelium
          << "\nTransport    : " << p.transport
          << "\nPerturbation : " << p.perturbation
          << ", l0=" << p.dominantDegree
          << ", amplitude=" << p.relativeAmplitude << ", seed=" << p.seed
          << ", normalization=" << p.normalization
          << ", field RMS=" << std::sqrt(problem->interface().fieldVariance())
          << "\nInterface L/R: " << p.thicknessRatio
          << "\nInitialization: conservative-nodal, bounded mole-fraction fit; "
             "projection depth="
          << p.projectionDepth << "; resample ONLY at t=0\n"
          << "Volume       : pressure-equilibrium split / "
          << (c.fullFV ? "full-fv" : "HG DG/FV")
          << "; HLLC surface/FV, first order FV; alpha max/min=1/0.001, MPI "
             "smoothing\nIntegrator   : SSPRK3, stage positivity and "
             "accepted-step AMR\nDegree       : "
          << c.degree << "\nMPI ranks    : " << mpi.size()
          << "\nBase elements: " << c.base[0] << 'x' << c.base[1] << 'x'
          << c.base[2] << "\nExtra levels : " << c.levels
          << "\nMesh path    : " << c.path << "\nNominal finest h [m]: "
          << 2 * p.halfWidth /
                 (*std::min_element(c.base.begin(), c.base.end()) *
                  (1 << c.levels))
          << "\nCells per l0 wavelength: "
          << 2 * physical::pi * p.radius / p.dominantDegree /
                 (2 * p.halfWidth /
                  (*std::min_element(c.base.begin(), c.base.end()) *
                   (1 << c.levels)))
          << "; diagnostic only, coarse defaults do not resolve l0=40\n"
          << "CFL H/V      : " << c.cfl << '/' << c.cflV
          << "\nRetry        : max retries=" << c.retry.maximumRetries
          << ", factor=" << c.retry.reductionFactor
          << ", min dt=" << physical::decimal(c.retry.minimumDt)
          << "\nMean repair  : " << c.repair
          << "\nFloors rho/p/theta: " << c.floors.density << '/'
          << c.floors.pressure << '/' << c.floors.theta
          << "\nInitial refine/geometry buffer: " << c.initialRefine << '/'
          << c.geometryBuffer
          << "\nAMR schedule : accepted characteristic travel=" << c.motion
          << ", time cap=" << physical::decimal(c.interval)
          << ", coarsening delay=" << c.coarseningDelay
          << "\nAMR controller: thresholds=0.25/1, hysteresis=0.125/0.5\n"
          << "AMR budgets global/local: " << c.adaptation.maximumGlobalLeaves
          << '/' << c.adaptation.maximumLocalLeaves
          << ", repartition=" << c.repartition
          << "\nAMR scales material/pressure/density/compression/vorticity/HG: "
          << c.sensor.materialScale << '/' << c.sensor.pressureScale << '/'
          << c.sensor.densityScale << '/' << c.sensor.compressionScale << '/'
          << c.sensor.vorticityScale << '/' << c.sensor.hgScale
          << ", density enabled=" << c.sensor.density
          << "\nAMR buffer layers/decay: " << c.sensor.bufferLayers << '/'
          << c.sensor.bufferDecay
          << ", pre/post diagnostics=" << c.amrDiagnostics
          << "\nTime span [s]: [0.0," << physical::decimal(p.endTime)
          << "]\nCSV/VTK interval [s]: " << physical::decimal(c.csvInterval)
          << '/' << physical::decimal(c.vtkInterval)
          << "\nAngular grid : " << c.polar << 'x' << c.azimuthal
          << ", radial points=" << c.rayPoints
          << "\nVTK enabled/initial/intermediate: " << c.vtk << '/'
          << c.vtkInitial << '/' << c.vtkSnapshots
          << ", format=" << vtuDataFormatName3D(c.vtkOptions.format)
          << ", compression=" << vtuCompressionName3D(c.vtkOptions.compression)
          << ", subcells=" << c.vtkOptions.subcellsPerDirection
          << "\nConservation : accepted SSPRK3 stage flux budgets for six "
             "conservative variables; theta transfer diagnostic "
             "only\nInterface    : actual leaf-local DG Y_He=0.5 roots; "
             "outermost root, not a resolved folded surface\nWave proxies : 26 "
             "convex-interpolated radial profiles; temporal secants, not exact "
             "shock tracking\nNo convergence decision, restart or old "
             "reference data\n";
      if (p.background == "ponchaut")
        out << "Preparation intervals/table/time: "
            << p.backgroundOptions.intervals << '/'
            << p.backgroundOptions.tableIntervals << '/'
            << p.backgroundOptions.timeIntervals
            << ", launch Mach=" << p.backgroundOptions.launchMach
            << ", xi max=" << p.backgroundOptions.maximumXi
            << ", CFL=" << p.backgroundOptions.cfl
            << ", steps=" << problem->finiteBackground().preparationSteps()
            << ", frames=" << problem->finiteBackground().frameCount() << "\n";
      else
        out << "Chisnell legacy weak-shock thermodynamics remain unvalidated; "
               "focus time="
            << physical::decimal(problem->focusTime()) << "\n";
      out << "Log interval/max steps: " << c.logInterval << '/' << c.maxSteps
          << "; initial only=" << c.initialOnly << "\nVTK variables: ";
      if (c.vtkOptions.selectedVariables.empty())
        out << "all";
      for (const auto& name : c.vtkOptions.selectedVariables)
        out << name << ' ';
      out << '\n';
      return out.str();
    };
    adaptiveMPICollectiveTry3D(comm, "Pullin AMR output setup", [&] {
      if (!mpi.isRoot())
        return;
      std::filesystem::create_directories(directory);
      for (auto* s : {&history, &amrHistory, &initialHistory, &manifest})
        s->exceptions(std::ios::failbit | std::ios::badbit);
      history.open(directory /
                   "pullin_air_helium_implosion_amr_3d_mpi_history.csv");
      amrHistory.open(directory / "amr_history.csv");
      initialHistory.open(directory / "initial_amr_history.csv");
      manifest.open(directory / "pullin_samples.csv");
      std::ofstream parameters(directory / "run_parameters.txt");
      parameters << description();
      if (!parameters)
        throw std::runtime_error("Cannot write run parameters");
      std::cout << description();
      history
          << "sample,time,steps,degree,mpi_ranks,mesh_path,transport,"
             "background,base_elements_x,base_elements_y,base_elements_z,mesh_"
             "revision,leaf_elements,dofs,h_min,h_max,dt_hyperbolic,dt_"
             "parabolic,dt_accepted,dt_min,dt_max,rejected_attempts,background_"
             "radius,background_mach,air_compression_radius_proxy,air_valid_"
             "rays,measured_air_front_mach_secant,helium_compression_radius_"
             "proxy,helium_valid_rays,outward_compression_radius_proxy,outward_"
             "valid_rays,interface_mean_radius,interface_rms,interface_min,"
             "interface_max,interface_valid_rays,interface_valid_weight";
      for (const auto& name : physical::plotNames)
        history << ',' << name << "_min," << name << "_max";
      history << ",closure_rms,alpha_mean,active_fraction,helium_center_x,"
                 "helium_center_y,helium_center_z,helium_mole_volume,core_"
                 "pressure_mean,core_quadrature_volume,hot_x,hot_y,hot_z";
      for (const char* kind : {"integral", "change", "rate", "outward_flux",
                               "rate_balance", "cumulative_budget_error"})
        for (const char* name : conserved)
          history << ',' << kind << '_' << name;
      history
          << ",amr_events,refined_parents,coarsened_parents,balance_refined_"
             "parents,migrated_cells,transfer_change_max,positivity_limited,"
             "positivity_failed,species_mean_repaired,species_mean_compensated,"
             "species_mass_redistributed,species_mean_repair_max,species_mean_"
             "repair_relative_max,hllc_fallbacks,advance_wall_time,amr_wall_"
             "time,output_wall_time,wall_time";
      for (int l = 0; l <= c.levels; ++l)
        history << ",leaves_level_" << l;
      history << '\n';
      amrHistory << "time,event,revision,old_leaves,new_leaves,refined_parents,"
                    "coarsened_parents,balance_refined_parents,migrated_cells,"
                    "limited_refined_families,limited_coarsened_parents,"
                    "minimum_scaling,eta_max,characteristic_travel,amr_seconds";
      for (int j = 0; j < 7; ++j)
        amrHistory << ",transfer_change_q" << j;
      amrHistory << '\n';
      initialHistory
          << "pass,revision,old_leaves,new_leaves,transfer_change_max,resample_"
             "change_max,projection_mean_residual,helium_mass\n";
      manifest << "index,sample,time,stem,csv_written,vtk_written,spectrum_"
                  "written,mesh_revision,leaf_elements\n";
    });
    if (c.initialRefine && c.path != "uniform" && c.levels > 0) {
      ShockBubbleInitialAMRConfig3D options;
      options.controller = {
          0, c.levels > 1 ? c.levels - 1 : 0, c.levels, .25, 1, .125, .5};
      options.indicator = c.sensor;
      options.geometryBufferLayers = c.geometryBuffer;
      options.adaptation = c.adaptation;
      options.sampler = [&](const auto& h, auto* a) {
        return model::sampleInitial(h, *problem, a);
      };
      initializeShockBubbleAMR3D(
          runtime, roots, model::geometry(*problem, c.levels),
          [problem](const Eigen::Vector3d& x, const auto&) -> Eigen::VectorXd {
            return problem->initial(x);
          },
          [problem](const auto& b) -> Eigen::VectorXd {
            return physical::averageInitial(
                *problem, b.low, b.high, problem->parameters().projectionDepth);
          },
          options,
          [&](const auto& record) {
            audit = record.sampling;
            if (!mpi.isRoot())
              return;
            initialHistory
                << std::setprecision(17) << record.pass << ','
                << record.revision << ',' << record.adaptation.oldLeaves << ','
                << record.adaptation.newLeaves << ','
                << record.transferredIntegralChange.cwiseAbs().maxCoeff() << ','
                << record.resampledIntegralChange.cwiseAbs().maxCoeff() << ','
                << record.sampling.relativeMeanResidual << ','
                << record.sampling.targetIntegral(5) << '\n';
            initialHistory.flush();
            std::cout << "Initial AMR pass " << record.pass
                      << ", leaves = " << record.adaptation.oldLeaves << " -> "
                      << record.adaptation.newLeaves << ", mean_residual = "
                      << record.sampling.relativeMeanResidual << '\n';
          });
    }
    auto initial = runtime.state();
    positive.apply(runtime.hyperbolic(), initial);
    runtime.acceptState(std::move(initial));
    const auto baseline = runtime.hyperbolic().integral(runtime.state());
    Eigen::VectorXd boundaryIntegral = Eigen::VectorXd::Zero(7);
    auto cache = model::snapshotCache(runtime.hyperbolic(), roots);
    ThreeLevelAMRController3D controller(
        {0, c.levels > 1 ? c.levels - 1 : 0, c.levels, .25, 1, .125, .5});
    ConsecutiveAMRCoarseningDelay3D delay(c.coarseningDelay);
    double time = 0, dtH = 0, dtV = std::numeric_limits<double>::infinity(),
           dt = 0, dtMin = std::numeric_limits<double>::infinity(), dtMax = 0,
           travel = 0, lastAMR = 0;
    double advanceSeconds = 0, amrSeconds = 0, outputSeconds = 0,
           transferMax = 0, previousAir = 0, previousAirTime = 0;
    bool havePreviousAir = false;
    std::uint64_t steps = 0, rejected = 0, events = 0, refined = 0,
                  coarsened = 0, balanced = 0, migrated = 0;
    int snapshot = 0;
    std::size_t next = 0;
    const double tolerance = 64 * std::numeric_limits<double>::epsilon() *
                             std::max(p.endTime, 1e-12);
    std::vector<std::pair<double, std::string>> vtkSeries;
    std::unique_ptr<model::InterfaceRays> rays;
    std::uint64_t rayRevision = std::numeric_limits<std::uint64_t>::max();
    const double initializationSeconds = wall();
    auto report = [&](const std::string& sample, bool save,
                      bool first = false) {
      const double begin = wall();
      const auto& h = runtime.hyperbolic();
      auto a =
          model::analyze(runtime, roots, *problem, c.sensor, cache,
                         *setup.boundary, *setup.flux, viscous, time, c.levels);
      if (!rays || rayRevision != runtime.meshRevision()) {
        rays = std::make_unique<model::InterfaceRays>(h, p, c.base, c.levels,
                                                      c.polar, c.azimuthal);
        rayRevision = runtime.meshRevision();
      }
      const auto radii = rays->radii(runtime.state(), ref, comm);
      const auto shape = physical::interfaceStatistics(*rays, radii);
      const auto profiles =
          model::radialProfiles(*problem, h, runtime.state(),
                                h.computeBlendingWeights(runtime.state()),
                                c.base, c.levels, c.rayPoints);
      const auto wave = physical::waves(*problem, profiles, c.rayPoints);
      double measured = std::numeric_limits<double>::quiet_NaN();
      if (wave.airRays) {
        if (havePreviousAir && time > previousAirTime)
          measured = -(wave.airRadius - previousAir) /
                     (time - previousAirTime) /
                     std::sqrt(p.gammaAir * p.gasAir() * p.temperature);
        if (!havePreviousAir || time > previousAirTime) {
          previousAir = wave.airRadius;
          previousAirTime = time;
          havePreviousAir = true;
        }
      }
      const Eigen::VectorXd change = a.integral - baseline,
                            budget = change + boundaryIntegral,
                            rateBalance = a.rate + a.outward;
      const auto local = positive.cumulativeStatistics();
      const auto counts = amr_mpi3d::reduceVector(
          {double(local.limitedElements), double(local.failedElements),
           double(local.meanRepairedElements),
           double(local.meanCompensatedElements),
           local.redistributedSpeciesMass},
          comm);
      const auto repair = amr_mpi3d::reduceVector(
          {local.maximumMeanRepair, local.maximumRelativeMeanRepair}, comm,
          true);
      double fallbacks = mpiAllReduceSum(
          double(dynamic_cast<const PressureEquilibriumHLLCFlux3D&>(*setup.flux)
                     .fallbackCount()),
          comm);
      const auto timing = amr_mpi3d::reduceVector(
          {advanceSeconds, amrSeconds, outputSeconds, wall()}, comm, true);
      adaptiveMPICollectiveTry3D(comm, "Pullin adaptive history", [&] {
        if (!mpi.isRoot())
          return;
        std::cout << sample << ": time = " << physical::decimal(time)
                  << ", steps = " << steps
                  << ", leaves = " << h.forest().numGlobalLeaves()
                  << ", revision = " << runtime.meshRevision()
                  << std::scientific << std::setprecision(6)
                  << ", shock_background_R = "
                  << problem->backgroundRadius(time)
                  << ", interface_R = " << shape.mean
                  << ", interface_rms = " << shape.rms << ", rho_range = ["
                  << a.minimum(0) << ',' << a.maximum(0) << "], p_range = ["
                  << a.minimum(4) << ',' << a.maximum(4) << "], T_range = ["
                  << a.minimum(5) << ',' << a.maximum(5) << "], closure = "
                  << std::max(std::abs(a.minimum(11)), std::abs(a.maximum(11)))
                  << ", mass_budget = " << budget(4) + budget(5)
                  << ", energy_budget = " << budget(3)
                  << ", rejected = " << rejected << ", dt = " << dt
                  << ", wall_time = " << std::fixed << std::setprecision(3)
                  << timing[3] << " s\n"
                  << std::flush;
        history << sample << ',' << physical::decimal(time) << ','
                << std::setprecision(17) << steps << ',' << c.degree << ','
                << mpi.size() << ',' << c.path << ',' << p.transport << ','
                << p.background << ',' << c.base[0] << ',' << c.base[1] << ','
                << c.base[2] << ',' << runtime.meshRevision() << ','
                << h.forest().numGlobalLeaves() << ','
                << h.forest().numGlobalLeaves() * ref.numNodes() * 7 << ','
                << a.hmin << ',' << a.hmax << ',' << dtH << ',';
        optional(history, dtV);
        history << ',' << dt << ',';
        optional(history, dtMin);
        history << ',' << dtMax << ',' << rejected << ','
                << problem->backgroundRadius(time) << ','
                << problem->backgroundMach(time) << ',';
        optional(history, wave.airRadius);
        history << ',' << wave.airRays << ',';
        optional(history, measured);
        history << ',';
        optional(history, wave.heliumRadius);
        history << ',' << wave.heliumRays << ',';
        optional(history, wave.outwardRadius);
        history << ',' << wave.outwardRays;
        for (double v : {shape.mean, shape.rms, shape.minimum, shape.maximum}) {
          history << ',';
          optional(history, v);
        }
        history << ',' << shape.valid << ',' << shape.validWeight;
        for (int v = 0; v < physical::plotVariables; ++v)
          history << ',' << a.minimum(v) << ',' << a.maximum(v);
        history << ',' << a.closureRms << ',' << a.alphaVolumeMean << ','
                << a.active << ',' << a.center.x() << ',' << a.center.y() << ','
                << a.center.z() << ',' << a.speciesVolume << ',';
        optional(history, a.corePressure);
        history << ',' << a.coreVolume << ',' << a.hot.x() << ',' << a.hot.y()
                << ',' << a.hot.z();
        for (const auto* v : std::array<const Eigen::VectorXd*, 6>{
                 {&a.integral, &change, &a.rate, &a.outward, &rateBalance,
                  &budget}})
          for (int j = 0; j < 6; ++j)
            history << ',' << (*v)(j);
        history << ',' << events << ',' << refined << ',' << coarsened << ','
                << balanced << ',' << migrated << ',' << transferMax;
        for (double v : counts)
          history << ',' << v;
        history << ',' << repair[0] << ',' << repair[1] << ',' << fallbacks;
        for (double v : timing)
          history << ',' << v;
        for (double v : a.levels)
          history << ',' << v;
        history << '\n';
        history.flush();
      });
      if (save) {
        const int flags = first || sample == "Final"
                              ? 3
                              : c.eventFlags.at(c.snapshots.at(next - 1));
        const bool vtkSlot = (flags & 2) != 0,
                   writeVtk =
                       c.vtk && (first ? c.vtkInitial
                                       : sample == "Final" ||
                                             (c.vtkSnapshots && vtkSlot));
        std::ostringstream name;
        if (first)
          name << "pullin_initial";
        else if (sample == "Final")
          name << "pullin_final";
        else
          name << "pullin_sample_" << std::setw(4) << std::setfill('0')
               << snapshot;
        const auto stem = name.str();
        adaptiveMPICollectiveTry3D(comm, "Pullin adaptive CSV snapshots", [&] {
          if (!mpi.isRoot())
            return;
          if (first)
            physical::writeGeometry(directory, *problem, *rays);
          physical::writeSnapshotCsv(directory, stem, time, *problem, *rays,
                                     radii, profiles, c.rayPoints, vtkSlot);
        });
        if (first)
          model::writeInitializationAudit(directory, h, *problem,
                                          runtime.state(), audit, *rays, radii);
        if (writeVtk) {
          writeDistributedAdaptiveSolutionVtu3D(
              directory / (stem + ".pvtu"), h, a.fields, model::names(), time,
              runtime.meshRevision(), c.vtkOptions);
          vtkSeries.emplace_back(time, stem + ".pvtu");
        }
        adaptiveMPICollectiveTry3D(comm, "Pullin adaptive manifest", [&] {
          if (!mpi.isRoot())
            return;
          manifest << snapshot << ',' << sample << ','
                   << physical::decimal(time) << ',' << stem << ",1,"
                   << writeVtk << ',' << vtkSlot << ','
                   << runtime.meshRevision() << ','
                   << h.forest().numGlobalLeaves() << '\n';
          manifest.flush();
          if (c.vtk) {
            std::ofstream out(directory / "pullin.pvd");
            out << "<VTKFile type=\"Collection\" version=\"0.1\" "
                   "byte_order=\"LittleEndian\"><Collection>\n";
            for (const auto& e : vtkSeries)
              out << "<DataSet timestep=\"" << physical::decimal(e.first)
                  << "\" file=\"" << e.second << "\"/>\n";
            out << "</Collection></VTKFile>\n";
            if (!out)
              throw std::runtime_error("Cannot write Pullin PVD");
          }
        });
        ++snapshot;
      }
      outputSeconds += wall() - begin;
    };
    report("Initial", true, true);
    while (time < p.endTime - tolerance) {
      if (steps >= std::uint64_t(c.maxSteps))
        throw std::runtime_error(
            "Maximum accepted steps reached before final time");
      const double stepStart = wall();
      const auto& h = runtime.hyperbolic();
      dtH = h.estimateHyperbolicDt(runtime.state(), c.cfl);
      dtV = viscous ? runtime.parabolic()->estimateParabolicDt(runtime.state(),
                                                               c.cflV)
                    : std::numeric_limits<double>::infinity();
      const double waveTime =
          c.path == "dynamic" ? model::crossingTime(h, runtime.state(), cache,
                                                    problem->equation())
                              : std::numeric_limits<double>::infinity();
      const double adaptationTarget =
          c.path == "dynamic"
              ? std::min(time + std::max(0., c.motion - travel) * waveTime,
                         c.interval > 0
                             ? lastAMR + c.interval
                             : std::numeric_limits<double>::infinity())
              : std::numeric_limits<double>::infinity();
      const double target = std::min(
          {p.endTime, next < c.snapshots.size() ? c.snapshots[next] : p.endTime,
           adaptationTarget});
      const double requested = std::min({dtH, dtV, target - time});
      auto accepted = model::advance(runtime, runtime.state(), time, requested,
                                     viscous, positive, cache, *setup.boundary,
                                     *setup.flux, c.retry);
      dt = accepted.dt;
      rejected += accepted.rejected;
      boundaryIntegral += accepted.boundary;
      runtime.acceptState(std::move(accepted.state));
      time += dt;
      if (std::abs(time - target) <= tolerance)
        time = target;
      ++steps;
      dtMin = std::min(dtMin, dt);
      dtMax = std::max(dtMax, dt);
      if (c.path == "dynamic")
        travel += dt / waveTime;
      advanceSeconds += wall() - stepStart;
      if (c.path == "dynamic" && time < p.endTime - tolerance &&
          (std::abs(time - adaptationTarget) <= tolerance ||
           travel >= c.motion - 128 * std::numeric_limits<double>::epsilon())) {
        if (c.amrDiagnostics)
          report("PreAdapt", false);
        const double begin = wall();
        const auto indicators = computeShockBubbleAMRIndicators3D(
            runtime.hyperbolic(), roots.topology(), runtime.state(), c.sensor);
        std::vector<AMRDecision3D> decisions;
        adaptiveMPICollectiveTry3D(comm, "Pullin AMR controller", [&] {
          decisions =
              delay.filter(runtime.state().layout(),
                           controller.decisions(runtime.state().layout(),
                                                indicators.buffered));
        });
        const double eta = mpiAllReduceMax(
            indicators.buffered.size() ? indicators.buffered.maxCoeff() : 0,
            comm);
        const auto before = runtime.hyperbolic().integral(runtime.state());
        auto stats = runtime.adapt(decisions, c.adaptation);
        delay.redistribute(runtime.state().layout(), comm);
        const Eigen::VectorXd delta =
            runtime.hyperbolic().integral(runtime.state()) - before;
        if (stats.meshChanged() || stats.migratedCells)
          cache = model::snapshotCache(runtime.hyperbolic(), roots);
        transferMax = std::max(transferMax, delta.cwiseAbs().maxCoeff());
        ++events;
        refined += stats.requestedRefinedParents;
        coarsened += stats.coarsenedParents;
        balanced += stats.balanceRefinedParents;
        migrated += stats.migratedCells;
        const double elapsed = mpiAllReduceMax(wall() - begin, comm);
        amrSeconds += wall() - begin;
        adaptiveMPICollectiveTry3D(comm, "Pullin AMR event output", [&] {
          if (!mpi.isRoot())
            return;
          amrHistory << physical::decimal(time) << ',' << events << ','
                     << runtime.meshRevision() << ',' << stats.oldLeaves << ','
                     << stats.newLeaves << ',' << stats.requestedRefinedParents
                     << ',' << stats.coarsenedParents << ','
                     << stats.balanceRefinedParents << ','
                     << stats.migratedCells << ','
                     << stats.limitedRefinedFamilies << ','
                     << stats.limitedCoarsenedParents << ','
                     << std::setprecision(17) << stats.minimumScaling << ','
                     << eta << ',' << travel << ',' << elapsed;
          for (int j = 0; j < 7; ++j)
            amrHistory << ',' << delta(j);
          amrHistory << '\n';
          amrHistory.flush();
          if (stats.meshChanged() || stats.migratedCells)
            std::cout << "AMR: time = " << physical::decimal(time)
                      << ", leaves = " << stats.oldLeaves << " -> "
                      << stats.newLeaves
                      << ", refine/coarsen = " << stats.requestedRefinedParents
                      << '/' << stats.coarsenedParents
                      << ", migrated = " << stats.migratedCells
                      << ", revision = " << runtime.meshRevision() << '\n';
        });
        lastAMR = time;
        travel = 0;
        if (c.amrDiagnostics)
          report("PostAdapt", false);
      }
      if (next < c.snapshots.size() &&
          std::abs(time - c.snapshots[next]) <= tolerance) {
        ++next;
        report("Snapshot", true);
      } else if (c.logInterval && steps % c.logInterval == 0 &&
                 time < p.endTime - tolerance)
        report("Progress", false);
    }
    if (p.endTime > 0)
      report("Final", true);
    const auto timing =
        amr_mpi3d::reduceVector({initializationSeconds, advanceSeconds,
                                 amrSeconds, outputSeconds, wall()},
                                comm, true);
    adaptiveMPICollectiveTry3D(comm, "Pullin AMR final timing", [&] {
      if (!mpi.isRoot())
        return;
      std::ofstream out(directory / "timing_summary.csv");
      out << "initialization_seconds,advance_seconds,amr_seconds,output_"
             "seconds,total_seconds\n"
          << std::setprecision(17);
      for (std::size_t i = 0; i < timing.size(); ++i) {
        if (i)
          out << ',';
        out << timing[i];
      }
      out << '\n';
      if (!out)
        throw std::runtime_error("Cannot write timing summary");
    });
    if (mpi.isRoot())
      std::cout << "Completed Pullin implosion AMR at time = "
                << physical::decimal(time) << ", steps = " << steps
                << ", rejected = " << rejected << ", AMR events = " << events
                << "\nHistory: "
                << directory /
                       "pullin_air_helium_implosion_amr_3d_mpi_history.csv"
                << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "rank " << mpi.rank() << ": " << error.what() << '\n';
    return 1;
  }
}
