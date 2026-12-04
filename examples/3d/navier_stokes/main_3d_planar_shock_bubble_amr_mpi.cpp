#include "adaptive_planar_shock_bubble_3d.hpp"
#include <chrono>
#include <iostream>
#include <map>

namespace {
using namespace dgsem;
namespace model = dgsem::examples::adaptive_planar_bubble;
namespace physical = dgsem::examples::planar_shock_bubble;
struct Config {
  physical::Parameters physical;
  physical::Scheme scheme;
  std::array<int, 3> base{{16, 8, 8}};
  int degree = 3, levels = 2, geometryBuffer = 1, coarseningDelay = 2,
      logInterval = 100, maxSteps = 1000000;
  int linePoints = 2001, sliceNx = 257, sliceNr = 129;
  double end = 0, tauEnd = 25, cfl = .08, cflV = .1, repair = 1e-7, motion = .5,
         interval = 0;
  bool initialRefine = true, repartition = true, vtk = true, vtkInitial = true,
       vtkSnapshots = false, profiles = true, slices = true,
       amrDiagnostics = false;
  std::string path = "dynamic",
              output =
                  "docs/results/3d/navier_stokes/planar_shock_bubble_amr_mpi";
  std::vector<double> snapshots;
  ShockBubbleAMRIndicatorConfig3D sensor;
  AdaptivePressureEquilibriumFloors3D floors;
  AdaptivePositivityRetryOptions3D retry;
  DistributedAMROptions3D adaptation;
  VtuOutputOptions3D vtkOptions;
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
  throw std::invalid_argument("Expected true/false or 1/0");
}
std::vector<std::string> strings(const std::string& s) {
  if (s == "none")
    return {};
  if (s.empty() || s.front() == ',' || s.back() == ',')
    throw std::invalid_argument("Invalid list");
  std::vector<std::string> r;
  std::stringstream in(s);
  std::string v;
  while (std::getline(in, v, ','))
    r.push_back(v);
  return r;
}
std::vector<double> numbers(const std::string& s) {
  std::vector<double> r;
  for (const auto& v : strings(s))
    r.push_back(real(v));
  return r;
}
Eigen::Vector3d vector3(const std::string& s) {
  auto a = numbers(s);
  if (a.size() != 3)
    throw std::invalid_argument("Three coordinates required");
  return {a[0], a[1], a[2]};
}
Config parse(int argc, char** argv) {
  Config c;
  std::map<std::string, std::string> args;
  for (int i = 1; i < argc; ++i) {
    std::string s = argv[i];
    auto p = s.find('=');
    if (s.rfind("--", 0) != 0 || p == std::string::npos ||
        !args.emplace(s.substr(2, p - 2), s.substr(p + 1)).second)
      throw std::invalid_argument("Use each --key=value once");
  }
  for (const auto& [k, v] : args) {
    if (k == "degree")
      c.degree = integer(v);
    else if (k == "base-elements") {
      auto n = strings(v);
      if (n.size() != 3)
        throw std::invalid_argument("Three base counts required");
      for (int d = 0; d < 3; ++d)
        c.base[d] = integer(n[d]);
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
    else if (k == "amr-max-leaves" || k == "amr-max-local-leaves") {
      std::size_t n;
      const auto value = std::stoull(v, &n);
      if (n != v.size() || v.front() == '-')
        throw std::invalid_argument("Invalid leaf budget");
      if (k == "amr-max-leaves")
        c.adaptation.maximumGlobalLeaves = value;
      else
        c.adaptation.maximumLocalLeaves = value;
    } else if (k == "amr-diagnostics")
      c.amrDiagnostics = boolean(v);
    else if (k == "buffer-layers")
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
    else if (k == "box-min")
      c.physical.minimum = vector3(v);
    else if (k == "box-max")
      c.physical.maximum = vector3(v);
    else if (k == "bubble-center")
      c.physical.center = vector3(v);
    else if (k == "bubble-radius")
      c.physical.radius = real(v);
    else if (k == "shock-position")
      c.physical.shockPosition = real(v);
    else if (k == "mach")
      c.physical.mach = real(v);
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
    else if (k == "reference-speed")
      c.physical.referenceSpeed = real(v);
    else if (k == "interface-samples")
      c.physical.interfaceSamples = integer(v);
    else if (k == "transport")
      c.physical.transport = v;
    else if (k == "boundary")
      c.physical.boundary = v;
    else if (k == "mode")
      c.scheme.mode = v;
    else if (k == "integrator") {
      if (v != "ssprk3")
        throw std::invalid_argument(
            "Adaptive planar driver supports integrator=ssprk3");
    } else if (k == "volume-form")
      c.scheme.form = v;
    else if (k == "surface-flux")
      c.scheme.surface = v;
    else if (k == "fv-flux")
      c.scheme.fv = v;
    else if (k == "alpha-max")
      c.scheme.alphaMax = real(v);
    else if (k == "alpha-min")
      c.scheme.alphaMin = real(v);
    else if (k == "alpha-smooth")
      c.scheme.smooth = boolean(v);
    else if (k == "theta-speed") {
      if (v != "arithmetic" && v != "hllc-contact")
        throw std::invalid_argument("Unknown theta speed");
      c.physical.thetaSpeed =
          v == "arithmetic"
              ? PressureEquilibriumThetaInterfaceSpeed3D::kArithmeticMean
              : PressureEquilibriumThetaInterfaceSpeed3D::kHLLCContact;
    } else if (k == "t-end")
      c.end = real(v);
    else if (k == "tau-end")
      c.tauEnd = real(v);
    else if (k == "cfl")
      c.cfl = real(v);
    else if (k == "cfl-parabolic")
      c.cflV = real(v);
    else if (k == "max-steps")
      c.maxSteps = integer(v);
    else if (k == "log-interval")
      c.logInterval = integer(v);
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
        throw std::invalid_argument("VTK format: ascii|binary");
      c.vtkOptions.format = v == "ascii" ? VtuDataFormat3D::kAscii
                                         : VtuDataFormat3D::kAppendedRaw;
    } else if (k == "vtk-compression") {
      if (v != "none" && v != "zlib")
        throw std::invalid_argument("VTK compression: none|zlib");
      c.vtkOptions.compression =
          v == "none" ? VtuCompression3D::kNone : VtuCompression3D::kZlib;
    } else if (k == "vtk-variables")
      c.vtkOptions.selectedVariables = strings(v);
    else if (k == "profiles")
      c.profiles = boolean(v);
    else if (k == "slices")
      c.slices = boolean(v);
    else if (k == "line-points")
      c.linePoints = integer(v);
    else if (k == "slice-nx")
      c.sliceNx = integer(v);
    else if (k == "slice-nr")
      c.sliceNr = integer(v);
    else if (k == "output-dir")
      c.output = v;
    else if (k == "snapshot-times" || k == "snapshot-taus") {
    } else
      throw std::invalid_argument("Unknown planar AMR option: --" + k);
  }
  c.physical.validate();
  c.scheme.validate();
  c.sensor.validate();
  physical::Problem p(c.physical);
  if (args.count("t-end") && args.count("tau-end"))
    throw std::invalid_argument("Choose t-end OR tau-end");
  if (!args.count("t-end"))
    c.end = p.physicalTime(c.tauEnd);
  if (c.degree < 1 || c.degree > 6 || c.levels < 0 || c.levels > 6 ||
      c.geometryBuffer < 0 || c.geometryBuffer > 8 || c.coarseningDelay < 1 ||
      c.motion <= 0 || c.motion > 1 || c.interval < 0 || c.end < 0 ||
      c.logInterval < 0 || c.maxSteps < 1 || c.cfl <= 0 || c.cflV <= 0 ||
      c.repair < 0 || c.retry.maximumRetries < 0 ||
      c.retry.reductionFactor <= 0 || c.retry.reductionFactor >= 1 ||
      c.retry.minimumDt <= 0 || c.floors.pressure <= 0 || c.floors.theta <= 0 ||
      c.floors.density <= 0 || c.linePoints < 2 || c.linePoints > 1000000 ||
      c.sliceNx < 2 || c.sliceNr < 2 || c.sliceNx > 10000 ||
      c.sliceNr > 10000 || c.vtkOptions.subcellsPerDirection < 0 ||
      c.vtkOptions.subcellsPerDirection > 64 || c.output.empty() ||
      (c.path != "dynamic" && c.path != "fixed" && c.path != "uniform"))
    throw std::invalid_argument("Invalid planar AMR options");
  std::uint64_t roots = 1;
  for (int n : c.base) {
    if (n < 1 || n > 128)
      throw std::invalid_argument("Base counts 1..128");
    roots *= n;
  }
  const auto initialLeaves =
      roots * (c.path == "uniform" ? (1ULL << (3 * c.levels)) : 1ULL);
  if (c.adaptation.maximumGlobalLeaves &&
      initialLeaves > c.adaptation.maximumGlobalLeaves)
    throw std::invalid_argument("Initial leaf budget exceeded");
  if (c.vtkOptions.compression == VtuCompression3D::kZlib &&
      (c.vtkOptions.format != VtuDataFormat3D::kAppendedRaw ||
       !vtuZlibCompressionAvailable3D()))
    throw std::invalid_argument("Zlib requires a supported binary VTK build");
  if (args.count("snapshot-times") && args.count("snapshot-taus"))
    throw std::invalid_argument("Choose snapshot-times OR snapshot-taus");
  const bool explicitTimes =
      args.count("snapshot-times") || args.count("snapshot-taus");
  if (args.count("snapshot-times"))
    c.snapshots = numbers(args.at("snapshot-times"));
  else {
    const auto tau = args.count("snapshot-taus")
                         ? numbers(args.at("snapshot-taus"))
                         : std::vector<double>{1.4, 2.6, 5.2, 9.9, 15, 24.9};
    for (double t : tau)
      c.snapshots.push_back(p.physicalTime(t));
  }
  if (!explicitTimes)
    c.snapshots.erase(
        std::remove_if(c.snapshots.begin(), c.snapshots.end(),
                       [&](double t) { return t <= 0 || t >= c.end; }),
        c.snapshots.end());
  std::sort(c.snapshots.begin(), c.snapshots.end());
  for (std::size_t i = 0; i < c.snapshots.size(); ++i)
    if (c.snapshots[i] <= 0 || c.snapshots[i] >= c.end ||
        (i && c.snapshots[i] == c.snapshots[i - 1]))
      throw std::invalid_argument(
          "Snapshot times must be distinct inside the time span");
  if (!c.vtk)
    c.vtkInitial = c.vtkSnapshots = false;
  c.adaptation.minimumLevel = 0;
  c.adaptation.maximumLevel = c.levels;
  c.adaptation.repartition = c.repartition;
  c.adaptation.floors = c.floors;
  return c;
}
void optional(std::ostream& out, double x) {
  if (std::isfinite(x))
    out << x;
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
              << "DGSEM planar shock-bubble dynamic AMR MPI\n"
                 "--degree=3 --base-elements=16,8,8 --levels=2 "
                 "--mesh-path=dynamic|fixed|uniform\n"
                 "--transport=inviscid|chapman-enskog "
                 "--boundary=characteristic|extrapolate\n"
                 "--mode=hybrid|dg|full-fv --volume-form=split|standard "
                 "--surface-flux=hllc|rusanov --fv-flux=hllc|rusanov\n"
                 "--t-end=seconds OR --tau-end=25 "
                 "--snapshot-taus=1.4,2.6,5.2,9.9,15,24.9 OR "
                 "--snapshot-times=seconds,...|none\n"
                 "--initial-refine=true --geometry-buffer=1 "
                 "--amr-motion-cfl=0.5 --amr-time-interval=0\n"
                 "--amr-coarsening-delay=2 --amr-repartition=true "
                 "--amr-max-leaves=1000000 --amr-max-local-leaves=0 "
                 "--amr-diagnostics=false\n"
                 "--material-scale=0.1 --pressure-scale=0.1 "
                 "--density-scale=0.2 --use-density=false "
                 "--compression-scale=0.1 --vorticity-scale=0.1 "
                 "--hg-scale=0.25\n"
                 "--buffer-layers=1 --buffer-decay=0.5 --cfl=0.08 "
                 "--cfl-parabolic=0.1 --species-mean-repair-tol=0.0000001\n"
                 "--retry-attempts=8 --retry-factor=0.5 "
                 "--minimum-dt=0.00000000000001 --max-steps=1000000 "
                 "--log-interval=100\n"
                 "--vtk=true --vtk-initial=true --vtk-snapshots=false "
                 "--vtk-format=binary|ascii --vtk-compression=none|zlib "
                 "--vtk-subcells=0 --vtk-variables=names,...\n"
                 "--profiles=true --line-points=2001 --slices=true "
                 "--slice-nx=257 --slice-nr=129 --output-dir=path\n"
                 "Physical box/bubble/gas overrides use the existing planar "
                 "example's option names. No checkpoint.\n";
        return 0;
      }
    Config c;
    adaptiveMPICollectiveTry3D(comm, "Planar AMR options",
                               [&] { c = parse(argc, argv); });
    const auto started = std::chrono::steady_clock::now();
    auto wall = [&] {
      return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                           started)
          .count();
    };
    auto problem = std::make_shared<physical::Problem>(c.physical);
    const bool viscous = c.physical.transport != "inviscid";
    const auto& p = c.physical;
    OrthonormalLegendre3D ref(c.degree);
    CartesianHexMesh3D roots(p.minimum.x(), p.maximum.x(), p.minimum.y(),
                             p.maximum.y(), p.minimum.z(), p.maximum.z(),
                             c.base[0], c.base[1], c.base[2], ref);
    auto setup = model::discretization(ref, roots, problem, c.scheme);
    auto initializers = model::initializers(problem, c.levels);
    auto forest = discoverDistributedOctForest3D(
        roots.topology(),
        uniformDistributedLeaves3D(roots.numElements(),
                                   c.path == "uniform" ? c.levels : 0, comm),
        comm);
    auto bootstrap = std::make_unique<DistributedAdaptiveDGSpatialOperator3D>(
        ref, roots, std::move(forest), setup.recipe.equation, setup.flux,
        setup.boundary, setup.recipe.volume, SourceTermFunction3D{}, comm);
    ShockBubbleInitialSamplingAudit3D audit;
    auto seed = sampleShockBubbleInitial3D(*bootstrap, initializers.point,
                                           initializers.mean, &audit);
    bootstrap.reset();
    DistributedAdaptiveRuntime3D runtime(setup.recipe, std::move(seed), comm);
    DistributedAdaptivePressureEquilibriumPositivityHook3D positive(c.floors,
                                                                    c.repair);
    const std::filesystem::path directory = c.output;
    std::ofstream history, amrHistory, initialHistory, manifest;
    auto description = [&] {
      std::ostringstream o;
      o << std::setprecision(17)
        << "DGSEM 3D planar shock-bubble adaptive MPI\nReference    : "
           "Niederhaus et al., JFM 594 (2008), air/helium scenario\nDegree     "
           "  : "
        << c.degree << "\nMPI ranks    : " << mpi.size()
        << "\nBase elements: " << c.base[0] << 'x' << c.base[1] << 'x'
        << c.base[2] << "\nMesh path    : " << c.path
        << "\nExtra levels : " << c.levels << "\nDomain       : ("
        << p.minimum.transpose() << ") to (" << p.maximum.transpose()
        << ")\nBubble center: (" << p.center.transpose()
        << "), radius = " << p.radius
        << "\nShock        : x = " << p.shockPosition << ", Mach = " << p.mach
        << "\nAmbient      : p = " << p.pressure << ", T = " << p.temperature
        << "\nGas gamma    : " << p.gammaAir << ", " << p.gammaHelium
        << "\nMolar masses : " << p.molarAir << ", " << p.molarHelium
        << "\nTransport    : " << p.transport
        << "\nBoundary     : " << p.boundary
        << ", matched hyperbolic/BR1\nVolume       : "
        << setup.recipe.volume->name()
        << "\nSurface flux : " << setup.flux->name()
        << "\nFV flux      : " << setup.fvFlux->name()
        << "; reconstruction = first-order\nHG alpha     : max = "
        << c.scheme.alphaMax << ", min = " << c.scheme.alphaMin
        << ", smoothing = " << c.scheme.smooth << "\nTheta speed  : "
        << (p.thetaSpeed ==
                    PressureEquilibriumThetaInterfaceSpeed3D::kArithmeticMean
                ? "arithmetic"
                : "hllc-contact")
        << "\nInitial sphere samples per direction: " << p.interfaceSamples
        << "\nIntegrator   : SSPRK3, stage positivity, typed retry\nCFL H/V    "
           "  : "
        << c.cfl << '/' << c.cflV << "\nInitial AMR  : " << c.initialRefine
        << ", resample only at t=0; geometry buffer = " << c.geometryBuffer
        << "\nAMR control  : three-level "
           "max-combination, thresholds 0.25/1, coarsening hysteresis "
           "0.125/0.5\nAMR schedule : accepted characteristic travel <= "
        << c.motion
        << " cells; time interval cap = " << physical::decimal(c.interval)
        << "\nCoarsening delay: " << c.coarseningDelay
        << "\nAMR budgets  : global = " << c.adaptation.maximumGlobalLeaves
        << ", local = " << c.adaptation.maximumLocalLeaves
        << ", repartition = " << c.repartition
        << "\nAMR scales   : material = " << c.sensor.materialScale
        << ", pressure = " << c.sensor.pressureScale
        << ", density = " << c.sensor.densityScale
        << ", use density = " << c.sensor.density
        << ", compression = " << c.sensor.compressionScale
        << ", vorticity = " << c.sensor.vorticityScale
        << ", HG = " << c.sensor.hgScale
        << "\nAMR buffer   : layers = " << c.sensor.bufferLayers
        << ", decay = " << c.sensor.bufferDecay
        << "; pre/post diagnostics = " << c.amrDiagnostics
        << "\nFloors       : density = " << c.floors.density
        << ", pressure = " << c.floors.pressure
        << ", theta = " << c.floors.theta
        << "; species mean repair tolerance = " << c.repair
        << "\nRetry        : attempts = " << c.retry.maximumRetries
        << ", factor = " << c.retry.reductionFactor
        << ", minimum dt = " << physical::decimal(c.retry.minimumDt)
        << "; max steps = " << c.maxSteps
        << "\nLog interval : " << c.logInterval << "\nTime span    : [0, "
        << physical::decimal(c.end)
        << "] s; final tau = " << problem->tau(c.end) << "\nSnapshots    : ";
      for (double t : c.snapshots)
        o << physical::decimal(t) << ' ';
      o << "\nVTK          : nodal/subcell solution, "
        << vtuDataFormatName3D(c.vtkOptions.format) << ", "
        << vtuCompressionName3D(c.vtkOptions.compression)
        << ", subcells = " << c.vtkOptions.subcellsPerDirection
        << "; enabled/initial/intermediate = " << c.vtk << '/' << c.vtkInitial
        << '/' << c.vtkSnapshots << "; variables = ";
      if (c.vtkOptions.selectedVariables.empty())
        o << "all";
      for (const auto& name : c.vtkOptions.selectedVariables)
        o << name << ' ';
      o << "\nCSV sampling : profiles = " << c.profiles
        << ", line points = " << c.linePoints << "; slices = " << c.slices
        << ", nx/nr = " << c.sliceNx << '/' << c.sliceNr
        << "\nCSV          : adaptive leaf ownership; piecewise linear derived "
           "LGL fields\nConservation : accepted SSPRK3 stage boundary flux "
           "budget; theta is independent/nonconservative\n";
      return o.str();
    };
    adaptiveMPICollectiveTry3D(comm, "Planar AMR output setup", [&] {
      if (!mpi.isRoot())
        return;
      std::filesystem::create_directories(directory);
      for (auto* stream : {&history, &amrHistory, &initialHistory, &manifest})
        stream->exceptions(std::ios::badbit | std::ios::failbit);
      history.open(directory / "planar_shock_bubble_amr_3d_mpi_history.csv");
      amrHistory.open(directory / "amr_history.csv");
      initialHistory.open(directory / "initial_amr_history.csv");
      manifest.open(directory / "shock_bubble_samples.csv");
      std::ofstream parameters(directory / "run_parameters.txt");
      parameters << description();
      if (!parameters)
        throw std::runtime_error("Cannot write parameters");
      std::cout << description();
      history
          << "sample,time,time_since_impact,tau,steps,degree,mpi_ranks,base_"
             "elements_x,base_elements_y,base_elements_z,mesh_path,transport,"
             "mesh_revision,leaf_elements,dofs,h_min,h_max,dt_hyperbolic,dt_"
             "parabolic,dt_accepted,dt_min,dt_max,rejected_attempts";
      for (auto name : physical::plotNames)
        history << ',' << name << "_min," << name << "_max";
      history << ",closure_relative_rms,alpha_volume_mean,alpha_max,active_"
                 "fraction,helium_center_x,helium_center_y,helium_center_z,"
                 "helium_sigma_x,helium_sigma_y,helium_sigma_z,weighted_"
                 "species_volume,weighted_species_volume_ratio,compression_"
                 "ratio,has_XHe_half_contour";
      for (const char* kind : {"bubble_min", "bubble_max", "temperature_peak"})
        for (const char* axis : {"x", "y", "z"})
          history << ',' << kind << '_' << axis;
      for (const char* kind : {"integral", "change", "rate", "net_outward_flux",
                               "rate_balance", "cumulative_budget_error"})
        for (const char* name : conserved)
          history << ',' << kind << '_' << name;
      history
          << ",amr_events,refined_parents,coarsened_parents,balance_refined_"
             "parents,migrated_cells,transfer_change_max,positivity_limited,"
             "positivity_failed,species_mean_repaired,species_mean_compensated,"
             "species_mean_repair_max,species_mean_repair_relative_max,species_"
             "mass_redistributed,hllc_fallbacks,analytic_initial_helium_mass,"
             "initial_helium_mass_relative_error,advance_wall_time,amr_wall_"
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
      manifest
          << "index,sample,time,time_since_impact,tau,stem,vtk_written,slices_"
             "written,profile_written,mesh_revision,leaf_elements\n";
    });
    if (c.initialRefine && c.path != "uniform" && c.levels > 0) {
      ShockBubbleInitialAMRConfig3D options;
      options.controller = {
          0, c.levels > 1 ? c.levels - 1 : 0, c.levels, .25, 1, .125, .5};
      options.indicator = c.sensor;
      options.geometryBufferLayers = c.geometryBuffer;
      options.adaptation = c.adaptation;
      initializeShockBubbleAMR3D(
          runtime, roots, initializers.geometry, initializers.point,
          initializers.mean, options,
          [&](const ShockBubbleInitialAMRPass3D& record) {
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
    const double analyticHelium =
        problem->helium()(5) * problem->analyticVolume();
    auto cache = model::snapshotCache(runtime.hyperbolic(), roots);
    ThreeLevelAMRController3D controller(
        {0, c.levels > 1 ? c.levels - 1 : 0, c.levels, .25, 1, .125, .5});
    ConsecutiveAMRCoarseningDelay3D delay(c.coarseningDelay);
    double time = 0, dtH = 0, dtV = std::numeric_limits<double>::infinity(),
           dt = 0, dtMin = std::numeric_limits<double>::infinity(), dtMax = 0,
           travel = 0, lastAMR = 0;
    double advanceSeconds = 0, amrSeconds = 0, outputSeconds = 0,
           transferMax = 0, initialVolume = 0;
    std::uint64_t steps = 0, rejected = 0, events = 0, refined = 0,
                  coarsened = 0, balanced = 0, migrated = 0;
    int snapshot = 0;
    std::size_t next = 0;
    const double tolerance =
        64 * std::numeric_limits<double>::epsilon() * std::max(c.end, 1e-12);
    std::vector<std::pair<double, std::string>> vtkSeries;
    const double initializationSeconds = wall();
    if (mpi.isRoot())
      std::cout << "Starting degree " << c.degree << ", base Kx = " << c.base[0]
                << ", Ky = " << c.base[1] << ", Kz = " << c.base[2]
                << ", leaves = "
                << runtime.hyperbolic().forest().numGlobalLeaves() << '\n';
    auto report = [&](const std::string& sample, bool save,
                      bool first = false) {
      const double before = wall();
      auto a =
          model::analyze(runtime, roots, *problem, c.sensor, cache,
                         *setup.boundary, *setup.flux, viscous, time, c.levels);
      if (first)
        initialVolume = a.speciesVolume;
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
      double localFallbacks = 0;
      for (const auto* f : {setup.flux.get(), setup.fvFlux.get()})
        if (const auto* hllc =
                dynamic_cast<const PressureEquilibriumHLLCFlux3D*>(f))
          localFallbacks += hllc->fallbackCount();
      const double fallbacks = mpiAllReduceSum(localFallbacks, comm);
      const double maxAdvance = mpiAllReduceMax(advanceSeconds, comm),
                   maxAMR = mpiAllReduceMax(amrSeconds, comm),
                   maxOutput = mpiAllReduceMax(outputSeconds, comm),
                   elapsed = mpiAllReduceMax(wall(), comm);
      const auto& h = runtime.hyperbolic();
      adaptiveMPICollectiveTry3D(comm, "Planar AMR history", [&] {
        if (!mpi.isRoot())
          return;
        std::cout << sample << ": time = " << physical::decimal(time)
                  << ", tau = " << std::fixed << std::setprecision(6)
                  << problem->tau(time) << ", steps = " << steps
                  << ", leaves = " << h.forest().numGlobalLeaves()
                  << ", revision = " << runtime.meshRevision()
                  << std::scientific << ", rho_range = [" << a.minimum(0) << ','
                  << a.maximum(0) << "], p_range = [" << a.minimum(4) << ','
                  << a.maximum(4) << "], T_range = [" << a.minimum(5) << ','
                  << a.maximum(5) << "], closure = "
                  << std::max(std::abs(a.minimum(12)), std::abs(a.maximum(12)))
                  << ", He_center = [" << a.center.transpose()
                  << "], He_volume_ratio = "
                  << (initialVolume > 0 ? a.speciesVolume / initialVolume : 0)
                  << ", mass_budget = " << budget(4) + budget(5)
                  << ", energy_budget = " << budget(3)
                  << ", alpha_max = " << a.alphaMax
                  << ", rejected = " << rejected << ", dt = " << dt
                  << ", wall_time = " << std::fixed << std::setprecision(3)
                  << elapsed << " s\n"
                  << std::flush;
        history << sample << ',' << physical::decimal(time) << ','
                << physical::decimal(time - problem->impactTime()) << ','
                << std::setprecision(17) << problem->tau(time) << ',' << steps
                << ',' << c.degree << ',' << mpi.size() << ',' << c.base[0]
                << ',' << c.base[1] << ',' << c.base[2] << ',' << c.path << ','
                << p.transport << ',' << runtime.meshRevision() << ','
                << h.forest().numGlobalLeaves() << ','
                << h.forest().numGlobalLeaves() * ref.numNodes() * 7 << ','
                << a.hmin << ',' << a.hmax << ',' << dtH << ',';
        optional(history, dtV);
        history << ',' << dt << ',';
        optional(history, dtMin);
        history << ',' << dtMax << ',' << rejected;
        for (int v = 0; v < physical::kPlotVariables; ++v)
          history << ',' << a.minimum(v) << ',' << a.maximum(v);
        history << ',' << a.closureRms << ',' << a.alphaVolumeMean << ','
                << a.alphaMax << ',' << a.active;
        for (int d = 0; d < 3; ++d)
          history << ',' << a.center(d);
        for (int d = 0; d < 3; ++d)
          history << ',' << a.sigma(d);
        history << ',' << a.speciesVolume << ',';
        if (initialVolume > 0)
          history << a.speciesVolume / initialVolume;
        history << ',';
        if (a.speciesVolume > 0)
          history << initialVolume / a.speciesVolume;
        history << ',' << (a.contour > 0);
        for (int d = 0; d < 3; ++d) {
          history << ',';
          if (a.contour)
            history << a.bubbleMin(d);
        }
        for (int d = 0; d < 3; ++d) {
          history << ',';
          if (a.contour)
            history << a.bubbleMax(d);
        }
        for (int d = 0; d < 3; ++d)
          history << ',' << a.hot(d);
        for (const auto* v : std::array<const Eigen::VectorXd*, 6>{
                 {&a.integral, &change, &a.rate, &a.outward, &rateBalance,
                  &budget}})
          for (int j = 0; j < 6; ++j)
            history << ',' << (*v)(j);
        history << ',' << events << ',' << refined << ',' << coarsened << ','
                << balanced << ',' << migrated << ',' << transferMax << ','
                << counts[0] << ',' << counts[1] << ',' << counts[2] << ','
                << counts[3] << ',' << repair[0] << ',' << repair[1] << ','
                << counts[4] << ',' << fallbacks << ',' << analyticHelium << ','
                << (baseline(5) - analyticHelium) / analyticHelium << ','
                << maxAdvance << ',' << maxAMR << ',' << maxOutput << ','
                << elapsed;
        for (double n : a.levels)
          history << ',' << n;
        history << '\n';
        history.flush();
      });
      if (save) {
        std::ostringstream stem;
        if (first)
          stem << "shock_bubble_initial";
        else if (sample == "Final")
          stem << "shock_bubble_final";
        else
          stem << "shock_bubble_sample_" << std::setw(4) << std::setfill('0')
               << snapshot;
        const bool writeVtk =
            c.vtk &&
            (first ? c.vtkInitial : sample == "Final" || c.vtkSnapshots);
        if (c.profiles)
          model::sampledCSV(directory / (stem.str() + "_axis.csv"), h, a.fields,
                            *problem, c.base, c.levels, c.linePoints, 1, 0,
                            time, runtime.meshRevision());
        if (c.slices)
          for (int angle : {0, 45, 90, 135})
            model::sampledCSV(directory / (stem.str() + "_slice_" +
                                           std::to_string(angle) + ".csv"),
                              h, a.fields, *problem, c.base, c.levels,
                              c.sliceNx, c.sliceNr, angle, time,
                              runtime.meshRevision());
        if (writeVtk) {
          writeDistributedAdaptiveSolutionVtu3D(
              directory / (stem.str() + ".pvtu"), h, a.fields, model::names(),
              time, runtime.meshRevision(), c.vtkOptions);
          vtkSeries.emplace_back(time, stem.str() + ".pvtu");
        }
        adaptiveMPICollectiveTry3D(comm, "Planar AMR snapshot manifest", [&] {
          if (!mpi.isRoot())
            return;
          manifest << snapshot << ',' << sample << ','
                   << physical::decimal(time) << ','
                   << physical::decimal(time - problem->impactTime()) << ','
                   << problem->tau(time) << ',' << stem.str() << ',' << writeVtk
                   << ',' << c.slices << ',' << c.profiles << ','
                   << runtime.meshRevision() << ','
                   << h.forest().numGlobalLeaves() << '\n';
          manifest.flush();
          if (c.vtk) {
            std::ofstream collection(directory / "shock_bubble.pvd");
            collection << "<VTKFile type=\"Collection\" version=\"0.1\" "
                          "byte_order=\"LittleEndian\"><Collection>\n";
            for (const auto& point : vtkSeries)
              collection << "<DataSet timestep=\""
                         << physical::decimal(point.first) << "\" file=\""
                         << point.second << "\"/>\n";
            collection << "</Collection></VTKFile>\n";
            if (!collection)
              throw std::runtime_error("Cannot write PVD collection");
          }
        });
        ++snapshot;
      }
      outputSeconds += wall() - before;
    };
    report("Initial", true, true);
    while (time < c.end - tolerance) {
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
          {c.end, next < c.snapshots.size() ? c.snapshots[next] : c.end,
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
      if (c.path == "dynamic" && time < c.end - tolerance &&
          (std::abs(time - adaptationTarget) <= tolerance ||
           travel >= c.motion - 128 * std::numeric_limits<double>::epsilon())) {
        if (c.amrDiagnostics)
          report("PreAdapt", false);
        const double begin = wall();
        const auto indicators = computeShockBubbleAMRIndicators3D(
            runtime.hyperbolic(), roots.topology(), runtime.state(), c.sensor);
        std::vector<AMRDecision3D> decisions;
        adaptiveMPICollectiveTry3D(comm, "Planar AMR controller", [&] {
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
        adaptiveMPICollectiveTry3D(comm, "Planar AMR event output", [&] {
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
                 time < c.end - tolerance)
        report("Progress", false);
    }
    report("Final", true);
    const auto timing =
        amr_mpi3d::reduceVector({initializationSeconds, advanceSeconds,
                                 amrSeconds, outputSeconds, wall()},
                                comm, true);
    adaptiveMPICollectiveTry3D(comm, "Planar AMR final timing", [&] {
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
      std::cout << "Completed planar shock-bubble AMR at time = "
                << physical::decimal(time) << ", steps = " << steps
                << ", rejected = " << rejected << ", AMR events = " << events
                << "\nHistory: "
                << directory / "planar_shock_bubble_amr_3d_mpi_history.csv"
                << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "rank " << mpi.rank() << ": " << error.what() << '\n';
    return 1;
  }
}
