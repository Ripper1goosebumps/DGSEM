#include "dgsem2d.hpp"

#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <stdexcept>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kGamma = 1.4;
constexpr double kXLeft = 0.0;
constexpr double kXRight = 4.0;
constexpr double kYBottom = 0.0;
constexpr double kYTop = 1.0;
constexpr double kEndTime = 0.2;
constexpr double kCfl = 0.1;
constexpr int kDegree = 2;
constexpr int kNumElementsX = 40;
constexpr int kNumElementsY = 10;
constexpr int kProgressInterval = 25;

constexpr double kInitialShockFootX = 1.0 / 6.0;
constexpr double kShockAngleRadians = kPi / 3.0;
constexpr double kShockMachNumber = 10.0;
constexpr double kLimiterTvbConstant = 0.0;
constexpr double kDensityFloor = 5.0e-6;
constexpr double kPressureFloor = 5.0e-6;
constexpr double kHgAlphaMax = 0.5;
constexpr double kHgAlphaMin = 0.001;
constexpr bool kHgAlphaSmooth = true;

const dgsem::EulerPrimitiveState2D kPreShockState{1.4, 0.0, 0.0, 1.0};
const dgsem::EulerPrimitiveState2D kPostShockState{
    8.0, 8.25 * std::cos(kPi / 6.0), -8.25 * std::sin(kPi / 6.0), 116.5};

struct PrimitiveDiagnostics {
  double minDensity = std::numeric_limits<double>::infinity();
  double minPressure = std::numeric_limits<double>::infinity();
  double maxDensity = 0.0;
  double maxPressure = 0.0;
  double maxMach = 0.0;
};

struct RunConfig {
  int degree = kDegree;
  int numElementsX = kNumElementsX;
  int numElementsY = kNumElementsY;
  double cfl = kCfl;
  int progressInterval = kProgressInterval;
  std::filesystem::path outputDir = "docs/results/2d/euler/double_mach_reflection";
};

RunConfig parseArgs(int argc, char* argv[]) {
  RunConfig config;

  for (int i = 1; i < argc; ++i) {
    const std::string argument(argv[i]);
    auto requireValue = [&](const char* optionName) -> const char* {
      if (i + 1 >= argc) {
        throw std::invalid_argument(std::string("Missing value for option ") + optionName);
      }
      return argv[++i];
    };

    if (argument == "--nx") {
      config.numElementsX = std::stoi(requireValue("--nx"));
    } else if (argument == "--ny") {
      config.numElementsY = std::stoi(requireValue("--ny"));
    } else if (argument == "--degree") {
      config.degree = std::stoi(requireValue("--degree"));
    } else if (argument == "--cfl") {
      config.cfl = std::stod(requireValue("--cfl"));
    } else if (argument == "--progress-interval") {
      config.progressInterval = std::stoi(requireValue("--progress-interval"));
    } else if (argument == "--output-dir") {
      config.outputDir = requireValue("--output-dir");
    } else {
      throw std::invalid_argument("Unknown option: " + argument);
    }
  }

  if (config.degree < 0) {
    throw std::invalid_argument("--degree must be non-negative.");
  }
  if (config.numElementsX <= 0 || config.numElementsY <= 0) {
    throw std::invalid_argument("--nx and --ny must be positive.");
  }
  if (config.cfl <= 0.0) {
    throw std::invalid_argument("--cfl must be positive.");
  }
  if (config.progressInterval <= 0) {
    throw std::invalid_argument("--progress-interval must be positive.");
  }

  return config;
}

double preShockSoundSpeed() {
  return std::sqrt(kGamma * kPreShockState.pressure / kPreShockState.density);
}

double shockPositionX(double y, double timeValue) {
  const double normalShockSpeed = kShockMachNumber * preShockSoundSpeed();
  return kInitialShockFootX + y / std::tan(kShockAngleRadians) +
         normalShockSpeed * timeValue / std::sin(kShockAngleRadians);
}

bool isPostShockRegion(double x, double y, double timeValue) {
  return x <= shockPositionX(y, timeValue);
}

dgsem::EulerPrimitiveState2D doubleMachPrimitiveState(double x, double y,
                                                      double timeValue) {
  return isPostShockRegion(x, y, timeValue) ? kPostShockState : kPreShockState;
}

Eigen::Vector4d doubleMachConservativeState(const dgsem::EulerEquation2D& equation,
                                            double x, double y, double timeValue) {
  const dgsem::EulerPrimitiveState2D primitive =
      doubleMachPrimitiveState(x, y, timeValue);
  return equation.primitiveToConservative(primitive.density, primitive.velocityX,
                                          primitive.velocityY, primitive.pressure);
}

Eigen::Vector4d nodalState(const dgsem::Field2D& field, int node, int element) {
  Eigen::Vector4d state = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    state(variable) = field.var(variable)(node, element);
  }
  return state;
}

PrimitiveDiagnostics computeDiagnostics(const dgsem::EulerEquation2D& equation,
                                        const dgsem::DGSpatialOperator2D& spatial,
                                        const dgsem::Field2D& state) {
  PrimitiveDiagnostics diagnostics;

  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(state, node, element);
      const double density = equation.density(conservative);
      const double pressure = equation.pressure(conservative);
      const Eigen::Vector2d velocity = equation.velocity(conservative);
      const double soundSpeed = equation.soundSpeed(conservative);
      const double mach = velocity.norm() / soundSpeed;

      diagnostics.minDensity = std::min(diagnostics.minDensity, density);
      diagnostics.minPressure = std::min(diagnostics.minPressure, pressure);
      diagnostics.maxDensity = std::max(diagnostics.maxDensity, density);
      diagnostics.maxPressure = std::max(diagnostics.maxPressure, pressure);
      diagnostics.maxMach = std::max(diagnostics.maxMach, mach);
    }
  }

  return diagnostics;
}

void writeSolutionCsv(const std::filesystem::path& path,
                      const dgsem::EulerEquation2D& equation,
                      const dgsem::DGSpatialOperator2D& spatial,
                      const dgsem::Field2D& state,
                      const Eigen::VectorXd& hgAlpha,
                      double timeValue) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open solution CSV output file: " + path.string());
  }
  if (hgAlpha.size() != spatial.numElements()) {
    throw std::invalid_argument("HG alpha size does not match number of elements.");
  }

  out << "time,element,node,x,y,rho,u,v,p,mach,rho_exact_init,u_exact_init,"
         "v_exact_init,p_exact_init,hg_alpha\n";
  out << std::setprecision(16);

  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const double x = spatial.physicalNodesX()(node, element);
      const double y = spatial.physicalNodesY()(node, element);
      const Eigen::Vector4d conservative = nodalState(state, node, element);
      const Eigen::Vector4d primitive = equation.conservativeToPrimitive(conservative);
      const double mach =
          Eigen::Vector2d(primitive(1), primitive(2)).norm() / equation.soundSpeed(conservative);
      const dgsem::EulerPrimitiveState2D initialPrimitive =
          doubleMachPrimitiveState(x, y, 0.0);

      out << timeValue << ',' << element << ',' << node << ',' << x << ',' << y << ','
          << primitive(0) << ',' << primitive(1) << ',' << primitive(2) << ','
          << primitive(3) << ',' << mach << ',' << initialPrimitive.density << ','
          << initialPrimitive.velocityX << ',' << initialPrimitive.velocityY << ','
          << initialPrimitive.pressure << ',' << hgAlpha(element) << '\n';
    }
  }
}

void writeMetadataCsv(const std::filesystem::path& path,
                      const RunConfig& config,
                      const dgsem::OrthonormalLegendre2D& reference,
                      int numSteps, double minDt, double maxDt,
                      const PrimitiveDiagnostics& diagnostics,
                      const dgsem::HennemannGassnerIndicatorStats2D& hgStats) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open metadata CSV output file: " + path.string());
  }

  out << std::setprecision(16);
  out << "degree,num_elements_x,num_elements_y,x_left,x_right,y_bottom,y_top,"
         "gamma,end_time,cfl,shock_mach_number,shock_angle_radians,"
         "initial_shock_foot_x,tvb_constant,density_floor,pressure_floor,"
         "num_steps,min_dt,max_dt,cond_v,min_density,min_pressure,max_density,"
         "max_pressure,max_mach,hg_alpha_max_param,hg_alpha_min_param,"
         "hg_alpha_smooth,hg_active_elements,hg_min_alpha,hg_mean_alpha,"
         "hg_max_alpha\n";
  out << config.degree << ',' << config.numElementsX << ',' << config.numElementsY << ','
      << kXLeft << ',' << kXRight << ',' << kYBottom << ',' << kYTop << ',' << kGamma
      << ',' << kEndTime << ',' << config.cfl << ',' << kShockMachNumber << ','
      << kShockAngleRadians << ',' << kInitialShockFootX << ','
      << kLimiterTvbConstant << ',' << kDensityFloor << ',' << kPressureFloor << ','
      << numSteps << ',' << minDt << ',' << maxDt << ','
      << reference.vandermondeConditionNumber() << ',' << diagnostics.minDensity << ','
      << diagnostics.minPressure << ',' << diagnostics.maxDensity << ','
      << diagnostics.maxPressure << ',' << diagnostics.maxMach << ','
      << kHgAlphaMax << ',' << kHgAlphaMin << ','
      << (kHgAlphaSmooth ? 1 : 0) << ',' << hgStats.activeElements << ','
      << hgStats.minAlpha << ',' << hgStats.meanAlpha << ','
      << hgStats.maxAlpha << '\n';
}

}  // namespace

int main(int argc, char* argv[]) {
  const RunConfig config = parseArgs(argc, argv);
  const dgsem::OrthonormalLegendre2D reference(config.degree);
  auto mesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      kXLeft, kXRight, kYBottom, kYTop, config.numElementsX, config.numElementsY,
      reference);
  auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto rightBoundary = std::make_shared<dgsem::SupersonicOutflowEulerBoundary2D>();
  auto wallBoundary = std::make_shared<dgsem::SlipWallEulerBoundary2D>();
  auto doubleMachBoundary = std::make_shared<dgsem::DoubleMachReflectionBoundary2D>(
      kPreShockState, kPostShockState, kInitialShockFootX, kShockAngleRadians,
      kShockMachNumber, rightBoundary, wallBoundary);
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  boundary->registerBoundary("left", doubleMachBoundary)
      .registerBoundary("right", doubleMachBoundary)
      .registerBoundary("bottom", doubleMachBoundary)
      .registerBoundary("top", doubleMachBoundary);
  auto volumeFlux = std::make_shared<dgsem::EulerRanochaFlux2D>();
  const dgsem::HennemannGassnerShockIndicator2D shockIndicator(
      kHgAlphaMax, kHgAlphaMin, kHgAlphaSmooth,
      dgsem::HennemannGassnerVariable2D::kDensityPressure);
  auto highOrderVolumeIntegral =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(volumeFlux);
  auto volumeIntegral =
      std::make_shared<dgsem::VolumeIntegralShockCapturingHG2D>(
          shockIndicator, highOrderVolumeIntegral, surfaceFlux);

  dgsem::DGSpatialOperator2D spatial(reference, mesh, equation, surfaceFlux,
                                     boundary, volumeIntegral);

  auto integrator = std::make_shared<dgsem::SSPRK3Integrator2D>();
  auto stageHook = std::make_shared<dgsem::SequentialHyperbolicStageHook2D>(
      std::vector<std::shared_ptr<dgsem::HyperbolicStageHook2D>>{
          std::make_shared<dgsem::TVBMinmodLimiter2D>(kLimiterTvbConstant),
          std::make_shared<dgsem::EulerPositivityPreservingHook2D>(kDensityFloor,
                                                                   kPressureFloor)});
  dgsem::DGSolver2D solver(spatial, integrator, stageHook);

  dgsem::Field2D state = spatial.sample(
      [&](double x, double y) { return doubleMachConservativeState(*equation, x, y, 0.0); });

  double timeValue = 0.0;
  int step = 0;
  double minDt = std::numeric_limits<double>::infinity();
  double maxDt = 0.0;

  while (timeValue < kEndTime) {
    const double dtEstimate = solver.estimateHyperbolicDt(state, config.cfl);
    const double dt = std::min(dtEstimate, kEndTime - timeValue);
    solver.advanceOneStepHyperbolic(state, timeValue, dt);
    timeValue += dt;
    ++step;
    minDt = std::min(minDt, dt);
    maxDt = std::max(maxDt, dt);

    if (step % config.progressInterval == 0 || timeValue >= kEndTime) {
      const PrimitiveDiagnostics diagnostics = computeDiagnostics(*equation, spatial, state);
      const dgsem::HennemannGassnerIndicatorStats2D hgStats =
          shockIndicator.summarize(
              shockIndicator.computeAlpha(reference, *mesh, *equation, state));
      std::cout << "step " << step << ", t = " << std::setprecision(10) << timeValue
                << ", dt = " << dt << ", min(rho) = " << diagnostics.minDensity
                << ", min(p) = " << diagnostics.minPressure
                << ", max(HG alpha) = " << hgStats.maxAlpha << std::endl;
    }
  }

  const PrimitiveDiagnostics diagnostics = computeDiagnostics(*equation, spatial, state);
  const Eigen::VectorXd hgAlpha =
      shockIndicator.computeAlpha(reference, *mesh, *equation, state);
  const dgsem::HennemannGassnerIndicatorStats2D hgStats =
      shockIndicator.summarize(hgAlpha);

  std::filesystem::create_directories(config.outputDir);
  const std::filesystem::path solutionCsvPath =
      config.outputDir / "dgsem2d_euler_double_mach_reflection_solution.csv";
  const std::filesystem::path metadataCsvPath =
      config.outputDir / "dgsem2d_euler_double_mach_reflection_metadata.csv";

  writeSolutionCsv(solutionCsvPath, *equation, spatial, state, hgAlpha, timeValue);
  writeMetadataCsv(metadataCsvPath, config, reference, step, minDt, maxDt,
                   diagnostics, hgStats);

  std::cout << "DGSEM 2D Euler double Mach reflection example\n";
  std::cout << "Equation       : " << equation->name() << "\n";
  std::cout << "Surface flux   : " << surfaceFlux->name() << "\n";
  std::cout << "Volume integral: " << volumeIntegral->name() << "\n";
  std::cout << "HG indicator   : " << shockIndicator.name() << "\n";
  std::cout << "Boundary       : " << boundary->name() << "\n";
  std::cout << "Integrator     : " << integrator->name() << "\n";
  std::cout << "Stage hook     : " << stageHook->name() << "\n";
  std::cout << "N = " << config.degree << ", Nx = " << config.numElementsX
            << ", Ny = " << config.numElementsY << ", tEnd = " << kEndTime
            << ", CFL = " << config.cfl << "\n";
  std::cout << "Shock Mach     : " << kShockMachNumber
            << ", angle = " << kShockAngleRadians
            << ", x_foot = " << kInitialShockFootX << "\n";
  std::cout << "cond(V)        : " << reference.vandermondeConditionNumber() << "\n";
  std::cout << "Steps          : " << step << "\n";
  std::cout << "dt range       : [" << minDt << ", " << maxDt << "]\n";
  std::cout << "min/max rho    : " << diagnostics.minDensity << " / "
            << diagnostics.maxDensity << "\n";
  std::cout << "min/max p      : " << diagnostics.minPressure << " / "
            << diagnostics.maxPressure << "\n";
  std::cout << "max Mach       : " << diagnostics.maxMach << "\n";
  std::cout << "HG active elems: " << hgStats.activeElements << " / "
            << spatial.numElements() << "\n";
  std::cout << "HG alpha range : [" << hgStats.minAlpha << ", "
            << hgStats.maxAlpha << "], mean = " << hgStats.meanAlpha << "\n";
  std::cout << "Solution CSV   : " << solutionCsvPath << "\n";
  std::cout << "Metadata CSV   : " << metadataCsvPath << "\n";

  return 0;
}
