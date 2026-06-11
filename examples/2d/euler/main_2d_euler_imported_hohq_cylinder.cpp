#include "dgsem2d.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

constexpr double kGamma = 1.4;
constexpr double kDensityInf = 1.0;
constexpr double kPressureInf = 1.0;
constexpr double kMachInf = 0.25;
constexpr double kAngleOfAttackDegrees = 0.0;
constexpr double kCfl = 0.06;
constexpr double kDensityResidualDropTolerance = 1.0e-8;
constexpr double kMaxSteadyTime = 100.0;
constexpr int kMaxSteadySteps = 500000;
constexpr int kResidualStatusFrequency = 1000;
constexpr int kDegree = 4;

const std::filesystem::path kMeshPath =
    "examples/2d/mesh/data/hohq_cylinder_quad.mesh";
const std::filesystem::path kOutputDir =
    "docs/results/2d/euler/imported_hohq_cylinder";

struct FieldSummary {
  double densityMin = std::numeric_limits<double>::infinity();
  double densityMax = -std::numeric_limits<double>::infinity();
  double pressureMin = std::numeric_limits<double>::infinity();
  double pressureMax = -std::numeric_limits<double>::infinity();
  double machMax = 0.0;
  double mass = 0.0;
  double maxAbsRhs = 0.0;
};

struct RuntimeEstimate {
  double initialDt = 0.0;
  int estimatedSteps = 0;
  double oneStepSeconds = 0.0;
  double estimatedRuntimeSeconds = 0.0;
};

struct SteadySolveSummary {
  dgsem::Field2D state;
  int numSteps = 0;
  double finalTime = 0.0;
  double minDt = std::numeric_limits<double>::infinity();
  double maxDt = 0.0;
  double initialDensityResidualL2 = 0.0;
  double finalDensityResidualL2 = 0.0;
  double densityResidualRatio = 1.0;
  bool reachedResidualTolerance = false;
  std::string stopReason;
};

class FreestreamEulerBoundary2D final
    : public dgsem::HyperbolicBoundaryCondition2D {
 public:
  explicit FreestreamEulerBoundary2D(Eigen::Vector4d state)
      : state_(std::move(state)) {}

  std::string name() const override { return "EulerFreestream2D"; }

  void validateForEquation(
      const dgsem::HyperbolicEquation2D& equation) const override {
    if (dynamic_cast<const dgsem::EulerEquation2D*>(&equation) == nullptr) {
      throw std::invalid_argument(
          "FreestreamEulerBoundary2D requires EulerEquation2D.");
    }
  }

  Eigen::VectorXd exteriorState(
      const dgsem::HyperbolicEquation2D& equation,
      const dgsem::HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override {
    (void)equation;
    (void)faceGeometry;
    (void)interiorState;
    (void)time;
    return state_;
  }

 private:
  Eigen::Vector4d state_ = Eigen::Vector4d::Zero();
};

double degreesToRadians(double degrees) {
  return degrees * 3.14159265358979323846 / 180.0;
}

bool hasFlag(int argc, char** argv, const std::string& flag) {
  for (int i = 1; i < argc; ++i) {
    if (argv[i] == flag) {
      return true;
    }
  }
  return false;
}

Eigen::Vector4d nodalState(const dgsem::Field2D& field, int node, int element) {
  Eigen::Vector4d state = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    state(variable) = field.var(variable)(node, element);
  }
  return state;
}

double maxAbsAllVariables(const dgsem::Field2D& field) {
  double maximum = 0.0;
  for (int variable = 0; variable < field.numVars(); ++variable) {
    maximum = std::max(maximum, field.var(variable).cwiseAbs().maxCoeff());
  }
  return maximum;
}

double densityResidualL2(const dgsem::DGSpatialOperator2D& spatial,
                         const dgsem::Field2D& rhs) {
  double integral = 0.0;
  double area = 0.0;
  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const double weight =
          spatial.reference().weights()(node) *
          spatial.mesh().jacobians()(node, element);
      const double residual = rhs.var(dgsem::EulerEquation2D::kDensityIndex)(
          node, element);
      integral += weight * residual * residual;
      area += weight;
    }
  }
  if (area <= 0.0) {
    throw std::runtime_error("densityResidualL2 requires positive mesh area.");
  }
  return std::sqrt(integral / area);
}

Eigen::Vector4d freestreamState(const dgsem::EulerEquation2D& equation) {
  const double soundSpeed = std::sqrt(kGamma * kPressureInf / kDensityInf);
  const double speed = kMachInf * soundSpeed;
  const double angle = degreesToRadians(kAngleOfAttackDegrees);
  return equation.primitiveToConservative(kDensityInf, speed * std::cos(angle),
                                          speed * std::sin(angle), kPressureInf);
}

std::string boundaryName(const dgsem::Mesh2D& mesh, int element, int localFace) {
  const int face = mesh.elementToFace()(localFace, element);
  const std::string& name = mesh.faceBoundaryNames()[face];
  return name.empty() ? "---" : name;
}

std::array<double, 4> meshBounds(const dgsem::Mesh2D& mesh) {
  double xMin = mesh.x().minCoeff();
  double xMax = mesh.x().maxCoeff();
  double yMin = mesh.y().minCoeff();
  double yMax = mesh.y().maxCoeff();
  const double xSpan = std::max(1.0e-12, xMax - xMin);
  const double ySpan = std::max(1.0e-12, yMax - yMin);
  const double padding = 0.08 * std::max(xSpan, ySpan);
  return {xMin - padding, xMax + padding, yMin - padding, yMax + padding};
}

std::string colorMap(double value, double minValue, double maxValue) {
  double t = 0.5;
  if (maxValue > minValue) {
    t = (value - minValue) / (maxValue - minValue);
  }
  t = std::clamp(t, 0.0, 1.0);

  const int r = static_cast<int>(255.0 * t);
  const int g = static_cast<int>(120.0 * (1.0 - std::abs(2.0 * t - 1.0)));
  const int b = static_cast<int>(255.0 * (1.0 - t));
  std::ostringstream color;
  color << "rgb(" << r << "," << g << "," << b << ")";
  return color.str();
}

FieldSummary summarizeField(const dgsem::EulerEquation2D& equation,
                            const dgsem::DGSpatialOperator2D& spatial,
                            const dgsem::Field2D& state) {
  FieldSummary summary;
  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(state, node, element);
      const double density = equation.density(conservative);
      const double pressure = equation.pressure(conservative);
      const Eigen::Vector2d velocity = equation.velocity(conservative);
      const double soundSpeed = equation.soundSpeed(conservative);
      const double mach = velocity.norm() / soundSpeed;
      const double weight =
          spatial.reference().weights()(node) *
          spatial.mesh().jacobians()(node, element);

      if (!std::isfinite(density) || !std::isfinite(pressure) ||
          density <= 0.0 || pressure <= 0.0) {
        throw std::runtime_error(
            "Imported HOHQ cylinder Euler case produced nonphysical state.");
      }

      summary.densityMin = std::min(summary.densityMin, density);
      summary.densityMax = std::max(summary.densityMax, density);
      summary.pressureMin = std::min(summary.pressureMin, pressure);
      summary.pressureMax = std::max(summary.pressureMax, pressure);
      summary.machMax = std::max(summary.machMax, mach);
      summary.mass += weight * density;
    }
  }
  summary.maxAbsRhs = maxAbsAllVariables(spatial.computeHyperbolicRHS(state));
  return summary;
}

RuntimeEstimate estimateRuntime(const dgsem::DGSolver2D& solver,
                                const dgsem::Field2D& initialState) {
  RuntimeEstimate estimate;
  estimate.initialDt = solver.estimateHyperbolicDt(initialState, kCfl);
  if (!std::isfinite(estimate.initialDt) || estimate.initialDt <= 0.0) {
    throw std::runtime_error(
        "Imported HOHQ cylinder Euler case produced invalid initial dt.");
  }

  const int maxTimeSteps =
      static_cast<int>(std::ceil(kMaxSteadyTime / estimate.initialDt));
  estimate.estimatedSteps = std::min(kMaxSteadySteps, maxTimeSteps);
  dgsem::Field2D benchmarkState = initialState;
  const double benchmarkDt = std::min(estimate.initialDt, kMaxSteadyTime);
  const auto start = std::chrono::steady_clock::now();
  solver.advanceOneStepHyperbolic(benchmarkState, 0.0, benchmarkDt);
  const auto stop = std::chrono::steady_clock::now();
  estimate.oneStepSeconds =
      std::chrono::duration<double>(stop - start).count();
  estimate.estimatedRuntimeSeconds =
      estimate.oneStepSeconds * estimate.estimatedSteps;
  return estimate;
}

SteadySolveSummary solveUntilDensityResidualDrop(
    const dgsem::DGSolver2D& solver, const dgsem::Field2D& initialState) {
  SteadySolveSummary summary{initialState};
  const dgsem::DGSpatialOperator2D& spatial = solver.spatialOperator();
  dgsem::Field2D rhs = solver.computeHyperbolicRHS(summary.state, 0.0);
  summary.initialDensityResidualL2 = densityResidualL2(spatial, rhs);
  summary.finalDensityResidualL2 = summary.initialDensityResidualL2;
  summary.densityResidualRatio = 1.0;

  if (summary.initialDensityResidualL2 <= 0.0 ||
      !std::isfinite(summary.initialDensityResidualL2)) {
    summary.reachedResidualTolerance = true;
    summary.stopReason = "initial_residual_zero_or_invalid";
    summary.minDt = 0.0;
    return summary;
  }

  std::cout << "Initial rho residual L2: "
            << summary.initialDensityResidualL2 << '\n';
  while (summary.densityResidualRatio > kDensityResidualDropTolerance &&
         summary.numSteps < kMaxSteadySteps &&
         summary.finalTime < kMaxSteadyTime) {
    const double dtEstimate = solver.estimateHyperbolicDt(summary.state, kCfl);
    if (!std::isfinite(dtEstimate) || dtEstimate <= 0.0) {
      throw std::runtime_error(
          "Imported HOHQ cylinder Euler steady solve produced invalid dt.");
    }
    const double dt = std::min(dtEstimate, kMaxSteadyTime - summary.finalTime);
    solver.advanceOneStepHyperbolic(summary.state, summary.finalTime, dt);
    summary.finalTime += dt;
    summary.minDt = std::min(summary.minDt, dt);
    summary.maxDt = std::max(summary.maxDt, dt);
    ++summary.numSteps;

    rhs = solver.computeHyperbolicRHS(summary.state, summary.finalTime);
    summary.finalDensityResidualL2 = densityResidualL2(spatial, rhs);
    if (!std::isfinite(summary.finalDensityResidualL2)) {
      throw std::runtime_error(
          "Imported HOHQ cylinder Euler steady solve produced non-finite "
          "density residual.");
    }
    summary.densityResidualRatio =
        summary.finalDensityResidualL2 / summary.initialDensityResidualL2;

    if (summary.numSteps % kResidualStatusFrequency == 0) {
      std::cout << "  step " << summary.numSteps << ", t = "
                << summary.finalTime << ", rho residual ratio = "
                << summary.densityResidualRatio << '\n';
    }
  }

  if (summary.numSteps == 0) {
    summary.minDt = 0.0;
  }
  summary.reachedResidualTolerance =
      summary.densityResidualRatio <= kDensityResidualDropTolerance;
  if (summary.reachedResidualTolerance) {
    summary.stopReason = "density_residual_drop";
  } else if (summary.numSteps >= kMaxSteadySteps) {
    summary.stopReason = "max_steps";
  } else {
    summary.stopReason = "max_time";
  }
  return summary;
}

void writeSolutionCsv(const std::filesystem::path& path,
                      const dgsem::EulerEquation2D& equation,
                      const dgsem::DGSpatialOperator2D& spatial,
                      const dgsem::Field2D& state, double time) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open imported HOHQ cylinder CSV: " +
                             path.string());
  }

  out << "time,element,node,x,y,density,velocity_x,velocity_y,pressure,mach\n";
  out << std::setprecision(16);
  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(state, node, element);
      const double density = equation.density(conservative);
      const Eigen::Vector2d velocity = equation.velocity(conservative);
      const double pressure = equation.pressure(conservative);
      const double mach = velocity.norm() / equation.soundSpeed(conservative);
      out << time << ',' << element << ',' << node << ','
          << spatial.physicalNodesX()(node, element) << ','
          << spatial.physicalNodesY()(node, element) << ',' << density << ','
          << velocity(0) << ',' << velocity(1) << ',' << pressure << ','
          << mach << '\n';
    }
  }
}

void writeMetadataCsv(const std::filesystem::path& path,
                      const dgsem::CurvilinearQuadMeshData2D& data,
                      const dgsem::DGSpatialOperator2D& spatial,
                      const RuntimeEstimate& runtimeEstimate,
                      const SteadySolveSummary& solveSummary,
                      const FieldSummary& initialSummary,
                      const FieldSummary& finalSummary) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open imported HOHQ cylinder metadata: " +
                             path.string());
  }

  out << std::setprecision(16);
  out << "mesh_file,degree,geometry_degree,num_elements,num_faces,"
         "num_global_nodes,num_curved_faces,gamma,mach_inf,angle_of_attack_deg,"
         "density_inf,pressure_inf,cfl,residual_drop_tolerance,max_steady_time,"
         "max_steady_steps,final_time,num_steps,min_dt,max_dt,stop_reason,"
         "reached_residual_tolerance,initial_density_residual_l2,"
         "final_density_residual_l2,density_residual_ratio,initial_dt,"
         "estimated_max_steps,one_step_seconds,estimated_max_runtime_seconds,"
         "initial_mass,final_mass,mass_change,initial_rhs_max,final_rhs_max,"
         "density_min,density_max,pressure_min,pressure_max,mach_max\n";
  out << kMeshPath.string() << ',' << kDegree << ',' << data.geometryDegree << ','
      << spatial.mesh().numElements() << ',' << spatial.mesh().numFaces() << ','
      << spatial.mesh().numGlobalNodes() << ',' << data.curvedFaces.size()
      << ',' << kGamma << ',' << kMachInf << ',' << kAngleOfAttackDegrees << ','
      << kDensityInf << ',' << kPressureInf << ',' << kCfl << ','
      << kDensityResidualDropTolerance << ',' << kMaxSteadyTime << ','
      << kMaxSteadySteps << ',' << solveSummary.finalTime << ','
      << solveSummary.numSteps << ',' << solveSummary.minDt << ','
      << solveSummary.maxDt << ',' << solveSummary.stopReason << ','
      << (solveSummary.reachedResidualTolerance ? 1 : 0) << ','
      << solveSummary.initialDensityResidualL2 << ','
      << solveSummary.finalDensityResidualL2 << ','
      << solveSummary.densityResidualRatio
      << ',' << runtimeEstimate.initialDt << ','
      << runtimeEstimate.estimatedSteps << ','
      << runtimeEstimate.oneStepSeconds << ','
      << runtimeEstimate.estimatedRuntimeSeconds << ','
      << initialSummary.mass << ',' << finalSummary.mass << ','
      << (finalSummary.mass - initialSummary.mass) << ','
      << initialSummary.maxAbsRhs << ',' << finalSummary.maxAbsRhs << ','
      << finalSummary.densityMin << ',' << finalSummary.densityMax << ','
      << finalSummary.pressureMin << ',' << finalSummary.pressureMax << ','
      << finalSummary.machMax << '\n';
}

void writeFieldSvg(
    const std::filesystem::path& path, const dgsem::EulerEquation2D& equation,
    const dgsem::DGSpatialOperator2D& spatial, const dgsem::Field2D& state,
    const std::string& title,
    const std::function<double(const Eigen::Vector4d&)>& scalar) {
  constexpr int width = 1000;
  constexpr int height = 1000;
  constexpr double leftMargin = 90.0;
  constexpr double rightMargin = 80.0;
  constexpr double topMargin = 92.0;
  constexpr double bottomMargin = 118.0;

  double scalarMin = std::numeric_limits<double>::infinity();
  double scalarMax = -std::numeric_limits<double>::infinity();
  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const double value = scalar(nodalState(state, node, element));
      scalarMin = std::min(scalarMin, value);
      scalarMax = std::max(scalarMax, value);
    }
  }

  const auto bounds = meshBounds(spatial.mesh());
  const double xMin = bounds[0];
  const double xMax = bounds[1];
  const double yMin = bounds[2];
  const double yMax = bounds[3];
  const double plotWidth = width - leftMargin - rightMargin;
  const double plotHeight = height - topMargin - bottomMargin;

  auto mapX = [&](double x) {
    return leftMargin + (x - xMin) / (xMax - xMin) * plotWidth;
  };
  auto mapY = [&](double y) {
    return topMargin + (yMax - y) / (yMax - yMin) * plotHeight;
  };

  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open imported HOHQ cylinder SVG: " +
                             path.string());
  }

  out << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
  out << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width
      << "\" height=\"" << height << "\" viewBox=\"0 0 " << width << ' '
      << height << "\">\n";
  out << "  <rect x=\"0\" y=\"0\" width=\"" << width << "\" height=\""
      << height << "\" fill=\"#ffffff\"/>\n";
  out << "  <text x=\"" << width * 0.5
      << "\" y=\"48\" text-anchor=\"middle\" font-size=\"28\" "
         "font-family=\"Arial, Helvetica, sans-serif\" fill=\"#111827\">"
      << title << "</text>\n";
  out << std::fixed << std::setprecision(6);

  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(state, node, element);
      (void)equation;
      const double value = scalar(conservative);
      out << "  <circle cx=\"" << mapX(spatial.physicalNodesX()(node, element))
          << "\" cy=\"" << mapY(spatial.physicalNodesY()(node, element))
          << "\" r=\"2.7\" fill=\"" << colorMap(value, scalarMin, scalarMax)
          << "\" fill-opacity=\"0.78\"/>\n";
    }
  }

  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int localFace = 0; localFace < dgsem::OrthonormalLegendre2D::kNumFaces;
         ++localFace) {
      const dgsem::FaceGeometry2D face = spatial.mesh().faceGeometry(element, localFace);
      const bool boundary = boundaryName(spatial.mesh(), element, localFace) != "---";
      out << "  <polyline points=\"";
      for (int localNode = 0; localNode < spatial.numFaceNodes(); ++localNode) {
        if (localNode > 0) {
          out << ' ';
        }
        out << mapX(face.x(localNode)) << ',' << mapY(face.y(localNode));
      }
      out << "\" fill=\"none\" stroke=\"" << (boundary ? "#111827" : "#6b7280")
          << "\" stroke-width=\"" << (boundary ? 2.0 : 0.8)
          << "\" stroke-opacity=\"" << (boundary ? 0.96 : 0.58)
          << "\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>\n";
    }
  }

  out << "  <text x=\"" << width * 0.5 << "\" y=\"" << (height - 52)
      << "\" text-anchor=\"middle\" font-size=\"18\" "
         "font-family=\"Arial, Helvetica, sans-serif\" fill=\"#111827\">"
      << "min=" << scalarMin << "  max=" << scalarMax << "</text>\n";
  out << "</svg>\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const bool estimateOnly = hasFlag(argc, argv, "--estimate-only");
    const dgsem::OrthonormalLegendre2D reference(kDegree);
    dgsem::CurvilinearQuadMeshData2D data = dgsem::readHohqMesh2D(kMeshPath);
    auto mesh =
        std::make_shared<dgsem::CurvilinearQuadMesh2D>(data, reference);
    auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
    const Eigen::Vector4d freeStream = freestreamState(*equation);

    auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    auto freestreamBoundary =
        std::make_shared<FreestreamEulerBoundary2D>(freeStream);
    boundary->registerBoundary("cylinder",
                               std::make_shared<dgsem::SlipWallEulerBoundary2D>())
        .registerBoundary("Left", freestreamBoundary)
        .registerBoundary("Right", freestreamBoundary)
        .registerBoundary("Top", freestreamBoundary)
        .registerBoundary("Bottom", freestreamBoundary);

    auto surfaceFlux = std::make_shared<dgsem::HLLCFlux2D>();
    auto volumeIntegral =
        std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
            std::make_shared<dgsem::EulerRanochaFlux2D>());
    dgsem::DGSpatialOperator2D spatial(reference, mesh, equation, surfaceFlux,
                                       boundary, volumeIntegral);
    dgsem::DGSolver2D solver(spatial,
                             std::make_shared<dgsem::RK4Integrator2D>());

    const dgsem::Field2D initialState =
        spatial.sample([&](double, double) { return freeStream; });
    const FieldSummary initialSummary =
        summarizeField(*equation, spatial, initialState);
    const RuntimeEstimate runtimeEstimate =
        estimateRuntime(solver, initialState);

    std::cout << "DGSEM 2D Euler imported HOHQ cylinder example\n";
    std::cout << "Mesh file      : " << kMeshPath << '\n';
    std::cout << "Elements       : " << mesh->numElements() << '\n';
    std::cout << "Faces          : " << mesh->numFaces() << '\n';
    std::cout << "Curved faces   : " << data.curvedFaces.size() << '\n';
    std::cout << "Equation       : " << equation->name() << '\n';
    std::cout << "Surface flux   : " << surfaceFlux->name() << '\n';
    std::cout << "Volume integral: " << volumeIntegral->name() << '\n';
    std::cout << "Integrator     : " << solver.integrator().name() << '\n';
    std::cout << "Mach_inf       : " << kMachInf << '\n';
    std::cout << "CFL            : " << kCfl << '\n';
    std::cout << "Residual target: "
              << kDensityResidualDropTolerance << '\n';
    std::cout << "Max t/steps    : " << kMaxSteadyTime << ", "
              << kMaxSteadySteps << '\n';
    std::cout << "Initial dt     : " << runtimeEstimate.initialDt << '\n';
    std::cout << "Max est. steps : " << runtimeEstimate.estimatedSteps << '\n';
    std::cout << "One-step time  : " << runtimeEstimate.oneStepSeconds << " s\n";
    std::cout << "Max est. run   : "
              << runtimeEstimate.estimatedRuntimeSeconds << " s\n";
    if (estimateOnly) {
      return 0;
    }

    const SteadySolveSummary solveSummary =
        solveUntilDensityResidualDrop(solver, initialState);
    const dgsem::Field2D& finalState = solveSummary.state;
    const FieldSummary finalSummary =
        summarizeField(*equation, spatial, finalState);

    std::filesystem::create_directories(kOutputDir);
    const std::filesystem::path solutionCsvPath =
        kOutputDir / "dgsem2d_euler_imported_hohq_cylinder_solution.csv";
    const std::filesystem::path metadataCsvPath =
        kOutputDir / "dgsem2d_euler_imported_hohq_cylinder_metadata.csv";
    const std::filesystem::path densitySvgPath =
        kOutputDir / "dgsem2d_euler_imported_hohq_cylinder_density.svg";
    const std::filesystem::path pressureSvgPath =
        kOutputDir / "dgsem2d_euler_imported_hohq_cylinder_pressure.svg";

    writeSolutionCsv(solutionCsvPath, *equation, spatial, finalState,
                     solveSummary.finalTime);
    writeMetadataCsv(metadataCsvPath, data, spatial, runtimeEstimate,
                     solveSummary, initialSummary, finalSummary);
    writeFieldSvg(densitySvgPath, *equation, spatial, finalState,
                  "Imported HOHQ Cylinder Euler: density",
                  [&](const Eigen::Vector4d& state) {
                    return equation->density(state);
                  });
    writeFieldSvg(pressureSvgPath, *equation, spatial, finalState,
                  "Imported HOHQ Cylinder Euler: pressure",
                  [&](const Eigen::Vector4d& state) {
                    return equation->pressure(state);
                  });

    std::cout << "Stop reason    : " << solveSummary.stopReason << '\n';
    std::cout << "Steps/time     : " << solveSummary.numSteps << ", "
              << solveSummary.finalTime << '\n';
    std::cout << "dt range       : [" << solveSummary.minDt << ", "
              << solveSummary.maxDt << "]\n";
    std::cout << "Rho residual   : " << solveSummary.initialDensityResidualL2
              << " -> " << solveSummary.finalDensityResidualL2
              << " (ratio = " << solveSummary.densityResidualRatio << ")\n";
    std::cout << "Mass change    : " << (finalSummary.mass - initialSummary.mass) << '\n';
    std::cout << "Density range  : [" << finalSummary.densityMin << ", "
              << finalSummary.densityMax << "]\n";
    std::cout << "Pressure range : [" << finalSummary.pressureMin << ", "
              << finalSummary.pressureMax << "]\n";
    std::cout << "Max Mach       : " << finalSummary.machMax << '\n';
    std::cout << "Solution CSV   : " << solutionCsvPath << '\n';
    std::cout << "Metadata CSV   : " << metadataCsvPath << '\n';
    std::cout << "Density SVG    : " << densitySvgPath << '\n';
    std::cout << "Pressure SVG   : " << pressureSvgPath << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Imported HOHQ cylinder Euler case failed: " << e.what()
              << '\n';
    return 1;
  }
}
