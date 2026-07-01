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
constexpr double kPrandtl = 0.72;
constexpr double kDensityInf = 1.0;
constexpr double kPressureInf = 1.0;
constexpr double kMachInf = 0.2;
constexpr double kAngleOfAttackDegrees = 0.0;
constexpr double kCylinderRadius = 0.35;
constexpr double kReynoldsDiameter = 100.0;
constexpr double kEndTime = 0.05;
constexpr double kCfl = 0.04;
constexpr double kCflParabolic = 0.5;
constexpr int kDegree = 4;

const std::filesystem::path kMeshPath =
    "examples/2d/mesh/data/hohq_cylinder_quad.mesh";
const std::filesystem::path kOutputDir =
    "docs/results/2d/navier_stokes/imported_hohq_cylinder";

struct FieldSummary {
  double densityMin = std::numeric_limits<double>::infinity();
  double densityMax = -std::numeric_limits<double>::infinity();
  double pressureMin = std::numeric_limits<double>::infinity();
  double pressureMax = -std::numeric_limits<double>::infinity();
  double temperatureMin = std::numeric_limits<double>::infinity();
  double temperatureMax = -std::numeric_limits<double>::infinity();
  double machMax = 0.0;
  double mass = 0.0;
  double maxAbsRhs = 0.0;
};

struct RuntimeEstimate {
  double initialHyperbolicDt = 0.0;
  double initialParabolicDt = 0.0;
  double initialDt = 0.0;
  int estimatedSteps = 0;
  double oneStepSeconds = 0.0;
  double estimatedRuntimeSeconds = 0.0;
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

double soundSpeedInf() {
  return std::sqrt(kGamma * kPressureInf / kDensityInf);
}

double velocityInf() {
  return kMachInf * soundSpeedInf();
}

double dynamicViscosity() {
  return kDensityInf * velocityInf() * (2.0 * kCylinderRadius) /
         kReynoldsDiameter;
}

Eigen::Vector4d freestreamState(const dgsem::EulerEquation2D& equation) {
  const double speed = velocityInf();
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

FieldSummary summarizeField(
    const dgsem::EulerEquation2D& equation,
    const dgsem::DGHyperbolicParabolicOperator2D& spatial,
    const dgsem::Field2D& state) {
  FieldSummary summary;
  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(state, node, element);
      const double density = equation.density(conservative);
      const double pressure = equation.pressure(conservative);
      const double temperature = pressure / density;
      const Eigen::Vector2d velocity = equation.velocity(conservative);
      const double soundSpeed = equation.soundSpeed(conservative);
      const double mach = velocity.norm() / soundSpeed;
      const double weight =
          spatial.reference().weights()(node) *
          spatial.mesh().jacobians()(node, element);

      if (!std::isfinite(density) || !std::isfinite(pressure) ||
          !std::isfinite(temperature) || density <= 0.0 || pressure <= 0.0 ||
          temperature <= 0.0) {
        throw std::runtime_error(
            "Imported HOHQ cylinder Navier-Stokes case produced "
            "nonphysical state.");
      }

      summary.densityMin = std::min(summary.densityMin, density);
      summary.densityMax = std::max(summary.densityMax, density);
      summary.pressureMin = std::min(summary.pressureMin, pressure);
      summary.pressureMax = std::max(summary.pressureMax, pressure);
      summary.temperatureMin = std::min(summary.temperatureMin, temperature);
      summary.temperatureMax = std::max(summary.temperatureMax, temperature);
      summary.machMax = std::max(summary.machMax, mach);
      summary.mass += weight * density;
    }
  }
  summary.maxAbsRhs = maxAbsAllVariables(spatial.computeRHS(state));
  return summary;
}

RuntimeEstimate estimateRuntime(
    const dgsem::DGHyperbolicParabolicSolver2D& solver,
    const dgsem::Field2D& initialState) {
  RuntimeEstimate estimate;
  estimate.initialHyperbolicDt =
      solver.estimateHyperbolicDt(initialState, kCfl);
  estimate.initialParabolicDt =
      solver.estimateParabolicDt(initialState, kCflParabolic);
  estimate.initialDt =
      std::min(estimate.initialHyperbolicDt, estimate.initialParabolicDt);
  if (!std::isfinite(estimate.initialDt) || estimate.initialDt <= 0.0) {
    throw std::runtime_error(
        "Imported HOHQ cylinder Navier-Stokes case produced invalid dt.");
  }

  estimate.estimatedSteps =
      static_cast<int>(std::ceil(kEndTime / estimate.initialDt));
  dgsem::Field2D benchmarkState = initialState;
  const double benchmarkDt = std::min(estimate.initialDt, kEndTime);
  const auto start = std::chrono::steady_clock::now();
  solver.advanceOneStep(benchmarkState, 0.0, benchmarkDt);
  const auto stop = std::chrono::steady_clock::now();
  estimate.oneStepSeconds =
      std::chrono::duration<double>(stop - start).count();
  estimate.estimatedRuntimeSeconds =
      estimate.oneStepSeconds * estimate.estimatedSteps;
  return estimate;
}

void writeSolutionCsv(
    const std::filesystem::path& path, const dgsem::EulerEquation2D& equation,
    const dgsem::DGHyperbolicParabolicOperator2D& spatial,
    const dgsem::Field2D& state, double time) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open imported HOHQ cylinder NS CSV: " +
                             path.string());
  }

  out << "time,element,node,x,y,density,velocity_x,velocity_y,pressure,"
         "temperature,mach\n";
  out << std::setprecision(16);
  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(state, node, element);
      const double density = equation.density(conservative);
      const Eigen::Vector2d velocity = equation.velocity(conservative);
      const double pressure = equation.pressure(conservative);
      const double temperature = pressure / density;
      const double mach = velocity.norm() / equation.soundSpeed(conservative);
      out << time << ',' << element << ',' << node << ','
          << spatial.physicalNodesX()(node, element) << ','
          << spatial.physicalNodesY()(node, element) << ',' << density << ','
          << velocity(0) << ',' << velocity(1) << ',' << pressure << ','
          << temperature << ',' << mach << '\n';
    }
  }
}

void writeMetadataCsv(const std::filesystem::path& path,
                      const dgsem::CurvilinearQuadMeshData2D& data,
                      const dgsem::DGHyperbolicParabolicOperator2D& spatial,
                      const dgsem::CompressibleNavierStokesDiffusion2D& diffusion,
                      const RuntimeEstimate& runtimeEstimate,
                      const FieldSummary& initialSummary,
                      const FieldSummary& finalSummary) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error(
        "Cannot open imported HOHQ cylinder NS metadata: " + path.string());
  }

  out << std::setprecision(16);
  out << "mesh_file,degree,geometry_degree,num_elements,num_faces,"
         "num_global_nodes,num_curved_faces,gamma,mach_inf,angle_of_attack_deg,"
         "reynolds_diameter,diameter,density_inf,pressure_inf,mu,prandtl,"
         "thermal_conductivity,cfl,cfl_parabolic,end_time,initial_hyperbolic_dt,"
         "initial_parabolic_dt,initial_dt,estimated_steps,one_step_seconds,"
         "estimated_runtime_seconds,initial_mass,final_mass,mass_change,"
         "initial_rhs_max,final_rhs_max,density_min,density_max,pressure_min,"
         "pressure_max,temperature_min,temperature_max,mach_max\n";
  out << kMeshPath.string() << ',' << kDegree << ',' << data.geometryDegree << ','
      << spatial.mesh().numElements() << ',' << spatial.mesh().numFaces() << ','
      << spatial.mesh().numGlobalNodes() << ',' << data.curvedFaces.size()
      << ',' << kGamma << ',' << kMachInf << ',' << kAngleOfAttackDegrees
      << ',' << kReynoldsDiameter << ',' << 2.0 * kCylinderRadius << ','
      << kDensityInf << ',' << kPressureInf << ','
      << diffusion.dynamicViscosity() << ',' << diffusion.prandtlNumber()
      << ',' << diffusion.thermalConductivity() << ',' << kCfl << ','
      << kCflParabolic << ',' << kEndTime << ','
      << runtimeEstimate.initialHyperbolicDt << ','
      << runtimeEstimate.initialParabolicDt << ','
      << runtimeEstimate.initialDt << ','
      << runtimeEstimate.estimatedSteps << ','
      << runtimeEstimate.oneStepSeconds << ','
      << runtimeEstimate.estimatedRuntimeSeconds << ','
      << initialSummary.mass << ',' << finalSummary.mass << ','
      << (finalSummary.mass - initialSummary.mass) << ','
      << initialSummary.maxAbsRhs << ',' << finalSummary.maxAbsRhs << ','
      << finalSummary.densityMin << ',' << finalSummary.densityMax << ','
      << finalSummary.pressureMin << ',' << finalSummary.pressureMax << ','
      << finalSummary.temperatureMin << ',' << finalSummary.temperatureMax
      << ',' << finalSummary.machMax << '\n';
}

void writeFieldSvg(
    const std::filesystem::path& path, const dgsem::EulerEquation2D& equation,
    const dgsem::DGHyperbolicParabolicOperator2D& spatial,
    const dgsem::Field2D& state, const std::string& title,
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
    throw std::runtime_error("Cannot open imported HOHQ cylinder NS SVG: " +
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
      const dgsem::FaceGeometry2D face =
          spatial.mesh().faceGeometry(element, localFace);
      const bool boundary =
          boundaryName(spatial.mesh(), element, localFace) != "---";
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

    auto hyperbolicBoundary =
        std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    auto freestreamBoundary =
        std::make_shared<FreestreamEulerBoundary2D>(freeStream);
    hyperbolicBoundary
        ->registerBoundary("cylinder",
                           std::make_shared<dgsem::SlipWallEulerBoundary2D>())
        .registerBoundary("Left", freestreamBoundary)
        .registerBoundary("Right", freestreamBoundary)
        .registerBoundary("Top", freestreamBoundary)
        .registerBoundary("Bottom", freestreamBoundary);

    auto surfaceFlux = std::make_shared<dgsem::HLLCFlux2D>();
    auto volumeIntegral =
        std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
            std::make_shared<dgsem::EulerRanochaFlux2D>());
    auto diffusion =
        std::make_shared<dgsem::CompressibleNavierStokesDiffusion2D>(
            *equation, dynamicViscosity(), kPrandtl);
    const Eigen::Vector4d freestreamGradientVariables =
        diffusion->gradientVariables(freeStream);
    auto parabolicBoundary =
        std::make_shared<dgsem::ParabolicBoundaryRegistry2D>();
    auto farfieldParabolic =
        std::make_shared<dgsem::DirichletParabolicBoundary2D>(
            freestreamGradientVariables);
    parabolicBoundary
        ->registerBoundary(
            "cylinder",
            std::make_shared<dgsem::NoSlipIsothermalWallNavierStokesBoundary2D>(
                Eigen::Vector2d(0.0, 0.0), kPressureInf / kDensityInf))
        .registerBoundary("Left", farfieldParabolic)
        .registerBoundary("Right", farfieldParabolic)
        .registerBoundary("Top", farfieldParabolic)
        .registerBoundary("Bottom", farfieldParabolic);

    dgsem::DGSpatialOperator2D hyperbolic(
        reference, mesh, equation, surfaceFlux, hyperbolicBoundary,
        volumeIntegral);
    auto parabolic = std::make_shared<dgsem::BR1ParabolicOperator2D>(reference, mesh, diffusion,
                                            parabolicBoundary);
    dgsem::DGHyperbolicParabolicOperator2D spatial(hyperbolic, parabolic);
    dgsem::DGHyperbolicParabolicSolver2D solver(
        spatial, std::make_shared<dgsem::RK4HyperbolicParabolicIntegrator2D>());

    const dgsem::Field2D initialState =
        solver.spatialOperator().sample([&](double, double) {
          return freeStream;
        });
    const FieldSummary initialSummary =
        summarizeField(*equation, solver.spatialOperator(), initialState);
    const RuntimeEstimate runtimeEstimate =
        estimateRuntime(solver, initialState);

    std::cout << "DGSEM 2D Navier-Stokes imported HOHQ cylinder example\n";
    std::cout << "Mesh file      : " << kMeshPath << '\n';
    std::cout << "Elements       : " << mesh->numElements() << '\n';
    std::cout << "Faces          : " << mesh->numFaces() << '\n';
    std::cout << "Curved faces   : " << data.curvedFaces.size() << '\n';
    std::cout << "Equation       : " << equation->name() << '\n';
    std::cout << "Diffusion      : " << diffusion->name() << '\n';
    std::cout << "Surface flux   : " << surfaceFlux->name() << '\n';
    std::cout << "Volume integral: " << volumeIntegral->name() << '\n';
    std::cout << "Integrator     : "
              << solver.hyperbolicParabolicIntegrator().name() << '\n';
    std::cout << "Mach_inf       : " << kMachInf << '\n';
    std::cout << "Re_D, mu, Pr   : " << kReynoldsDiameter << ", "
              << diffusion->dynamicViscosity() << ", "
              << diffusion->prandtlNumber() << '\n';
    std::cout << "tEnd, CFLs     : " << kEndTime << ", " << kCfl << ", "
              << kCflParabolic << '\n';
    std::cout << "Initial dt H/P : " << runtimeEstimate.initialHyperbolicDt
              << ", " << runtimeEstimate.initialParabolicDt << '\n';
    std::cout << "Initial dt     : " << runtimeEstimate.initialDt << '\n';
    std::cout << "Estimated steps: " << runtimeEstimate.estimatedSteps << '\n';
    std::cout << "One-step time  : " << runtimeEstimate.oneStepSeconds << " s\n";
    std::cout << "Estimated run  : "
              << runtimeEstimate.estimatedRuntimeSeconds << " s\n";
    if (estimateOnly) {
      return 0;
    }

    const dgsem::Field2D finalState = solver.solveWithCfl(
        initialState, 0.0, kEndTime, kCfl, kCflParabolic);
    const FieldSummary finalSummary =
        summarizeField(*equation, solver.spatialOperator(), finalState);

    std::filesystem::create_directories(kOutputDir);
    const std::filesystem::path solutionCsvPath =
        kOutputDir / "dgsem2d_navier_stokes_imported_hohq_cylinder_solution.csv";
    const std::filesystem::path metadataCsvPath =
        kOutputDir / "dgsem2d_navier_stokes_imported_hohq_cylinder_metadata.csv";
    const std::filesystem::path densitySvgPath =
        kOutputDir / "dgsem2d_navier_stokes_imported_hohq_cylinder_density.svg";
    const std::filesystem::path pressureSvgPath =
        kOutputDir / "dgsem2d_navier_stokes_imported_hohq_cylinder_pressure.svg";

    writeSolutionCsv(solutionCsvPath, *equation, solver.spatialOperator(),
                     finalState, kEndTime);
    writeMetadataCsv(metadataCsvPath, data, solver.spatialOperator(),
                     *diffusion, runtimeEstimate, initialSummary, finalSummary);
    writeFieldSvg(densitySvgPath, *equation, solver.spatialOperator(),
                  finalState,
                  "Imported HOHQ Cylinder Navier-Stokes: density",
                  [&](const Eigen::Vector4d& state) {
                    return equation->density(state);
                  });
    writeFieldSvg(pressureSvgPath, *equation, solver.spatialOperator(),
                  finalState,
                  "Imported HOHQ Cylinder Navier-Stokes: pressure",
                  [&](const Eigen::Vector4d& state) {
                    return equation->pressure(state);
                  });

    std::cout << "Mass change    : "
              << (finalSummary.mass - initialSummary.mass) << '\n';
    std::cout << "Density range  : [" << finalSummary.densityMin << ", "
              << finalSummary.densityMax << "]\n";
    std::cout << "Pressure range : [" << finalSummary.pressureMin << ", "
              << finalSummary.pressureMax << "]\n";
    std::cout << "Temp range     : [" << finalSummary.temperatureMin << ", "
              << finalSummary.temperatureMax << "]\n";
    std::cout << "Max Mach       : " << finalSummary.machMax << '\n';
    std::cout << "Solution CSV   : " << solutionCsvPath << '\n';
    std::cout << "Metadata CSV   : " << metadataCsvPath << '\n';
    std::cout << "Density SVG    : " << densitySvgPath << '\n';
    std::cout << "Pressure SVG   : " << pressureSvgPath << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Imported HOHQ cylinder Navier-Stokes case failed: "
              << e.what() << '\n';
    return 1;
  }
}
