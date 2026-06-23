#include "dgsem2d.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kGamma = 1.4;
constexpr double kXLeft = 0.0;
constexpr double kXRight = 10.0;
constexpr double kYBottom = 0.0;
constexpr double kYTop = 10.0;
constexpr double kDensityBackground = 1.0;
constexpr double kVelocityXBackground = 1.0;
constexpr double kVelocityYBackground = 1.0;
constexpr double kPressureBackground = 1.0;
constexpr double kCenterX0 = 5.0;
constexpr double kCenterY0 = 5.0;
constexpr double kVortexStrength = 5.0;
constexpr double kEndTime = 10.0;
constexpr double kCfl = 0.3;
constexpr int kDegree = 3;
constexpr int kNumElementsX = 20;
constexpr int kNumElementsY = 20;

struct PrimitiveState {
  double density = 0.0;
  double velocityX = 0.0;
  double velocityY = 0.0;
  double pressure = 0.0;
};

struct ErrorSummary {
  double densityL2 = 0.0;
  double velocityXL2 = 0.0;
  double velocityYL2 = 0.0;
  double pressureL2 = 0.0;
  double densityLinf = 0.0;
  double velocityXLinf = 0.0;
  double velocityYLinf = 0.0;
  double pressureLinf = 0.0;
};

double wrapPeriodic(double x, double left, double right) {
  const double length = right - left;
  double shifted = std::fmod(x - left, length);
  if (shifted < 0.0) {
    shifted += length;
  }
  return shifted + left;
}

PrimitiveState exactPrimitiveState(double x, double y, double timeValue) {
  const double x0 =
      wrapPeriodic(x - kVelocityXBackground * timeValue, kXLeft, kXRight);
  const double y0 =
      wrapPeriodic(y - kVelocityYBackground * timeValue, kYBottom, kYTop);

  const double xBar = x0 - kCenterX0;
  const double yBar = y0 - kCenterY0;
  const double radiusSquared = xBar * xBar + yBar * yBar;
  const double expHalf = std::exp(0.5 * (1.0 - radiusSquared));
  const double expFull = std::exp(1.0 - radiusSquared);

  const double deltaVelocityX =
      -(kVortexStrength / (2.0 * kPi)) * yBar * expHalf;
  const double deltaVelocityY =
      (kVortexStrength / (2.0 * kPi)) * xBar * expHalf;
  const double deltaTemperature =
      -((kGamma - 1.0) * kVortexStrength * kVortexStrength /
        (8.0 * kGamma * kPi * kPi)) *
      expFull;
  const double temperature = 1.0 + deltaTemperature;
  if (temperature <= 0.0) {
    throw std::runtime_error(
        "Isentropic vortex exact state produced non-positive temperature.");
  }

  PrimitiveState primitive;
  primitive.density =
      kDensityBackground * std::pow(temperature, 1.0 / (kGamma - 1.0));
  primitive.velocityX = kVelocityXBackground + deltaVelocityX;
  primitive.velocityY = kVelocityYBackground + deltaVelocityY;
  primitive.pressure =
      kPressureBackground * std::pow(temperature, kGamma / (kGamma - 1.0));
  return primitive;
}

Eigen::Vector4d exactConservativeState(const dgsem::EulerEquation2D& equation,
                                       double x, double y, double timeValue) {
  const PrimitiveState primitive = exactPrimitiveState(x, y, timeValue);
  return equation.primitiveToConservative(
      primitive.density, primitive.velocityX, primitive.velocityY,
      primitive.pressure);
}

Eigen::Vector4d nodalState(const dgsem::Field2D& field, int node, int element) {
  Eigen::Vector4d state = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    state(variable) = field.var(variable)(node, element);
  }
  return state;
}

ErrorSummary computeErrors(const dgsem::EulerEquation2D& equation,
                           const dgsem::DGSpatialOperator2D& spatial,
                           const dgsem::Field2D& numerical,
                           double timeValue) {
  ErrorSummary errors;

  double densityL2Squared = 0.0;
  double velocityXL2Squared = 0.0;
  double velocityYL2Squared = 0.0;
  double pressureL2Squared = 0.0;

  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(numerical, node, element);
      const Eigen::Vector4d primitiveNumerical =
          equation.conservativeToPrimitive(conservative);
      const PrimitiveState primitiveExact = exactPrimitiveState(
          spatial.physicalNodesX()(node, element),
          spatial.physicalNodesY()(node, element), timeValue);

      const double densityError = primitiveNumerical(0) - primitiveExact.density;
      const double velocityXError = primitiveNumerical(1) - primitiveExact.velocityX;
      const double velocityYError = primitiveNumerical(2) - primitiveExact.velocityY;
      const double pressureError = primitiveNumerical(3) - primitiveExact.pressure;
      const double weight =
          spatial.reference().weights()(node) * spatial.mesh().jacobians()(node, element);

      densityL2Squared += weight * densityError * densityError;
      velocityXL2Squared += weight * velocityXError * velocityXError;
      velocityYL2Squared += weight * velocityYError * velocityYError;
      pressureL2Squared += weight * pressureError * pressureError;

      errors.densityLinf = std::max(errors.densityLinf, std::abs(densityError));
      errors.velocityXLinf = std::max(errors.velocityXLinf, std::abs(velocityXError));
      errors.velocityYLinf = std::max(errors.velocityYLinf, std::abs(velocityYError));
      errors.pressureLinf = std::max(errors.pressureLinf, std::abs(pressureError));
    }
  }

  errors.densityL2 = std::sqrt(densityL2Squared);
  errors.velocityXL2 = std::sqrt(velocityXL2Squared);
  errors.velocityYL2 = std::sqrt(velocityYL2Squared);
  errors.pressureL2 = std::sqrt(pressureL2Squared);
  return errors;
}

void writeSolutionCsv(const std::filesystem::path& path,
                      const dgsem::EulerEquation2D& equation,
                      const dgsem::DGSpatialOperator2D& spatial,
                      const dgsem::Field2D& numerical, double timeValue) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open solution CSV output file: " + path.string());
  }

  out << "time,element,node,x,y,rho_numerical,rho_exact,u_numerical,u_exact,"
         "v_numerical,v_exact,p_numerical,p_exact,rho_error,u_error,v_error,p_error\n";
  out << std::setprecision(16);

  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const double x = spatial.physicalNodesX()(node, element);
      const double y = spatial.physicalNodesY()(node, element);
      const Eigen::Vector4d conservative = nodalState(numerical, node, element);
      const Eigen::Vector4d primitiveNumerical =
          equation.conservativeToPrimitive(conservative);
      const PrimitiveState primitiveExact = exactPrimitiveState(x, y, timeValue);

      out << timeValue << ',' << element << ',' << node << ',' << x << ',' << y << ','
          << primitiveNumerical(0) << ',' << primitiveExact.density << ','
          << primitiveNumerical(1) << ',' << primitiveExact.velocityX << ','
          << primitiveNumerical(2) << ',' << primitiveExact.velocityY << ','
          << primitiveNumerical(3) << ',' << primitiveExact.pressure << ','
          << (primitiveNumerical(0) - primitiveExact.density) << ','
          << (primitiveNumerical(1) - primitiveExact.velocityX) << ','
          << (primitiveNumerical(2) - primitiveExact.velocityY) << ','
          << (primitiveNumerical(3) - primitiveExact.pressure) << '\n';
    }
  }
}

void writeMetadataCsv(const std::filesystem::path& path,
                      const dgsem::OrthonormalLegendre2D& reference,
                      const ErrorSummary& errors) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open metadata CSV output file: " + path.string());
  }

  out << std::setprecision(16);
  out << "degree,num_elements_x,num_elements_y,x_left,x_right,y_bottom,y_top,gamma,"
         "background_density,background_velocity_x,background_velocity_y,"
         "background_pressure,vortex_strength,center_x0,center_y0,cfl,time_end,"
         "cond_v,density_l2_error,velocity_x_l2_error,velocity_y_l2_error,"
         "pressure_l2_error,density_linf_error,velocity_x_linf_error,"
         "velocity_y_linf_error,pressure_linf_error\n";
  out << kDegree << ',' << kNumElementsX << ',' << kNumElementsY << ',' << kXLeft << ','
      << kXRight << ',' << kYBottom << ',' << kYTop << ',' << kGamma << ','
      << kDensityBackground << ',' << kVelocityXBackground << ','
      << kVelocityYBackground << ',' << kPressureBackground << ','
      << kVortexStrength << ',' << kCenterX0 << ',' << kCenterY0 << ',' << kCfl
      << ',' << kEndTime << ',' << reference.vandermondeConditionNumber() << ','
      << errors.densityL2 << ',' << errors.velocityXL2 << ','
      << errors.velocityYL2 << ',' << errors.pressureL2 << ','
      << errors.densityLinf << ',' << errors.velocityXLinf << ','
      << errors.velocityYLinf << ',' << errors.pressureLinf << '\n';
}

}  // namespace

int main() {
  const dgsem::OrthonormalLegendre2D reference(kDegree);
  auto mesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      kXLeft, kXRight, kYBottom, kYTop, kNumElementsX, kNumElementsY, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  auto volumeFlux = std::make_shared<dgsem::EulerRanochaFlux2D>();
  auto volumeIntegral =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(volumeFlux);

  dgsem::DGSpatialOperator2D spatial(reference, mesh, equation, surfaceFlux,
                                     boundary, volumeIntegral);
  auto integrator = std::make_shared<dgsem::RK4Integrator2D>();
  dgsem::DGSolver2D solver(spatial, integrator);

  const dgsem::Field2D initialState = spatial.sample([&](double x, double y) {
    return exactConservativeState(*equation, x, y, 0.0);
  });

  const dgsem::Field2D numerical =
      solver.solveHyperbolicWithCfl(initialState, 0.0, kEndTime, kCfl);
  const ErrorSummary errors = computeErrors(*equation, spatial, numerical, kEndTime);

  const std::filesystem::path outputDir = "docs/results/2d/euler/isentropic_vortex";
  std::filesystem::create_directories(outputDir);
  const std::filesystem::path solutionCsvPath =
      outputDir / "dgsem2d_euler_isentropic_vortex_solution.csv";
  const std::filesystem::path metadataCsvPath =
      outputDir / "dgsem2d_euler_isentropic_vortex_metadata.csv";

  writeSolutionCsv(solutionCsvPath, *equation, spatial, numerical, kEndTime);
  writeMetadataCsv(metadataCsvPath, reference, errors);

  std::cout << "DGSEM 2D Euler isentropic vortex example\n";
  std::cout << "Equation       : " << equation->name() << "\n";
  std::cout << "Surface flux   : " << surfaceFlux->name() << "\n";
  std::cout << "Volume integral: " << volumeIntegral->name() << "\n";
  std::cout << "Boundary       : " << boundary->name() << "\n";
  std::cout << "Integrator     : " << integrator->name() << "\n";
  std::cout << "N = " << kDegree << ", Nx = " << kNumElementsX
            << ", Ny = " << kNumElementsY << ", tEnd = " << kEndTime
            << ", CFL = " << kCfl << "\n";
  std::cout << "gamma = " << kGamma << ", vortex strength = " << kVortexStrength
            << ", background flow = (" << kVelocityXBackground << ", "
            << kVelocityYBackground << ")\n";
  std::cout << "cond(V)        : " << reference.vandermondeConditionNumber() << "\n";
  std::cout << "Density L2/Linf    = " << errors.densityL2 << " / "
            << errors.densityLinf << "\n";
  std::cout << "Velocity-x L2/Linf = " << errors.velocityXL2 << " / "
            << errors.velocityXLinf << "\n";
  std::cout << "Velocity-y L2/Linf = " << errors.velocityYL2 << " / "
            << errors.velocityYLinf << "\n";
  std::cout << "Pressure L2/Linf   = " << errors.pressureL2 << " / "
            << errors.pressureLinf << "\n";
  std::cout << "Solution CSV   : " << solutionCsvPath << "\n";
  std::cout << "Metadata CSV   : " << metadataCsvPath << "\n";

  return 0;
}
