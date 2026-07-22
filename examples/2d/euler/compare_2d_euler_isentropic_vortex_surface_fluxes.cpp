#include "dgsem2d.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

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
const std::vector<int> kMeshSizes = {40};

struct PrimitiveState {
  double density = 0.0;
  double velocityX = 0.0;
  double velocityY = 0.0;
  double pressure = 0.0;
};

struct ErrorSummary {
  double densityL2 = 0.0;
  double densityLinf = 0.0;
};

struct FluxConvergenceRow {
  std::string fluxName;
  int degree = 0;
  int numElementsX = 0;
  int numElementsY = 0;
  double meshSize = 0.0;
  double densityL2Error = 0.0;
  double densityLinfError = 0.0;
  double densityL2ObservedOrder = std::numeric_limits<double>::quiet_NaN();
  double densityLinfObservedOrder = std::numeric_limits<double>::quiet_NaN();
  double expectedOrder = 0.0;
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
                                       double x, double y,
                                       double timeValue) {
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

ErrorSummary computeDensityErrors(const dgsem::EulerEquation2D& equation,
                                  const dgsem::DGSpatialOperator2D& spatial,
                                  const dgsem::Field2D& numerical,
                                  double timeValue) {
  double densityL2Squared = 0.0;
  double densityLinf = 0.0;

  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(numerical, node, element);
      const double densityNumerical = equation.density(conservative);
      const double densityExact =
          exactPrimitiveState(spatial.physicalNodesX()(node, element),
                              spatial.physicalNodesY()(node, element),
                              timeValue)
              .density;
      const double densityError = densityNumerical - densityExact;
      const double weight =
          spatial.reference().weights()(node) * spatial.mesh().jacobians()(node, element);

      densityL2Squared += weight * densityError * densityError;
      densityLinf = std::max(densityLinf, std::abs(densityError));
    }
  }

  return {std::sqrt(densityL2Squared), densityLinf};
}

std::shared_ptr<dgsem::HyperbolicNumericalFlux2D> makeSurfaceFlux(
    const std::string& fluxName) {
  if (fluxName == "Rusanov") {
    return std::make_shared<dgsem::RusanovFlux2D>();
  }
  if (fluxName == "HLL") {
    return std::make_shared<dgsem::HLLFlux2D>();
  }
  if (fluxName == "HLLC") {
    return std::make_shared<dgsem::HLLCFlux2D>();
  }
  if (fluxName == "Roe") {
    return std::make_shared<dgsem::RoeFlux2D>();
  }
  throw std::invalid_argument("Unsupported surface flux name: " + fluxName);
}

ErrorSummary runCase(const std::string& fluxName, int numElementsPerDirection) {
  const dgsem::OrthonormalLegendre2D reference(kDegree);
  auto mesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      kXLeft, kXRight, kYBottom, kYTop, numElementsPerDirection,
      numElementsPerDirection, reference, dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
  auto surfaceFlux = makeSurfaceFlux(fluxName);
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
  return computeDensityErrors(*equation, spatial, numerical, kEndTime);
}

void writeCsv(const std::filesystem::path& path,
              const std::vector<FluxConvergenceRow>& rows) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error(
        "Cannot open isentropic vortex surface-flux comparison CSV output file: " +
        path.string());
  }

  out << "flux,degree,num_elements_x,num_elements_y,mesh_size,density_l2_error,"
         "density_linf_error,density_l2_observed_order,"
         "density_linf_observed_order,expected_order\n";
  out << std::fixed << std::setprecision(16);

  for (const auto& row : rows) {
    out << row.fluxName << ',' << row.degree << ',' << row.numElementsX << ','
        << row.numElementsY << ',' << row.meshSize << ',' << row.densityL2Error
        << ',' << row.densityLinfError << ',';
    if (std::isnan(row.densityL2ObservedOrder)) {
      out << "nan,";
    } else {
      out << row.densityL2ObservedOrder << ',';
    }
    if (std::isnan(row.densityLinfObservedOrder)) {
      out << "nan,";
    } else {
      out << row.densityLinfObservedOrder << ',';
    }
    out << row.expectedOrder << '\n';
  }
}

}  // namespace

int main() {
  const std::vector<std::string> fluxNames = {"Rusanov", "HLL", "HLLC", "Roe"};
  std::vector<FluxConvergenceRow> rows;

  std::cout << "DGSEM 2D Euler isentropic vortex surface-flux comparison\n";
  std::cout << "Volume       : FluxDifferencingVolumeIntegral2D(EulerRanochaFlux2D)\n";
  std::cout << "Boundary     : Periodic\n";
  std::cout << "Integrator   : RK4\n";
  std::cout << "N = " << kDegree << ", gamma = " << kGamma
            << ", tEnd = " << kEndTime << ", CFL = " << kCfl << std::endl;

  for (const auto& fluxName : fluxNames) {
    ErrorSummary previousErrors;
    int previousMeshSize = 0;

    std::cout << "\nSurface flux = " << fluxName << std::endl;
    for (int meshSize : kMeshSizes) {
      const ErrorSummary errors = runCase(fluxName, meshSize);
      double l2ObservedOrder = std::numeric_limits<double>::quiet_NaN();
      double linfObservedOrder = std::numeric_limits<double>::quiet_NaN();

      if (previousMeshSize > 0) {
        const double refinementRatio =
            static_cast<double>(meshSize) / static_cast<double>(previousMeshSize);
        l2ObservedOrder = std::log(previousErrors.densityL2 / errors.densityL2) /
                          std::log(refinementRatio);
        linfObservedOrder =
            std::log(previousErrors.densityLinf / errors.densityLinf) /
            std::log(refinementRatio);
      }

      rows.push_back({fluxName,
                      kDegree,
                      meshSize,
                      meshSize,
                      (kXRight - kXLeft) / static_cast<double>(meshSize),
                      errors.densityL2,
                      errors.densityLinf,
                      l2ObservedOrder,
                      linfObservedOrder,
                      static_cast<double>(kDegree + 1)});

      std::cout << "Kx = " << meshSize << ", Ky = " << meshSize
                << ", density L2 = " << errors.densityL2
                << ", density Linf = " << errors.densityLinf;
      if (!std::isnan(l2ObservedOrder)) {
        std::cout << ", order(L2) = " << l2ObservedOrder
                  << ", order(Linf) = " << linfObservedOrder;
      }
      std::cout << std::endl;

      previousErrors = errors;
      previousMeshSize = meshSize;
    }
  }

  const std::filesystem::path outputDir =
      "docs/results/2d/euler/isentropic_vortex_surface_flux_comparison";
  std::filesystem::create_directories(outputDir);
  const std::filesystem::path csvPath =
      outputDir / "euler_isentropic_vortex_2d_surface_flux_comparison.csv";
  writeCsv(csvPath, rows);

  std::cout << "\nWrote surface-flux comparison CSV to: " << csvPath << std::endl;
  return 0;
}
