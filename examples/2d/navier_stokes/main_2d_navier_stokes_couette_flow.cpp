#include "dgsem2d.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>

namespace {

constexpr double kGamma = 1.4;
constexpr double kPrandtl = 0.72;
constexpr double kDynamicViscosity = 1.0e-2;
constexpr double kXLeft = 0.0;
constexpr double kXRight = 2.0;
constexpr double kYBottom = 0.0;
constexpr double kYTop = 1.0;
constexpr double kDensity0 = 1.0;
constexpr double kPressure0 = 10.0;
constexpr double kBottomWallVelocityX = 0.0;
constexpr double kTopWallVelocityX = 0.2;
constexpr double kWallTemperature = kPressure0 / kDensity0;
constexpr double kEndTime = 0.05;
constexpr double kCfl = 0.18;
constexpr double kCflParabolic = 0.1;
constexpr int kDegree = 3;
constexpr int kNumElementsX = 8;
constexpr int kNumElementsY = 8;

struct PrimitiveState {
  double density = 0.0;
  double velocityX = 0.0;
  double velocityY = 0.0;
  double pressure = 0.0;
};

struct Diagnostics {
  double mass = 0.0;
  double totalEnergy = 0.0;
  double kineticEnergy = 0.0;
  double minDensity = std::numeric_limits<double>::infinity();
  double maxDensity = 0.0;
  double minPressure = std::numeric_limits<double>::infinity();
  double maxPressure = 0.0;
  double maxMach = 0.0;
};

struct ErrorSummary {
  double velocityXL2 = 0.0;
  double velocityXLinf = 0.0;
};

double exactVelocityX(double y) {
  const double eta = (y - kYBottom) / (kYTop - kYBottom);
  return kBottomWallVelocityX +
         (kTopWallVelocityX - kBottomWallVelocityX) * eta;
}

PrimitiveState exactPrimitiveState(double, double y) {
  PrimitiveState primitive;
  primitive.density = kDensity0;
  primitive.velocityX = exactVelocityX(y);
  primitive.velocityY = 0.0;
  primitive.pressure = kPressure0;
  return primitive;
}

Eigen::Vector4d exactConservativeState(const dgsem::EulerEquation2D& equation,
                                       double x, double y) {
  const PrimitiveState primitive = exactPrimitiveState(x, y);
  return equation.primitiveToConservative(
      primitive.density, primitive.velocityX, primitive.velocityY,
      primitive.pressure);
}

Eigen::Vector4d nodalState(const dgsem::Field2D& field, int node,
                           int element) {
  Eigen::Vector4d state = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    state(variable) = field.var(variable)(node, element);
  }
  return state;
}

Diagnostics computeDiagnostics(
    const dgsem::EulerEquation2D& equation,
    const dgsem::DGHyperbolicParabolicOperator2D& spatial,
    const dgsem::Field2D& state) {
  Diagnostics diagnostics;

  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(state, node, element);
      const Eigen::Vector4d primitive =
          equation.conservativeToPrimitive(conservative);
      const double density = primitive(0);
      const double velocityX = primitive(1);
      const double velocityY = primitive(2);
      const double pressure = primitive(3);
      const double velocitySquared =
          velocityX * velocityX + velocityY * velocityY;
      const double weight =
          spatial.reference().weights()(node) *
          spatial.mesh().jacobians()(node, element);
      const double mach =
          std::sqrt(velocitySquared) / equation.soundSpeed(conservative);

      diagnostics.mass += weight * density;
      diagnostics.totalEnergy +=
          weight * conservative(dgsem::EulerEquation2D::kEnergyIndex);
      diagnostics.kineticEnergy += weight * 0.5 * density * velocitySquared;
      diagnostics.minDensity = std::min(diagnostics.minDensity, density);
      diagnostics.maxDensity = std::max(diagnostics.maxDensity, density);
      diagnostics.minPressure = std::min(diagnostics.minPressure, pressure);
      diagnostics.maxPressure = std::max(diagnostics.maxPressure, pressure);
      diagnostics.maxMach = std::max(diagnostics.maxMach, mach);
    }
  }

  return diagnostics;
}

ErrorSummary computeVelocityError(
    const dgsem::EulerEquation2D& equation,
    const dgsem::DGHyperbolicParabolicOperator2D& spatial,
    const dgsem::Field2D& numerical) {
  ErrorSummary errors;
  double velocityXL2Squared = 0.0;

  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(numerical, node, element);
      const Eigen::Vector4d primitive =
          equation.conservativeToPrimitive(conservative);
      const double y = spatial.physicalNodesY()(node, element);
      const double velocityError = primitive(1) - exactVelocityX(y);
      const double weight =
          spatial.reference().weights()(node) *
          spatial.mesh().jacobians()(node, element);

      velocityXL2Squared += weight * velocityError * velocityError;
      errors.velocityXLinf =
          std::max(errors.velocityXLinf, std::abs(velocityError));
    }
  }

  errors.velocityXL2 = std::sqrt(velocityXL2Squared);
  return errors;
}

void writeSolutionCsv(const std::filesystem::path& path,
                      const dgsem::EulerEquation2D& equation,
                      const dgsem::DGHyperbolicParabolicOperator2D& spatial,
                      const dgsem::Field2D& state, double timeValue) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open solution CSV output file: " +
                             path.string());
  }

  out << "time,element,node,x,y,rho,u,u_exact,u_error,v,p,mach,total_energy\n";
  out << std::setprecision(16);

  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(state, node, element);
      const Eigen::Vector4d primitive =
          equation.conservativeToPrimitive(conservative);
      const double x = spatial.physicalNodesX()(node, element);
      const double y = spatial.physicalNodesY()(node, element);
      const double velocityExact = exactVelocityX(y);
      const double velocitySquared =
          primitive(1) * primitive(1) + primitive(2) * primitive(2);
      const double mach =
          std::sqrt(velocitySquared) / equation.soundSpeed(conservative);

      out << timeValue << ',' << element << ',' << node << ',' << x << ','
          << y << ',' << primitive(0) << ',' << primitive(1) << ','
          << velocityExact << ',' << (primitive(1) - velocityExact) << ','
          << primitive(2) << ',' << primitive(3) << ',' << mach << ','
          << conservative(dgsem::EulerEquation2D::kEnergyIndex) << '\n';
    }
  }
}

void writeDiagnosticsCsv(const std::filesystem::path& path,
                         const Diagnostics& initial,
                         const Diagnostics& final,
                         const ErrorSummary& errors) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open diagnostics CSV output file: " +
                             path.string());
  }

  out << std::setprecision(16);
  out << "stage,mass,total_energy,kinetic_energy,min_density,max_density,"
         "min_pressure,max_pressure,max_mach,velocity_x_l2_error,"
         "velocity_x_linf_error\n";
  const auto writeRow = [&](const char* stage, const Diagnostics& diagnostics,
                            bool includeErrors) {
    out << stage << ',' << diagnostics.mass << ',' << diagnostics.totalEnergy
        << ',' << diagnostics.kineticEnergy << ',' << diagnostics.minDensity
        << ',' << diagnostics.maxDensity << ',' << diagnostics.minPressure
        << ',' << diagnostics.maxPressure << ',' << diagnostics.maxMach << ',';
    if (includeErrors) {
      out << errors.velocityXL2 << ',' << errors.velocityXLinf;
    } else {
      out << ',';
    }
    out << '\n';
  };
  writeRow("initial", initial, false);
  writeRow("final", final, true);
}

void writeMetadataCsv(const std::filesystem::path& path,
                      const dgsem::OrthonormalLegendre2D& reference,
                      const dgsem::CompressibleNavierStokesDiffusion2D& diffusion,
                      const Diagnostics& initial, const Diagnostics& final,
                      const ErrorSummary& errors) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open metadata CSV output file: " +
                             path.string());
  }

  out << std::setprecision(16);
  out << "degree,num_elements_x,num_elements_y,x_left,x_right,y_bottom,y_top,"
         "gamma,prandtl,dynamic_viscosity,thermal_conductivity,density0,"
         "pressure0,wall_temperature,bottom_wall_velocity_x,"
         "top_wall_velocity_x,cfl,cfl_parabolic,time_end,cond_v,initial_mass,"
         "final_mass,initial_total_energy,final_total_energy,"
         "initial_kinetic_energy,final_kinetic_energy,final_min_density,"
         "final_max_density,final_min_pressure,final_max_pressure,"
         "final_max_mach,velocity_x_l2_error,velocity_x_linf_error\n";
  out << kDegree << ',' << kNumElementsX << ',' << kNumElementsY << ','
      << kXLeft << ',' << kXRight << ',' << kYBottom << ',' << kYTop << ','
      << kGamma << ',' << kPrandtl << ',' << kDynamicViscosity << ','
      << diffusion.thermalConductivity() << ',' << kDensity0 << ','
      << kPressure0 << ',' << kWallTemperature << ','
      << kBottomWallVelocityX << ',' << kTopWallVelocityX << ',' << kCfl
      << ',' << kCflParabolic << ',' << kEndTime << ','
      << reference.vandermondeConditionNumber() << ',' << initial.mass << ','
      << final.mass << ',' << initial.totalEnergy << ','
      << final.totalEnergy << ',' << initial.kineticEnergy << ','
      << final.kineticEnergy << ',' << final.minDensity << ','
      << final.maxDensity << ',' << final.minPressure << ','
      << final.maxPressure << ',' << final.maxMach << ','
      << errors.velocityXL2 << ',' << errors.velocityXLinf << '\n';
}

}  // namespace

int main() {
  const dgsem::OrthonormalLegendre2D reference(kDegree);
  auto mesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      kXLeft, kXRight, kYBottom, kYTop, kNumElementsX, kNumElementsY,
      reference, dgsem::CartesianPeriodicFaces2D{true, false});
  auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto hyperbolicBoundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  auto slipWall = std::make_shared<dgsem::SlipWallEulerBoundary2D>();
  hyperbolicBoundary->registerBoundary("bottom", slipWall)
      .registerBoundary("top", slipWall);
  auto volumeFlux = std::make_shared<dgsem::EulerRanochaFlux2D>();
  auto volumeIntegral =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(volumeFlux);
  auto diffusion =
      std::make_shared<dgsem::CompressibleNavierStokesDiffusion2D>(
          *equation, kDynamicViscosity, kPrandtl);
  auto parabolicBoundary =
      std::make_shared<dgsem::ParabolicBoundaryRegistry2D>();
  parabolicBoundary
      ->registerBoundary(
          "bottom",
          std::make_shared<dgsem::NoSlipIsothermalWallNavierStokesBoundary2D>(
              Eigen::Vector2d(kBottomWallVelocityX, 0.0), kWallTemperature))
      .registerBoundary(
          "top",
          std::make_shared<dgsem::NoSlipIsothermalWallNavierStokesBoundary2D>(
              Eigen::Vector2d(kTopWallVelocityX, 0.0), kWallTemperature));

  dgsem::DGSpatialOperator2D hyperbolic(reference, mesh, equation, surfaceFlux,
                                        hyperbolicBoundary, volumeIntegral);
  auto parabolic = std::make_shared<dgsem::BR1ParabolicOperator2D>(reference, mesh, diffusion,
                                          parabolicBoundary);
  dgsem::DGHyperbolicParabolicOperator2D spatial(hyperbolic, parabolic);
  auto integrator =
      std::make_shared<dgsem::SSPRK3HyperbolicParabolicIntegrator2D>();
  dgsem::DGHyperbolicParabolicSolver2D solver(spatial, integrator);

  const dgsem::Field2D initialState = spatial.sample([&](double x, double y) {
    return exactConservativeState(*equation, x, y);
  });
  const Diagnostics initialDiagnostics =
      computeDiagnostics(*equation, spatial, initialState);

  const dgsem::Field2D numerical =
      solver.solveWithCfl(initialState, 0.0, kEndTime, kCfl, kCflParabolic);
  const Diagnostics finalDiagnostics =
      computeDiagnostics(*equation, spatial, numerical);
  const ErrorSummary errors =
      computeVelocityError(*equation, spatial, numerical);

  const std::filesystem::path outputDir =
      "docs/results/2d/navier_stokes/couette_flow";
  std::filesystem::create_directories(outputDir);
  const std::filesystem::path solutionCsvPath =
      outputDir / "dgsem2d_navier_stokes_couette_flow_solution.csv";
  const std::filesystem::path diagnosticsCsvPath =
      outputDir / "dgsem2d_navier_stokes_couette_flow_diagnostics.csv";
  const std::filesystem::path metadataCsvPath =
      outputDir / "dgsem2d_navier_stokes_couette_flow_metadata.csv";

  writeSolutionCsv(solutionCsvPath, *equation, spatial, numerical, kEndTime);
  writeDiagnosticsCsv(diagnosticsCsvPath, initialDiagnostics, finalDiagnostics,
                      errors);
  writeMetadataCsv(metadataCsvPath, reference, *diffusion, initialDiagnostics,
                   finalDiagnostics, errors);

  std::cout << "DGSEM 2D Navier-Stokes Couette flow example\n";
  std::cout << "Equation       : " << equation->name() << "\n";
  std::cout << "Diffusion      : " << diffusion->name() << "\n";
  std::cout << "Surface flux   : " << surfaceFlux->name() << "\n";
  std::cout << "Volume integral: " << volumeIntegral->name() << "\n";
  std::cout << "Hyperbolic BC  : " << hyperbolicBoundary->name() << "\n";
  std::cout << "Parabolic BC   : " << parabolicBoundary->name() << "\n";
  std::cout << "Integrator     : " << integrator->name() << "\n";
  std::cout << "N = " << kDegree << ", Nx = " << kNumElementsX
            << ", Ny = " << kNumElementsY << ", tEnd = " << kEndTime
            << ", CFL = " << kCfl
            << ", CFL_parabolic = " << kCflParabolic << "\n";
  std::cout << "mu = " << diffusion->dynamicViscosity()
            << ", Pr = " << diffusion->prandtlNumber()
            << ", kappa = " << diffusion->thermalConductivity() << "\n";
  std::cout << "Wall velocities bottom/top = " << kBottomWallVelocityX
            << " / " << kTopWallVelocityX << "\n";
  std::cout << "Velocity-x L2/Linf error   = " << errors.velocityXL2
            << " / " << errors.velocityXLinf << "\n";
  std::cout << "Mass initial/final         = " << initialDiagnostics.mass
            << " / " << finalDiagnostics.mass << "\n";
  std::cout << "Final rho min/max          = " << finalDiagnostics.minDensity
            << " / " << finalDiagnostics.maxDensity << "\n";
  std::cout << "Final p min/max            = " << finalDiagnostics.minPressure
            << " / " << finalDiagnostics.maxPressure << "\n";
  std::cout << "Final max Mach             = " << finalDiagnostics.maxMach
            << "\n";
  std::cout << "Solution CSV               : " << solutionCsvPath << "\n";
  std::cout << "Diagnostics CSV            : " << diagnosticsCsvPath << "\n";
  std::cout << "Metadata CSV               : " << metadataCsvPath << "\n";

  return 0;
}
