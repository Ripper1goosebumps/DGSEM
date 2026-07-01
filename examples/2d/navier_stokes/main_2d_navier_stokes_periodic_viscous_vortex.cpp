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

constexpr double kPi = 3.14159265358979323846;
constexpr double kGamma = 1.4;
constexpr double kPrandtl = 0.72;
constexpr double kDynamicViscosity = 2.0e-3;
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
constexpr double kEndTime = 0.1;
constexpr double kCfl = 0.18;
constexpr double kCflParabolic = 0.1;
constexpr int kDegree = 3;
constexpr int kNumElementsX = 10;
constexpr int kNumElementsY = 10;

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

PrimitiveState initialPrimitiveState(double x, double y) {
  const double xBar = x - kCenterX0;
  const double yBar = y - kCenterY0;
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
        "Periodic viscous vortex produced non-positive temperature.");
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

Eigen::Vector4d initialConservativeState(
    const dgsem::EulerEquation2D& equation, double x, double y) {
  const PrimitiveState primitive = initialPrimitiveState(x, y);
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

void writeSolutionCsv(const std::filesystem::path& path,
                      const dgsem::EulerEquation2D& equation,
                      const dgsem::DGHyperbolicParabolicOperator2D& spatial,
                      const dgsem::Field2D& state, double timeValue) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open solution CSV output file: " +
                             path.string());
  }

  out << "time,element,node,x,y,rho,u,v,p,mach,total_energy\n";
  out << std::setprecision(16);

  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(state, node, element);
      const Eigen::Vector4d primitive =
          equation.conservativeToPrimitive(conservative);
      const double velocitySquared =
          primitive(1) * primitive(1) + primitive(2) * primitive(2);
      const double mach =
          std::sqrt(velocitySquared) / equation.soundSpeed(conservative);

      out << timeValue << ',' << element << ',' << node << ','
          << spatial.physicalNodesX()(node, element) << ','
          << spatial.physicalNodesY()(node, element) << ',' << primitive(0)
          << ',' << primitive(1) << ',' << primitive(2) << ',' << primitive(3)
          << ',' << mach << ','
          << conservative(dgsem::EulerEquation2D::kEnergyIndex) << '\n';
    }
  }
}

void writeDiagnosticsCsv(const std::filesystem::path& path,
                         const Diagnostics& initial,
                         const Diagnostics& final) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open diagnostics CSV output file: " +
                             path.string());
  }

  out << std::setprecision(16);
  out << "stage,mass,total_energy,kinetic_energy,min_density,max_density,"
         "min_pressure,max_pressure,max_mach\n";
  const auto writeRow = [&](const char* stage,
                            const Diagnostics& diagnostics) {
    out << stage << ',' << diagnostics.mass << ',' << diagnostics.totalEnergy
        << ',' << diagnostics.kineticEnergy << ',' << diagnostics.minDensity
        << ',' << diagnostics.maxDensity << ',' << diagnostics.minPressure
        << ',' << diagnostics.maxPressure << ',' << diagnostics.maxMach << '\n';
  };
  writeRow("initial", initial);
  writeRow("final", final);
}

void writeMetadataCsv(const std::filesystem::path& path,
                      const dgsem::OrthonormalLegendre2D& reference,
                      const dgsem::CompressibleNavierStokesDiffusion2D& diffusion,
                      const Diagnostics& initial, const Diagnostics& final) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open metadata CSV output file: " +
                             path.string());
  }

  out << std::setprecision(16);
  out << "degree,num_elements_x,num_elements_y,x_left,x_right,y_bottom,y_top,"
         "gamma,prandtl,dynamic_viscosity,thermal_conductivity,"
         "background_density,background_velocity_x,background_velocity_y,"
         "background_pressure,vortex_strength,center_x0,center_y0,cfl,"
         "cfl_parabolic,time_end,cond_v,initial_mass,final_mass,"
         "initial_total_energy,final_total_energy,initial_kinetic_energy,"
         "final_kinetic_energy,final_min_density,final_max_density,"
         "final_min_pressure,final_max_pressure,final_max_mach\n";
  out << kDegree << ',' << kNumElementsX << ',' << kNumElementsY << ','
      << kXLeft << ',' << kXRight << ',' << kYBottom << ',' << kYTop << ','
      << kGamma << ',' << kPrandtl << ',' << kDynamicViscosity << ','
      << diffusion.thermalConductivity() << ',' << kDensityBackground << ','
      << kVelocityXBackground << ',' << kVelocityYBackground << ','
      << kPressureBackground << ',' << kVortexStrength << ',' << kCenterX0
      << ',' << kCenterY0 << ',' << kCfl << ',' << kCflParabolic << ','
      << kEndTime << ',' << reference.vandermondeConditionNumber() << ','
      << initial.mass << ',' << final.mass << ',' << initial.totalEnergy << ','
      << final.totalEnergy << ',' << initial.kineticEnergy << ','
      << final.kineticEnergy << ',' << final.minDensity << ','
      << final.maxDensity << ',' << final.minPressure << ','
      << final.maxPressure << ',' << final.maxMach << '\n';
}

}  // namespace

int main() {
  const dgsem::OrthonormalLegendre2D reference(kDegree);
  auto mesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      kXLeft, kXRight, kYBottom, kYTop, kNumElementsX, kNumElementsY,
      reference, dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  auto volumeFlux = std::make_shared<dgsem::EulerRanochaFlux2D>();
  auto volumeIntegral =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(volumeFlux);
  auto diffusion =
      std::make_shared<dgsem::CompressibleNavierStokesDiffusion2D>(
          *equation, kDynamicViscosity, kPrandtl);

  dgsem::DGSpatialOperator2D hyperbolic(reference, mesh, equation, surfaceFlux,
                                        boundary, volumeIntegral);
  auto parabolic = std::make_shared<dgsem::BR1ParabolicOperator2D>(reference, mesh, diffusion);
  dgsem::DGHyperbolicParabolicOperator2D spatial(hyperbolic, parabolic);
  auto integrator =
      std::make_shared<dgsem::SSPRK3HyperbolicParabolicIntegrator2D>();
  dgsem::DGHyperbolicParabolicSolver2D solver(spatial, integrator);

  const dgsem::Field2D initialState = spatial.sample([&](double x, double y) {
    return initialConservativeState(*equation, x, y);
  });
  const Diagnostics initialDiagnostics =
      computeDiagnostics(*equation, spatial, initialState);

  const dgsem::Field2D numerical =
      solver.solveWithCfl(initialState, 0.0, kEndTime, kCfl, kCflParabolic);
  const Diagnostics finalDiagnostics =
      computeDiagnostics(*equation, spatial, numerical);

  const std::filesystem::path outputDir =
      "docs/results/2d/navier_stokes/periodic_viscous_vortex";
  std::filesystem::create_directories(outputDir);
  const std::filesystem::path solutionCsvPath =
      outputDir / "dgsem2d_navier_stokes_periodic_viscous_vortex_solution.csv";
  const std::filesystem::path diagnosticsCsvPath =
      outputDir / "dgsem2d_navier_stokes_periodic_viscous_vortex_diagnostics.csv";
  const std::filesystem::path metadataCsvPath =
      outputDir / "dgsem2d_navier_stokes_periodic_viscous_vortex_metadata.csv";

  writeSolutionCsv(solutionCsvPath, *equation, spatial, numerical, kEndTime);
  writeDiagnosticsCsv(diagnosticsCsvPath, initialDiagnostics, finalDiagnostics);
  writeMetadataCsv(metadataCsvPath, reference, *diffusion, initialDiagnostics,
                   finalDiagnostics);

  std::cout << "DGSEM 2D Navier-Stokes periodic viscous vortex example\n";
  std::cout << "Equation       : " << equation->name() << "\n";
  std::cout << "Diffusion      : " << diffusion->name() << "\n";
  std::cout << "Surface flux   : " << surfaceFlux->name() << "\n";
  std::cout << "Volume integral: " << volumeIntegral->name() << "\n";
  std::cout << "Integrator     : " << integrator->name() << "\n";
  std::cout << "N = " << kDegree << ", Nx = " << kNumElementsX
            << ", Ny = " << kNumElementsY << ", tEnd = " << kEndTime
            << ", CFL = " << kCfl
            << ", CFL_parabolic = " << kCflParabolic << "\n";
  std::cout << "mu = " << diffusion->dynamicViscosity()
            << ", Pr = " << diffusion->prandtlNumber()
            << ", kappa = " << diffusion->thermalConductivity() << "\n";
  std::cout << "Mass initial/final         = " << initialDiagnostics.mass
            << " / " << finalDiagnostics.mass << "\n";
  std::cout << "Total energy initial/final = "
            << initialDiagnostics.totalEnergy << " / "
            << finalDiagnostics.totalEnergy << "\n";
  std::cout << "Kinetic energy initial/final = "
            << initialDiagnostics.kineticEnergy << " / "
            << finalDiagnostics.kineticEnergy << "\n";
  std::cout << "Final rho min/max = " << finalDiagnostics.minDensity << " / "
            << finalDiagnostics.maxDensity << "\n";
  std::cout << "Final p min/max   = " << finalDiagnostics.minPressure << " / "
            << finalDiagnostics.maxPressure << "\n";
  std::cout << "Final max Mach    = " << finalDiagnostics.maxMach << "\n";
  std::cout << "Solution CSV      : " << solutionCsvPath << "\n";
  std::cout << "Diagnostics CSV   : " << diagnosticsCsvPath << "\n";
  std::cout << "Metadata CSV      : " << metadataCsvPath << "\n";

  return 0;
}
