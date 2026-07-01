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
#include <string>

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
constexpr double kTolerance = 2.0e-9;
constexpr int kDegree = 3;
constexpr int kNumElementsX = 10;
constexpr int kNumElementsY = 10;
const std::filesystem::path kOutputDir =
    "docs/results/2d/navier_stokes/periodic_viscous_vortex_mpi";
const std::string kOutputBaseName = "dgsem2d_navier_stokes_periodic_mpi";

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

Diagnostics computeLocalDiagnostics(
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

Diagnostics reduceDiagnostics(const Diagnostics& local,
                              MPI_Comm communicator) {
  Diagnostics global;
  global.mass = dgsem::mpiAllReduceSum(local.mass, communicator);
  global.totalEnergy =
      dgsem::mpiAllReduceSum(local.totalEnergy, communicator);
  global.kineticEnergy =
      dgsem::mpiAllReduceSum(local.kineticEnergy, communicator);
  global.minDensity = dgsem::mpiAllReduceMin(local.minDensity, communicator);
  global.maxDensity = dgsem::mpiAllReduceMax(local.maxDensity, communicator);
  global.minPressure = dgsem::mpiAllReduceMin(local.minPressure, communicator);
  global.maxPressure = dgsem::mpiAllReduceMax(local.maxPressure, communicator);
  global.maxMach = dgsem::mpiAllReduceMax(local.maxMach, communicator);
  return global;
}

double maxDifferenceAgainstGlobal(const dgsem::Field2D& localField,
                                  const dgsem::Field2D& globalField,
                                  const dgsem::StaticLocalMesh2D& localMesh) {
  double maximum = 0.0;
  for (int localElement = 0; localElement < localMesh.numLocalElements();
       ++localElement) {
    const int globalElement = localMesh.globalElement(localElement);
    for (int variable = 0; variable < localField.numVars(); ++variable) {
      const double diff =
          (localField.var(variable).col(localElement) -
           globalField.var(variable).col(globalElement))
              .cwiseAbs()
              .maxCoeff();
      maximum = std::max(maximum, diff);
    }
  }
  return maximum;
}

void writeDiagnosticsCsv(const std::filesystem::path& path,
                         const Diagnostics& initial,
                         const Diagnostics& final) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open MPI diagnostics CSV output file: " +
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
        << ',' << diagnostics.maxPressure << ',' << diagnostics.maxMach
        << '\n';
  };
  writeRow("initial", initial);
  writeRow("final", final);
}

void writeMetadataCsv(
    const std::filesystem::path& path,
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::CompressibleNavierStokesDiffusion2D& diffusion,
    int numRanks, int globalElements, int partitionedElements,
    double initialGlobalDt, double maxSerialDifference) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open MPI metadata CSV output file: " +
                             path.string());
  }

  out << std::setprecision(16);
  out << "degree,num_elements_x,num_elements_y,x_left,x_right,y_bottom,y_top,"
         "gamma,prandtl,dynamic_viscosity,thermal_conductivity,"
         "background_density,background_velocity_x,background_velocity_y,"
         "background_pressure,vortex_strength,center_x0,center_y0,cfl,"
         "cfl_parabolic,time_end,num_ranks,global_elements,"
         "partitioned_elements,cond_v,initial_global_dt,max_serial_difference,"
         "solution_file_pattern\n";
  out << kDegree << ',' << kNumElementsX << ',' << kNumElementsY << ','
      << kXLeft << ',' << kXRight << ',' << kYBottom << ',' << kYTop << ','
      << kGamma << ',' << kPrandtl << ',' << kDynamicViscosity << ','
      << diffusion.thermalConductivity() << ',' << kDensityBackground << ','
      << kVelocityXBackground << ',' << kVelocityYBackground << ','
      << kPressureBackground << ',' << kVortexStrength << ',' << kCenterX0
      << ',' << kCenterY0 << ',' << kCfl << ',' << kCflParabolic << ','
      << kEndTime << ',' << numRanks << ',' << globalElements << ','
      << partitionedElements << ',' << reference.vandermondeConditionNumber()
      << ',' << initialGlobalDt << ',' << maxSerialDifference
      << ',' << dgsem::mpiRankFilePattern(kOutputBaseName, "solution")
      << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  dgsem::RankAwareLogger logger(mpi);

  const dgsem::OrthonormalLegendre2D reference(kDegree);
  auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  auto volumeFlux = std::make_shared<dgsem::EulerRanochaFlux2D>();
  auto volumeIntegral =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(volumeFlux);
  auto diffusion =
      std::make_shared<dgsem::CompressibleNavierStokesDiffusion2D>(
          *equation, kDynamicViscosity, kPrandtl);

  dgsem::CartesianPeriodicFaces2D periodicFaces;
  periodicFaces.x = true;
  periodicFaces.y = true;
  auto globalMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      kXLeft, kXRight, kYBottom, kYTop, kNumElementsX, kNumElementsY,
      reference, periodicFaces);
  dgsem::DGSpatialOperator2D globalHyperbolic(
      reference, globalMesh, equation, surfaceFlux, boundary, volumeIntegral);
  auto globalParabolic = std::make_shared<dgsem::BR1ParabolicOperator2D>(reference, globalMesh,
                                                diffusion);
  dgsem::DGHyperbolicParabolicOperator2D globalSpatial(globalHyperbolic,
                                                       globalParabolic);
  dgsem::DGHyperbolicParabolicSolver2D globalSolver(
      globalSpatial,
      std::make_shared<dgsem::SSPRK3HyperbolicParabolicIntegrator2D>());

  const dgsem::Field2D globalInitial =
      globalSpatial.sample([&](double x, double y) {
        return initialConservativeState(*equation, x, y);
      });
  const dgsem::Field2D globalFinal =
      globalSolver.solveWithCfl(globalInitial, 0.0, kEndTime, kCfl,
                                kCflParabolic);

  const dgsem::StaticElementPartition2D partition(
      globalMesh->numElements(), mpi.rank(), mpi.size());
  const dgsem::StaticLocalMesh2D localMesh =
      dgsem::buildStaticLocalCartesianMesh2D(*globalMesh, partition,
                                             reference);

  if (mpi.isRoot()) {
    std::filesystem::create_directories(kOutputDir);
    dgsem::removeMPIRankCsvFiles(kOutputDir, kOutputBaseName, "solution");
  }
#if DGSEM_USE_MPI
  MPI_Barrier(mpi.communicator());
#endif

  double localMaxDifference = 0.0;
  double localInitialDt = 0.0;
  Diagnostics localInitialDiagnostics;
  Diagnostics localFinalDiagnostics;
  if (localMesh.hasMesh()) {
    auto localMeshPtr = localMesh.meshPtr();
    auto localBoundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    dgsem::DGSpatialOperator2D localHyperbolic(
        reference, localMeshPtr, equation, surfaceFlux, localBoundary,
        volumeIntegral);
    auto localParabolic = std::make_shared<dgsem::BR1ParabolicOperator2D>(reference, localMeshPtr,
                                                 diffusion);
    dgsem::DGHyperbolicParabolicOperator2D localSpatial(localHyperbolic,
                                                        localParabolic);
    dgsem::DGHyperbolicParabolicSolver2D localSolver(
        localSpatial,
        std::make_shared<dgsem::SSPRK3HyperbolicParabolicIntegrator2D>());
    const dgsem::Field2D localInitial =
        dgsem::extractLocalField2D(globalInitial, localMesh);

    localInitialDiagnostics =
        computeLocalDiagnostics(*equation, localSpatial, localInitial);
    localInitialDt = localSolver.estimateGlobalHyperbolicParabolicDt(
        localInitial, kCfl, kCflParabolic, mpi.communicator());
    const dgsem::Field2D localFinal =
        localSolver.solveWithGlobalCflAndMPIInterfaceFaces(
            localInitial, 0.0, kEndTime, kCfl, kCflParabolic, localMesh,
            mpi.communicator());

    localFinalDiagnostics =
        computeLocalDiagnostics(*equation, localSpatial, localFinal);
    localMaxDifference =
        maxDifferenceAgainstGlobal(localFinal, globalFinal, localMesh);

    const std::filesystem::path solutionCsvPath =
        dgsem::mpiRankCsvPath(kOutputDir, kOutputBaseName, "solution",
                              mpi.rank());
    dgsem::writeMPIEulerStateSolutionCsv2D(
        solutionCsvPath, *equation, localSpatial.mesh(), localMesh, localFinal,
        kEndTime, mpi.rank());
  }

  const double globalMaxDifference =
      dgsem::mpiAllReduceMax(localMaxDifference, mpi.communicator());
  const double globalInitialDt =
      dgsem::mpiAllReduceMax(localInitialDt, mpi.communicator());
  const double globalLocalElements = dgsem::mpiAllReduceSum(
      static_cast<double>(localMesh.numLocalElements()), mpi.communicator());
  const int partitionedElements = static_cast<int>(globalLocalElements);
  const Diagnostics initialDiagnostics =
      reduceDiagnostics(localInitialDiagnostics, mpi.communicator());
  const Diagnostics finalDiagnostics =
      reduceDiagnostics(localFinalDiagnostics, mpi.communicator());

  if (mpi.isRoot()) {
    const std::filesystem::path diagnosticsCsvPath =
        kOutputDir / "dgsem2d_navier_stokes_periodic_mpi_diagnostics.csv";
    const std::filesystem::path metadataCsvPath =
        kOutputDir / "dgsem2d_navier_stokes_periodic_mpi_metadata.csv";
    writeDiagnosticsCsv(diagnosticsCsvPath, initialDiagnostics,
                        finalDiagnostics);
    writeMetadataCsv(metadataCsvPath, reference, *diffusion, mpi.size(),
                     globalMesh->numElements(), partitionedElements,
                     globalInitialDt, globalMaxDifference);
  }

  logger.root() << std::setprecision(16)
                << "2D Navier-Stokes periodic viscous vortex MPI example\n"
                << "  ranks              : " << mpi.size() << '\n'
                << "  degree             : " << kDegree << '\n'
                << "  global elements    : " << globalMesh->numElements()
                << '\n'
                << "  partitioned elems  : " << partitionedElements << '\n'
                << "  final time         : " << kEndTime << '\n'
                << "  CFL                : " << kCfl << '\n'
                << "  CFL parabolic      : " << kCflParabolic << '\n'
                << "  mu                 : " << diffusion->dynamicViscosity()
                << '\n'
                << "  Pr                 : " << diffusion->prandtlNumber()
                << '\n'
                << "  initial global dt  : " << globalInitialDt << '\n'
                << "  mass initial/final : " << initialDiagnostics.mass
                << " / " << finalDiagnostics.mass << '\n'
                << "  energy initial/final: " << initialDiagnostics.totalEnergy
                << " / " << finalDiagnostics.totalEnergy << '\n'
                << "  final rho min/max  : " << finalDiagnostics.minDensity
                << " / " << finalDiagnostics.maxDensity << '\n'
                << "  final p min/max    : " << finalDiagnostics.minPressure
                << " / " << finalDiagnostics.maxPressure << '\n'
                << "  final max Mach     : " << finalDiagnostics.maxMach
                << '\n'
                << "  max serial diff    : " << globalMaxDifference << '\n'
                << "  output directory   : " << kOutputDir << '\n';

  if (globalMaxDifference > kTolerance) {
    logger.rootError()
        << "MPI periodic Navier-Stokes example failed: max difference "
        << globalMaxDifference << " exceeds " << kTolerance << ".\n";
    return 1;
  }

  logger.root() << "  status             : passed\n";
  return 0;
}
