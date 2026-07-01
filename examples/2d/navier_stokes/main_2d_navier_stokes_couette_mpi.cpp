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
constexpr double kTolerance = 2.0e-9;
constexpr int kDegree = 3;
constexpr int kNumElementsX = 8;
constexpr int kNumElementsY = 8;
const std::filesystem::path kOutputDir =
    "docs/results/2d/navier_stokes/couette_flow_mpi";
const std::string kOutputBaseName = "dgsem2d_navier_stokes_couette_mpi";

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

struct ErrorAccumulation {
  double velocityXL2Squared = 0.0;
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

ErrorAccumulation computeLocalVelocityError(
    const dgsem::EulerEquation2D& equation,
    const dgsem::DGHyperbolicParabolicOperator2D& spatial,
    const dgsem::Field2D& numerical) {
  ErrorAccumulation errors;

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

      errors.velocityXL2Squared += weight * velocityError * velocityError;
      errors.velocityXLinf =
          std::max(errors.velocityXLinf, std::abs(velocityError));
    }
  }

  return errors;
}

ErrorAccumulation reduceErrors(const ErrorAccumulation& local,
                               MPI_Comm communicator) {
  ErrorAccumulation global;
  global.velocityXL2Squared =
      dgsem::mpiAllReduceSum(local.velocityXL2Squared, communicator);
  global.velocityXLinf =
      dgsem::mpiAllReduceMax(local.velocityXLinf, communicator);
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

std::shared_ptr<dgsem::HyperbolicBoundaryRegistry2D>
makeHyperbolicBoundary() {
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  auto slipWall = std::make_shared<dgsem::SlipWallEulerBoundary2D>();
  boundary->registerBoundary("bottom", slipWall)
      .registerBoundary("top", slipWall);
  return boundary;
}

std::shared_ptr<dgsem::ParabolicBoundaryRegistry2D>
makeParabolicBoundary() {
  auto boundary = std::make_shared<dgsem::ParabolicBoundaryRegistry2D>();
  boundary
      ->registerBoundary(
          "bottom",
          std::make_shared<dgsem::NoSlipIsothermalWallNavierStokesBoundary2D>(
              Eigen::Vector2d(kBottomWallVelocityX, 0.0), kWallTemperature))
      .registerBoundary(
          "top",
          std::make_shared<dgsem::NoSlipIsothermalWallNavierStokesBoundary2D>(
              Eigen::Vector2d(kTopWallVelocityX, 0.0), kWallTemperature));
  return boundary;
}

void writeLocalSolutionCsv(
    const std::filesystem::path& path,
    const dgsem::EulerEquation2D& equation,
    const dgsem::DGHyperbolicParabolicOperator2D& spatial,
    const dgsem::StaticLocalMesh2D& localMesh, const dgsem::Field2D& state,
    double timeValue, int rank) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open MPI solution CSV output file: " +
                             path.string());
  }

  out << "time,rank,local_element,global_element,node,x,y,rho,u,u_exact,"
         "u_error,v,p,mach,total_energy\n";
  out << std::setprecision(16);

  for (int localElement = 0; localElement < localMesh.numLocalElements();
       ++localElement) {
    const int globalElement = localMesh.globalElement(localElement);
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative =
          nodalState(state, node, localElement);
      const Eigen::Vector4d primitive =
          equation.conservativeToPrimitive(conservative);
      const double x = spatial.physicalNodesX()(node, localElement);
      const double y = spatial.physicalNodesY()(node, localElement);
      const double velocityExact = exactVelocityX(y);
      const double velocitySquared =
          primitive(1) * primitive(1) + primitive(2) * primitive(2);
      const double mach =
          std::sqrt(velocitySquared) / equation.soundSpeed(conservative);

      out << timeValue << ',' << rank << ',' << localElement << ','
          << globalElement << ',' << node << ',' << x << ',' << y << ','
          << primitive(0) << ',' << primitive(1) << ',' << velocityExact
          << ',' << (primitive(1) - velocityExact) << ',' << primitive(2)
          << ',' << primitive(3) << ',' << mach << ','
          << conservative(dgsem::EulerEquation2D::kEnergyIndex) << '\n';
    }
  }
}

void writeDiagnosticsCsv(const std::filesystem::path& path,
                         const Diagnostics& initial,
                         const Diagnostics& final,
                         const ErrorAccumulation& errors,
                         double maxSerialDifference) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open MPI diagnostics CSV output file: " +
                             path.string());
  }

  out << std::setprecision(16);
  out << "stage,mass,total_energy,kinetic_energy,min_density,max_density,"
         "min_pressure,max_pressure,max_mach,velocity_x_l2_error,"
         "velocity_x_linf_error,max_serial_difference\n";
  const auto writeRow = [&](const char* stage,
                            const Diagnostics& diagnostics,
                            bool includeErrors) {
    out << stage << ',' << diagnostics.mass << ',' << diagnostics.totalEnergy
        << ',' << diagnostics.kineticEnergy << ',' << diagnostics.minDensity
        << ',' << diagnostics.maxDensity << ',' << diagnostics.minPressure
        << ',' << diagnostics.maxPressure << ',' << diagnostics.maxMach << ',';
    if (includeErrors) {
      out << std::sqrt(errors.velocityXL2Squared) << ','
          << errors.velocityXLinf << ',' << maxSerialDifference;
    } else {
      out << ",,";
    }
    out << '\n';
  };
  writeRow("initial", initial, false);
  writeRow("final", final, true);
}

void writeMetadataCsv(
    const std::filesystem::path& path,
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::CompressibleNavierStokesDiffusion2D& diffusion,
    int numRanks, int globalElements, int partitionedElements,
    double initialGlobalDt, const Diagnostics& initial,
    const Diagnostics& final, const ErrorAccumulation& errors,
    double maxSerialDifference) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open MPI metadata CSV output file: " +
                             path.string());
  }

  out << std::setprecision(16);
  out << "degree,num_elements_x,num_elements_y,x_left,x_right,y_bottom,y_top,"
         "gamma,prandtl,dynamic_viscosity,thermal_conductivity,density0,"
         "pressure0,wall_temperature,bottom_wall_velocity_x,"
         "top_wall_velocity_x,cfl,cfl_parabolic,time_end,num_ranks,"
         "global_elements,partitioned_elements,cond_v,initial_global_dt,"
         "initial_mass,final_mass,initial_total_energy,final_total_energy,"
         "initial_kinetic_energy,final_kinetic_energy,final_min_density,"
         "final_max_density,final_min_pressure,final_max_pressure,"
         "final_max_mach,velocity_x_l2_error,velocity_x_linf_error,"
         "max_serial_difference,solution_file_pattern\n";
  out << kDegree << ',' << kNumElementsX << ',' << kNumElementsY << ','
      << kXLeft << ',' << kXRight << ',' << kYBottom << ',' << kYTop << ','
      << kGamma << ',' << kPrandtl << ',' << kDynamicViscosity << ','
      << diffusion.thermalConductivity() << ',' << kDensity0 << ','
      << kPressure0 << ',' << kWallTemperature << ','
      << kBottomWallVelocityX << ',' << kTopWallVelocityX << ',' << kCfl
      << ',' << kCflParabolic << ',' << kEndTime << ',' << numRanks << ','
      << globalElements << ',' << partitionedElements << ','
      << reference.vandermondeConditionNumber() << ',' << initialGlobalDt
      << ',' << initial.mass << ',' << final.mass << ','
      << initial.totalEnergy << ',' << final.totalEnergy << ','
      << initial.kineticEnergy << ',' << final.kineticEnergy << ','
      << final.minDensity << ',' << final.maxDensity << ','
      << final.minPressure << ',' << final.maxPressure << ','
      << final.maxMach << ',' << std::sqrt(errors.velocityXL2Squared) << ','
      << errors.velocityXLinf << ',' << maxSerialDifference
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
  auto volumeFlux = std::make_shared<dgsem::EulerRanochaFlux2D>();
  auto volumeIntegral =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(volumeFlux);
  auto diffusion =
      std::make_shared<dgsem::CompressibleNavierStokesDiffusion2D>(
          *equation, kDynamicViscosity, kPrandtl);

  dgsem::CartesianPeriodicFaces2D periodicFaces;
  periodicFaces.x = true;
  auto globalMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      kXLeft, kXRight, kYBottom, kYTop, kNumElementsX, kNumElementsY,
      reference, periodicFaces);
  dgsem::DGSpatialOperator2D globalHyperbolic(
      reference, globalMesh, equation, surfaceFlux, makeHyperbolicBoundary(),
      volumeIntegral);
  auto globalParabolic = std::make_shared<dgsem::BR1ParabolicOperator2D>(
      reference, globalMesh, diffusion, makeParabolicBoundary());
  dgsem::DGHyperbolicParabolicOperator2D globalSpatial(globalHyperbolic,
                                                       globalParabolic);
  dgsem::DGHyperbolicParabolicSolver2D globalSolver(
      globalSpatial,
      std::make_shared<dgsem::SSPRK3HyperbolicParabolicIntegrator2D>());

  const dgsem::Field2D globalInitial =
      globalSpatial.sample([&](double x, double y) {
        return exactConservativeState(*equation, x, y);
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
  ErrorAccumulation localErrors;

  if (localMesh.hasMesh()) {
    auto localMeshPtr = localMesh.meshPtr();
    dgsem::DGSpatialOperator2D localHyperbolic(
        reference, localMeshPtr, equation, surfaceFlux,
        makeHyperbolicBoundary(), volumeIntegral);
    auto localParabolic = std::make_shared<dgsem::BR1ParabolicOperator2D>(
        reference, localMeshPtr, diffusion, makeParabolicBoundary());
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
    localErrors =
        computeLocalVelocityError(*equation, localSpatial, localFinal);
    localMaxDifference =
        maxDifferenceAgainstGlobal(localFinal, globalFinal, localMesh);

    const std::filesystem::path solutionCsvPath =
        dgsem::mpiRankCsvPath(kOutputDir, kOutputBaseName, "solution",
                              mpi.rank());
    writeLocalSolutionCsv(solutionCsvPath, *equation, localSpatial, localMesh,
                          localFinal, kEndTime, mpi.rank());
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
  const ErrorAccumulation errors =
      reduceErrors(localErrors, mpi.communicator());

  if (mpi.isRoot()) {
    const std::filesystem::path diagnosticsCsvPath =
        kOutputDir / "dgsem2d_navier_stokes_couette_mpi_diagnostics.csv";
    const std::filesystem::path metadataCsvPath =
        kOutputDir / "dgsem2d_navier_stokes_couette_mpi_metadata.csv";
    writeDiagnosticsCsv(diagnosticsCsvPath, initialDiagnostics,
                        finalDiagnostics, errors, globalMaxDifference);
    writeMetadataCsv(metadataCsvPath, reference, *diffusion, mpi.size(),
                     globalMesh->numElements(), partitionedElements,
                     globalInitialDt, initialDiagnostics, finalDiagnostics,
                     errors, globalMaxDifference);
  }

  logger.root() << std::setprecision(16)
                << "2D Navier-Stokes Couette flow MPI example\n"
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
                << "  wall u bottom/top  : " << kBottomWallVelocityX
                << " / " << kTopWallVelocityX << '\n'
                << "  initial global dt  : " << globalInitialDt << '\n'
                << "  mass initial/final : " << initialDiagnostics.mass
                << " / " << finalDiagnostics.mass << '\n'
                << "  final rho min/max  : " << finalDiagnostics.minDensity
                << " / " << finalDiagnostics.maxDensity << '\n'
                << "  final p min/max    : " << finalDiagnostics.minPressure
                << " / " << finalDiagnostics.maxPressure << '\n'
                << "  final max Mach     : " << finalDiagnostics.maxMach
                << '\n'
                << "  velocity u L2/Linf : "
                << std::sqrt(errors.velocityXL2Squared) << " / "
                << errors.velocityXLinf << '\n'
                << "  max serial diff    : " << globalMaxDifference << '\n'
                << "  output directory   : " << kOutputDir << '\n';

  if (globalMaxDifference > kTolerance) {
    logger.rootError()
        << "MPI Couette Navier-Stokes example failed: max difference "
        << globalMaxDifference << " exceeds " << kTolerance << ".\n";
    return 1;
  }

  logger.root() << "  status             : passed\n";
  return 0;
}
