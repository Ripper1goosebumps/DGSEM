#include "dgsem2d.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

constexpr double kGamma = 1.4;
constexpr double kXLeft = 0.0;
constexpr double kXRight = 2.0;
constexpr double kYBottom = -1.0;
constexpr double kYTop = 1.0;
constexpr double kCfl = 0.05;
constexpr double kFinalTime = 0.01;
constexpr double kTolerance = 5.0e-11;
constexpr int kDegree = 3;
constexpr int kNumElementsX = 8;
constexpr int kNumElementsY = 16;
const std::filesystem::path kOutputDir =
    "docs/results/2d/euler/periodic_mpi";
const std::string kOutputBaseName = "dgsem2d_euler_periodic_mpi";

dgsem::Field2D sampleEulerState(const dgsem::EulerEquation2D& equation,
                                const dgsem::Mesh2D& mesh) {
  dgsem::Field2D state(equation.numVars(), mesh.numNodesPerElement(),
                       mesh.numElements());
  for (int element = 0; element < mesh.numElements(); ++element) {
    for (int node = 0; node < mesh.numNodesPerElement(); ++node) {
      const double x = mesh.x()(node, element);
      const double y = mesh.y()(node, element);
      const double density = 1.0 + 0.07 * std::sin(0.9 * x + 1.3 * y);
      const double velocityX = 0.28 + 0.05 * std::cos(1.1 * x - 0.2 * y);
      const double velocityY = -0.11 + 0.04 * std::sin(0.4 * x + 1.7 * y);
      const double pressure = 1.0 + 0.05 * std::cos(0.6 * x - 0.8 * y);
      const Eigen::Vector4d conservative =
          equation.primitiveToConservative(density, velocityX, velocityY,
                                           pressure);
      for (int variable = 0; variable < equation.numVars(); ++variable) {
        state.var(variable)(node, element) = conservative(variable);
      }
    }
  }
  return state;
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

void writeMetadataCsv(const std::filesystem::path& path,
                      const dgsem::OrthonormalLegendre2D& reference,
                      int numRanks, int globalElements,
                      int partitionedElements, double initialGlobalDt,
                      double finalDensityResidual,
                      double maxSerialDifference) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open MPI metadata CSV output file: " +
                             path.string());
  }

  out << std::setprecision(16);
  out << "degree,num_elements_x,num_elements_y,x_left,x_right,y_bottom,y_top,"
         "gamma,cfl,time_end,num_ranks,global_elements,partitioned_elements,"
         "cond_v,initial_global_dt,final_density_rhs_l2,max_serial_difference,"
         "solution_file_pattern\n";
  out << kDegree << ',' << kNumElementsX << ',' << kNumElementsY << ','
      << kXLeft << ',' << kXRight << ',' << kYBottom << ',' << kYTop << ','
      << kGamma << ',' << kCfl << ',' << kFinalTime << ',' << numRanks << ','
      << globalElements << ',' << partitionedElements << ','
      << reference.vandermondeConditionNumber() << ',' << initialGlobalDt
      << ',' << finalDensityResidual << ',' << maxSerialDifference
      << ',' << dgsem::mpiRankFilePattern(kOutputBaseName, "solution")
      << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  dgsem::RankAwareLogger logger(mpi);

  const dgsem::OrthonormalLegendre2D reference(kDegree);
  auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
  auto flux = std::make_shared<dgsem::RusanovFlux2D>();
  auto globalBoundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();

  dgsem::CartesianPeriodicFaces2D periodicFaces;
  periodicFaces.x = true;
  periodicFaces.y = true;
  auto globalMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      kXLeft, kXRight, kYBottom, kYTop, kNumElementsX, kNumElementsY,
      reference, periodicFaces);
  dgsem::DGSpatialOperator2D globalSpatial(reference, globalMesh, equation,
                                           flux, globalBoundary);
  dgsem::DGSolver2D globalSolver(
      globalSpatial, std::make_shared<dgsem::SSPRK3Integrator2D>());
  const dgsem::Field2D globalInitial =
      sampleEulerState(*equation, *globalMesh);
  const dgsem::Field2D globalFinal =
      globalSolver.solveHyperbolicWithCfl(globalInitial, 0.0, kFinalTime,
                                          kCfl);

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
  double localFinalDensityResidual = 0.0;
  if (localMesh.hasMesh()) {
    auto localMeshPtr = localMesh.meshPtr();
    auto localBoundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    dgsem::DGSpatialOperator2D localSpatial(reference, localMeshPtr, equation,
                                            flux, localBoundary);
    dgsem::DGSolver2D localSolver(
        localSpatial, std::make_shared<dgsem::SSPRK3Integrator2D>());
    const dgsem::Field2D localInitial =
        dgsem::extractLocalField2D(globalInitial, localMesh);

    localInitialDt =
        localSolver.estimateGlobalHyperbolicDt(localInitial, kCfl,
                                               mpi.communicator());
    const dgsem::Field2D localFinal =
        localSolver.solveHyperbolicWithGlobalCflAndMPIInterfaceFaces(
            localInitial, 0.0, kFinalTime, kCfl, localMesh,
            mpi.communicator());
    localMaxDifference =
        maxDifferenceAgainstGlobal(localFinal, globalFinal, localMesh);

    const dgsem::Field2D localFinalRhs =
        localSpatial.computeHyperbolicRHSWithMPIInterfaceFaces(
            localFinal, kFinalTime, localMesh, mpi.communicator());
    localFinalDensityResidual = localSpatial.globalVariableL2Norm(
        localFinalRhs, dgsem::EulerEquation2D::kDensityIndex,
        mpi.communicator());

    const std::filesystem::path solutionCsvPath =
        dgsem::mpiRankCsvPath(kOutputDir, kOutputBaseName, "solution",
                              mpi.rank());
    dgsem::writeMPIEulerStateSolutionCsv2D(
        solutionCsvPath, *equation, localSpatial.mesh(), localMesh, localFinal,
        kFinalTime, mpi.rank());
  }

  const double globalMaxDifference =
      dgsem::mpiAllReduceMax(localMaxDifference, mpi.communicator());
  const double globalInitialDt =
      dgsem::mpiAllReduceMax(localInitialDt, mpi.communicator());
  const double globalFinalDensityResidual =
      dgsem::mpiAllReduceMax(localFinalDensityResidual, mpi.communicator());
  const double globalLocalElements = dgsem::mpiAllReduceSum(
      static_cast<double>(localMesh.numLocalElements()), mpi.communicator());
  const int partitionedElements = static_cast<int>(globalLocalElements);

  if (mpi.isRoot()) {
    const std::filesystem::path metadataCsvPath =
        kOutputDir / "dgsem2d_euler_periodic_mpi_metadata.csv";
    writeMetadataCsv(metadataCsvPath, reference, mpi.size(),
                     globalMesh->numElements(), partitionedElements,
                     globalInitialDt, globalFinalDensityResidual,
                     globalMaxDifference);
  }

  logger.root() << std::setprecision(16)
                << "2D Euler periodic MPI example\n"
                << "  ranks              : " << mpi.size() << '\n'
                << "  degree             : " << kDegree << '\n'
                << "  global elements    : " << globalMesh->numElements()
                << '\n'
                << "  partitioned elems  : " << partitionedElements << '\n'
                << "  final time         : " << kFinalTime << '\n'
                << "  CFL                : " << kCfl << '\n'
                << "  initial global dt  : " << globalInitialDt << '\n'
                << "  final rho RHS L2   : " << globalFinalDensityResidual
                << '\n'
                << "  max serial diff    : " << globalMaxDifference << '\n'
                << "  output directory   : " << kOutputDir << '\n';

  if (globalMaxDifference > kTolerance) {
    logger.rootError() << "MPI periodic Euler example failed: max difference "
                       << globalMaxDifference << " exceeds " << kTolerance
                       << ".\n";
    return 1;
  }

  logger.root() << "  status             : passed\n";
  return 0;
}
