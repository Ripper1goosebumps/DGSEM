#include "dgsem2d.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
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
const std::vector<int> kMeshSizes = {20, 40, 80, 160};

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

struct ConvergenceRow {
  int degree = 0;
  int numElementsX = 0;
  int numElementsY = 0;
  int numRanks = 0;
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

Eigen::Vector4d nodalState(const dgsem::Field2D& field, int node,
                           int element) {
  Eigen::Vector4d state = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    state(variable) = field.var(variable)(node, element);
  }
  return state;
}

ErrorSummary computeGlobalDensityErrors(
    const dgsem::EulerEquation2D& equation,
    const dgsem::DGSpatialOperator2D& spatial,
    const dgsem::Field2D& numerical, double timeValue,
    MPI_Comm communicator) {
  double localL2Squared = 0.0;
  double localLinf = 0.0;

  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative =
          nodalState(numerical, node, element);
      const double densityNumerical = equation.density(conservative);
      const double densityExact =
          exactPrimitiveState(spatial.physicalNodesX()(node, element),
                              spatial.physicalNodesY()(node, element),
                              timeValue)
              .density;
      const double densityError = densityNumerical - densityExact;
      const double weight = spatial.reference().weights()(node) *
                            spatial.mesh().jacobians()(node, element);
      localL2Squared += weight * densityError * densityError;
      localLinf = std::max(localLinf, std::abs(densityError));
    }
  }

  return {std::sqrt(dgsem::mpiAllReduceSum(localL2Squared, communicator)),
          dgsem::mpiAllReduceMax(localLinf, communicator)};
}

ErrorSummary runCase(int numElementsPerDirection,
                     const dgsem::MPIEnvironment& mpi) {
  const dgsem::OrthonormalLegendre2D reference(kDegree);
  auto globalMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      kXLeft, kXRight, kYBottom, kYTop, numElementsPerDirection,
      numElementsPerDirection, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  if (mpi.size() > globalMesh->numElements()) {
    throw std::invalid_argument(
        "Isentropic-vortex MPI convergence requires no more ranks than "
        "global elements.");
  }

  const dgsem::StaticElementPartition2D partition(
      globalMesh->numElements(), mpi.rank(), mpi.size());
  const dgsem::StaticLocalMesh2D localMesh =
      dgsem::buildStaticLocalCartesianMesh2D(*globalMesh, partition,
                                             reference);
  if (!localMesh.hasMesh()) {
    throw std::runtime_error(
        "Isentropic-vortex MPI convergence produced an empty local mesh.");
  }

  auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  auto volumeFlux = std::make_shared<dgsem::EulerRanochaFlux2D>();
  auto volumeIntegral =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(volumeFlux);
  dgsem::DGSpatialOperator2D spatial(reference, localMesh.meshPtr(), equation,
                                     surfaceFlux, boundary, volumeIntegral);
  dgsem::DGSolver2D solver(
      spatial, std::make_shared<dgsem::RK4Integrator2D>());

  const dgsem::Field2D initialState =
      spatial.sample([&](double x, double y) {
        return exactConservativeState(*equation, x, y, 0.0);
      });
  const dgsem::Field2D numerical =
      solver.solveHyperbolicWithGlobalCflAndMPIInterfaceFaces(
          initialState, 0.0, kEndTime, kCfl, localMesh,
          mpi.communicator());

  const double partitionedElements = dgsem::mpiAllReduceSum(
      static_cast<double>(localMesh.numLocalElements()), mpi.communicator());
  if (static_cast<int>(partitionedElements) != globalMesh->numElements()) {
    throw std::runtime_error(
        "Isentropic-vortex MPI partition does not cover the global mesh.");
  }

  return computeGlobalDensityErrors(*equation, spatial, numerical, kEndTime,
                                    mpi.communicator());
}

void writeCsv(const std::filesystem::path& path,
              const std::vector<ConvergenceRow>& rows) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error(
        "Cannot open MPI isentropic-vortex convergence CSV output file: " +
        path.string());
  }

  out << "degree,num_elements_x,num_elements_y,num_ranks,mesh_size,"
         "density_l2_error,density_linf_error,density_l2_observed_order,"
         "density_linf_observed_order,expected_order\n";
  out << std::fixed << std::setprecision(16);
  for (const auto& row : rows) {
    out << row.degree << ',' << row.numElementsX << ',' << row.numElementsY
        << ',' << row.numRanks << ',' << row.meshSize << ','
        << row.densityL2Error << ',' << row.densityLinfError << ',';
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

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  std::vector<ConvergenceRow> rows;
  ErrorSummary previousErrors;
  int previousMeshSize = 0;

  if (mpi.isRoot()) {
    std::cout << "DGSEM 2D Euler isentropic vortex MPI convergence study\n";
    std::cout << "Surface flux : Rusanov\n";
    std::cout
        << "Volume       : FluxDifferencingVolumeIntegral2D(EulerRanochaFlux2D)\n";
    std::cout << "Boundary     : Periodic\n";
    std::cout << "Integrator   : RK4\n";
    std::cout << "MPI ranks    : " << mpi.size() << '\n';
    std::cout << "N = " << kDegree << ", gamma = " << kGamma
              << ", tEnd = " << kEndTime << ", CFL = " << kCfl
              << std::endl;
  }

  for (int meshSize : kMeshSizes) {
    const ErrorSummary errors = runCase(meshSize, mpi);
    double l2ObservedOrder = std::numeric_limits<double>::quiet_NaN();
    double linfObservedOrder = std::numeric_limits<double>::quiet_NaN();

    if (previousMeshSize > 0) {
      const double refinementRatio =
          static_cast<double>(meshSize) /
          static_cast<double>(previousMeshSize);
      l2ObservedOrder =
          std::log(previousErrors.densityL2 / errors.densityL2) /
          std::log(refinementRatio);
      linfObservedOrder =
          std::log(previousErrors.densityLinf / errors.densityLinf) /
          std::log(refinementRatio);
    }

    rows.push_back({kDegree,
                    meshSize,
                    meshSize,
                    mpi.size(),
                    (kXRight - kXLeft) / static_cast<double>(meshSize),
                    errors.densityL2,
                    errors.densityLinf,
                    l2ObservedOrder,
                    linfObservedOrder,
                    static_cast<double>(kDegree + 1)});

    if (mpi.isRoot()) {
      std::cout << "Kx = " << meshSize << ", Ky = " << meshSize
                << ", density L2 = " << errors.densityL2
                << ", density Linf = " << errors.densityLinf;
      if (!std::isnan(l2ObservedOrder)) {
        std::cout << ", order(L2) = " << l2ObservedOrder
                  << ", order(Linf) = " << linfObservedOrder;
      }
      std::cout << ", expected = " << (kDegree + 1) << std::endl;
    }

    previousErrors = errors;
    previousMeshSize = meshSize;
  }

  if (mpi.isRoot()) {
    const std::filesystem::path outputDir =
        "docs/results/2d/euler/isentropic_vortex_convergence_mpi";
    std::filesystem::create_directories(outputDir);
    const std::filesystem::path csvPath =
        outputDir / "euler_isentropic_vortex_2d_density_convergence_mpi.csv";
    writeCsv(csvPath, rows);
    std::cout << "\nWrote density convergence CSV to: " << csvPath
              << std::endl;
  }

  return 0;
}
