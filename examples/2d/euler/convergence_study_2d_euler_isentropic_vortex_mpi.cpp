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
constexpr double kXLeft = -10.0;
constexpr double kXRight = 10.0;
constexpr double kYBottom = -10.0;
constexpr double kYTop = 10.0;
constexpr double kVelocityXBackground = 1.0;
constexpr double kVelocityYBackground = 1.0;
constexpr double kCenterX0 = 0.0;
constexpr double kCenterY0 = 0.0;
constexpr double kVortexStrength = 13.5;
constexpr double kVortexRadius = 1.5;
constexpr double kMachParameter = 0.4;
constexpr double kEndTime = 20.0;
constexpr double kCfl = 0.15;
constexpr int kDegree = 3;
const std::vector<int> kMeshSizes = {160, 320};

struct PrimitiveState {
  double density = 0.0;
  double velocityX = 0.0;
  double velocityY = 0.0;
  double pressure = 0.0;
};

struct NormalizedDensityErrors {
  double densityL2 = 0.0;
  double densityLinf = 0.0;
};

struct ConvergenceRow {
  int degree = 0;
  int numElementsX = 0;
  int numElementsY = 0;
  int numRanks = 0;
  double meshSize = 0.0;
  double densityFinalExactL2Error = 0.0;
  double densityFinalExactLinfError = 0.0;
  double densityFinalExactL2ObservedOrder =
      std::numeric_limits<double>::quiet_NaN();
  double densityFinalExactLinfObservedOrder =
      std::numeric_limits<double>::quiet_NaN();
  double expectedOrder = 0.0;
};

PrimitiveState exactPrimitiveState(double x, double y, double timeValue) {
  // At tEnd the vortex has completed one full traversal of the periodic
  // domain. Resetting to t = 0 mirrors the paper's reference elixir.
  if (timeValue == kEndTime) {
    timeValue = 0.0;
  }

  const double centerX =
      kCenterX0 + kVelocityXBackground * timeValue;
  const double centerY =
      kCenterY0 + kVelocityYBackground * timeValue;
  const double deltaX = x - centerX;
  const double deltaY = y - centerY;
  const double radiusSquared = deltaX * deltaX + deltaY * deltaY;
  const double f =
      (1.0 - radiusSquared) /
      (2.0 * kVortexRadius * kVortexRadius);
  const double thermodynamicBase =
      1.0 -
      std::pow(kVortexStrength * kMachParameter / kPi, 2) *
          (kGamma - 1.0) * std::exp(2.0 * f) / 8.0;
  if (!(thermodynamicBase > 0.0)) {
    throw std::runtime_error(
        "Isentropic vortex exact state produced a non-positive "
        "thermodynamic base.");
  }

  const double perturbationScale =
      kVortexStrength / (2.0 * kPi * kVortexRadius) * std::exp(f);

  PrimitiveState primitive;
  primitive.density =
      std::pow(thermodynamicBase, 1.0 / (kGamma - 1.0));
  primitive.velocityX =
      kVelocityXBackground + perturbationScale * deltaY;
  primitive.velocityY =
      kVelocityYBackground - perturbationScale * deltaX;
  primitive.pressure =
      std::pow(primitive.density, kGamma) /
      (kGamma * kMachParameter * kMachParameter);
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

NormalizedDensityErrors computeGlobalNormalizedDensityErrors(
    const dgsem::OrthonormalLegendre2D& solutionReference,
    const dgsem::StaticLocalMesh2D& localMesh,
    const dgsem::Field2D& numerical, int numElementsX, int numElementsY,
    double timeValue, MPI_Comm communicator) {
  if (numElementsX <= 0 || numElementsY <= 0) {
    throw std::invalid_argument(
        "Normalized error calculation requires positive mesh dimensions.");
  }
  if (numerical.numVars() <= dgsem::EulerEquation2D::kDensityIndex ||
      numerical.numNodesPerElement() != solutionReference.numNodes() ||
      numerical.numElements() != localMesh.numLocalElements()) {
    throw std::invalid_argument(
        "Normalized error calculation received an incompatible field.");
  }
  const int postprocessingDegree = 2 * solutionReference.degree() + 3;
  const dgsem::OrthonormalLegendre2D postReference(postprocessingDegree);
  const Eigen::MatrixXd nodalToModal =
      solutionReference.vandermonde().colPivHouseholderQr().solve(
          Eigen::MatrixXd::Identity(solutionReference.numNodes(),
                                    solutionReference.numNodes()));
  Eigen::MatrixXd interpolation(postReference.numNodes(),
                                solutionReference.numNodes());
  for (int node = 0; node < postReference.numNodes(); ++node) {
    interpolation.row(node) =
        solutionReference
            .evalBasis(postReference.rNodes()(node),
                       postReference.sNodes()(node))
            .transpose() *
        nodalToModal;
  }

  const double dx =
      (kXRight - kXLeft) / static_cast<double>(numElementsX);
  const double dy =
      (kYTop - kYBottom) / static_cast<double>(numElementsY);
  const double elementJacobian = 0.25 * dx * dy;
  const double domainArea =
      (kXRight - kXLeft) * (kYTop - kYBottom);
  if (!(domainArea > 0.0)) {
    throw std::invalid_argument(
        "Normalized error calculation requires positive domain area.");
  }

  double localL2Squared = 0.0;
  double localLinf = 0.0;
  for (int localElement = 0;
       localElement < localMesh.numLocalElements(); ++localElement) {
    const int globalElement = localMesh.globalElement(localElement);
    const int elementX = globalElement % numElementsX;
    const int elementY = globalElement / numElementsX;
    if (elementY >= numElementsY) {
      throw std::out_of_range(
          "Local element index lies outside the Cartesian mesh.");
    }

    const Eigen::VectorXd nodalDensity =
        numerical.var(dgsem::EulerEquation2D::kDensityIndex)
            .col(localElement);
    const Eigen::VectorXd postDensity = interpolation * nodalDensity;
    for (int node = 0; node < postReference.numNodes(); ++node) {
      const double r = postReference.rNodes()(node);
      const double s = postReference.sNodes()(node);
      const double x =
          kXLeft +
          (static_cast<double>(elementX) + 0.5 * (r + 1.0)) * dx;
      const double y =
          kYBottom +
          (static_cast<double>(elementY) + 0.5 * (s + 1.0)) * dy;
      const double densityExact =
          exactPrimitiveState(x, y, timeValue).density;
      const double densityError = postDensity(node) - densityExact;
      const double quadratureWeight =
          postReference.weights()(node) * elementJacobian;
      localL2Squared +=
          quadratureWeight * densityError * densityError;
      localLinf = std::max(localLinf, std::abs(densityError));
    }
  }

  const double globalL2Squared =
      dgsem::mpiAllReduceSum(localL2Squared, communicator);
  const double globalLinf =
      dgsem::mpiAllReduceMax(localLinf, communicator);
  return {std::sqrt(globalL2Squared / domainArea), globalLinf};
}

NormalizedDensityErrors runCase(int numElementsPerDirection,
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
  auto surfaceFlux = std::make_shared<dgsem::HLLCFlux2D>();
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

  return computeGlobalNormalizedDensityErrors(
      reference, localMesh, numerical, numElementsPerDirection,
      numElementsPerDirection, kEndTime, mpi.communicator());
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
         "density_final_exact_rms_l2_error,density_final_exact_linf_error,"
         "density_final_exact_l2_observed_order,"
         "density_final_exact_linf_observed_order,expected_order\n";
  out << std::fixed << std::setprecision(16);
  for (const auto& row : rows) {
    const auto writeOptional = [&](double value) {
      if (std::isnan(value)) {
        out << "nan";
      } else {
        out << value;
      }
    };

    out << row.degree << ',' << row.numElementsX << ',' << row.numElementsY
        << ',' << row.numRanks << ',' << row.meshSize << ','
        << row.densityFinalExactL2Error << ','
        << row.densityFinalExactLinfError << ',';
    writeOptional(row.densityFinalExactL2ObservedOrder);
    out << ',';
    writeOptional(row.densityFinalExactLinfObservedOrder);
    out << ',' << row.expectedOrder << '\n';
  }
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  std::vector<ConvergenceRow> rows;
  NormalizedDensityErrors previousErrors;
  int previousMeshSize = 0;

  if (mpi.isRoot()) {
    std::cout << "DGSEM 2D Euler isentropic vortex MPI convergence study\n";
    std::cout << "Surface flux : HLLC\n";
    std::cout << "Volume       : FluxDifferencingVolumeIntegral2D(EulerRanochaFlux2D)\n";
    std::cout << "Error norm   : RMS L2 = sqrt(integral(error^2) / domain area), "
                 "Linf = max(abs(error))\n";
    std::cout << "Diagnostic   : final exact only\n";
    std::cout << "Boundary     : Periodic\n";
    std::cout << "Integrator   : RK4\n";
    std::cout << "MPI ranks    : " << mpi.size() << '\n';
    std::cout << "N = " << kDegree << ", gamma = " << kGamma
              << ", S = " << kVortexStrength
              << ", R = " << kVortexRadius
              << ", M = " << kMachParameter
              << ", v_inf = (" << kVelocityXBackground << ", "
              << kVelocityYBackground << ")"
              << ", center = (" << kCenterX0 << ", " << kCenterY0 << ")"
              << ", domain = [-10,10]^2, tEnd = " << kEndTime
              << ", CFL = " << kCfl << std::endl;
  }

  for (int meshSize : kMeshSizes) {
    const NormalizedDensityErrors errors = runCase(meshSize, mpi);
    double finalExactL2ObservedOrder =
        std::numeric_limits<double>::quiet_NaN();
    double finalExactLinfObservedOrder =
        std::numeric_limits<double>::quiet_NaN();

    if (previousMeshSize > 0) {
      const double refinementRatio =
          static_cast<double>(meshSize) /
          static_cast<double>(previousMeshSize);
      const double logRefinementRatio = std::log(refinementRatio);
      finalExactL2ObservedOrder =
          std::log(previousErrors.densityL2 / errors.densityL2) /
          logRefinementRatio;
      finalExactLinfObservedOrder =
          std::log(previousErrors.densityLinf / errors.densityLinf) /
          logRefinementRatio;
    }

    ConvergenceRow row;
    row.degree = kDegree;
    row.numElementsX = meshSize;
    row.numElementsY = meshSize;
    row.numRanks = mpi.size();
    row.meshSize =
        (kXRight - kXLeft) / static_cast<double>(meshSize);
    row.densityFinalExactL2Error = errors.densityL2;
    row.densityFinalExactLinfError = errors.densityLinf;
    row.densityFinalExactL2ObservedOrder = finalExactL2ObservedOrder;
    row.densityFinalExactLinfObservedOrder = finalExactLinfObservedOrder;
    row.expectedOrder = static_cast<double>(kDegree + 1);
    rows.push_back(row);

    if (mpi.isRoot()) {
      std::cout << "Kx = " << meshSize << ", Ky = " << meshSize
                << ", final exact density RMS L2 = " << errors.densityL2
                << ", density Linf = " << errors.densityLinf;
      if (!std::isnan(finalExactL2ObservedOrder)) {
        std::cout << ", order(L2) = " << finalExactL2ObservedOrder
                  << ", order(Linf) = " << finalExactLinfObservedOrder;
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
