#include "dgsem2d.hpp"

#include <array>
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
constexpr double kXRight = 1.0;
constexpr double kYBottom = 0.0;
constexpr double kYTop = 1.0;
constexpr double kAmplitude = 1.0;
constexpr double kOmega = 2.0 * kPi;
constexpr double kWaveNumberX = 2.0 * kPi;
constexpr double kWaveNumberY = 2.0 * kPi;
constexpr double kEndTime = 1.0;
constexpr double kCfl = 0.3;
constexpr int kDegree = 3;
constexpr int kNumVars = 4;
const std::vector<int> kMeshSizes = {20, 40, 80, 160, 320, 640};
const std::array<const char*, kNumVars> kVariableNames = {
    "density", "momentum_x", "momentum_y", "energy"};
const std::array<const char*, kNumVars> kVariableLabels = {
    "rho", "rho*u", "rho*v", "E"};

struct ErrorSummary {
  std::array<double, kNumVars> l2{};
  std::array<double, kNumVars> linf{};
  double totalL2 = 0.0;
  double totalLinf = 0.0;
};

struct ConvergenceRow {
  int degree = 0;
  int numElementsX = 0;
  int numElementsY = 0;
  int numRanks = 0;
  double meshSize = 0.0;
  ErrorSummary errors;
  std::array<double, kNumVars> l2ObservedOrder{};
  std::array<double, kNumVars> linfObservedOrder{};
  double totalL2ObservedOrder = std::numeric_limits<double>::quiet_NaN();
  double totalLinfObservedOrder = std::numeric_limits<double>::quiet_NaN();
  double expectedOrder = 0.0;
};

double phase(double x, double y, double timeValue) {
  return kOmega * timeValue - kWaveNumberX * x - kWaveNumberY * y;
}

Eigen::Vector4d exactConservativeState(const dgsem::EulerEquation2D& equation,
                                       double x, double y,
                                       double timeValue) {
  const double sinusoid = std::sin(phase(x, y, timeValue));
  const double density = 2.0 + kAmplitude * sinusoid;
  const double pressure = 2.0 + kAmplitude * sinusoid;
  return equation.primitiveToConservative(density, 0.0, 0.0, pressure);
}

Eigen::Vector4d sourceTerm(double x, double y, double timeValue) {
  const double cosine = std::cos(phase(x, y, timeValue));
  Eigen::Vector4d source = Eigen::Vector4d::Zero();
  source(dgsem::EulerEquation2D::kDensityIndex) =
      kOmega * kAmplitude * cosine;
  source(dgsem::EulerEquation2D::kMomentumXIndex) =
      -kWaveNumberX * kAmplitude * cosine;
  source(dgsem::EulerEquation2D::kMomentumYIndex) =
      -kWaveNumberY * kAmplitude * cosine;
  source(dgsem::EulerEquation2D::kEnergyIndex) =
      kOmega * kAmplitude * cosine / (kGamma - 1.0);
  return source;
}

dgsem::Field2D sourceField(const dgsem::DGSpatialOperator2D& spatial,
                           double timeValue) {
  dgsem::Field2D source(spatial.numVariables(), spatial.numNodesPerElement(),
                        spatial.numElements());
  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d nodalSource =
          sourceTerm(spatial.physicalNodesX()(node, element),
                     spatial.physicalNodesY()(node, element), timeValue);
      for (int variable = 0; variable < spatial.numVariables(); ++variable) {
        source.var(variable)(node, element) = nodalSource(variable);
      }
    }
  }
  return source;
}

dgsem::Field2D computeRhsWithSource(
    const dgsem::DGSpatialOperator2D& spatial,
    const dgsem::StaticLocalMesh2D& localMesh,
    const dgsem::MPIInterfaceExchangeCache2D& exchangeCache,
    const dgsem::Field2D& state, double timeValue) {
  dgsem::Field2D rhs = spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
      state, timeValue, localMesh, exchangeCache);
  rhs += sourceField(spatial, timeValue);
  return rhs;
}

void rk4StepWithSource(const dgsem::DGSpatialOperator2D& spatial,
                       const dgsem::StaticLocalMesh2D& localMesh,
                       dgsem::Field2D& state, double timeValue, double dt,
                       MPI_Comm communicator) {
  const dgsem::MPIInterfaceExchangeCache2D exchangeCache(
      localMesh, spatial.reference(), communicator);

  const dgsem::Field2D k1 =
      computeRhsWithSource(spatial, localMesh, exchangeCache, state, timeValue);
  const dgsem::Field2D k2 = computeRhsWithSource(
      spatial, localMesh, exchangeCache, state + 0.5 * dt * k1,
      timeValue + 0.5 * dt);
  const dgsem::Field2D k3 = computeRhsWithSource(
      spatial, localMesh, exchangeCache, state + 0.5 * dt * k2,
      timeValue + 0.5 * dt);
  const dgsem::Field2D k4 = computeRhsWithSource(
      spatial, localMesh, exchangeCache, state + dt * k3, timeValue + dt);

  state += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}

dgsem::Field2D solveWithSource(const dgsem::DGSpatialOperator2D& spatial,
                               const dgsem::StaticLocalMesh2D& localMesh,
                               const dgsem::Field2D& initialState, double t0,
                               double tEnd, double cfl,
                               MPI_Comm communicator) {
  dgsem::Field2D state = initialState;
  double timeValue = t0;

  while (timeValue < tEnd) {
    const double dtEstimate =
        spatial.estimateGlobalHyperbolicDt(state, cfl, communicator);
    const double dt = std::min(dtEstimate, tEnd - timeValue);
    if (!(dt > 0.0) || !std::isfinite(dt)) {
      throw std::runtime_error(
          "Sinusoidal MMS MPI convergence produced an invalid time step.");
    }
    rk4StepWithSource(spatial, localMesh, state, timeValue, dt, communicator);
    timeValue += dt;
  }

  return state;
}

ErrorSummary computeGlobalErrors(const dgsem::EulerEquation2D& equation,
                                 const dgsem::DGSpatialOperator2D& spatial,
                                 const dgsem::Field2D& numerical,
                                 double timeValue, MPI_Comm communicator) {
  std::array<double, kNumVars> localL2Squared{};
  std::array<double, kNumVars> localLinf{};

  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d exact =
          exactConservativeState(equation, spatial.physicalNodesX()(node, element),
                                 spatial.physicalNodesY()(node, element),
                                 timeValue);
      const double weight = spatial.reference().weights()(node) *
                            spatial.mesh().jacobians()(node, element);
      for (int variable = 0; variable < kNumVars; ++variable) {
        const double error =
            numerical.var(variable)(node, element) - exact(variable);
        localL2Squared[variable] += weight * error * error;
        localLinf[variable] = std::max(localLinf[variable], std::abs(error));
      }
    }
  }

  ErrorSummary summary;
  double totalL2Squared = 0.0;
  for (int variable = 0; variable < kNumVars; ++variable) {
    const double globalL2Squared =
        dgsem::mpiAllReduceSum(localL2Squared[variable], communicator);
    summary.l2[variable] = std::sqrt(globalL2Squared);
    summary.linf[variable] =
        dgsem::mpiAllReduceMax(localLinf[variable], communicator);
    totalL2Squared += globalL2Squared;
    summary.totalLinf = std::max(summary.totalLinf, summary.linf[variable]);
  }
  summary.totalL2 = std::sqrt(totalL2Squared);
  return summary;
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
        "Sinusoidal MMS MPI convergence requires no more ranks than global "
        "elements.");
  }

  const dgsem::StaticElementPartition2D partition(
      globalMesh->numElements(), mpi.rank(), mpi.size());
  const dgsem::StaticLocalMesh2D localMesh =
      dgsem::buildStaticLocalCartesianMesh2D(*globalMesh, partition,
                                             reference);
  if (!localMesh.hasMesh()) {
    throw std::runtime_error(
        "Sinusoidal MMS MPI convergence produced an empty local mesh.");
  }

  auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  auto volumeIntegral = std::make_shared<dgsem::StandardVolumeIntegral2D>();
  dgsem::DGSpatialOperator2D spatial(reference, localMesh.meshPtr(), equation,
                                     surfaceFlux, boundary, volumeIntegral);

  const dgsem::Field2D initialState =
      spatial.sample([&](double x, double y) {
        return exactConservativeState(*equation, x, y, 0.0);
      });
  const dgsem::Field2D numerical =
      solveWithSource(spatial, localMesh, initialState, 0.0, kEndTime, kCfl,
                      mpi.communicator());

  const double partitionedElements = dgsem::mpiAllReduceSum(
      static_cast<double>(localMesh.numLocalElements()), mpi.communicator());
  if (static_cast<int>(partitionedElements) != globalMesh->numElements()) {
    throw std::runtime_error(
        "Sinusoidal MMS MPI partition does not cover the global mesh.");
  }

  return computeGlobalErrors(*equation, spatial, numerical, kEndTime,
                             mpi.communicator());
}

double observedOrder(double previousError, double currentError,
                     double refinementRatio) {
  if (!(previousError > 0.0) || !(currentError > 0.0) ||
      !(refinementRatio > 0.0)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return std::log(previousError / currentError) / std::log(refinementRatio);
}

void writeMaybeNan(std::ostream& out, double value) {
  if (std::isnan(value)) {
    out << "nan";
  } else {
    out << value;
  }
}

void writeCsv(const std::filesystem::path& path,
              const std::vector<ConvergenceRow>& rows) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error(
        "Cannot open sinusoidal Euler MMS MPI convergence CSV output file: " +
        path.string());
  }

  out << "degree,num_elements_x,num_elements_y,num_ranks,mesh_size";
  for (const char* name : kVariableNames) {
    out << ',' << name << "_l2_error";
  }
  out << ",total_l2_error";
  for (const char* name : kVariableNames) {
    out << ',' << name << "_linf_error";
  }
  out << ",total_linf_error";
  for (const char* name : kVariableNames) {
    out << ',' << name << "_l2_observed_order";
  }
  for (const char* name : kVariableNames) {
    out << ',' << name << "_linf_observed_order";
  }
  out << ",total_l2_observed_order,total_linf_observed_order,expected_order\n";

  out << std::fixed << std::setprecision(16);
  for (const auto& row : rows) {
    out << row.degree << ',' << row.numElementsX << ',' << row.numElementsY
        << ',' << row.numRanks << ',' << row.meshSize;
    for (double error : row.errors.l2) {
      out << ',' << error;
    }
    out << ',' << row.errors.totalL2;
    for (double error : row.errors.linf) {
      out << ',' << error;
    }
    out << ',' << row.errors.totalLinf;
    for (double order : row.l2ObservedOrder) {
      out << ',';
      writeMaybeNan(out, order);
    }
    for (double order : row.linfObservedOrder) {
      out << ',';
      writeMaybeNan(out, order);
    }
    out << ',';
    writeMaybeNan(out, row.totalL2ObservedOrder);
    out << ',';
    writeMaybeNan(out, row.totalLinfObservedOrder);
    out << ',' << row.expectedOrder << '\n';
  }
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  std::vector<ConvergenceRow> rows;
  ErrorSummary previousErrors;
  int previousMeshSize = 0;

  if (mpi.isRoot()) {
    std::cout << "DGSEM 2D Euler sinusoidal MMS MPI convergence study\n";
    std::cout << "Manufactured primitive state:\n";
    std::cout << "  rho = p = 2 + sin(omega t - kx x - ky y), u = v = 0\n";
    std::cout << "Surface flux : Rusanov\n";
    std::cout << "Volume       : StandardVolumeIntegral2D\n";
    std::cout << "Boundary     : Periodic\n";
    std::cout << "Integrator   : RK4 with source terms\n";
    std::cout << "MPI ranks    : " << mpi.size() << '\n';
    std::cout << "N = " << kDegree << ", gamma = " << kGamma
              << ", omega = kx = ky = 2*pi"
              << ", tEnd = " << kEndTime << ", CFL = " << kCfl
              << std::endl;
  }

  for (int meshSize : kMeshSizes) {
    const ErrorSummary errors = runCase(meshSize, mpi);
    std::array<double, kNumVars> l2ObservedOrders{};
    std::array<double, kNumVars> linfObservedOrders{};
    l2ObservedOrders.fill(std::numeric_limits<double>::quiet_NaN());
    linfObservedOrders.fill(std::numeric_limits<double>::quiet_NaN());
    double totalL2ObservedOrder = std::numeric_limits<double>::quiet_NaN();
    double totalLinfObservedOrder = std::numeric_limits<double>::quiet_NaN();

    if (previousMeshSize > 0) {
      const double refinementRatio =
          static_cast<double>(meshSize) /
          static_cast<double>(previousMeshSize);
      for (int variable = 0; variable < kNumVars; ++variable) {
        l2ObservedOrders[variable] = observedOrder(
            previousErrors.l2[variable], errors.l2[variable],
            refinementRatio);
        linfObservedOrders[variable] = observedOrder(
            previousErrors.linf[variable], errors.linf[variable],
            refinementRatio);
      }
      totalL2ObservedOrder = observedOrder(
          previousErrors.totalL2, errors.totalL2, refinementRatio);
      totalLinfObservedOrder = observedOrder(
          previousErrors.totalLinf, errors.totalLinf, refinementRatio);
    }

    rows.push_back({kDegree,
                    meshSize,
                    meshSize,
                    mpi.size(),
                    (kXRight - kXLeft) / static_cast<double>(meshSize),
                    errors,
                    l2ObservedOrders,
                    linfObservedOrders,
                    totalL2ObservedOrder,
                    totalLinfObservedOrder,
                    static_cast<double>(kDegree + 1)});

    if (mpi.isRoot()) {
      std::cout << "Kx = " << meshSize << ", Ky = " << meshSize
                << ", total L2 = " << errors.totalL2
                << ", total Linf = " << errors.totalLinf;
      if (!std::isnan(totalL2ObservedOrder)) {
        std::cout << ", order(total L2) = " << totalL2ObservedOrder
                  << ", order(total Linf) = " << totalLinfObservedOrder;
      }
      std::cout << ", expected = " << (kDegree + 1) << std::endl;
      for (int variable = 0; variable < kNumVars; ++variable) {
        std::cout << "  " << std::setw(5) << kVariableLabels[variable]
                  << " L2 = " << errors.l2[variable]
                  << ", Linf = " << errors.linf[variable];
        if (!std::isnan(l2ObservedOrders[variable])) {
          std::cout << ", order(L2) = " << l2ObservedOrders[variable]
                    << ", order(Linf) = " << linfObservedOrders[variable];
        }
        std::cout << std::endl;
      }
    }

    previousErrors = errors;
    previousMeshSize = meshSize;
  }

  if (mpi.isRoot()) {
    const std::filesystem::path outputDir =
        "docs/results/2d/euler/sinusoidal_mms_convergence_mpi";
    std::filesystem::create_directories(outputDir);
    const std::filesystem::path csvPath =
        outputDir / "euler_sinusoidal_mms_2d_convergence_mpi.csv";
    writeCsv(csvPath, rows);

    std::ofstream readme(outputDir / "README.md");
    readme << "# 2D Euler sinusoidal MMS convergence (MPI)\n\n"
           << "Manufactured solution on `[0,1]^2` with periodic boundaries:\n\n"
           << "```text\n"
           << "rho = p = 2 + sin(omega t - kx x - ky y), u = v = 0\n"
           << "omega = kx = ky = 2*pi, gamma = 1.4, T = 1\n"
           << "```\n\n"
           << "The DGSEM discretization uses `StandardVolumeIntegral2D`, Rusanov "
              "surface fluxes, and RK4 with source terms.\n\n"
           << "- `euler_sinusoidal_mms_2d_convergence_mpi.csv`: conservative "
              "variable L2/Linf errors and observed orders.\n";

    std::cout << "\nWrote convergence CSV to: " << csvPath << std::endl;
  }

  return 0;
}
