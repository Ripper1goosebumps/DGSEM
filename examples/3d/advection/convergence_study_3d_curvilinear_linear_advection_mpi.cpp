#include "dgsem3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct ConvergenceRow {
  int degree = 0;
  int numElements1D = 0;
  long long numElements = 0;
  long long degreesOfFreedom = 0;
  long long timeSteps = 0;
  double meshSize = 0.0;
  double effectiveCfl = 0.0;
  double rmsL2Error = 0.0;
  double observedOrder = std::numeric_limits<double>::quiet_NaN();
  double expectedOrder = 0.0;
  double massChange = 0.0;
  double minimumJacobian = 0.0;
  double maximumJacobian = 0.0;
  double metricIdentityResidual = 0.0;
  double wallTimeSeconds = 0.0;
};

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kLeft = -1.0;
constexpr double kRight = 1.0;
constexpr double kDefaultEndTime = 4.0;
constexpr double kDefaultBaseCfl = 0.15;
const Eigen::Vector3d kVelocity(0.7, -0.4, 0.2);

Eigen::Vector3d periodicWarp(double xi, double eta, double zeta) {
  const double warp =
      std::sin(kPi * xi) * std::sin(kPi * eta) * std::sin(kPi * zeta);
  return {xi + 0.08 * warp, eta - 0.06 * warp, zeta + 0.05 * warp};
}

double wrapPeriodic(double coordinate) {
  constexpr double length = kRight - kLeft;
  double shifted = std::fmod(coordinate - kLeft, length);
  if (shifted < 0.0) {
    shifted += length;
  }
  return shifted + kLeft;
}

double initialCondition(double x, double y, double z) {
  return 1.0 + 0.2 * std::sin(kPi * (x + y + z));
}

double exactSolution(double x, double y, double z, double time) {
  return initialCondition(
      wrapPeriodic(x - kVelocity(0) * time),
      wrapPeriodic(y - kVelocity(1) * time),
      wrapPeriodic(z - kVelocity(2) * time));
}

std::vector<int> parsePositiveIntegerList(const std::string& input,
                                          const char* name) {
  std::vector<int> values;
  std::istringstream stream(input);
  std::string token;
  while (std::getline(stream, token, ',')) {
    if (token.empty()) {
      throw std::invalid_argument(std::string(name) +
                                  " list contains an empty entry.");
    }
    std::size_t consumed = 0;
    const int value = std::stoi(token, &consumed);
    if (consumed != token.size() || value < 1) {
      throw std::invalid_argument(std::string(name) +
                                  " entries must be positive integers.");
    }
    values.push_back(value);
  }
  if (values.empty()) {
    throw std::invalid_argument(std::string(name) + " list cannot be empty.");
  }
  std::sort(values.begin(), values.end());
  if (std::adjacent_find(values.begin(), values.end()) != values.end()) {
    throw std::invalid_argument(std::string(name) +
                                " list contains duplicate entries.");
  }
  return values;
}

std::string joinIntegerList(const std::vector<int>& values) {
  std::ostringstream out;
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index > 0) {
      out << ',';
    }
    out << values[index];
  }
  return out.str();
}

double localIntegral(const dgsem::DGSpatialOperator3D& spatial,
                     const dgsem::Field3D& field) {
  double integral = 0.0;
  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      integral += spatial.reference().weights()(node) *
                  spatial.mesh().jacobians()(node, element) *
                  field.var(0)(node, element);
    }
  }
  return integral;
}

double accuracyCfl(int degree, int numElements1D, double baseCfl) {
  // The RK method is fourth order. With dt ~ h^(1 + exponent), this choice
  // makes its global error O(h^(degree + 2)) for degree >= 3, one order
  // smaller than the expected O(h^(degree + 1)) spatial error.
  const double exponent =
      std::max(0.0, (static_cast<double>(degree) - 2.0) / 4.0);
  return baseCfl *
         std::pow(1.0 / static_cast<double>(numElements1D), exponent);
}

ConvergenceRow runCase(int degree, int numElements1D, double endTime,
                       double baseCfl,
                       const dgsem::MPIEnvironment& mpi) {
  const int numGlobalElements =
      dgsem::CartesianHexMeshGenerator3D::numElements(
          numElements1D, numElements1D, numElements1D);
  if (numGlobalElements < mpi.size()) {
    throw std::invalid_argument(
        "Curvilinear convergence requires at least one element per MPI "
        "rank; increase the smallest mesh size or reduce MPI ranks.");
  }

  const dgsem::OrthonormalLegendre3D reference(degree);
  const dgsem::StaticElementPartition3D partition(
      numElements1D, numElements1D, numElements1D, mpi.rank(), mpi.size());
  if (mpi.isRoot()) {
    const auto grid = partition.processGrid();
    std::cout << "MPI topology: " << grid[0] << " x " << grid[1]
              << " x " << grid[2] << " Cartesian blocks\n";
  }
  const dgsem::StaticLocalMesh3D localMesh =
      dgsem::buildStaticLocalCurvilinearHexMesh3D(
          numElements1D, numElements1D, numElements1D, reference,
          partition, periodicWarp,
          dgsem::CartesianPeriodicFaces3D{true, true, true});
  const dgsem::MPIInterfaceExchangeCache3D exchangeCache(
      localMesh, reference, mpi.communicator());

  auto equation =
      std::make_shared<dgsem::LinearAdvectionEquation3D>(kVelocity);
  auto flux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  dgsem::DGSpatialOperator3D spatial(
      reference, localMesh.meshPtr(), equation, flux, boundary);
  auto integrator =
      std::make_shared<dgsem::CarpenterKennedy2N54Integrator3D>();
  dgsem::DGSolver3D solver(spatial, integrator);

  const dgsem::Field3D initial = spatial.sampleScalar(initialCondition);
  dgsem::Field3D numerical = initial;
  const double effectiveCfl = accuracyCfl(degree, numElements1D, baseCfl);
  double time = 0.0;
  long long timeSteps = 0;
  const auto start = std::chrono::steady_clock::now();
  while (time < endTime) {
    const double estimate = solver.estimateGlobalHyperbolicDt(
        numerical, effectiveCfl, mpi.communicator());
    const double step = std::min(estimate, endTime - time);
    if (!std::isfinite(step) || !(step > 0.0)) {
      throw std::runtime_error(
          "Curvilinear convergence CFL estimate is not usable.");
    }
    solver.advanceOneStepHyperbolicWithMPIInterfaceFaces(
        numerical, time, step, localMesh, exchangeCache);
    time += step;
    ++timeSteps;
  }
  const double localWallTime = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - start).count();

  const dgsem::Field3D exact = spatial.sampleScalar(
      [endTime](double x, double y, double z) {
        return exactSolution(x, y, z, endTime);
      });
  const double rmsError = solver.globalVariableL2Norm(
      numerical - exact, 0, mpi.communicator());
  const double initialMass = dgsem::mpiAllReduceSum(
      localIntegral(spatial, initial), mpi.communicator());
  const double finalMass = dgsem::mpiAllReduceSum(
      localIntegral(spatial, numerical), mpi.communicator());
  const double minimumJacobian = dgsem::mpiAllReduceMin(
      localMesh.mesh().jacobians().minCoeff(), mpi.communicator());
  const double maximumJacobian = dgsem::mpiAllReduceMax(
      localMesh.mesh().jacobians().maxCoeff(), mpi.communicator());
  const double metricResidual = dgsem::mpiAllReduceMax(
      dgsem::maxDiscreteMetricIdentityResidual3D(reference,
                                                 localMesh.mesh()),
      mpi.communicator());
  const double wallTime =
      dgsem::mpiAllReduceMax(localWallTime, mpi.communicator());
  const long long nodes1D = reference.numNodes1D();
  return {degree,
          numElements1D,
          numGlobalElements,
          static_cast<long long>(numGlobalElements) * nodes1D * nodes1D *
              nodes1D,
          timeSteps,
          (kRight - kLeft) / static_cast<double>(numElements1D),
          effectiveCfl,
          rmsError,
          std::numeric_limits<double>::quiet_NaN(),
          static_cast<double>(degree + 1),
          finalMass - initialMass,
          minimumJacobian,
          maximumJacobian,
          metricResidual,
          wallTime};
}

void writeCsv(const std::filesystem::path& path,
              const std::vector<ConvergenceRow>& rows, int mpiRanks,
              double endTime) {
  if (!path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path());
  }
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open curved convergence CSV: " +
                             path.string());
  }
  out << "degree,mpi_ranks,num_elements_x,num_elements_y,num_elements_z,"
         "num_elements,dofs,mesh_size,effective_cfl,time_steps,end_time,"
         "rms_l2_error,observed_order,expected_order,mass_change,"
         "min_jacobian,max_jacobian,metric_identity_residual,"
         "wall_time_seconds\n";
  out << std::setprecision(16);
  for (const ConvergenceRow& row : rows) {
    out << row.degree << ',' << mpiRanks << ',' << row.numElements1D << ','
        << row.numElements1D << ',' << row.numElements1D << ','
        << row.numElements << ',' << row.degreesOfFreedom << ','
        << row.meshSize << ',' << row.effectiveCfl << ',' << row.timeSteps
        << ',' << endTime << ',' << row.rmsL2Error << ',';
    if (std::isnan(row.observedOrder)) {
      out << "nan";
    } else {
      out << row.observedOrder;
    }
    out << ',' << row.expectedOrder << ',' << row.massChange << ','
        << row.minimumJacobian << ',' << row.maximumJacobian << ','
        << row.metricIdentityResidual << ',' << row.wallTimeSeconds << '\n';
  }
}

void writeCompletedCaseLog(std::ostream& out, const ConvergenceRow& row,
                           int mpiRanks) {
  out << "Degree " << row.degree << ", MPI ranks = " << mpiRanks
      << ", Kx = " << row.numElements1D
      << ", Ky = " << row.numElements1D
      << ", Kz = " << row.numElements1D
      << ", error = " << std::scientific << std::setprecision(6)
      << row.rmsL2Error;
  if (!std::isnan(row.observedOrder)) {
    out << ", order = " << std::defaultfloat << std::setprecision(6)
        << row.observedOrder;
  }
  out << ", expected = " << std::defaultfloat
      << static_cast<int>(row.expectedOrder)
      << ", dofs = " << row.degreesOfFreedom
      << ", mesh_size = " << std::scientific << std::setprecision(6)
      << row.meshSize << ", mass_change = " << row.massChange
      << ", metric_residual = " << row.metricIdentityResidual
      << ", jacobian_range = [" << row.minimumJacobian << ", "
      << row.maximumJacobian << "]"
      << ", effective_cfl = " << row.effectiveCfl
      << ", steps = " << row.timeSteps
      << ", wall_time = " << std::fixed << std::setprecision(3)
      << row.wallTimeSeconds << " s\n";
}

bool degreeConvergenceVerified(const std::vector<ConvergenceRow>& rows,
                               int degree) {
  std::vector<const ConvergenceRow*> selected;
  for (const ConvergenceRow& row : rows) {
    if (row.degree == degree) {
      selected.push_back(&row);
    }
  }
  if (selected.size() < 2) {
    return false;
  }
  for (std::size_t index = 1; index < selected.size(); ++index) {
    if (!(selected[index]->rmsL2Error <
          selected[index - 1]->rmsL2Error)) {
      return false;
    }
  }
  const double lastOrder = selected.back()->observedOrder;
  return std::isfinite(lastOrder) &&
         lastOrder >= static_cast<double>(degree + 1) - 0.75;
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  const std::filesystem::path csvPath =
      argc > 1
          ? std::filesystem::path(argv[1])
          : std::filesystem::path(
                "docs/results/3d/advection/curvilinear_linear_advection_mpi/"
                "curvilinear_linear_advection_3d_mpi_convergence.csv");
  const std::vector<int> degrees =
      argc > 2 ? parsePositiveIntegerList(argv[2], "Degree")
               : std::vector<int>{2, 3, 4};
  const std::vector<int> meshSizes =
      argc > 3 ? parsePositiveIntegerList(argv[3], "Mesh size")
               : std::vector<int>{2, 4, 8};
  const double endTime = argc > 4 ? std::stod(argv[4]) : kDefaultEndTime;
  const double baseCfl = argc > 5 ? std::stod(argv[5]) : kDefaultBaseCfl;
  if (!std::isfinite(endTime) || !(endTime > 0.0) ||
      !std::isfinite(baseCfl) || !(baseCfl > 0.0)) {
    throw std::invalid_argument("End time and base CFL must be finite > 0.");
  }

  if (mpi.isRoot()) {
    const dgsem::LinearAdvectionEquation3D equation(kVelocity);
    const dgsem::RusanovFlux3D flux;
    const dgsem::CarpenterKennedy2N54Integrator3D integrator;
    std::cout
        << "DGSEM 3D curvilinear linear advection MPI convergence study\n"
        << "Equation     : " << equation.name() << '\n'
        << "Flux         : " << flux.name() << '\n'
        << "Boundary     : Periodic\n"
        << "Geometry     : isoparametric LGL / invariant-curl metrics\n"
        << "Mapping      : periodic trigonometric warp\n"
        << "Integrator   : " << integrator.name() << " (order 4)\n"
        << "MPI ranks    : " << mpi.size() << '\n'
        << "Degrees      : " << joinIntegerList(degrees) << '\n'
        << "Mesh sizes   : " << joinIntegerList(meshSizes) << '\n'
        << "Velocity     : (" << kVelocity(0) << ", " << kVelocity(1)
        << ", " << kVelocity(2) << ")\n"
        << "Time span    : [0, " << endTime << "]"
        << (std::abs(endTime - kDefaultEndTime) < 1.0e-14
                ? " (one wave period)\n"
                : "\n")
        << "Base CFL     : " << baseCfl << '\n'
        << "CFL scaling  : CFL_eff = base_CFL * K^(-max(0,(N-2)/4))\n"
        << "Error norm   : sqrt(integral(error^2)/domain_volume)\n"
        << "Order check  : decreasing errors and final order >= N+1-0.75\n";
  }

  std::vector<ConvergenceRow> rows;
  rows.reserve(degrees.size() * meshSizes.size());
  for (int degree : degrees) {
    const std::size_t degreeRowBegin = rows.size();
    for (int meshSize : meshSizes) {
      if (mpi.isRoot()) {
        std::cout << "Starting degree " << degree << ", Kx = " << meshSize
                  << ", Ky = " << meshSize << ", Kz = " << meshSize
                  << std::endl;
      }
      rows.push_back(runCase(degree, meshSize, endTime, baseCfl, mpi));
      if (rows.size() > degreeRowBegin + 1) {
        ConvergenceRow& current = rows.back();
        const ConvergenceRow& previous = rows[rows.size() - 2];
        current.observedOrder =
            std::log(previous.rmsL2Error / current.rmsL2Error) /
            std::log(previous.meshSize / current.meshSize);
      }
      if (mpi.isRoot()) {
        writeCompletedCaseLog(std::cout, rows.back(), mpi.size());
      }
    }
  }

  if (mpi.isRoot()) {
    writeCsv(csvPath, rows, mpi.size(), endTime);
    bool allVerified = true;
    for (int degree : degrees) {
      const bool verified = degreeConvergenceVerified(rows, degree);
      allVerified = allVerified && verified;
      std::cout << "Degree " << degree << " convergence check: "
                << (verified ? "PASS" : "NOT YET ASYMPTOTIC")
                << " (target order " << degree + 1 << ")\n";
    }
    std::cout << "Overall convergence check: "
              << (allVerified ? "PASS" : "REVIEW") << '\n'
              << "CSV                      : " << csvPath << '\n';
  }
  return 0;
}
