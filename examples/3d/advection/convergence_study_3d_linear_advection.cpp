#include "dgsem3d.hpp"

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

struct ConvergenceRow {
  int numElements = 0;
  int degreesOfFreedom = 0;
  double meshSize = 0.0;
  double rmsL2Error = 0.0;
  double observedOrder = std::numeric_limits<double>::quiet_NaN();
  double massChange = 0.0;
};

constexpr int kDegree = 3;
constexpr double kPi = 3.14159265358979323846;
constexpr double kLeft = -1.0;
constexpr double kRight = 1.0;
constexpr double kEndTime = 0.2;
constexpr double kCfl = 0.15;
constexpr std::array<int, 4> kMeshSizes = {2, 4, 8, 16};
const Eigen::Vector3d kVelocity(0.7, -0.4, 0.2);

double initialCondition(double x, double y, double z) {
  return 1.0 + 0.2 * std::sin(kPi * (x + y + z));
}

double exactSolution(double x, double y, double z, double time) {
  return initialCondition(x - kVelocity(0) * time,
                          y - kVelocity(1) * time,
                          z - kVelocity(2) * time);
}

double weightedIntegral(const dgsem::DGSpatialOperator3D& spatial,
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

ConvergenceRow runCase(int numElements) {
  const dgsem::OrthonormalLegendre3D reference(kDegree);
  auto mesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      kLeft, kRight, kLeft, kRight, kLeft, kRight, numElements,
      numElements, numElements, reference,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  auto equation =
      std::make_shared<dgsem::LinearAdvectionEquation3D>(kVelocity);
  auto flux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  dgsem::DGSpatialOperator3D spatial(reference, mesh, equation, flux,
                                     boundary);
  auto integrator =
      std::make_shared<dgsem::CarpenterKennedy2N54Integrator3D>();
  dgsem::DGSolver3D solver(spatial, integrator);

  const dgsem::Field3D initial = spatial.sampleScalar(initialCondition);
  const dgsem::Field3D numerical =
      solver.solveHyperbolicWithCfl(initial, 0.0, kEndTime, kCfl);
  const dgsem::Field3D exact = spatial.sampleScalar(
      [](double x, double y, double z) {
        return exactSolution(x, y, z, kEndTime);
      });
  const int nodes1D = reference.numNodes1D();
  return {numElements,
          numElements * numElements * numElements * nodes1D * nodes1D *
              nodes1D,
          (kRight - kLeft) / static_cast<double>(numElements),
          solver.variableL2Norm(numerical - exact, 0),
          std::numeric_limits<double>::quiet_NaN(),
          weightedIntegral(spatial, numerical) -
              weightedIntegral(spatial, initial)};
}

void writeCsv(const std::filesystem::path& path,
              const std::vector<ConvergenceRow>& rows) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open convergence CSV: " +
                             path.string());
  }

  out << "degree,num_elements_x,num_elements_y,num_elements_z,dofs,"
         "mesh_size,rms_l2_error,observed_order,expected_order,mass_change\n";
  out << std::setprecision(16);
  for (const ConvergenceRow& row : rows) {
    out << kDegree << ',' << row.numElements << ',' << row.numElements << ','
        << row.numElements << ',' << row.degreesOfFreedom << ','
        << row.meshSize << ',' << row.rmsL2Error << ',';
    if (std::isnan(row.observedOrder)) {
      out << "nan";
    } else {
      out << row.observedOrder;
    }
    out << ',' << kDegree + 1 << ',' << row.massChange << '\n';
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<ConvergenceRow> rows;
  rows.reserve(kMeshSizes.size());
  for (int meshSize : kMeshSizes) {
    rows.push_back(runCase(meshSize));
    if (rows.size() > 1) {
      ConvergenceRow& current = rows.back();
      const ConvergenceRow& previous = rows[rows.size() - 2];
      current.observedOrder =
          std::log(previous.rmsL2Error / current.rmsL2Error) /
          std::log(previous.meshSize / current.meshSize);
    }
  }

  const std::filesystem::path outputDirectory =
      argc > 1
          ? std::filesystem::path(argv[1])
          : std::filesystem::path(
                "docs/results/3d/advection/linear_advection_convergence");
  std::filesystem::create_directories(outputDirectory);
  const std::filesystem::path csvPath =
      outputDirectory / "linear_advection_3d_convergence.csv";
  writeCsv(csvPath, rows);

  std::cout << "DGSEM 3D periodic linear-advection convergence study\n";
  std::cout << "Degree    : " << kDegree << '\n';
  std::cout << "Velocity  : (" << kVelocity(0) << ", " << kVelocity(1)
            << ", " << kVelocity(2) << ")\n";
  std::cout << "Integrator: CarpenterKennedy2N54\n";
  std::cout << "CSV       : " << csvPath << "\n\n";
  std::cout << std::left << std::setw(10) << "K^3" << std::setw(14)
            << "DOFs" << std::setw(22) << "RMS L2 error"
            << std::setw(18) << "Observed order" << "Mass change\n";
  for (const ConvergenceRow& row : rows) {
    std::cout << std::left << std::setw(10)
              << (std::to_string(row.numElements) + "^3")
              << std::setw(14) << row.degreesOfFreedom << std::scientific
              << std::setprecision(10) << std::setw(22) << row.rmsL2Error;
    if (std::isnan(row.observedOrder)) {
      std::cout << std::setw(18) << "-";
    } else {
      std::cout << std::fixed << std::setprecision(6) << std::setw(18)
                << row.observedOrder;
    }
    std::cout << std::scientific << std::setprecision(3) << row.massChange
              << '\n';
  }
  return 0;
}
