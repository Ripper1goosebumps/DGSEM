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
constexpr double kXRight = 2.0;
constexpr double kYBottom = 0.0;
constexpr double kYTop = 2.0;
constexpr double kEndTime = 2.0;
constexpr double kCfl = 1.0;
constexpr int kDegree = 3;
const std::vector<int> kMeshSizes = {4, 8, 16, 32, 64};

struct ErrorSummary {
  double densityL2 = 0.0;
  double densityLinf = 0.0;
};

struct ConvergenceRow {
  int degree = 0;
  int numElementsX = 0;
  int numElementsY = 0;
  double meshSize = 0.0;
  double densityL2Error = 0.0;
  double densityLinfError = 0.0;
  double densityL2ObservedOrder = std::numeric_limits<double>::quiet_NaN();
  double densityLinfObservedOrder = std::numeric_limits<double>::quiet_NaN();
  double expectedOrder = 0.0;
};

double exactDensity(double x, double y, double timeValue) {
  return 2.0 + 0.1 * std::sin(kPi * (x + y - timeValue));
}

Eigen::Vector4d exactConservative(const dgsem::EulerEquation2D&, double x,
                                  double y, double timeValue) {
  const double rho = exactDensity(x, y, timeValue);
  Eigen::Vector4d state = Eigen::Vector4d::Zero();
  state(dgsem::EulerEquation2D::kDensityIndex) = rho;
  state(dgsem::EulerEquation2D::kMomentumXIndex) = rho;
  state(dgsem::EulerEquation2D::kMomentumYIndex) = rho;
  state(dgsem::EulerEquation2D::kEnergyIndex) = rho * rho;
  return state;
}

Eigen::Vector4d sourceTerm(double x, double y, double timeValue) {
  const double rho = exactDensity(x, y, timeValue);
  const double rhoX = 0.1 * kPi * std::cos(kPi * (x + y - timeValue));
  const double pressureDerivativeFactor = (2.0 * rho - 1.0) * (kGamma - 1.0);

  Eigen::Vector4d source = Eigen::Vector4d::Zero();
  source(dgsem::EulerEquation2D::kDensityIndex) = rhoX;
  source(dgsem::EulerEquation2D::kMomentumXIndex) =
      rhoX * (1.0 + pressureDerivativeFactor);
  source(dgsem::EulerEquation2D::kMomentumYIndex) =
      source(dgsem::EulerEquation2D::kMomentumXIndex);
  source(dgsem::EulerEquation2D::kEnergyIndex) =
      2.0 * rhoX * (rho + pressureDerivativeFactor);
  return source;
}

Eigen::Vector4d stateAtNode(const dgsem::Field2D& field, int node, int element) {
  Eigen::Vector4d state = Eigen::Vector4d::Zero();
  for (int v = 0; v < 4; ++v) {
    state(v) = field.var(v)(node, element);
  }
  return state;
}

dgsem::Field2D sourceField(const dgsem::DGSpatialOperator2D& spatial,
                           double timeValue) {
  dgsem::Field2D source(spatial.numVariables(), spatial.numNodesPerElement(),
                        spatial.numElements());
  for (int e = 0; e < spatial.numElements(); ++e) {
    for (int i = 0; i < spatial.numNodesPerElement(); ++i) {
      const Eigen::Vector4d nodalSource = sourceTerm(
          spatial.physicalNodesX()(i, e), spatial.physicalNodesY()(i, e), timeValue);
      for (int v = 0; v < spatial.numVariables(); ++v) {
        source.var(v)(i, e) = nodalSource(v);
      }
    }
  }
  return source;
}

dgsem::Field2D computeRhsWithSource(const dgsem::DGSpatialOperator2D& spatial,
                                    const dgsem::Field2D& state,
                                    double timeValue) {
  return spatial.computeHyperbolicRHS(state) + sourceField(spatial, timeValue);
}

void rk4StepWithSource(const dgsem::DGSpatialOperator2D& spatial,
                       dgsem::Field2D& state, double timeValue, double dt) {
  const dgsem::Field2D k1 = computeRhsWithSource(spatial, state, timeValue);
  const dgsem::Field2D k2 = computeRhsWithSource(
      spatial, state + 0.5 * dt * k1, timeValue + 0.5 * dt);
  const dgsem::Field2D k3 = computeRhsWithSource(
      spatial, state + 0.5 * dt * k2, timeValue + 0.5 * dt);
  const dgsem::Field2D k4 = computeRhsWithSource(
      spatial, state + dt * k3, timeValue + dt);

  state += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}

dgsem::Field2D solveWithSource(const dgsem::DGSpatialOperator2D& spatial,
                               const dgsem::Field2D& initialState,
                               double t0, double tEnd, double cfl) {
  dgsem::Field2D state = initialState;
  double timeValue = t0;

  while (timeValue < tEnd) {
    const double dtEstimate = spatial.estimateHyperbolicDt(state, cfl);
    const double dt = std::min(dtEstimate, tEnd - timeValue);
    rk4StepWithSource(spatial, state, timeValue, dt);
    timeValue += dt;
  }

  return state;
}

ErrorSummary computeDensityErrors(const dgsem::EulerEquation2D& equation,
                                  const dgsem::CartesianQuadMesh2D& mesh,
                                  const dgsem::OrthonormalLegendre2D& reference,
                                  const dgsem::Field2D& numerical,
                                  double timeValue) {
  double densityL2Squared = 0.0;
  double densityLinf = 0.0;

  for (int e = 0; e < mesh.numElements(); ++e) {
    for (int i = 0; i < mesh.numNodesPerElement(); ++i) {
      const Eigen::Vector4d numericalState = stateAtNode(numerical, i, e);
      const double numericalDensity = equation.density(numericalState);
      const double exact = exactDensity(mesh.x()(i, e), mesh.y()(i, e), timeValue);
      const double error = numericalDensity - exact;
      const double weight = reference.weights()(i) * mesh.jacobians()(i, e);

      densityL2Squared += weight * error * error;
      densityLinf = std::max(densityLinf, std::abs(error));
    }
  }

  return {std::sqrt(densityL2Squared), densityLinf};
}

ErrorSummary runCase(int numElementsPerDirection) {
  const dgsem::OrthonormalLegendre2D reference(kDegree);
  auto mesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      kXLeft, kXRight, kYBottom, kYTop, numElementsPerDirection,
      numElementsPerDirection, reference, dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  auto volumeFlux = std::make_shared<dgsem::EulerRanochaFlux2D>();
  auto volumeIntegral =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(volumeFlux);

  dgsem::DGSpatialOperator2D spatial(reference, mesh, equation, surfaceFlux,
                                     boundary, volumeIntegral);

  const dgsem::Field2D initialState = spatial.sample(
      [&](double x, double y) { return exactConservative(*equation, x, y, 0.0); });
  const dgsem::Field2D numerical =
      solveWithSource(spatial, initialState, 0.0, kEndTime, kCfl);

  return computeDensityErrors(*equation, *mesh, reference, numerical, kEndTime);
}

void writeCsv(const std::filesystem::path& path,
              const std::vector<ConvergenceRow>& rows) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open smooth Euler convergence CSV output file: " +
                             path.string());
  }

  out << "degree,num_elements_x,num_elements_y,mesh_size,density_l2_error,"
         "density_linf_error,density_l2_observed_order,"
         "density_linf_observed_order,expected_order\n";
  out << std::fixed << std::setprecision(16);
  for (const auto& row : rows) {
    out << row.degree << ',' << row.numElementsX << ',' << row.numElementsY
        << ',' << row.meshSize << ',' << row.densityL2Error << ','
        << row.densityLinfError << ',';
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

int main() {
  std::vector<ConvergenceRow> rows;
  ErrorSummary previousErrors;
  int previousMeshSize = 0;

  std::cout << "DGSEM 2D Euler smooth source-terms convergence study\n";
  std::cout << "Initial condition/source: Trixi.jl CompressibleEulerEquations2D "
               "convergence test\n";
  std::cout << "Surface flux : Rusanov\n";
  std::cout << "Volume       : FluxDifferencingVolumeIntegral2D(EulerRanochaFlux2D)\n";
  std::cout << "Boundary     : Periodic\n";
  std::cout << "Integrator   : RK4 with source terms\n";
  std::cout << "N = " << kDegree << ", gamma = " << kGamma
            << ", tEnd = " << kEndTime << ", CFL = " << kCfl << std::endl;

  for (int meshSize : kMeshSizes) {
    const ErrorSummary errors = runCase(meshSize);
    double l2ObservedOrder = std::numeric_limits<double>::quiet_NaN();
    double linfObservedOrder = std::numeric_limits<double>::quiet_NaN();
    if (previousMeshSize > 0) {
      const double refinementRatio =
          static_cast<double>(meshSize) / static_cast<double>(previousMeshSize);
      l2ObservedOrder = std::log(previousErrors.densityL2 / errors.densityL2) /
                        std::log(refinementRatio);
      linfObservedOrder =
          std::log(previousErrors.densityLinf / errors.densityLinf) /
          std::log(refinementRatio);
    }

    rows.push_back({kDegree, meshSize, meshSize,
                    (kXRight - kXLeft) / static_cast<double>(meshSize),
                    errors.densityL2, errors.densityLinf,
                    l2ObservedOrder, linfObservedOrder,
                    static_cast<double>(kDegree + 1)});

    std::cout << "Kx = " << meshSize << ", Ky = " << meshSize
              << ", density L2 = " << errors.densityL2
              << ", density Linf = " << errors.densityLinf;
    if (!std::isnan(l2ObservedOrder)) {
      std::cout << ", order(L2) = " << l2ObservedOrder
                << ", order(Linf) = " << linfObservedOrder;
    }
    std::cout << ", expected = " << (kDegree + 1) << std::endl;

    previousErrors = errors;
    previousMeshSize = meshSize;
  }

  const std::filesystem::path outputDir =
      "docs/results/2d/euler/smooth_source_terms_convergence";
  std::filesystem::create_directories(outputDir);
  const std::filesystem::path csvPath =
      outputDir / "euler_smooth_source_terms_2d_density_convergence.csv";
  writeCsv(csvPath, rows);

  std::ofstream readme(outputDir / "README.md");
  readme << "# 2D Euler smooth source-terms convergence\n\n"
         << "This case follows Trixi.jl's CompressibleEulerEquations2D "
            "convergence-test setup with a smooth manufactured solution and "
            "source terms. The volume discretization uses "
            "FluxDifferencingVolumeIntegral2D(EulerRanochaFlux2D).\n\n"
         << "- `euler_smooth_source_terms_2d_density_convergence.csv`: density "
            "L2/Linf errors and observed orders.\n"
         << "- `euler_smooth_source_terms_2d_density_convergence_loglog.png`: "
            "log-log density convergence plot.\n";

  std::cout << "CSV         : " << csvPath << std::endl;
  return 0;
}
