#include "dgsem1d.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

struct ResultRow {
  int numElements = 0;
  double error = 0.0;
  double observedOrder = std::numeric_limits<double>::quiet_NaN();
};

double wrapPeriodic(double x, double left, double right) {
  const double length = right - left;
  double y = std::fmod(x - left, length);
  if (y < 0.0) {
    y += length;
  }
  return y + left;
}

double squareWaveInitial(double x) {
  return (x >= -0.25 && x <= 0.25) ? 1.0 : 0.0;
}

double sineInitial(double x) {
  const double pi = std::acos(-1.0);
  constexpr int mode = 5;
  return std::sin(2.0 * static_cast<double>(mode) * pi * x);
}

double weightedL2Error(const dgsem::DGSpatialOperator1D& spatial,
                       const dgsem::Field1D& numerical,
                       const dgsem::Field1D& exact,
                       int var = 0) {
  numerical.assertCompatible(exact, "weightedL2Error");

  const auto& w = spatial.reference().weights();
  const auto& J = spatial.mesh().jacobians();

  double accum = 0.0;
  for (int e = 0; e < numerical.numElements(); ++e) {
    const Eigen::ArrayXd diff2 =
        (numerical.var(var).col(e) - exact.var(var).col(e)).array().square();
    accum += (w.array() * diff2).sum() * J(e);
  }

  return std::sqrt(accum);
}

template <typename InitialFunc, typename ExactFunc>
double runCase(int degree,
               int numElements,
               double xLeft,
               double xRight,
               double speed,
               double tEnd,
               double cfl,
               const std::shared_ptr<dgsem::HyperbolicTimeIntegrator1D>& integrator,
               InitialFunc initialFunc,
               ExactFunc exactFunc) {
  auto mesh = std::make_shared<dgsem::SegmentMesh1D>(xLeft, xRight, numElements);
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation>(speed);

  dgsem::DGSpatialOperator1D spatial(
      dgsem::OrthonormalLegendre1D(degree), mesh, equation,
      dgsem::BoundaryCondition1D::Periodic());

  dgsem::DGSolver1D solver(spatial, integrator);
  dgsem::Field1D numerical = spatial.sampleScalar(initialFunc);

  const double dxMin = mesh->elementSizes().minCoeff();
  const double dtCfl = cfl * dxMin / ((2.0 * degree + 1.0) * std::abs(speed));

  double time = 0.0;
  while (time < tEnd) {
    const double dt = std::min(dtCfl, tEnd - time);
    solver.advanceOneStepHyperbolic(numerical, dt);
    time += dt;
  }

  dgsem::Field1D exact = spatial.sampleScalar(
      [&](double x) { return exactFunc(x, time, speed, xLeft, xRight); });
  return weightedL2Error(spatial, numerical, exact);
}

std::vector<ResultRow> buildStudy(const std::vector<int>& grids,
                                  int degree,
                                  double xLeft,
                                  double xRight,
                                  double speed,
                                  double tEnd,
                                  double cfl,
                                  const std::shared_ptr<dgsem::HyperbolicTimeIntegrator1D>&
                                      integrator,
                                  double (*initialFunc)(double),
                                  double (*exactFunc)(double, double, double, double, double)) {
  std::vector<ResultRow> rows;
  rows.reserve(grids.size());

  for (int K : grids) {
    ResultRow row;
    row.numElements = K;
    row.error = runCase(degree, K, xLeft, xRight, speed, tEnd, cfl, integrator,
                        initialFunc, exactFunc);
    rows.push_back(row);
  }

  for (std::size_t i = 1; i < rows.size(); ++i) {
    rows[i].observedOrder =
        std::log(rows[i - 1].error / rows[i].error) /
        std::log(static_cast<double>(rows[i].numElements) /
                 static_cast<double>(rows[i - 1].numElements));
  }

  return rows;
}

double squareWaveExact(double x, double t, double speed, double left, double right) {
  return squareWaveInitial(wrapPeriodic(x - speed * t, left, right));
}

double sineExact(double x, double t, double speed, double left, double right) {
  return sineInitial(wrapPeriodic(x - speed * t, left, right));
}

void printTable(const std::string& title, int degree, const std::vector<ResultRow>& rows) {
  std::cout << "\n" << title << " (degree N = " << degree << ")\n";
  std::cout << std::left << std::setw(10) << "K" << std::setw(20) << "Weighted L2 error"
            << "Observed order\n";
  for (const auto& row : rows) {
    std::cout << std::left << std::setw(10) << row.numElements << std::setw(20)
              << std::setprecision(10) << std::scientific << row.error;
    if (std::isnan(row.observedOrder)) {
      std::cout << "-\n";
    } else {
      std::cout << std::fixed << std::setprecision(6) << row.observedOrder << "\n";
    }
  }
}

void writeCsv(const std::filesystem::path& path,
              const std::string& caseName,
              int degree,
              const std::vector<ResultRow>& rows) {
  std::ofstream out(path, std::ios::app);
  if (!out) {
    throw std::runtime_error("Cannot open convergence CSV: " + path.string());
  }

  for (const auto& row : rows) {
    out << caseName << "," << degree << "," << row.numElements << "," << std::setprecision(16)
        << row.error << ",";
    if (std::isnan(row.observedOrder)) {
      out << "nan";
    } else {
      out << row.observedOrder;
    }
    out << "\n";
  }
}

}  // namespace

int main() {
  const std::vector<int> grids = {20, 40, 80, 160, 320};
  constexpr double xLeft = -0.5;
  constexpr double xRight = 0.5;
  constexpr double speed = 1.0;
  constexpr double tEnd = 0.20;

  const auto rk4 = std::make_shared<dgsem::RK4Integrator1D>();
  const auto ssprk3 = std::make_shared<dgsem::SSPRK3Integrator1D>();

  const std::vector<ResultRow> sineRows =
      buildStudy(grids, 4, xLeft, xRight, speed, tEnd, 0.10, rk4, sineInitial, sineExact);
  const std::vector<ResultRow> squareRows =
      buildStudy(grids, 3, xLeft, xRight, speed, tEnd, 0.08, ssprk3, squareWaveInitial,
                 squareWaveExact);

  printTable("Sine-wave convergence", 4, sineRows);
  printTable("Square-wave convergence", 3, squareRows);

  const std::filesystem::path outDir = "docs/results/1d/advection/convergence";
  std::filesystem::create_directories(outDir);
  const std::filesystem::path csvPath = outDir / "convergence_study.csv";

  {
    std::ofstream out(csvPath);
    if (!out) {
      throw std::runtime_error("Cannot create convergence CSV: " + csvPath.string());
    }
    out << "case,degree,num_elements,weighted_l2_error,observed_order\n";
  }

  writeCsv(csvPath, "sine_wave", 4, sineRows);
  writeCsv(csvPath, "square_wave", 3, squareRows);

  std::cout << "\nCSV written to: " << csvPath << "\n";
  return 0;
}
