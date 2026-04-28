#include "dgsem1d.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Curve = std::vector<std::pair<double, double>>;

double wrapPeriodic(double x, double left, double right) {
  const double length = right - left;
  double y = std::fmod(x - left, length);
  if (y < 0.0) {
    y += length;
  }
  return y + left;
}

double squareWaveInitial(double x) {
  if (x >= -0.25 && x <= 0.25) {
    return 1.0;
  }
  return 0.0;
}

double squareWaveExact(double x, double t, double speed, double left, double right) {
  const double x0 = wrapPeriodic(x - speed * t, left, right);
  return squareWaveInitial(x0);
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

Curve collectCurve(const dgsem::DGSpatialOperator1D& spatial,
                   const dgsem::Field1D& field,
                   int var = 0) {
  const Eigen::MatrixXd X = spatial.physicalNodes();
  const Eigen::MatrixXd& U = field.var(var);

  if (X.rows() != U.rows() || X.cols() != U.cols()) {
    throw std::runtime_error("collectCurve: X and U shape mismatch.");
  }

  Curve curve;
  curve.reserve(static_cast<std::size_t>(X.size()));
  for (int e = 0; e < X.cols(); ++e) {
    for (int i = 0; i < X.rows(); ++i) {
      curve.emplace_back(X(i, e), U(i, e));
    }
  }

  std::sort(curve.begin(), curve.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  return curve;
}

Curve sampleExactCurve(double xLeft,
                       double xRight,
                       double timeValue,
                       double speed,
                       int numSamples) {
  if (numSamples < 2) {
    throw std::invalid_argument("sampleExactCurve requires at least 2 samples.");
  }

  Curve curve;
  curve.reserve(static_cast<std::size_t>(numSamples));
  for (int i = 0; i < numSamples; ++i) {
    const double s = static_cast<double>(i) / static_cast<double>(numSamples - 1);
    const double x = xLeft + (xRight - xLeft) * s;
    curve.emplace_back(x, squareWaveExact(x, timeValue, speed, xLeft, xRight));
  }
  return curve;
}

void writeCurveCsv(const std::filesystem::path& path,
                   const Curve& curve,
                   const std::string& xName,
                   const std::string& yName) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open CSV output file: " + path.string());
  }

  out << xName << "," << yName << "\n";
  out << std::fixed << std::setprecision(16);
  for (const auto& point : curve) {
    out << point.first << "," << point.second << "\n";
  }
}

void writeMetadataCsv(const std::filesystem::path& path,
                      double xLeft,
                      double xRight,
                      double speed,
                      double timeValue,
                      int degree,
                      int numElements,
                      double l2Error) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open metadata CSV file: " + path.string());
  }

  out << "parameter,value\n";
  out << std::fixed << std::setprecision(16);
  out << "x_left," << xLeft << "\n";
  out << "x_right," << xRight << "\n";
  out << "speed," << speed << "\n";
  out << "time," << timeValue << "\n";
  out << "degree," << degree << "\n";
  out << "num_elements," << numElements << "\n";
  out << "weighted_l2_error," << l2Error << "\n";
}

std::pair<double, double> curveMinMaxY(const Curve& curve) {
  if (curve.empty()) {
    throw std::runtime_error("curveMinMaxY: empty curve.");
  }

  double yMin = curve.front().second;
  double yMax = curve.front().second;
  for (const auto& point : curve) {
    yMin = std::min(yMin, point.second);
    yMax = std::max(yMax, point.second);
  }
  return {yMin, yMax};
}

void writeScientificPlotSvg(const std::filesystem::path& path,
                            double xLeft,
                            double xRight,
                            const Curve& numerical,
                            const Curve& exact,
                            double timeValue,
                            int degree,
                            int numElements,
                            double l2Error) {
  if (numerical.empty() || exact.empty()) {
    throw std::runtime_error("writeScientificPlotSvg: curves must be non-empty.");
  }

  const auto numMinMax = curveMinMaxY(numerical);
  const auto exMinMax = curveMinMaxY(exact);
  const double yMin = std::min(-0.10, std::min(numMinMax.first, exMinMax.first));
  const double yMax = std::max(1.10, std::max(numMinMax.second, exMinMax.second));
  const double yPad = 0.06 * (yMax - yMin);

  const int width = 1600;
  const int height = 980;
  const double plotLeft = 140.0;
  const double plotRight = 1520.0;
  const double plotTop = 110.0;
  const double plotBottom = 860.0;

  auto mapX = [&](double x) {
    return plotLeft + (x - xLeft) / (xRight - xLeft) * (plotRight - plotLeft);
  };
  auto mapY = [&](double y) {
    return plotBottom - (y - (yMin - yPad)) / ((yMax - yMin) + 2.0 * yPad) *
                            (plotBottom - plotTop);
  };

  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open SVG output file: " + path.string());
  }

  out << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
  out << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width
      << "\" height=\"" << height << "\" viewBox=\"0 0 " << width << " " << height << "\">\n";
  out << "  <rect x=\"0\" y=\"0\" width=\"" << width << "\" height=\"" << height
      << "\" fill=\"#ffffff\"/>\n";
  out << "  <rect x=\"" << plotLeft << "\" y=\"" << plotTop << "\" width=\""
      << (plotRight - plotLeft) << "\" height=\"" << (plotBottom - plotTop)
      << "\" fill=\"#ffffff\"/>\n";

  const int nXTicks = 8;
  const int nYTicks = 7;
  out << std::fixed << std::setprecision(3);
  for (int i = 0; i <= nXTicks; ++i) {
    const double x = xLeft + (xRight - xLeft) * static_cast<double>(i) /
                                 static_cast<double>(nXTicks);
    const double px = mapX(x);
    out << "  <line x1=\"" << px << "\" y1=\"" << plotTop << "\" x2=\"" << px
        << "\" y2=\"" << plotBottom << "\" stroke=\"#e5e7eb\" stroke-width=\"1.2\"/>\n";
    out << "  <text x=\"" << px << "\" y=\"" << (plotBottom + 36.0)
        << "\" text-anchor=\"middle\" font-family=\"Times New Roman\" font-size=\"24\""
        << " fill=\"#111827\">" << x << "</text>\n";
  }
  for (int i = 0; i <= nYTicks; ++i) {
    const double y = (yMin - yPad) + ((yMax - yMin) + 2.0 * yPad) *
                                     static_cast<double>(i) / static_cast<double>(nYTicks);
    const double py = mapY(y);
    out << "  <line x1=\"" << plotLeft << "\" y1=\"" << py << "\" x2=\"" << plotRight
        << "\" y2=\"" << py << "\" stroke=\"#e5e7eb\" stroke-width=\"1.2\"/>\n";
    out << "  <text x=\"" << (plotLeft - 20.0) << "\" y=\"" << (py + 8.0)
        << "\" text-anchor=\"end\" font-family=\"Times New Roman\" font-size=\"24\""
        << " fill=\"#111827\">" << y << "</text>\n";
  }

  out << "  <line x1=\"" << plotLeft << "\" y1=\"" << plotTop << "\" x2=\"" << plotLeft
      << "\" y2=\"" << plotBottom << "\" stroke=\"#111827\" stroke-width=\"2.4\"/>\n";
  out << "  <line x1=\"" << plotLeft << "\" y1=\"" << plotBottom << "\" x2=\"" << plotRight
      << "\" y2=\"" << plotBottom << "\" stroke=\"#111827\" stroke-width=\"2.4\"/>\n";

  auto writePolyline = [&](const Curve& curve,
                           const std::string& color,
                           double strokeWidth,
                           const std::string& dashArray) {
    out << "  <polyline fill=\"none\" stroke=\"" << color << "\" stroke-width=\""
        << strokeWidth << "\"";
    if (!dashArray.empty()) {
      out << " stroke-dasharray=\"" << dashArray << "\" stroke-linecap=\"round\"";
    }
    out << " points=\"";
    for (const auto& point : curve) {
      out << mapX(point.first) << "," << mapY(point.second) << " ";
    }
    out << "\"/>\n";
  };

  writePolyline(exact, "#111827", 4.0, "18,10");
  writePolyline(numerical, "#2563eb", 3.0, "");

  for (const auto& point : numerical) {
    out << "  <circle cx=\"" << mapX(point.first) << "\" cy=\"" << mapY(point.second)
        << "\" r=\"3.0\" fill=\"#2563eb\"/>\n";
  }

  const double legendX = plotRight - 470.0;
  const double legendY = plotTop + 30.0;
  const double legendW = 400.0;
  const double legendH = 112.0;
  out << "  <rect x=\"" << legendX << "\" y=\"" << legendY << "\" width=\"" << legendW
      << "\" height=\"" << legendH
      << "\" fill=\"#ffffff\" stroke=\"#111827\" stroke-width=\"1.6\"/>\n";

  out << "  <line x1=\"" << (legendX + 24.0) << "\" y1=\"" << (legendY + 38.0)
      << "\" x2=\"" << (legendX + 130.0) << "\" y2=\"" << (legendY + 38.0)
      << "\" stroke=\"#2563eb\" stroke-width=\"3.0\"/>\n";
  out << "  <text x=\"" << (legendX + 150.0) << "\" y=\"" << (legendY + 47.0)
      << "\" font-family=\"Times New Roman\" font-size=\"28\" fill=\"#111827\">"
      << "DGSEM solution at t = " << timeValue << "</text>\n";

  out << "  <line x1=\"" << (legendX + 24.0) << "\" y1=\"" << (legendY + 82.0)
      << "\" x2=\"" << (legendX + 130.0) << "\" y2=\"" << (legendY + 82.0)
      << "\" stroke=\"#111827\" stroke-width=\"4.0\" stroke-dasharray=\"18,10\""
      << " stroke-linecap=\"round\"/>\n";
  out << "  <text x=\"" << (legendX + 150.0) << "\" y=\"" << (legendY + 91.0)
      << "\" font-family=\"Times New Roman\" font-size=\"28\" fill=\"#111827\">"
      << "Exact square-wave solution" << "</text>\n";

  out << "  <text x=\"" << (0.5 * (plotLeft + plotRight)) << "\" y=\"62\""
      << " text-anchor=\"middle\" font-family=\"Times New Roman\" font-size=\"34\""
      << " fill=\"#111827\">Linear Advection of a Periodic Square Wave</text>\n";
  out << "  <text x=\"" << (0.5 * (plotLeft + plotRight)) << "\" y=\"" << (plotBottom + 86.0)
      << "\" text-anchor=\"middle\" font-family=\"Times New Roman\" font-style=\"italic\""
      << " font-size=\"32\" fill=\"#111827\">x</text>\n";
  out << "  <text x=\"46\" y=\"" << (0.5 * (plotTop + plotBottom))
      << "\" text-anchor=\"middle\" font-family=\"Times New Roman\" font-style=\"italic\""
      << " font-size=\"32\" fill=\"#111827\" transform=\"rotate(-90 46 "
      << (0.5 * (plotTop + plotBottom)) << ")\">u(x,t)</text>\n";

  out << "  <text x=\"" << plotLeft << "\" y=\"" << (plotBottom + 132.0)
      << "\" font-family=\"Times New Roman\" font-size=\"24\" fill=\"#374151\">"
      << "Polynomial degree N = " << degree << ", elements K = " << numElements
      << ", weighted L2 error = " << l2Error << "</text>\n";

  out << "</svg>\n";
}

}  // namespace

int main() {
  constexpr int N = 3;
  constexpr int K = 160;
  constexpr double xLeft = -0.5;
  constexpr double xRight = 0.5;
  constexpr double speed = 1.0;
  constexpr double tEnd = 0.20;

  auto mesh = std::make_shared<dgsem::SegmentMesh1D>(xLeft, xRight, K);
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation>(speed);

  dgsem::DGSpatialOperator1D spatial(
      dgsem::OrthonormalLegendre1D(N), mesh, equation,
      dgsem::BoundaryCondition1D::Periodic());

  auto integrator = std::make_shared<dgsem::SSPRK3Integrator1D>();
  dgsem::DGSolver1D solver(spatial, integrator);

  dgsem::Field1D numerical =
      spatial.sampleScalar([](double x) { return squareWaveInitial(x); });

  const double dxMin = mesh->elementSizes().minCoeff();
  const double dtCfl = 0.08 * dxMin / ((2.0 * N + 1.0) * std::abs(speed));

  double time = 0.0;
  while (time < tEnd) {
    const double dt = std::min(dtCfl, tEnd - time);
    solver.advanceOneStepHyperbolic(numerical, dt);
    time += dt;
  }

  dgsem::Field1D exactOnNodes = spatial.sampleScalar(
      [&](double x) { return squareWaveExact(x, time, speed, xLeft, xRight); });

  const double l2Error = weightedL2Error(spatial, numerical, exactOnNodes);
  const Curve numericalCurve = collectCurve(spatial, numerical);
  const Curve exactCurve = sampleExactCurve(xLeft, xRight, time, speed, 4001);

  const std::filesystem::path outputDir = "docs/results/1d/advection/square_wave";
  std::filesystem::create_directories(outputDir);
  const std::filesystem::path numericalCsvPath =
      outputDir / "dgsem_square_wave_advection_numerical.csv";
  const std::filesystem::path exactCsvPath =
      outputDir / "dgsem_square_wave_advection_exact.csv";
  const std::filesystem::path metaCsvPath =
      outputDir / "dgsem_square_wave_advection_metadata.csv";
  const std::filesystem::path svgPath = outputDir / "dgsem_square_wave_advection.svg";

  writeCurveCsv(numericalCsvPath, numericalCurve, "x", "u_numerical");
  writeCurveCsv(exactCsvPath, exactCurve, "x", "u_exact");
  writeMetadataCsv(metaCsvPath, xLeft, xRight, speed, time, N, K, l2Error);
  writeScientificPlotSvg(svgPath, xLeft, xRight, numericalCurve, exactCurve, time, N, K,
                         l2Error);

  std::cout << "DGSEM square-wave advection example\n";
  std::cout << "Equation       : " << equation->name() << "\n";
  std::cout << "Time integrator: " << integrator->name() << "\n";
  std::cout << "Domain         : [" << xLeft << ", " << xRight << "]\n";
  std::cout << "N = " << N << ", K = " << K << ", tEnd = " << time << "\n";
  std::cout << "Weighted L2 error = " << l2Error << "\n";
  std::cout << "Numerical CSV  : " << numericalCsvPath << "\n";
  std::cout << "Exact CSV      : " << exactCsvPath << "\n";
  std::cout << "Metadata CSV   : " << metaCsvPath << "\n";
  std::cout << "Visualization  : " << svgPath << "\n";

  return 0;
}
