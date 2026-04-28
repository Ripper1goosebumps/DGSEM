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

Curve collectCurve(const dgsem::DGSpatialOperator1D& spatial, const dgsem::Field1D& field,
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

std::pair<double, double> curveMinMaxY(const Curve& curve) {
  if (curve.empty()) {
    throw std::runtime_error("curveMinMaxY: empty curve.");
  }
  double yMin = curve.front().second;
  double yMax = curve.front().second;
  for (const auto& p : curve) {
    yMin = std::min(yMin, p.second);
    yMax = std::max(yMax, p.second);
  }
  return {yMin, yMax};
}

void writeCurveSvg(const std::filesystem::path& path, double xMin, double xMax,
                   const Curve& numerical, const Curve& exact, double timeValue) {
  if (numerical.empty() || exact.empty()) {
    throw std::runtime_error("writeCurveSvg: input curves must be non-empty.");
  }
  if (xMax <= xMin) {
    throw std::runtime_error("writeCurveSvg: require xMax > xMin.");
  }

  const std::pair<double, double> numMinMax = curveMinMaxY(numerical);
  const std::pair<double, double> exMinMax = curveMinMaxY(exact);
  const double numMin = numMinMax.first;
  const double numMax = numMinMax.second;
  const double exMin = exMinMax.first;
  const double exMax = exMinMax.second;
  const double yMin = std::min(numMin, exMin);
  const double yMax = std::max(numMax, exMax);
  const double yPad = std::max(1e-12, 0.08 * (yMax - yMin + 1e-12));

  const int width = 1600;
  const int height = 980;
  const double plotLeft = 105.0;
  const double plotRight = 1460.0;
  const double plotTop = 110.0;
  const double plotBottom = 860.0;

  auto mapX = [&](double x) {
    return plotLeft + (x - xMin) / (xMax - xMin) * (plotRight - plotLeft);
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
      << "\" fill=\"#ececec\"/>\n";

  out << "  <rect x=\"" << plotLeft << "\" y=\"" << plotTop << "\" width=\""
      << (plotRight - plotLeft) << "\" height=\"" << (plotBottom - plotTop)
      << "\" fill=\"#ececec\"/>\n";

  const int nXTicks = 8;
  const int nYTicks = 6;
  out << std::fixed << std::setprecision(3);
  for (int t = 0; t <= nXTicks; ++t) {
    const double x = xMin + (xMax - xMin) * static_cast<double>(t) / static_cast<double>(nXTicks);
    const double px = mapX(x);
    out << "  <line x1=\"" << px << "\" y1=\"" << plotTop << "\" x2=\"" << px
        << "\" y2=\"" << plotBottom << "\" stroke=\"#c9c9c9\" stroke-width=\"1\"/>\n";
    out << "  <text x=\"" << px << "\" y=\"" << (plotBottom + 34.0)
        << "\" text-anchor=\"middle\" font-family=\"Arial\" font-size=\"12\" fill=\"#374151\">"
        << x << "</text>\n";
  }

  for (int t = 0; t <= nYTicks; ++t) {
    const double y =
        (yMin - yPad) + ((yMax - yMin) + 2.0 * yPad) * static_cast<double>(t) / static_cast<double>(nYTicks);
    const double py = mapY(y);
    out << "  <line x1=\"" << plotLeft << "\" y1=\"" << py << "\" x2=\"" << plotRight
        << "\" y2=\"" << py << "\" stroke=\"#c9c9c9\" stroke-width=\"1\"/>\n";
    out << "  <text x=\"" << (plotLeft - 16.0) << "\" y=\"" << (py + 5.0)
        << "\" text-anchor=\"end\" font-family=\"Arial\" font-size=\"12\" fill=\"#374151\">"
        << y << "</text>\n";
  }

  out << "  <line x1=\"" << plotLeft << "\" y1=\"" << plotTop << "\" x2=\"" << plotLeft
      << "\" y2=\"" << plotBottom << "\" stroke=\"#111111\" stroke-width=\"2\"/>\n";
  out << "  <line x1=\"" << plotLeft << "\" y1=\"" << plotBottom << "\" x2=\"" << plotRight
      << "\" y2=\"" << plotBottom << "\" stroke=\"#111111\" stroke-width=\"2\"/>\n";

  auto writePolyline = [&](const Curve& curve, const std::string& color, double strokeWidth,
                           const std::string& dashArray) {
    out << "  <polyline fill=\"none\" stroke=\"" << color << "\" stroke-width=\"" << strokeWidth
        << "\"";
    if (!dashArray.empty()) {
      out << " stroke-dasharray=\"" << dashArray << "\" stroke-linecap=\"round\"";
    }
    out << " points=\"";
    for (const auto& p : curve) {
      out << mapX(p.first) << "," << mapY(p.second) << " ";
    }
    out << "\"/>\n";
  };

  writePolyline(numerical, "#4a86e8", 5.0, "");
  writePolyline(exact, "#cf6a3a", 4.0, "14,10");

  const double legendX = plotLeft + 42.0;
  const double legendY = plotTop + 24.0;
  const double legendW = 560.0;
  const double legendH = 105.0;
  out << "  <rect x=\"" << legendX << "\" y=\"" << legendY << "\" width=\"" << legendW
      << "\" height=\"" << legendH
      << "\" fill=\"#efefef\" stroke=\"#111111\" stroke-width=\"2\"/>\n";

  out << "  <line x1=\"" << (legendX + 18.0) << "\" y1=\"" << (legendY + 36.0)
      << "\" x2=\"" << (legendX + 120.0) << "\" y2=\"" << (legendY + 36.0)
      << "\" stroke=\"#4a86e8\" stroke-width=\"5\" stroke-linecap=\"round\"/>\n";
  out << "  <text x=\"" << (legendX + 134.0) << "\" y=\"" << (legendY + 43.0)
      << "\" font-family=\"Arial\" font-size=\"37\" fill=\"#111827\">"
      << "solution at t=" << timeValue << " (DGSEM)" << "</text>\n";

  out << "  <line x1=\"" << (legendX + 18.0) << "\" y1=\"" << (legendY + 74.0)
      << "\" x2=\"" << (legendX + 120.0) << "\" y2=\"" << (legendY + 74.0)
      << "\" stroke=\"#cf6a3a\" stroke-width=\"4\" stroke-dasharray=\"14,10\" stroke-linecap=\"round\"/>\n";
  out << "  <text x=\"" << (legendX + 134.0) << "\" y=\"" << (legendY + 81.0)
      << "\" font-family=\"Arial\" font-size=\"37\" fill=\"#111827\">"
      << "exact solution at t=" << timeValue << "</text>\n";

  out << "  <text x=\"" << (0.5 * (plotLeft + plotRight)) << "\" y=\"74\" text-anchor=\"middle\""
      << " font-family=\"Arial\" font-size=\"58\" fill=\"#111827\">"
      << "scalar" << "</text>\n";

  out << "  <text x=\"" << (0.5 * (plotLeft + plotRight)) << "\" y=\"" << (plotBottom + 72.0)
      << "\" text-anchor=\"middle\" font-family=\"Times New Roman\" font-style=\"italic\""
      << " font-size=\"58\" fill=\"#111827\">x</text>\n";

  out << "</svg>\n";
}

}  // namespace

int main() {
  const double pi = std::acos(-1.0);

  constexpr int N = 6;
  constexpr int K = 24;
  constexpr double xL = 0.0;
  const double xR = 2.0 * pi;
  constexpr double a = 1.0;

  auto mesh = std::make_shared<dgsem::SegmentMesh1D>(xL, xR, K);
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation>(a);

  dgsem::DGSpatialOperator1D spatial(
      dgsem::OrthonormalLegendre1D(N), mesh, equation,
      dgsem::BoundaryCondition1D::Periodic());

  auto integrator = std::make_shared<dgsem::RK4Integrator1D>();

  dgsem::DGSolver1D solver(spatial, integrator);

  dgsem::Field1D U = spatial.sampleScalar([](double x) { return std::sin(x); });

  const double dxMin = mesh->elementSizes().minCoeff();
  const double dtCfl = 0.12 * dxMin / ((2.0 * N + 1.0) * std::abs(a));
  const double tEnd = 2.0 * pi;

  double t = 0.0;
  while (t < tEnd) {
    const double dt = std::min(dtCfl, tEnd - t);
    solver.advanceOneStepHyperbolic(U, dt);
    t += dt;
  }

  dgsem::Field1D UExact = spatial.sampleScalar([&](double x) {
    const double x0 = wrapPeriodic(x - a * t, xL, xR);
    return std::sin(x0);
  });

  const double l2 = weightedL2Error(spatial, U, UExact);
  const Curve numericalCurve = collectCurve(spatial, U);
  const Curve exactCurve = collectCurve(spatial, UExact);

  const std::filesystem::path outDir = "docs/results/1d/advection/linear_advection";
  std::filesystem::create_directories(outDir);
  const std::filesystem::path svgPath = outDir / "dgsem_linear_advection_solution.svg";
  writeCurveSvg(svgPath, xL, xR, numericalCurve, exactCurve, t);

  std::cout << "DGSEM 1D modular example\n";
  std::cout << "Equation      : " << equation->name() << "\n";
  std::cout << "Time integrator: " << integrator->name() << "\n";
  std::cout << "N = " << N << ", K = " << K << ", tEnd = " << t << "\n";
  std::cout << "cond(V) with orthonormal Legendre basis = "
            << spatial.reference().vandermondeConditionNumber() << "\n";
  std::cout << "Weighted L2 error = " << l2 << "\n";
  std::cout << "Visualization : " << svgPath << "\n";

  return 0;
}
