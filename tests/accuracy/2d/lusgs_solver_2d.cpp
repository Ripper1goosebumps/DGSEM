#include "tests/common/test_utils_2d.hpp"

#include <algorithm>
#include <cmath>
#include <memory>

namespace {

double maximumAbsoluteValue(const dgsem::Field2D& field) {
  double result = 0.0;
  for (int variable = 0; variable < field.numVars(); ++variable) {
    result = std::max(
        result, field.var(variable).cwiseAbs().maxCoeff());
  }
  return result;
}

double squareNorm(const dgsem::Field2D& field) {
  double result = 0.0;
  for (int variable = 0; variable < field.numVars(); ++variable) {
    result += field.var(variable).squaredNorm();
  }
  return result;
}

}  // namespace

int main() {
  using dgsem::test::require;

  // Polynomial degree is deliberately varied here. The LU-SGS point blocks
  // remain one equation state wide while the number of points changes.
  for (int degree : {1, 3}) {
    const dgsem::OrthonormalLegendre2D reference(degree);
    auto mesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
        0.0, 1.0, 0.0, 1.0, 2, 2, reference,
        dgsem::CartesianPeriodicFaces2D{true, true});
    auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(
        Eigen::Vector2d(0.8, -0.35));
    auto flux = std::make_shared<dgsem::RusanovFlux2D>();
    auto boundary =
        std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    dgsem::DGSpatialOperator2D spatial(reference, mesh, equation, flux,
                                       boundary);
    dgsem::LUSGSOptions2D options;
    options.cfl = 0.25;
    dgsem::LUSGSSteadySolver2D solver(spatial, options);

    dgsem::Field2D constant = spatial.sampleScalar(
        [](double, double) { return 1.25; });
    const dgsem::Field2D original = constant;
    const dgsem::LUSGSIterationResult2D constantResult =
        solver.iterate(constant);
    require(maximumAbsoluteValue(constant - original) < 1.0e-11,
            "LU-SGS should preserve a constant periodic state.");
    require(constantResult.minimumLocalPseudoTimeStep > 0.0 &&
                constantResult.maximumLocalPseudoTimeStep >=
                    constantResult.minimumLocalPseudoTimeStep,
            "LU-SGS should report valid local pseudo-time steps.");

    dgsem::Field2D wave = spatial.sampleScalar([](double x, double y) {
      constexpr double pi = 3.14159265358979323846;
      return std::sin(2.0 * pi * x) * std::cos(2.0 * pi * y);
    });
    const double residualBefore =
        squareNorm(spatial.computeHyperbolicRHS(wave));
    solver.iterate(wave);
    const double residualAfter =
        squareNorm(spatial.computeHyperbolicRHS(wave));
    require(std::isfinite(residualAfter) && residualAfter < residualBefore,
            "A small-CFL LU-SGS iteration should reduce a smooth residual.");
  }

  return 0;
}
