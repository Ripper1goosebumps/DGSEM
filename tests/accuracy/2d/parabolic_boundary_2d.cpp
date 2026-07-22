#include "tests/common/test_utils_2d.hpp"

#include "dgsem/boundaries/2d/parabolic_boundary_2d.hpp"
#include "dgsem/equations/2d/euler_2d.hpp"
#include "dgsem/equations/2d/navier_stokes_2d.hpp"

#include <memory>
#include <string>
#include <utility>

namespace {

dgsem::ParabolicFaceGeometry2D makeFaceGeometry(
    std::string name, const Eigen::Vector2d& normal) {
  dgsem::ParabolicFaceGeometry2D geometry;
  geometry.boundaryName = std::move(name);
  geometry.outwardNormal = normal;
  return geometry;
}

}  // namespace

int main() {
  using dgsem::test::require;
  using dgsem::test::requireNear;

  const dgsem::EulerEquation2D equation(1.4);
  const dgsem::CompressibleNavierStokesDiffusion2D diffusion(equation, 0.2,
                                                             0.72);

  const Eigen::Vector2d farfieldVelocity(0.7, -0.2);
  const dgsem::VelocityDirichletAdiabaticFarfieldNavierStokesBoundary2D
      farfield(farfieldVelocity);
  farfield.validateForDiffusion(diffusion);
  require(farfield.name() ==
              "VelocityDirichletAdiabaticFarfieldNavierStokesBoundary2D",
          "parabolic farfield boundary should report a descriptive name.");

  Eigen::Vector4d interior = Eigen::Vector4d::Zero();
  interior(dgsem::CompressibleNavierStokesDiffusion2D::kDensityIndex) = 1.3;
  interior(dgsem::CompressibleNavierStokesDiffusion2D::kVelocityXIndex) = -1.0;
  interior(dgsem::CompressibleNavierStokesDiffusion2D::kVelocityYIndex) = 2.0;
  interior(dgsem::CompressibleNavierStokesDiffusion2D::kTemperatureIndex) = 4.5;

  const auto face =
      makeFaceGeometry("farfield", Eigen::Vector2d(3.0, 4.0));
  const Eigen::Vector4d boundaryVariables =
      farfield.boundaryGradientVariables(diffusion, face, interior, 0.25);

  requireNear(boundaryVariables(
                  dgsem::CompressibleNavierStokesDiffusion2D::kDensityIndex),
              1.3, 1.0e-14,
              "farfield parabolic boundary should preserve density.");
  requireNear(boundaryVariables(
                  dgsem::CompressibleNavierStokesDiffusion2D::kVelocityXIndex),
              farfieldVelocity(0), 1.0e-14,
              "farfield parabolic boundary should impose velocity-x.");
  requireNear(boundaryVariables(
                  dgsem::CompressibleNavierStokesDiffusion2D::kVelocityYIndex),
              farfieldVelocity(1), 1.0e-14,
              "farfield parabolic boundary should impose velocity-y.");
  requireNear(boundaryVariables(
                  dgsem::CompressibleNavierStokesDiffusion2D::kTemperatureIndex),
              4.5, 1.0e-14,
              "farfield parabolic boundary should preserve temperature.");

  Eigen::Vector4d heatOnlyGradientX = Eigen::Vector4d::Zero();
  Eigen::Vector4d heatOnlyGradientY = Eigen::Vector4d::Zero();
  heatOnlyGradientX(
      dgsem::CompressibleNavierStokesDiffusion2D::kTemperatureIndex) = 3.0;
  heatOnlyGradientY(
      dgsem::CompressibleNavierStokesDiffusion2D::kTemperatureIndex) = 4.0;
  const Eigen::Vector4d heatOnlyFlux = farfield.normalViscousFlux(
      diffusion, face, interior, heatOnlyGradientX, heatOnlyGradientY, 0.0);
  for (int variable = 0; variable < heatOnlyFlux.size(); ++variable) {
    requireNear(heatOnlyFlux(variable), 0.0, 1.0e-12,
                "farfield parabolic boundary should cancel normal heat flux.");
  }

  Eigen::Vector4d gradientX = Eigen::Vector4d::Zero();
  Eigen::Vector4d gradientY = Eigen::Vector4d::Zero();
  gradientX(dgsem::CompressibleNavierStokesDiffusion2D::kVelocityXIndex) = 0.3;
  gradientX(dgsem::CompressibleNavierStokesDiffusion2D::kVelocityYIndex) = -0.4;
  gradientY(dgsem::CompressibleNavierStokesDiffusion2D::kVelocityXIndex) = 0.6;
  gradientY(dgsem::CompressibleNavierStokesDiffusion2D::kVelocityYIndex) = -0.2;
  gradientX(dgsem::CompressibleNavierStokesDiffusion2D::kTemperatureIndex) =
      -1.2;
  gradientY(dgsem::CompressibleNavierStokesDiffusion2D::kTemperatureIndex) =
      0.9;

  Eigen::Vector4d expectedGradientX = gradientX;
  Eigen::Vector4d expectedGradientY = gradientY;
  const Eigen::Vector2d unitNormal = face.outwardNormal.normalized();
  const int temperatureIndex =
      dgsem::CompressibleNavierStokesDiffusion2D::kTemperatureIndex;
  const double normalTemperatureGradient =
      expectedGradientX(temperatureIndex) * unitNormal(0) +
      expectedGradientY(temperatureIndex) * unitNormal(1);
  expectedGradientX(temperatureIndex) -= normalTemperatureGradient * unitNormal(0);
  expectedGradientY(temperatureIndex) -= normalTemperatureGradient * unitNormal(1);

  Eigen::Vector4d expectedVariables = interior;
  expectedVariables(dgsem::CompressibleNavierStokesDiffusion2D::kVelocityXIndex) =
      farfieldVelocity(0);
  expectedVariables(dgsem::CompressibleNavierStokesDiffusion2D::kVelocityYIndex) =
      farfieldVelocity(1);

  const Eigen::Vector4d expectedFlux = diffusion.normalViscousFlux(
      expectedVariables, expectedGradientX, expectedGradientY,
      face.outwardNormal);
  const Eigen::Vector4d actualFlux = farfield.normalViscousFlux(
      diffusion, face, interior, gradientX, gradientY, 0.0);
  for (int variable = 0; variable < actualFlux.size(); ++variable) {
    requireNear(actualFlux(variable), expectedFlux(variable), 1.0e-12,
                "farfield parabolic boundary viscous flux mismatch.");
  }

  auto registry = std::make_shared<dgsem::ParabolicBoundaryRegistry2D>();
  auto farfieldShared = std::make_shared<
      dgsem::VelocityDirichletAdiabaticFarfieldNavierStokesBoundary2D>(
      farfieldVelocity);
  registry->registerBoundary("farfield", farfieldShared);
  const Eigen::Vector4d dispatched =
      registry->boundaryGradientVariables(diffusion, face, interior, 0.0);
  requireNear(dispatched(
                  dgsem::CompressibleNavierStokesDiffusion2D::kVelocityXIndex),
              farfieldVelocity(0), 1.0e-14,
              "parabolic boundary registry should dispatch farfield boundary.");

  return 0;
}
