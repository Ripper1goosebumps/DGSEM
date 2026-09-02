#include "tests/common/test_utils_2d.hpp"

#include "dgsem/core/2d/amr/adaptive_leaf_data_2d.hpp"
#include "dgsem/core/2d/amr/dgsem_amr_transfer_2d.hpp"
#include "dgsem/core/2d/amr/quad_forest_connectivity_2d.hpp"
#include "dgsem/core/2d/quad/cartesian_quad_mesh_2d.hpp"
#include "dgsem/core/2d/quad/unstructured_quad_mesh_2d.hpp"
#include "dgsem/operators/2d/adaptive_br1_parabolic_operator_2d.hpp"
#include "dgsem/operators/2d/br1_parabolic_operator_2d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>

namespace {

constexpr double kDensityX = 0.05;
constexpr double kDensityY = -0.03;
constexpr double kVelocityXX = 0.20;
constexpr double kVelocityXY = -0.10;
constexpr double kVelocityYX = 0.05;
constexpr double kVelocityYY = 0.25;
constexpr double kTemperatureX = 0.12;
constexpr double kTemperatureY = -0.07;

double linearViscousDissipation(
    const dgsem::CompressibleNavierStokesDiffusion2D& diffusion) {
  const double tau11 =
      diffusion.dynamicViscosity() *
      (4.0 * kVelocityXX - 2.0 * kVelocityYY) / 3.0;
  const double tau12 =
      diffusion.dynamicViscosity() *
      (kVelocityXY + kVelocityYX);
  const double tau22 =
      diffusion.dynamicViscosity() *
      (4.0 * kVelocityYY - 2.0 * kVelocityXX) / 3.0;
  return tau11 * kVelocityXX +
         tau12 * kVelocityYX +
         tau12 * kVelocityXY +
         tau22 * kVelocityYY;
}

void fillLinearPrimitiveState(
    dgsem::AdaptiveField2D& state,
    const dgsem::AdaptiveLeafGeometry2D& geometry,
    const dgsem::EulerEquation2D& equation) {
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const double x = geometry.elements().x(node, element);
      const double y = geometry.elements().y(node, element);
      const double density =
          1.1 + kDensityX * x + kDensityY * y;
      const double velocityX =
          0.3 + kVelocityXX * x + kVelocityXY * y;
      const double velocityY =
          -0.15 + kVelocityYX * x + kVelocityYY * y;
      const double temperature =
          1.0 + kTemperatureX * x + kTemperatureY * y;
      const Eigen::Vector4d conservative =
          equation.primitiveToConservative(
              density, velocityX, velocityY,
              density * temperature);
      for (int variable = 0; variable < state.numVars(); ++variable) {
        state.var(variable)(node, element) = conservative(variable);
      }
    }
  }
}

void fillConstantState(
    dgsem::AdaptiveField2D& state,
    const dgsem::EulerEquation2D& equation) {
  const Eigen::Vector4d conservative =
      equation.primitiveToConservative(1.2, 0.25, -0.1, 1.1);
  for (int variable = 0; variable < state.numVars(); ++variable) {
    state.var(variable).setConstant(conservative(variable));
  }
}

void requireFieldNear(
    const dgsem::Field2D& actual,
    const dgsem::Field2D& expected,
    double tolerance,
    const char* message) {
  actual.assertCompatible(expected, message);
  double maximum = 0.0;
  for (int variable = 0; variable < actual.numVars(); ++variable) {
    maximum = std::max(
        maximum,
        (actual.var(variable) - expected.var(variable))
            .cwiseAbs()
            .maxCoeff());
  }
  dgsem::test::require(maximum < tolerance, message);
}

double integrateField(
    const dgsem::Field2D& field, int variable,
    const dgsem::AdaptiveLeafGeometry2D& geometry,
    const dgsem::OrthonormalLegendre2D& reference) {
  double integral = 0.0;
  for (int element = 0; element < field.numElements(); ++element) {
    integral +=
        (reference.weights().array() *
         geometry.elements().jacobian.col(element).array() *
         field.var(variable).col(element).array())
            .sum();
  }
  return integral;
}

void fillPiecewiseConstantState(
    dgsem::AdaptiveField2D& state,
    const dgsem::EulerEquation2D& equation) {
  for (int element = 0; element < state.numElements(); ++element) {
    const double index = static_cast<double>(element + 1);
    const double density = 1.0 + 0.04 * index;
    const double velocityX = 0.15 + 0.03 * index;
    const double velocityY = -0.12 + 0.02 * index;
    const double temperature = 0.95 + 0.025 * index;
    const Eigen::Vector4d conservative =
        equation.primitiveToConservative(
            density, velocityX, velocityY,
            density * temperature);
    for (int variable = 0; variable < state.numVars(); ++variable) {
      state.var(variable).col(element).setConstant(
          conservative(variable));
    }
  }
}

void testReusableVolumeKernelsAndAdaptiveFrame() {
  using dgsem::test::requireNear;

  const dgsem::OrthonormalLegendre2D reference(3);
  auto rootMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      -0.4, 1.2, -0.6, 0.8, 1, 1, reference);
  const dgsem::EulerEquation2D equation(1.4);
  auto diffusion = std::make_shared<
      dgsem::CompressibleNavierStokesDiffusion2D>(
      equation, 0.08, 0.72);
  const dgsem::AdaptiveBR1ParabolicOperator2D adaptiveOperator(
      reference, diffusion);
  const dgsem::BR1ParabolicOperator2D fixedOperator(
      reference, rootMesh, diffusion);

  dgsem::QuadForest2D forest(1);
  const dgsem::DGSEMAMRTransfer2D transfer(reference);
  const dgsem::AdaptiveLeafGeometry2D geometry =
      dgsem::buildAdaptiveLeafGeometry2D(
          *rootMesh, forest, reference, transfer);
  dgsem::AdaptiveField2D state(
      equation.numVars(), reference.numNodes(), forest);
  fillLinearPrimitiveState(state, geometry, equation);

  const dgsem::AdaptiveField2D variables =
      adaptiveOperator.computeGradientVariables(state);
  for (int element = 0; element < variables.numElements(); ++element) {
    for (int node = 0; node < variables.numNodesPerElement(); ++node) {
      const double x = geometry.elements().x(node, element);
      const double y = geometry.elements().y(node, element);
      requireNear(
          variables.var(
              dgsem::CompressibleNavierStokesDiffusion2D::
                  kDensityIndex)(node, element),
          1.1 + kDensityX * x + kDensityY * y, 2.0e-14,
          "Adaptive BR1 density transformation mismatch.");
      requireNear(
          variables.var(
              dgsem::CompressibleNavierStokesDiffusion2D::
                  kVelocityXIndex)(node, element),
          0.3 + kVelocityXX * x + kVelocityXY * y, 2.0e-14,
          "Adaptive BR1 velocity-x transformation mismatch.");
      requireNear(
          variables.var(
              dgsem::CompressibleNavierStokesDiffusion2D::
                  kVelocityYIndex)(node, element),
          -0.15 + kVelocityYX * x + kVelocityYY * y, 2.0e-14,
          "Adaptive BR1 velocity-y transformation mismatch.");
      requireNear(
          variables.var(
              dgsem::CompressibleNavierStokesDiffusion2D::
                  kTemperatureIndex)(node, element),
          1.0 + kTemperatureX * x + kTemperatureY * y, 3.0e-14,
          "Adaptive BR1 temperature transformation mismatch.");
    }
  }

  const dgsem::Field2D fixedVariables =
      fixedOperator.computeGradientVariables(state.values());
  requireFieldNear(
      variables.values(), fixedVariables, 2.0e-14,
      "Fixed and adaptive BR1 operators must share variable kernels.");

  const dgsem::ParabolicGradient2D gradient =
      adaptiveOperator.computeVolumeGradient(state, geometry);
  const std::array<double, 4> expectedX = {
      kDensityX, kVelocityXX, kVelocityYX, kTemperatureX};
  const std::array<double, 4> expectedY = {
      kDensityY, kVelocityXY, kVelocityYY, kTemperatureY};
  for (int variable = 0; variable < gradient.numGradientVars();
       ++variable) {
    for (int element = 0; element < gradient.numElements(); ++element) {
      for (int node = 0; node < gradient.numNodesPerElement(); ++node) {
        requireNear(
            gradient.dWdx().var(variable)(node, element),
            expectedX[static_cast<std::size_t>(variable)], 2.0e-13,
            "Adaptive BR1 local x-gradient mismatch.");
        requireNear(
            gradient.dWdy().var(variable)(node, element),
            expectedY[static_cast<std::size_t>(variable)], 2.0e-13,
            "Adaptive BR1 local y-gradient mismatch.");
      }
    }
  }

  const double expectedDissipation =
      linearViscousDissipation(*diffusion);
  const dgsem::AdaptiveField2D volumeRhs =
      adaptiveOperator.computeVolumeParabolicRHS(state, geometry);
  for (int element = 0; element < volumeRhs.numElements(); ++element) {
    for (int node = 0; node < volumeRhs.numNodesPerElement(); ++node) {
      requireNear(
          volumeRhs.var(dgsem::EulerEquation2D::kDensityIndex)(
              node, element),
          0.0, 3.0e-13,
          "Adaptive BR1 volume density residual must vanish.");
      requireNear(
          volumeRhs.var(dgsem::EulerEquation2D::kMomentumXIndex)(
              node, element),
          0.0, 3.0e-13,
          "Adaptive BR1 volume momentum-x residual must vanish.");
      requireNear(
          volumeRhs.var(dgsem::EulerEquation2D::kMomentumYIndex)(
              node, element),
          0.0, 3.0e-13,
          "Adaptive BR1 volume momentum-y residual must vanish.");
      requireNear(
          volumeRhs.var(dgsem::EulerEquation2D::kEnergyIndex)(
              node, element),
          expectedDissipation, 5.0e-13,
          "Adaptive BR1 volume viscous dissipation mismatch.");
    }
  }

  constexpr double cfl = 0.35;
  requireNear(
      adaptiveOperator.estimateParabolicDt(state, geometry, cfl),
      fixedOperator.estimateParabolicDt(state.values(), cfl),
      2.0e-15,
      "Fixed and adaptive BR1 operators must share the CFL kernel.");
}

void testParabolicDtTracksLeafScale() {
  using dgsem::test::require;
  using dgsem::test::requireNear;

  const dgsem::OrthonormalLegendre2D reference(3);
  auto rootMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      0.0, 1.0, 0.0, 1.0, 1, 1, reference);
  const dgsem::EulerEquation2D equation(1.4);
  auto diffusion = std::make_shared<
      dgsem::CompressibleNavierStokesDiffusion2D>(
      equation, 0.05, 0.72);
  const dgsem::AdaptiveBR1ParabolicOperator2D adaptiveOperator(
      reference, diffusion);
  const dgsem::DGSEMAMRTransfer2D transfer(reference);

  dgsem::QuadForest2D rootForest(1);
  const dgsem::AdaptiveLeafGeometry2D rootGeometry =
      dgsem::buildAdaptiveLeafGeometry2D(
          *rootMesh, rootForest, reference, transfer);
  dgsem::AdaptiveField2D rootState(
      equation.numVars(), reference.numNodes(), rootForest);
  fillConstantState(rootState, equation);

  dgsem::QuadForest2D refinedForest(1);
  refinedForest.refineUniformly(1);
  const dgsem::AdaptiveLeafGeometry2D refinedGeometry =
      dgsem::buildAdaptiveLeafGeometry2D(
          *rootMesh, refinedForest, reference, transfer);
  dgsem::AdaptiveField2D refinedState(
      equation.numVars(), reference.numNodes(), refinedForest);
  fillConstantState(refinedState, equation);

  constexpr double cfl = 0.4;
  const double rootDt = adaptiveOperator.estimateParabolicDt(
      rootState, rootGeometry, cfl);
  const double refinedDt = adaptiveOperator.estimateParabolicDt(
      refinedState, refinedGeometry, cfl);
  requireNear(
      refinedDt, 0.25 * rootDt, 2.0e-15,
      "Level-one refinement must quarter the parabolic time step.");

  auto inviscidDiffusion = std::make_shared<
      dgsem::CompressibleNavierStokesDiffusion2D>(
      equation, 0.0, 0.72);
  const dgsem::AdaptiveBR1ParabolicOperator2D inviscidOperator(
      reference, inviscidDiffusion);
  require(
      std::isinf(inviscidOperator.estimateParabolicDt(
          rootState, rootGeometry, cfl)),
      "Zero viscosity must produce an infinite parabolic time-step limit.");
}

void testFullGradientBoundaryLifting() {
  using dgsem::test::requireNear;

  const dgsem::OrthonormalLegendre2D reference(3);
  auto rootMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      0.0, 1.0, 0.0, 1.0, 1, 1, reference);
  const dgsem::EulerEquation2D equation(1.4);
  auto diffusion = std::make_shared<
      dgsem::CompressibleNavierStokesDiffusion2D>(
      equation, 0.06, 0.72);
  auto boundaries =
      std::make_shared<dgsem::ParabolicBoundaryRegistry2D>();
  const Eigen::Vector4d interior(1.2, 0.1, -0.2, 1.0);
  const Eigen::Vector4d left(1.0, -0.1, -0.3, 0.9);
  const Eigen::Vector4d right(1.4, 0.35, 0.05, 1.2);
  const Eigen::Vector4d bottom(1.1, 0.0, -0.4, 0.85);
  const Eigen::Vector4d top(1.3, 0.2, 0.15, 1.1);
  boundaries->registerBoundary(
      "left",
      std::make_shared<dgsem::DirichletParabolicBoundary2D>(left));
  boundaries->registerBoundary(
      "right",
      std::make_shared<dgsem::DirichletParabolicBoundary2D>(right));
  boundaries->registerBoundary(
      "bottom",
      std::make_shared<dgsem::DirichletParabolicBoundary2D>(bottom));
  boundaries->registerBoundary(
      "top",
      std::make_shared<dgsem::DirichletParabolicBoundary2D>(top));
  const dgsem::AdaptiveBR1ParabolicOperator2D adaptiveOperator(
      reference, diffusion, boundaries);
  const dgsem::BR1ParabolicOperator2D fixedOperator(
      reference, rootMesh, diffusion, boundaries);

  dgsem::QuadForest2D forest(1);
  const dgsem::DGSEMAMRTransfer2D transfer(reference);
  const dgsem::AdaptiveLeafGeometry2D geometry =
      dgsem::buildAdaptiveLeafGeometry2D(
          *rootMesh, forest, reference, transfer);
  const dgsem::QuadForestConnectivity2D connectivity =
      dgsem::QuadForestConnectivityBuilder2D(
          rootMesh->topology())
          .build(forest);
  dgsem::AdaptiveField2D state(
      equation.numVars(), reference.numNodes(), forest);
  const Eigen::Vector4d conservative =
      equation.primitiveToConservative(
          interior(0), interior(1), interior(2),
          interior(0) * interior(3));
  for (int variable = 0; variable < state.numVars(); ++variable) {
    state.var(variable).setConstant(conservative(variable));
  }

  const dgsem::ParabolicGradient2D volumeGradient =
      adaptiveOperator.computeVolumeGradient(state, geometry);
  const dgsem::ParabolicGradient2D fullGradient =
      adaptiveOperator.computeGradient(
          state, geometry, connectivity, 0.37);
  const dgsem::ParabolicGradient2D fixedGradient =
      fixedOperator.computeGradient(state.values(), 0.37);
  requireFieldNear(
      fullGradient.dWdx(), fixedGradient.dWdx(), 3.0e-13,
      "Adaptive and fixed BR1 boundary x-gradients must match.");
  requireFieldNear(
      fullGradient.dWdy(), fixedGradient.dWdy(), 3.0e-13,
      "Adaptive and fixed BR1 boundary y-gradients must match.");
  const dgsem::AdaptiveField2D adaptiveRhs =
      adaptiveOperator.computeParabolicRHS(
          state, geometry, connectivity, 0.37);
  const dgsem::Field2D fixedRhs =
      fixedOperator.computeParabolicRHS(state.values(), 0.37);
  requireFieldNear(
      adaptiveRhs.values(), fixedRhs, 8.0e-13,
      "Adaptive and fixed BR1 boundary residuals must match.");
  for (int variable = 0;
       variable < diffusion->numGradientVars(); ++variable) {
    requireNear(
        volumeGradient.dWdx().var(variable).cwiseAbs().maxCoeff(),
        0.0, 2.0e-13,
        "Constant-state volume x-gradient must vanish.");
    requireNear(
        volumeGradient.dWdy().var(variable).cwiseAbs().maxCoeff(),
        0.0, 2.0e-13,
        "Constant-state volume y-gradient must vanish.");
    requireNear(
        integrateField(
            fullGradient.dWdx(), variable, geometry, reference),
        right(variable) - left(variable), 5.0e-13,
        "Adaptive BR1 boundary x-lifting integral mismatch.");
    requireNear(
        integrateField(
            fullGradient.dWdy(), variable, geometry, reference),
        top(variable) - bottom(variable), 5.0e-13,
        "Adaptive BR1 boundary y-lifting integral mismatch.");
  }
}

void testReversedConformingInterfaceGradient() {
  using dgsem::test::require;
  using dgsem::test::requireNear;

  const dgsem::OrthonormalLegendre2D reference(3);
  const std::vector<dgsem::MeshPoint2D> points = {
      {0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0},
      {0.0, 1.0}, {2.0, 0.0}, {2.0, 1.0}};
  const std::vector<dgsem::QuadElementNodes2D> elements = {
      {0, 1, 2, 3},
      {5, 2, 1, 4}};
  const std::vector<dgsem::QuadBoundaryEdge2D> boundaryEdges = {
      {0, 3, "outer"}, {0, 1, "outer"}, {3, 2, "outer"},
      {5, 4, "outer"}, {5, 2, "outer"}, {4, 1, "outer"}};
  auto rootMesh = std::make_shared<dgsem::UnstructuredQuadMesh2D>(
      points, elements, boundaryEdges, reference);
  const dgsem::EulerEquation2D equation(1.4);
  auto diffusion = std::make_shared<
      dgsem::CompressibleNavierStokesDiffusion2D>(
      equation, 0.07, 0.72);
  auto boundaries =
      std::make_shared<dgsem::ParabolicBoundaryRegistry2D>();
  boundaries->registerBoundary(
      "outer",
      std::make_shared<dgsem::ExtrapolateParabolicBoundary2D>());
  const dgsem::AdaptiveBR1ParabolicOperator2D adaptiveOperator(
      reference, diffusion, boundaries);

  dgsem::QuadForest2D forest(2);
  const dgsem::DGSEMAMRTransfer2D transfer(reference);
  const dgsem::AdaptiveLeafGeometry2D geometry =
      dgsem::buildAdaptiveLeafGeometry2D(
          *rootMesh, forest, reference, transfer);
  const dgsem::QuadForestConnectivity2D connectivity =
      dgsem::QuadForestConnectivityBuilder2D(
          rootMesh->topology())
          .build(forest);
  require(
      connectivity.interfaces.size() == 1 &&
          connectivity.interfaces.front().secondaryNodesReversed,
      "Reversed-interface fixture did not preserve node orientation.");

  dgsem::AdaptiveField2D state(
      equation.numVars(), reference.numNodes(), forest);
  fillLinearPrimitiveState(state, geometry, equation);
  const dgsem::ParabolicGradient2D gradient =
      adaptiveOperator.computeGradient(
          state, geometry, connectivity);
  const std::array<double, 4> expectedX = {
      kDensityX, kVelocityXX, kVelocityYX, kTemperatureX};
  const std::array<double, 4> expectedY = {
      kDensityY, kVelocityXY, kVelocityYY, kTemperatureY};
  for (int variable = 0;
       variable < gradient.numGradientVars(); ++variable) {
    for (int element = 0; element < gradient.numElements(); ++element) {
      for (int node = 0;
           node < gradient.numNodesPerElement(); ++node) {
        requireNear(
            gradient.dWdx().var(variable)(node, element),
            expectedX[static_cast<std::size_t>(variable)],
            5.0e-13,
            "Reversed conforming interface x-gradient mismatch.");
        requireNear(
            gradient.dWdy().var(variable)(node, element),
            expectedY[static_cast<std::size_t>(variable)],
            5.0e-13,
            "Reversed conforming interface y-gradient mismatch.");
      }
    }
  }

  dgsem::QuadForest2D mortarForest(2);
  mortarForest.refineUnbalanced(dgsem::CellId2D::root(0));
  const dgsem::AdaptiveLeafGeometry2D mortarGeometry =
      dgsem::buildAdaptiveLeafGeometry2D(
          *rootMesh, mortarForest, reference, transfer);
  const dgsem::QuadForestConnectivity2D mortarConnectivity =
      dgsem::QuadForestConnectivityBuilder2D(
          rootMesh->topology())
          .build(mortarForest);
  require(
      mortarConnectivity.mortars.size() == 1 &&
          mortarConnectivity.mortars.front().fineNodesReversed,
      "Reversed-mortar fixture did not preserve node orientation.");
  dgsem::AdaptiveField2D mortarState(
      equation.numVars(), reference.numNodes(), mortarForest);
  fillLinearPrimitiveState(mortarState, mortarGeometry, equation);
  const dgsem::ParabolicGradient2D mortarGradient =
      adaptiveOperator.computeGradient(
          mortarState, mortarGeometry, mortarConnectivity);
  for (int variable = 0;
       variable < mortarGradient.numGradientVars(); ++variable) {
    for (int element = 0;
         element < mortarGradient.numElements(); ++element) {
      for (int node = 0;
           node < mortarGradient.numNodesPerElement(); ++node) {
        requireNear(
            mortarGradient.dWdx().var(variable)(node, element),
            expectedX[static_cast<std::size_t>(variable)],
            7.0e-13,
            "Reversed mortar x-gradient mismatch.");
        requireNear(
            mortarGradient.dWdy().var(variable)(node, element),
            expectedY[static_cast<std::size_t>(variable)],
            7.0e-13,
            "Reversed mortar y-gradient mismatch.");
      }
    }
  }

  const dgsem::AdaptiveField2D mortarRhs =
      adaptiveOperator.computeParabolicRHS(
          mortarState, mortarGeometry, mortarConnectivity);
  const double expectedDissipation =
      linearViscousDissipation(*diffusion);
  for (int element = 0; element < mortarRhs.numElements(); ++element) {
    for (int node = 0;
         node < mortarRhs.numNodesPerElement(); ++node) {
      requireNear(
          mortarRhs.var(dgsem::EulerEquation2D::kDensityIndex)(
              node, element),
          0.0, 2.0e-11,
          "Reversed mortar density residual must vanish.");
      requireNear(
          mortarRhs.var(dgsem::EulerEquation2D::kMomentumXIndex)(
              node, element),
          0.0, 2.0e-11,
          "Reversed mortar momentum-x residual must vanish.");
      requireNear(
          mortarRhs.var(dgsem::EulerEquation2D::kMomentumYIndex)(
              node, element),
          0.0, 2.0e-11,
          "Reversed mortar momentum-y residual must vanish.");
      requireNear(
          mortarRhs.var(dgsem::EulerEquation2D::kEnergyIndex)(
              node, element),
          expectedDissipation, 3.0e-11,
          "Reversed mortar energy residual mismatch.");
    }
  }
}

void testNonconformingMortarGradientConservation() {
  using dgsem::test::require;
  using dgsem::test::requireNear;

  const dgsem::OrthonormalLegendre2D reference(3);
  auto rootMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      0.0, 2.0, 0.0, 1.0, 2, 1, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  const dgsem::EulerEquation2D equation(1.4);
  auto diffusion = std::make_shared<
      dgsem::CompressibleNavierStokesDiffusion2D>(
      equation, 0.05, 0.72);
  const dgsem::AdaptiveBR1ParabolicOperator2D adaptiveOperator(
      reference, diffusion);

  dgsem::QuadForest2D forest(2);
  forest.refineUnbalanced(dgsem::CellId2D::root(0));
  const dgsem::DGSEMAMRTransfer2D transfer(reference);
  const dgsem::AdaptiveLeafGeometry2D geometry =
      dgsem::buildAdaptiveLeafGeometry2D(
          *rootMesh, forest, reference, transfer);
  const dgsem::QuadForestConnectivity2D connectivity =
      dgsem::QuadForestConnectivityBuilder2D(
          rootMesh->topology())
          .build(forest);
  require(
      !connectivity.interfaces.empty() &&
          !connectivity.mortars.empty() &&
          connectivity.boundaryFaces.empty(),
      "Periodic nonconforming BR1 fixture is incomplete.");

  dgsem::AdaptiveField2D constantState(
      equation.numVars(), reference.numNodes(), forest);
  fillConstantState(constantState, equation);
  const dgsem::ParabolicGradient2D constantGradient =
      adaptiveOperator.computeGradient(
          constantState, geometry, connectivity);
  for (int variable = 0;
       variable < constantGradient.numGradientVars(); ++variable) {
    requireNear(
        constantGradient.dWdx()
            .var(variable)
            .cwiseAbs()
            .maxCoeff(),
        0.0, 2.0e-12,
        "Adaptive BR1 mortar must preserve a constant x-gradient.");
    requireNear(
        constantGradient.dWdy()
            .var(variable)
            .cwiseAbs()
            .maxCoeff(),
        0.0, 2.0e-12,
        "Adaptive BR1 mortar must preserve a constant y-gradient.");
  }
  const dgsem::AdaptiveField2D constantRhs =
      adaptiveOperator.computeParabolicRHS(
          constantState, geometry, connectivity);
  for (int variable = 0; variable < constantRhs.numVars(); ++variable) {
    requireNear(
        constantRhs.var(variable).cwiseAbs().maxCoeff(),
        0.0, 2.0e-11,
        "Adaptive BR1 mortar must preserve a constant-state residual.");
  }

  dgsem::AdaptiveField2D discontinuousState(
      equation.numVars(), reference.numNodes(), forest);
  fillPiecewiseConstantState(discontinuousState, equation);
  const dgsem::ParabolicGradient2D discontinuousGradient =
      adaptiveOperator.computeGradient(
          discontinuousState, geometry, connectivity);
  const dgsem::AdaptiveField2D discontinuousRhs =
      adaptiveOperator.computeParabolicRHS(
          discontinuousState, geometry, connectivity);
  for (int variable = 0;
       variable < discontinuousGradient.numGradientVars(); ++variable) {
    requireNear(
        integrateField(
            discontinuousGradient.dWdx(), variable,
            geometry, reference),
        0.0, 2.0e-12,
        "Periodic BR1 mortar x-gradient must be globally conservative.");
    requireNear(
        integrateField(
            discontinuousGradient.dWdy(), variable,
            geometry, reference),
        0.0, 2.0e-12,
        "Periodic BR1 mortar y-gradient must be globally conservative.");
    requireNear(
        integrateField(
            discontinuousRhs.values(), variable,
            geometry, reference),
        0.0, 2.0e-11,
        "Periodic BR1 mortar residual must be globally conservative.");
  }
}

}  // namespace

int main() {
  testReusableVolumeKernelsAndAdaptiveFrame();
  testParabolicDtTracksLeafScale();
  testFullGradientBoundaryLifting();
  testReversedConformingInterfaceGradient();
  testNonconformingMortarGradientConservation();
  return 0;
}
