#include "tests/common/test_utils_3d.hpp"

#include "dgsem3d.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

Eigen::Vector3d periodicWarp(double xi, double eta, double zeta) {
  const double warp =
      std::sin(kPi * xi) * std::sin(kPi * eta) * std::sin(kPi * zeta);
  return {xi + 0.08 * warp, eta - 0.06 * warp,
          zeta + 0.05 * warp};
}

double maxAbs(const dgsem::Field3D& field) {
  double maximum = 0.0;
  for (int variable = 0; variable < field.numVars(); ++variable) {
    maximum = std::max(
        maximum, field.var(variable).cwiseAbs().maxCoeff());
  }
  return maximum;
}

Eigen::VectorXd weightedIntegral(
    const dgsem::OrthonormalLegendre3D& reference,
    const dgsem::Mesh3D& mesh, const dgsem::Field3D& field) {
  Eigen::VectorXd integral = Eigen::VectorXd::Zero(field.numVars());
  for (int element = 0; element < mesh.numElements(); ++element) {
    for (int node = 0; node < reference.numNodes(); ++node) {
      const double weight =
          reference.weights()(node) * mesh.jacobians()(node, element);
      for (int variable = 0; variable < field.numVars(); ++variable) {
        integral(variable) +=
            weight * field.var(variable)(node, element);
      }
    }
  }
  return integral;
}

dgsem::Field3D constantEulerField(
    const dgsem::Mesh3D& mesh, const dgsem::EulerState3D& value) {
  dgsem::Field3D state(5, mesh.numNodesPerElement(), mesh.numElements());
  for (int variable = 0; variable < state.numVars(); ++variable) {
    state.var(variable).setConstant(value(variable));
  }
  return state;
}

void setHighestDensityMode(
    const dgsem::OrthonormalLegendre3D& reference,
    const dgsem::EulerEquation3D& equation, dgsem::Field3D& state,
    int element) {
  const int numNodes1D = reference.numNodes1D();
  const Eigen::MatrixXd& vandermonde =
      reference.lineReference().vandermonde();
  for (int k = 0; k < numNodes1D; ++k) {
    for (int j = 0; j < numNodes1D; ++j) {
      for (int i = 0; i < numNodes1D; ++i) {
        const double density =
            1.0 + 0.15 * vandermonde(i, reference.degree());
        const dgsem::EulerState3D value =
            equation.primitiveToConservative(
                density, 0.2, -0.08, 0.04, 1.0);
        const int node = reference.volumeNodeIndex(i, j, k);
        for (int variable = 0; variable < value.size(); ++variable) {
          state.var(variable)(node, element) = value(variable);
        }
      }
    }
  }
}

void testCurvilinearFreeStreamPreservation() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre3D reference(3);
  auto mesh = std::make_shared<dgsem::CurvilinearHexMesh3D>(
      2, 2, 2, reference, periodicWarp,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  const dgsem::EulerEquation3D equation(1.4);
  const dgsem::EulerState3D freeStream =
      equation.primitiveToConservative(1.1, 0.25, -0.12, 0.07, 0.95);
  const dgsem::Field3D state = constantEulerField(*mesh, freeStream);

  const dgsem::SubcellFiniteVolumeIntegral3D finiteVolume;
  require(finiteVolume.name() ==
              "SubcellFiniteVolumeIntegral3D(flux=Rusanov, "
              "reconstruction=FirstOrder)",
          "SubcellFiniteVolumeIntegral3D name mismatch.");
  const dgsem::Field3D finiteVolumeRhs =
      finiteVolume.computeVolumeRHS(reference, *mesh, equation, state);
  require(maxAbs(finiteVolumeRhs) < 2.0e-10,
          "Curvilinear LGL subcell FV did not preserve an Euler free "
          "stream.");

  const dgsem::VolumeIntegralShockCapturingHG3D hybrid;
  const dgsem::Field3D hybridRhs =
      hybrid.computeVolumeRHS(reference, *mesh, equation, state);
  const dgsem::Field3D highOrderRhs =
      hybrid.highOrderVolumeIntegral().computeVolumeRHS(
          reference, *mesh, equation, state);
  require(maxAbs(hybridRhs) < 2.0e-10 &&
              maxAbs(hybridRhs - highOrderRhs) < 2.0e-13,
          "Inactive HG blending should use the high-order free-stream RHS.");
}

void testConvexBlendAndConservation() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre3D reference(3);
  auto mesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 2, 2, 2, reference,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  auto equation = std::make_shared<dgsem::EulerEquation3D>(1.4);
  dgsem::Field3D state = constantEulerField(
      *mesh, equation->primitiveToConservative(
                 1.0, 0.2, -0.08, 0.04, 1.0));
  setHighestDensityMode(reference, *equation, state, 0);

  const dgsem::HennemannGassnerShockIndicator3D indicator(
      0.5, 0.001, true,
      dgsem::HennemannGassnerVariable3D::kDensityPressure);
  auto highOrder =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral3D>(
          std::make_shared<dgsem::EulerRanochaFlux3D>());
  auto lowOrderFlux = std::make_shared<dgsem::RusanovFlux3D>();
  auto hybrid = std::make_shared<dgsem::VolumeIntegralShockCapturingHG3D>(
      indicator, highOrder, lowOrderFlux);
  require(hybrid->name().find("VolumeIntegralShockCapturingHG3D") !=
                  std::string::npos &&
              &hybrid->defaultVolumeIntegral() ==
                  &hybrid->highOrderVolumeIntegral() &&
              hybrid->lowOrderFlux().name() == "Rusanov",
          "HG3D volume-integral configuration accessors mismatch.");

  const Eigen::VectorXd alpha =
      indicator.computeAlpha(reference, *mesh, *equation, state);
  require(alpha.maxCoeff() > 0.49,
          "Hybrid regression did not activate the HG indicator.");
  const dgsem::Field3D highOrderRhs =
      highOrder->computeVolumeRHS(reference, *mesh, *equation, state);
  const dgsem::SubcellFiniteVolumeIntegral3D lowOrder(lowOrderFlux);
  const dgsem::Field3D lowOrderRhs =
      lowOrder.computeVolumeRHS(reference, *mesh, *equation, state);
  const dgsem::Field3D hybridRhs =
      hybrid->computeVolumeRHS(reference, *mesh, *equation, state);
  double blendError = 0.0;
  for (int element = 0; element < mesh->numElements(); ++element) {
    for (int variable = 0; variable < equation->numVars(); ++variable) {
      const Eigen::VectorXd expected =
          (1.0 - alpha(element)) *
              highOrderRhs.var(variable).col(element) +
          alpha(element) * lowOrderRhs.var(variable).col(element);
      blendError = std::max(
          blendError,
          (hybridRhs.var(variable).col(element) - expected)
              .cwiseAbs()
              .maxCoeff());
    }
  }
  require(blendError < 3.0e-13,
          "HG3D volume RHS is not the requested DG/FV convex blend.");

  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  dgsem::DGSpatialOperator3D spatial(
      reference, mesh, equation, lowOrderFlux, boundary, hybrid);
  const dgsem::Field3D completeRhs =
      spatial.computeHyperbolicRHS(state);
  require(weightedIntegral(reference, *mesh, completeRhs).norm() <
              2.0e-11,
          "Periodic HG3D DG/FV spatial RHS is not globally conservative.");
}

void testMUSCLReconstructionAndFullFiniteVolumeMode() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre3D reference(3);
  auto mesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1, 1, 1, reference,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  const dgsem::EulerEquation3D equation(1.4);
  dgsem::Field3D state(5, reference.numNodes(), 1);
  for (int node = 0; node < reference.numNodes(); ++node) {
    const double x = mesh->x()(node, 0);
    const double y = mesh->y()(node, 0);
    const double z = mesh->z()(node, 0);
    const dgsem::EulerState3D value = equation.primitiveToConservative(
        1.0 + 0.08 * x + 0.03 * y * y,
        0.2 + 0.04 * x - 0.02 * z,
        -0.1 + 0.03 * y, 0.05 + 0.02 * z,
        1.0 + 0.04 * x + 0.02 * z * z);
    for (int variable = 0; variable < value.size(); ++variable) {
      state.var(variable)(node, 0) = value(variable);
    }
  }

  auto hllc = std::make_shared<dgsem::HLLCFlux3D>();
  const dgsem::SubcellFiniteVolumeIntegral3D firstOrder(hllc);
  const dgsem::SubcellFiniteVolumeIntegral3D minmod(
      hllc, dgsem::SubcellFiniteVolumeReconstruction3D::
                kMUSCLMinmodPrimitiveInner);
  const dgsem::SubcellFiniteVolumeIntegral3D mc(
      hllc, dgsem::SubcellFiniteVolumeReconstruction3D::
                kMUSCLMonotonizedCentralPrimitiveInner);
  const dgsem::Field3D firstRhs =
      firstOrder.computeVolumeRHS(reference, *mesh, equation, state);
  const dgsem::Field3D minmodRhs =
      minmod.computeVolumeRHS(reference, *mesh, equation, state);
  const dgsem::Field3D mcRhs =
      mc.computeVolumeRHS(reference, *mesh, equation, state);
  require(firstRhs.var(0).allFinite() && minmodRhs.var(0).allFinite() &&
              mcRhs.var(0).allFinite(),
          "3D first-order and MUSCL subcell FV RHS must be finite.");
  require(maxAbs(firstRhs - mcRhs) > 1.0e-10,
          "3D MUSCL should change a smooth nonconstant first-order RHS.");
  require((weightedIntegral(reference, *mesh, firstRhs) -
           weightedIntegral(reference, *mesh, minmodRhs))
                  .norm() < 2.0e-11 &&
              (weightedIntegral(reference, *mesh, firstRhs) -
               weightedIntegral(reference, *mesh, mcRhs))
                      .norm() < 2.0e-11,
          "3D MUSCL must retain the first-order subcell boundary integral.");
  require(mc.name().find("MUSCLMCPrimitiveInner") != std::string::npos &&
              minmod.name().find("MUSCLMinmodPrimitiveInner") !=
                  std::string::npos &&
              mc.numericalFlux().name() == "HLLC",
          "3D MUSCL/HLLC configuration is not exposed in the name/API.");

  const dgsem::HennemannGassnerShockIndicator3D indicator;
  auto highOrder =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral3D>(
          std::make_shared<dgsem::EulerRanochaFlux3D>());
  const dgsem::VolumeIntegralShockCapturingHG3D fullFiniteVolume(
      indicator, highOrder, hllc, nullptr,
      dgsem::SubcellFiniteVolumeReconstruction3D::
          kMUSCLMonotonizedCentralPrimitiveInner,
      dgsem::HybridVolumeMode3D::kFullFiniteVolume);
  const dgsem::Field3D fullFiniteVolumeRhs =
      fullFiniteVolume.computeVolumeRHS(reference, *mesh, equation, state);
  require(maxAbs(fullFiniteVolumeRhs - mcRhs) < 2.0e-13 &&
              fullFiniteVolume.mode() ==
                  dgsem::HybridVolumeMode3D::kFullFiniteVolume,
          "Full-FV alpha=1 mode must equal the configured subcell operator.");

  const dgsem::EulerState3D freeStream =
      equation.primitiveToConservative(1.0, 0.2, -0.1, 0.05, 1.0);
  const dgsem::Field3D constant = constantEulerField(*mesh, freeStream);
  require(maxAbs(mc.computeVolumeRHS(reference, *mesh, equation,
                                     constant)) < 2.0e-12,
          "3D MUSCL subcell FV must preserve a constant state.");
}

}  // namespace

int main() {
  testCurvilinearFreeStreamPreservation();
  testConvexBlendAndConservation();
  testMUSCLReconstructionAndFullFiniteVolumeMode();
  return 0;
}
