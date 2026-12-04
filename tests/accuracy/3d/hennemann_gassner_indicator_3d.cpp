#include "tests/common/test_utils_3d.hpp"

#include "dgsem3d.hpp"

#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

template <typename Exception, typename Function>
bool throws(Function&& function) {
  try {
    function();
  } catch (const Exception&) {
    return true;
  }
  return false;
}

Eigen::Vector3d periodicWarp(double xi, double eta, double zeta) {
  const double warp =
      std::sin(kPi * xi) * std::sin(kPi * eta) * std::sin(kPi * zeta);
  return {xi + 0.08 * warp, eta - 0.06 * warp,
          zeta + 0.05 * warp};
}

void fillEulerField(const dgsem::EulerEquation3D& equation,
                    dgsem::Field3D& state) {
  const dgsem::EulerState3D background =
      equation.primitiveToConservative(1.0, 0.2, -0.1, 0.05, 1.0);
  for (int variable = 0; variable < background.size(); ++variable) {
    state.var(variable).setConstant(background(variable));
  }
}

double tensorMode(const dgsem::OrthonormalLegendre3D& reference,
                  int i, int j, int k, int modeI, int modeJ, int modeK) {
  const Eigen::MatrixXd& vandermonde =
      reference.lineReference().vandermonde();
  return vandermonde(i, modeI) * vandermonde(j, modeJ) *
         vandermonde(k, modeK);
}

void setDensityMode(const dgsem::OrthonormalLegendre3D& reference,
                    const dgsem::EulerEquation3D& equation,
                    dgsem::Field3D& state, int element, int modeI,
                    int modeJ, int modeK, double amplitude) {
  const int n = reference.numNodes1D();
  for (int k = 0; k < n; ++k) {
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        const int node = reference.volumeNodeIndex(i, j, k);
        const double density =
            1.0 + amplitude *
                      tensorMode(reference, i, j, k, modeI, modeJ, modeK);
        const dgsem::EulerState3D value =
            equation.primitiveToConservative(
                density, 0.2, -0.1, 0.05, 1.0);
        for (int variable = 0; variable < value.size(); ++variable) {
          state.var(variable)(node, element) = value(variable);
        }
      }
    }
  }
}

void testConstructionAndValidation() {
  using dgsem::test::require;

  require(throws<std::invalid_argument>([] {
            dgsem::HennemannGassnerShockIndicator3D indicator(0.0);
          }),
          "3D HG indicator should reject alphaMax = 0.");
  require(throws<std::invalid_argument>([] {
            dgsem::HennemannGassnerShockIndicator3D indicator(
                0.5, std::numeric_limits<double>::quiet_NaN());
          }),
          "3D HG indicator should reject non-finite alphaMin.");

  const dgsem::OrthonormalLegendre3D reference(3);
  auto mesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1, 1, 1, reference);
  dgsem::EulerEquation3D euler(1.4);
  dgsem::Field3D wrongShape(4, reference.numNodes(), mesh->numElements());
  wrongShape.setZero();
  const dgsem::HennemannGassnerShockIndicator3D indicator;
  require(throws<std::invalid_argument>([&] {
            indicator.computeAlpha(reference, *mesh, euler, wrongShape);
          }),
          "3D HG indicator should reject a mismatched field.");

  dgsem::LinearAdvectionEquation3D scalarEquation(
      Eigen::Vector3d(1.0, 0.0, 0.0));
  dgsem::Field3D scalarState(
      1, reference.numNodes(), mesh->numElements());
  scalarState.var(0).setOnes();
  require(throws<std::logic_error>([&] {
            indicator.computeAlpha(reference, *mesh, scalarEquation,
                                   scalarState);
          }),
          "Density-pressure HG indicator should require Euler3D.");
}

void testModalDetectionAndSmoothing() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre3D reference(3);
  auto mesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 2, 2, 2, reference);
  const dgsem::EulerEquation3D equation(1.4);
  dgsem::Field3D state(
      equation.numVars(), reference.numNodes(), mesh->numElements());
  fillEulerField(equation, state);

  const dgsem::HennemannGassnerShockIndicator3D rawIndicator(
      0.5, 0.001, false,
      dgsem::HennemannGassnerVariable3D::kDensityPressure);
  require(rawIndicator.name() ==
              "HennemannGassnerShockIndicator3D(density_pressure)",
          "3D HG indicator name mismatch.");
  const Eigen::VectorXd constantAlpha =
      rawIndicator.computeAlpha(reference, *mesh, equation, state);
  require(constantAlpha.maxCoeff() == 0.0,
          "A constant state should not activate the 3D HG indicator.");

  dgsem::Field3D lowModeState = state;
  setDensityMode(reference, equation, lowModeState, 0, 1, 1, 1, 0.1);
  const Eigen::VectorXd lowModeAlpha =
      rawIndicator.computeAlpha(reference, *mesh, equation, lowModeState);
  require(lowModeAlpha.maxCoeff() < 1.0e-12,
          "Modes below the two highest layers should remain pure DG.");

  dgsem::Field3D highModeState = state;
  setDensityMode(reference, equation, highModeState, 0,
                 reference.degree(), 0, 0, 0.2);
  const Eigen::VectorXd rawAlpha =
      rawIndicator.computeAlpha(reference, *mesh, equation, highModeState);
  require(rawAlpha(0) > 0.49 && rawAlpha(0) <= rawIndicator.alphaMax(),
          "The highest Legendre mode should strongly activate HG.");
  require(rawAlpha.tail(rawAlpha.size() - 1).maxCoeff() == 0.0,
          "Raw HG coefficients should remain element-local.");

  const dgsem::HennemannGassnerShockIndicator3D smoothIndicator(
      0.5, 0.001, true,
      dgsem::HennemannGassnerVariable3D::kDensityPressure);
  const Eigen::VectorXd smoothAlpha = smoothIndicator.computeAlpha(
      reference, *mesh, equation, highModeState);
  const dgsem::MeshComputationCache3D cache =
      dgsem::buildMeshComputationCache3D(mesh->topology());
  int faceNeighbors = 0;
  for (const dgsem::InterfaceCache3D& interface : cache.interfaces) {
    if (interface.primaryElement == 0) {
      require(smoothAlpha(interface.secondaryElement) >=
                  0.5 * rawAlpha(0),
              "HG smoothing did not activate a face neighbor.");
      ++faceNeighbors;
    } else if (interface.secondaryElement == 0) {
      require(smoothAlpha(interface.primaryElement) >=
                  0.5 * rawAlpha(0),
              "HG smoothing did not activate a face neighbor.");
      ++faceNeighbors;
    }
  }
  require(faceNeighbors == 3,
          "A corner hexahedron should have three interior face neighbors.");
  const dgsem::HennemannGassnerIndicatorStats3D statistics =
      smoothIndicator.summarize(smoothAlpha);
  require(statistics.totalElements == 8 &&
              statistics.activeElements == 4 &&
              std::abs(statistics.activeFraction - 0.5) < 1.0e-15 &&
              statistics.maxAlpha <= smoothIndicator.alphaMax(),
          "3D HG indicator statistics are inconsistent.");
}

void testCurvedFreeStreamAndScalarVariable() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre3D reference(3);
  auto curvedMesh = std::make_shared<dgsem::CurvilinearHexMesh3D>(
      2, 2, 2, reference, periodicWarp,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  require(curvedMesh->jacobians().maxCoeff() -
              curvedMesh->jacobians().minCoeff() >
              1.0e-5,
          "HG curved-mesh test requires a varying Jacobian.");
  const dgsem::EulerEquation3D euler(1.4);
  dgsem::Field3D constantEuler(
      euler.numVars(), reference.numNodes(), curvedMesh->numElements());
  fillEulerField(euler, constantEuler);
  const dgsem::HennemannGassnerShockIndicator3D eulerIndicator;
  const Eigen::VectorXd curvedAlpha = eulerIndicator.computeAlpha(
      reference, *curvedMesh, euler, constantEuler);
  require(curvedAlpha.maxCoeff() == 0.0,
          "A curved-mesh Euler free stream should not activate HG.");

  auto scalarMesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1, 1, 1, reference);
  const dgsem::LinearAdvectionEquation3D scalarEquation(
      Eigen::Vector3d(0.7, -0.4, 0.2));
  dgsem::Field3D scalarState(
      1, reference.numNodes(), scalarMesh->numElements());
  const int n = reference.numNodes1D();
  const Eigen::MatrixXd& vandermonde =
      reference.lineReference().vandermonde();
  for (int k = 0; k < n; ++k) {
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        scalarState.var(0)(reference.volumeNodeIndex(i, j, k), 0) =
            1.0 + 0.2 * vandermonde(k, reference.degree());
      }
    }
  }
  const dgsem::HennemannGassnerShockIndicator3D scalarIndicator(
      0.5, 0.001, false,
      dgsem::HennemannGassnerVariable3D::kFirstComponent);
  const Eigen::VectorXd scalarAlpha = scalarIndicator.computeAlpha(
      reference, *scalarMesh, scalarEquation, scalarState);
  require(scalarAlpha(0) > 0.49,
          "First-component HG indicator should support scalar equations.");

  const dgsem::OrthonormalLegendre3D linearReference(1);
  auto linearMesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1, 1, 1,
      linearReference);
  dgsem::Field3D linearState(
      1, linearReference.numNodes(), linearMesh->numElements());
  linearState.var(0).setRandom();
  const Eigen::VectorXd linearAlpha = scalarIndicator.computeAlpha(
      linearReference, *linearMesh, scalarEquation, linearState);
  require(linearAlpha(0) == 0.0,
          "HG should stay inactive for polynomial degree below two.");
}

}  // namespace

int main() {
  testConstructionAndValidation();
  testModalDetectionAndSmoothing();
  testCurvedFreeStreamAndScalarVariable();
  return 0;
}
