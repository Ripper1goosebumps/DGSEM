#include "tests/common/test_utils_2d.hpp"

#include "dgsem/shock_indicator_2d.hpp"
#include "dgsem2d.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

Eigen::Vector4d nodalState(const dgsem::Field2D& field, int node, int element) {
  Eigen::Vector4d state = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    state(variable) = field.var(variable)(node, element);
  }
  return state;
}

std::shared_ptr<dgsem::UnstructuredQuadMesh2D> makeDistortedQuadMesh(
    const dgsem::OrthonormalLegendre2D& reference) {
  const std::vector<dgsem::MeshPoint2D> points = {
      {0.0, 0.0}, {1.0, 0.1}, {2.0, 0.0},
      {0.2, 1.0}, {1.1, 1.15}, {2.0, 0.9}};
  const std::vector<dgsem::QuadElementNodes2D> elements = {
      {0, 1, 4, 3},
      {1, 2, 5, 4},
  };
  const std::vector<dgsem::QuadBoundaryEdge2D> boundaryEdges = {
      {0, 1, "farfield"},
      {1, 2, "farfield"},
      {2, 5, "farfield"},
      {5, 4, "farfield"},
      {4, 3, "farfield"},
      {3, 0, "farfield"},
  };

  return std::make_shared<dgsem::UnstructuredQuadMesh2D>(
      points, elements, boundaryEdges, reference);
}

std::shared_ptr<dgsem::UnstructuredQuadMesh2D> makeRotatedAffineQuadMesh(
    const dgsem::OrthonormalLegendre2D& reference, double angle) {
  const double cosine = std::cos(angle);
  const double sine = std::sin(angle);
  const auto rotate = [&](double x, double y) {
    return dgsem::MeshPoint2D{cosine * x - sine * y,
                              sine * x + cosine * y};
  };
  const std::vector<dgsem::MeshPoint2D> points = {
      rotate(0.0, 0.0), rotate(1.5, 0.0),
      rotate(1.5, 0.75), rotate(0.0, 0.75)};
  const std::vector<dgsem::QuadElementNodes2D> elements = {
      {0, 1, 2, 3}};
  const std::vector<dgsem::QuadBoundaryEdge2D> boundaryEdges = {
      {0, 1, "farfield"}, {1, 2, "farfield"},
      {2, 3, "farfield"}, {3, 0, "farfield"}};
  return std::make_shared<dgsem::UnstructuredQuadMesh2D>(
      points, elements, boundaryEdges, reference);
}

int tensorNodeIndex(int i, int j, int numNodes1D) {
  return j * numNodes1D + i;
}

dgsem::Field2D legacyCartesianSubcellFiniteVolumeRhs(
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::Mesh2D& mesh,
    const dgsem::EulerEquation2D& equation,
    const dgsem::HyperbolicNumericalFlux2D& numericalFlux,
    const dgsem::Field2D& state) {
  const int numVars = state.numVars();
  const int numNodes1D = reference.numNodes1D();
  const Eigen::VectorXd& weights1D = reference.weights1D();
  const Eigen::Vector2d unitX = Eigen::Vector2d::UnitX();
  const Eigen::Vector2d unitY = Eigen::Vector2d::UnitY();
  dgsem::Field2D rhs = dgsem::Field2D::zerosLike(state);

  for (int element = 0; element < state.numElements(); ++element) {
    std::vector<Eigen::VectorXd> fluxXAlongR(
        (numNodes1D + 1) * numNodes1D);
    std::vector<Eigen::VectorXd> fluxYAlongR(
        (numNodes1D + 1) * numNodes1D);
    std::vector<Eigen::VectorXd> fluxXAlongS(
        numNodes1D * (numNodes1D + 1));
    std::vector<Eigen::VectorXd> fluxYAlongS(
        numNodes1D * (numNodes1D + 1));
    const auto rIndex = [&](int interfaceIndex, int j) {
      return j * (numNodes1D + 1) + interfaceIndex;
    };
    const auto sIndex = [&](int i, int interfaceIndex) {
      return interfaceIndex * numNodes1D + i;
    };

    for (int j = 0; j < numNodes1D; ++j) {
      const Eigen::VectorXd leftBoundaryState =
          nodalState(state, tensorNodeIndex(0, j, numNodes1D), element);
      fluxXAlongR[rIndex(0, j)] = equation.fluxX(leftBoundaryState);
      fluxYAlongR[rIndex(0, j)] = equation.fluxY(leftBoundaryState);
      for (int i = 1; i < numNodes1D; ++i) {
        const Eigen::VectorXd leftState = nodalState(
            state, tensorNodeIndex(i - 1, j, numNodes1D), element);
        const Eigen::VectorXd rightState = nodalState(
            state, tensorNodeIndex(i, j, numNodes1D), element);
        fluxXAlongR[rIndex(i, j)] = numericalFlux.evaluate(
            equation, leftState, rightState, unitX);
        fluxYAlongR[rIndex(i, j)] = numericalFlux.evaluate(
            equation, leftState, rightState, unitY);
      }
      const Eigen::VectorXd rightBoundaryState = nodalState(
          state, tensorNodeIndex(numNodes1D - 1, j, numNodes1D), element);
      fluxXAlongR[rIndex(numNodes1D, j)] =
          equation.fluxX(rightBoundaryState);
      fluxYAlongR[rIndex(numNodes1D, j)] =
          equation.fluxY(rightBoundaryState);
    }

    for (int i = 0; i < numNodes1D; ++i) {
      const Eigen::VectorXd bottomBoundaryState =
          nodalState(state, tensorNodeIndex(i, 0, numNodes1D), element);
      fluxXAlongS[sIndex(i, 0)] = equation.fluxX(bottomBoundaryState);
      fluxYAlongS[sIndex(i, 0)] = equation.fluxY(bottomBoundaryState);
      for (int j = 1; j < numNodes1D; ++j) {
        const Eigen::VectorXd bottomState = nodalState(
            state, tensorNodeIndex(i, j - 1, numNodes1D), element);
        const Eigen::VectorXd topState = nodalState(
            state, tensorNodeIndex(i, j, numNodes1D), element);
        fluxXAlongS[sIndex(i, j)] = numericalFlux.evaluate(
            equation, bottomState, topState, unitX);
        fluxYAlongS[sIndex(i, j)] = numericalFlux.evaluate(
            equation, bottomState, topState, unitY);
      }
      const Eigen::VectorXd topBoundaryState = nodalState(
          state, tensorNodeIndex(i, numNodes1D - 1, numNodes1D), element);
      fluxXAlongS[sIndex(i, numNodes1D)] =
          equation.fluxX(topBoundaryState);
      fluxYAlongS[sIndex(i, numNodes1D)] =
          equation.fluxY(topBoundaryState);
    }

    for (int j = 0; j < numNodes1D; ++j) {
      for (int i = 0; i < numNodes1D; ++i) {
        const int node = tensorNodeIndex(i, j, numNodes1D);
        const Eigen::VectorXd fluxXDifferenceR =
            (fluxXAlongR[rIndex(i + 1, j)] -
             fluxXAlongR[rIndex(i, j)]) /
            weights1D(i);
        const Eigen::VectorXd fluxYDifferenceR =
            (fluxYAlongR[rIndex(i + 1, j)] -
             fluxYAlongR[rIndex(i, j)]) /
            weights1D(i);
        const Eigen::VectorXd fluxXDifferenceS =
            (fluxXAlongS[sIndex(i, j + 1)] -
             fluxXAlongS[sIndex(i, j)]) /
            weights1D(j);
        const Eigen::VectorXd fluxYDifferenceS =
            (fluxYAlongS[sIndex(i, j + 1)] -
             fluxYAlongS[sIndex(i, j)]) /
            weights1D(j);
        for (int variable = 0; variable < numVars; ++variable) {
          rhs.var(variable)(node, element) =
              -(mesh.rx()(node, element) * fluxXDifferenceR(variable) +
                mesh.sx()(node, element) * fluxXDifferenceS(variable) +
                mesh.ry()(node, element) * fluxYDifferenceR(variable) +
                mesh.sy()(node, element) * fluxYDifferenceS(variable));
        }
      }
    }
  }
  return rhs;
}

}  // namespace

int main() {
  using dgsem::test::require;

  constexpr double gamma = 1.4;
  const dgsem::OrthonormalLegendre2D reference(3);
  auto mesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      0.0, 1.0, 0.0, 1.0, 2, 2, reference);
  const dgsem::EulerEquation2D equation(gamma);

  dgsem::Field2D constantState(4, reference.numNodes(), mesh->numElements());
  const Eigen::Vector4d baseState =
      equation.primitiveToConservative(1.0, 0.0, 0.0, 1.0);
  for (int element = 0; element < mesh->numElements(); ++element) {
    for (int node = 0; node < reference.numNodes(); ++node) {
      for (int variable = 0; variable < 4; ++variable) {
        constantState.var(variable)(node, element) = baseState(variable);
      }
    }
  }

  dgsem::HennemannGassnerShockIndicator2D indicatorNoSmooth(
      0.5, 0.001, false,
      dgsem::HennemannGassnerVariable2D::kDensityPressure);
  const Eigen::VectorXd constantAlpha =
      indicatorNoSmooth.computeAlpha(reference, *mesh, equation, constantState);

  require(constantAlpha.maxCoeff() < 1.0e-12,
          "HG indicator should remain inactive for a constant Euler state.");

  dgsem::Field2D oscillatoryState = constantState;
  const int highestMode = reference.numNodes() - 1;
  for (int node = 0; node < reference.numNodes(); ++node) {
    const double density =
        1.0 + 0.2 * reference.vandermonde()(node, highestMode);
    const Eigen::Vector4d conservative =
        equation.primitiveToConservative(density, 0.0, 0.0, 1.0);
    for (int variable = 0; variable < 4; ++variable) {
      oscillatoryState.var(variable)(node, 0) = conservative(variable);
    }
    require(equation.density(nodalState(oscillatoryState, node, 0)) > 0.0,
            "HG indicator test state should stay positive.");
  }

  const Eigen::VectorXd alpha =
      indicatorNoSmooth.computeAlpha(reference, *mesh, equation, oscillatoryState);
  require(alpha(0) > 0.0,
          "HG indicator should detect high-modal energy in the perturbed element.");
  require(alpha.tail(alpha.size() - 1).maxCoeff() < 1.0e-12,
          "HG indicator without smoothing should not mark constant neighbors.");

  dgsem::HennemannGassnerShockIndicator2D indicatorSmooth(
      0.5, 0.001, true,
      dgsem::HennemannGassnerVariable2D::kDensityPressure);
  const Eigen::VectorXd smoothedAlpha =
      indicatorSmooth.computeAlpha(reference, *mesh, equation, oscillatoryState);
  const auto stats = indicatorSmooth.summarize(smoothedAlpha);
  require(stats.activeElements >= 3,
          "HG indicator smoothing should activate face-neighbor elements.");

  auto highOrderVolumeIntegral =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
          std::make_shared<dgsem::EulerRanochaFlux2D>());
  auto lowOrderFlux = std::make_shared<dgsem::RusanovFlux2D>();
  dgsem::VolumeIntegralShockCapturingHG2D hgVolumeIntegral(
      indicatorSmooth, highOrderVolumeIntegral, lowOrderFlux);
  const dgsem::Field2D rhs =
      hgVolumeIntegral.computeVolumeRHS(reference, *mesh, equation, oscillatoryState);

  for (int variable = 0; variable < rhs.numVars(); ++variable) {
    require(rhs.var(variable).allFinite(),
            "VolumeIntegralShockCapturingHG2D should return finite RHS values.");
  }

  const dgsem::Field2D legacyLowOrderRhs =
      legacyCartesianSubcellFiniteVolumeRhs(
          reference, *mesh, equation, *lowOrderFlux, oscillatoryState);
  const dgsem::Field2D highOrderRhs =
      highOrderVolumeIntegral->computeVolumeRHS(
          reference, *mesh, equation, oscillatoryState);
  dgsem::Field2D legacyHgRhs = dgsem::Field2D::zerosLike(rhs);
  for (int element = 0; element < mesh->numElements(); ++element) {
    for (int variable = 0; variable < equation.numVars(); ++variable) {
      legacyHgRhs.var(variable).col(element) =
          (1.0 - smoothedAlpha(element)) *
              highOrderRhs.var(variable).col(element) +
          smoothedAlpha(element) *
              legacyLowOrderRhs.var(variable).col(element);
    }
  }
  double cartesianLegacyDifference = 0.0;
  for (int variable = 0; variable < rhs.numVars(); ++variable) {
    cartesianLegacyDifference = std::max(
        cartesianLegacyDifference,
        (rhs.var(variable) - legacyHgRhs.var(variable))
            .cwiseAbs()
            .maxCoeff());
  }
  std::cout << std::setprecision(16)
            << "Cartesian HG legacy/current max RHS difference = "
            << cartesianLegacyDifference << '\n';
  require(cartesianLegacyDifference < 1.0e-13,
          "Cartesian HG RHS should agree with the legacy formulation.");

  // Compare the original piecewise-constant LGL subcell FV update with the
  // second-order inner MUSCL reconstruction used by the RTI Trixi elixir.
  auto hllFlux = std::make_shared<dgsem::HLLFlux2D>();
  const dgsem::SubcellFiniteVolumeIntegral2D firstOrderSubcell(
      hllFlux, dgsem::SubcellFiniteVolumeReconstruction2D::kFirstOrder);
  const dgsem::SubcellFiniteVolumeIntegral2D secondOrderSubcell(
      hllFlux,
      dgsem::SubcellFiniteVolumeReconstruction2D::
          kMUSCLMonotonizedCentralPrimitiveInner);
  dgsem::Field2D smoothState(4, reference.numNodes(), mesh->numElements());
  for (int element = 0; element < mesh->numElements(); ++element) {
    for (int node = 0; node < reference.numNodes(); ++node) {
      const double x = mesh->x()(node, element);
      const double y = mesh->y()(node, element);
      const Eigen::Vector4d conservative =
          equation.primitiveToConservative(
              1.0 + 0.1 * x + 0.04 * y + 0.03 * x * x,
              0.2 + 0.06 * x - 0.02 * y,
              -0.1 + 0.03 * x + 0.05 * y,
              1.0 + 0.04 * x + 0.03 * y * y);
      for (int variable = 0; variable < 4; ++variable) {
        smoothState.var(variable)(node, element) = conservative(variable);
      }
    }
  }
  const dgsem::Field2D firstOrderSubcellRhs =
      firstOrderSubcell.computeVolumeRHS(reference, *mesh, equation,
                                         smoothState);
  const dgsem::Field2D secondOrderSubcellRhs =
      secondOrderSubcell.computeVolumeRHS(reference, *mesh, equation,
                                          smoothState);
  double subcellOrderDifference = 0.0;
  for (int variable = 0; variable < equation.numVars(); ++variable) {
    require(firstOrderSubcellRhs.var(variable).allFinite() &&
                secondOrderSubcellRhs.var(variable).allFinite(),
            "First- and second-order subcell FV RHS must remain finite.");
    subcellOrderDifference = std::max(
        subcellOrderDifference,
        (firstOrderSubcellRhs.var(variable) -
         secondOrderSubcellRhs.var(variable))
            .cwiseAbs()
            .maxCoeff());
    for (int element = 0; element < mesh->numElements(); ++element) {
      double firstOrderIntegral = 0.0;
      double secondOrderIntegral = 0.0;
      for (int node = 0; node < reference.numNodes(); ++node) {
        const double massWeight =
            reference.weights()(node) * mesh->jacobians()(node, element);
        firstOrderIntegral +=
            massWeight * firstOrderSubcellRhs.var(variable)(node, element);
        secondOrderIntegral +=
            massWeight * secondOrderSubcellRhs.var(variable)(node, element);
      }
      require(std::abs(firstOrderIntegral - secondOrderIntegral) < 1.0e-11,
              "O1 and O2 inner subcell FV must have identical element "
              "boundary-flux integrals.");
    }
  }
  require(subcellOrderDifference > 1.0e-10,
          "MUSCL-MC reconstruction should change a nonconstant subcell "
          "volume RHS.");
  const dgsem::Field2D secondOrderConstantRhs =
      secondOrderSubcell.computeVolumeRHS(reference, *mesh, equation,
                                          constantState);
  for (int variable = 0; variable < equation.numVars(); ++variable) {
    require(secondOrderConstantRhs.var(variable).cwiseAbs().maxCoeff() <
                1.0e-12,
            "MUSCL-MC subcell FV must preserve a constant Euler state.");
  }
  require(secondOrderSubcell.name().find("MUSCLMCPrimitiveInner") !=
              std::string::npos,
          "Second-order subcell FV name should expose its reconstruction.");

  dgsem::VolumeIntegralShockCapturingHG2D secondOrderHgVolumeIntegral(
      indicatorSmooth, highOrderVolumeIntegral, hllFlux, nullptr,
      dgsem::SubcellFiniteVolumeReconstruction2D::
          kMUSCLMonotonizedCentralPrimitiveInner);
  const dgsem::Field2D secondOrderHgRhs =
      secondOrderHgVolumeIntegral.computeVolumeRHS(
          reference, *mesh, equation, oscillatoryState);
  for (int variable = 0; variable < equation.numVars(); ++variable) {
    require(secondOrderHgRhs.var(variable).allFinite(),
            "HG blending with second-order MC subcell FV should return "
            "finite RHS values.");
  }

  auto distortedMesh = makeDistortedQuadMesh(reference);
  require(distortedMesh->sx().cwiseAbs().maxCoeff() > 1.0e-8 ||
              distortedMesh->ry().cwiseAbs().maxCoeff() > 1.0e-8,
          "Distorted HG regression mesh should exercise non-Cartesian metrics.");

  dgsem::Field2D distortedState(4, reference.numNodes(), distortedMesh->numElements());
  for (int element = 0; element < distortedMesh->numElements(); ++element) {
    for (int node = 0; node < reference.numNodes(); ++node) {
      for (int variable = 0; variable < 4; ++variable) {
        distortedState.var(variable)(node, element) = baseState(variable);
      }
    }
  }
  for (int node = 0; node < reference.numNodes(); ++node) {
    const double density =
        1.0 + 0.2 * reference.vandermonde()(node, highestMode);
    const Eigen::Vector4d conservative =
        equation.primitiveToConservative(density, 0.0, 0.0, 1.0);
    for (int variable = 0; variable < 4; ++variable) {
      distortedState.var(variable)(node, 0) = conservative(variable);
    }
  }

  const Eigen::VectorXd distortedAlpha =
      indicatorSmooth.computeAlpha(reference, *distortedMesh, equation, distortedState);
  require(distortedAlpha.maxCoeff() > 0.0,
          "Distorted HG regression state should activate low-order FV blending.");

  const dgsem::Field2D distortedRhs =
      hgVolumeIntegral.computeVolumeRHS(reference, *distortedMesh, equation,
                                        distortedState);
  for (int variable = 0; variable < distortedRhs.numVars(); ++variable) {
    require(distortedRhs.var(variable).allFinite(),
            "VolumeIntegralShockCapturingHG2D should support distorted quadrilateral meshes.");
  }

  constexpr double rotationAngle = 0.63;
  const double cosine = std::cos(rotationAngle);
  const double sine = std::sin(rotationAngle);
  auto affineMesh = makeRotatedAffineQuadMesh(reference, 0.0);
  auto rotatedAffineMesh =
      makeRotatedAffineQuadMesh(reference, rotationAngle);
  dgsem::Field2D affineState(4, reference.numNodes(), 1);
  dgsem::Field2D rotatedAffineState(4, reference.numNodes(), 1);
  for (int node = 0; node < reference.numNodes(); ++node) {
    const double r = reference.rNodes()(node);
    const double s = reference.sNodes()(node);
    const double density =
        1.0 + 0.15 * reference.vandermonde()(node, highestMode);
    const double velocityX = 0.35 + 0.08 * r;
    const double velocityY = -0.17 + 0.05 * s;
    const double pressure = 1.0 + 0.08 * r * s;
    const Eigen::Vector4d state = equation.primitiveToConservative(
        density, velocityX, velocityY, pressure);
    const Eigen::Vector4d rotatedState = equation.primitiveToConservative(
        density, cosine * velocityX - sine * velocityY,
        sine * velocityX + cosine * velocityY, pressure);
    for (int variable = 0; variable < 4; ++variable) {
      affineState.var(variable)(node, 0) = state(variable);
      rotatedAffineState.var(variable)(node, 0) = rotatedState(variable);
    }
  }

  const Eigen::VectorXd affineAlpha = indicatorNoSmooth.computeAlpha(
      reference, *affineMesh, equation, affineState);
  const Eigen::VectorXd rotatedAffineAlpha = indicatorNoSmooth.computeAlpha(
      reference, *rotatedAffineMesh, equation, rotatedAffineState);
  require(affineAlpha(0) > 0.0 &&
              std::abs(affineAlpha(0) - rotatedAffineAlpha(0)) < 1.0e-14,
          "HG indicator should be invariant under rigid rotation.");

  dgsem::VolumeIntegralShockCapturingHG2D rotationHgVolumeIntegral(
      indicatorNoSmooth, highOrderVolumeIntegral, lowOrderFlux);
  const dgsem::Field2D affineRhs = rotationHgVolumeIntegral.computeVolumeRHS(
      reference, *affineMesh, equation, affineState);
  const dgsem::Field2D rotatedAffineRhs =
      rotationHgVolumeIntegral.computeVolumeRHS(
          reference, *rotatedAffineMesh, equation, rotatedAffineState);
  double rotationError = 0.0;
  for (int node = 0; node < reference.numNodes(); ++node) {
    rotationError = std::max(
        rotationError,
        std::abs(rotatedAffineRhs.var(
                     dgsem::EulerEquation2D::kDensityIndex)(node, 0) -
                 affineRhs.var(
                     dgsem::EulerEquation2D::kDensityIndex)(node, 0)));
    rotationError = std::max(
        rotationError,
        std::abs(rotatedAffineRhs.var(
                     dgsem::EulerEquation2D::kEnergyIndex)(node, 0) -
                 affineRhs.var(
                     dgsem::EulerEquation2D::kEnergyIndex)(node, 0)));
    const double expectedMomentumX =
        cosine * affineRhs.var(
                     dgsem::EulerEquation2D::kMomentumXIndex)(node, 0) -
        sine * affineRhs.var(
                   dgsem::EulerEquation2D::kMomentumYIndex)(node, 0);
    const double expectedMomentumY =
        sine * affineRhs.var(
                   dgsem::EulerEquation2D::kMomentumXIndex)(node, 0) +
        cosine * affineRhs.var(
                     dgsem::EulerEquation2D::kMomentumYIndex)(node, 0);
    rotationError = std::max(
        rotationError,
        std::abs(rotatedAffineRhs.var(
                     dgsem::EulerEquation2D::kMomentumXIndex)(node, 0) -
                 expectedMomentumX));
    rotationError = std::max(
        rotationError,
        std::abs(rotatedAffineRhs.var(
                     dgsem::EulerEquation2D::kMomentumYIndex)(node, 0) -
                 expectedMomentumY));
  }
  require(rotationError < 1.0e-10,
          "HG subcell FV volume RHS should be invariant under rigid rotation.");

  return 0;
}
