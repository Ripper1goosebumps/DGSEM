#include "dgsem/operators/2d/volume_integral_2d.hpp"

#include "dgsem/core/2d/mpi_interface_exchange_2d.hpp"
#include "dgsem/equations/2d/euler_2d.hpp"
#include "dgsem/fluxes/2d/hyperbolic_numerical_flux_2d.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dgsem {
namespace {

Eigen::VectorXd stateAtNode(const Field2D& field, int node, int element) {
  Eigen::VectorXd state = Eigen::VectorXd::Zero(field.numVars());
  for (int v = 0; v < field.numVars(); ++v) {
    state(v) = field.var(v)(node, element);
  }
  return state;
}

int tensorNodeIndex(int i, int j, int numNodes1D) {
  return j * numNodes1D + i;
}

void validateShape(const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
                   const HyperbolicEquation2D& equation, const Field2D& state) {
  if (state.numVars() != equation.numVars() ||
      state.numNodesPerElement() != reference.numNodes() ||
      state.numElements() != mesh.numElements()) {
    throw std::invalid_argument(
        "VolumeIntegral2D state shape mismatch with reference, mesh, or equation.");
  }
}

void validateFluxSize(const Eigen::VectorXd& flux, int expectedSize,
                      const char* fluxName) {
  if (flux.size() != expectedSize) {
    throw std::logic_error(std::string("VolumeIntegral2D ") + fluxName +
                           " size does not match equation numVars().");
  }
}

const EulerEquation2D& requireEulerEquation(const HyperbolicEquation2D& equation,
                                            const char* context) {
  const auto* euler = dynamic_cast<const EulerEquation2D*>(&equation);
  if (euler == nullptr) {
    throw std::logic_error(std::string(context) + " requires EulerEquation2D.");
  }
  return *euler;
}

double logarithmicMean(double left, double right) {
  if (left <= 0.0 || right <= 0.0) {
    throw std::invalid_argument("logarithmicMean requires positive arguments.");
  }

  // Ismail-Roe expansion used by Trixi v0.15.8. Evaluating
  // (right - left) / (log(right) - log(left)) directly loses accuracy when
  // the two states are close, which creates a roundoff floor in entropy-
  // conservative flux differencing.
  const double f = (right - left) / (right + left);
  const double f2 = f * f;
  if (f2 < 1.0e-4) {
    const double denominator =
        2.0 + f2 * (2.0 / 3.0 +
                    f2 * (2.0 / 5.0 + f2 * (2.0 / 7.0)));
    return (left + right) / denominator;
  }

  return (right - left) / std::log(right / left);
}

double inverseLogarithmicMean(double left, double right) {
  if (left <= 0.0 || right <= 0.0) {
    throw std::invalid_argument("inverseLogarithmicMean requires positive arguments.");
  }

  const double f = (right - left) / (right + left);
  const double f2 = f * f;
  if (f2 < 1.0e-4) {
    const double numerator =
        2.0 + f2 * (2.0 / 3.0 +
                    f2 * (2.0 / 5.0 + f2 * (2.0 / 7.0)));
    return numerator / (left + right);
  }

  return std::log(right / left) / (right - left);
}

Eigen::Vector4d eulerRanochaFlux(const EulerEquation2D& equation,
                                 const Eigen::VectorXd& leftState,
                                 const Eigen::VectorXd& rightState,
                                 bool xDirection) {
  const double rhoLeft = equation.density(leftState);
  const double rhoRight = equation.density(rightState);
  const double velocityXLeft = equation.velocityX(leftState);
  const double velocityXRight = equation.velocityX(rightState);
  const double velocityYLeft = equation.velocityY(leftState);
  const double velocityYRight = equation.velocityY(rightState);
  const double pressureLeft = equation.pressure(leftState);
  const double pressureRight = equation.pressure(rightState);

  const double rhoLogMean = logarithmicMean(rhoLeft, rhoRight);
  const double pressureArithmeticMean = 0.5 * (pressureLeft + pressureRight);
  const double velocityXMean = 0.5 * (velocityXLeft + velocityXRight);
  const double velocityYMean = 0.5 * (velocityYLeft + velocityYRight);
  const double velocityProductMean =
      0.5 * (velocityXLeft * velocityXRight +
             velocityYLeft * velocityYRight);

  const double inverseRhoOverPressureMean =
      pressureLeft * pressureRight *
      inverseLogarithmicMean(rhoLeft * pressureRight,
                             rhoRight * pressureLeft);
  const double energyFactor =
      velocityProductMean +
      inverseRhoOverPressureMean / (equation.gamma() - 1.0);

  Eigen::Vector4d flux = Eigen::Vector4d::Zero();
  if (xDirection) {
    const double massFlux = rhoLogMean * velocityXMean;
    flux(EulerEquation2D::kDensityIndex) = massFlux;
    flux(EulerEquation2D::kMomentumXIndex) =
        massFlux * velocityXMean + pressureArithmeticMean;
    flux(EulerEquation2D::kMomentumYIndex) = massFlux * velocityYMean;
    flux(EulerEquation2D::kEnergyIndex) =
        massFlux * energyFactor +
        0.5 * (pressureLeft * velocityXRight +
               pressureRight * velocityXLeft);
  } else {
    const double massFlux = rhoLogMean * velocityYMean;
    flux(EulerEquation2D::kDensityIndex) = massFlux;
    flux(EulerEquation2D::kMomentumXIndex) = massFlux * velocityXMean;
    flux(EulerEquation2D::kMomentumYIndex) =
        massFlux * velocityYMean + pressureArithmeticMean;
    flux(EulerEquation2D::kEnergyIndex) =
        massFlux * energyFactor +
        0.5 * (pressureLeft * velocityYRight +
               pressureRight * velocityYLeft);
  }
  return flux;
}

Field2D computeSubcellFiniteVolumeRHS(
    const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
    const HyperbolicEquation2D& equation, const HyperbolicNumericalFlux2D& numericalFlux,
    const Field2D& state) {
  validateShape(reference, mesh, equation, state);

  const int numVars = equation.numVars();
  const int np = reference.numNodes();
  const int np1d = reference.numNodes1D();
  const int numElements = mesh.numElements();
  const Eigen::VectorXd& weights1D = reference.weights1D();

  Field2D rhs(numVars, np, numElements);
  rhs.setZero();

  for (int element = 0; element < numElements; ++element) {
    std::vector<Eigen::VectorXd> fluxAlongR((np1d + 1) * np1d);
    std::vector<Eigen::VectorXd> fluxAlongS(np1d * (np1d + 1));

    auto rFlux = [&](int interfaceIndex, int j) -> Eigen::VectorXd& {
      return fluxAlongR[j * (np1d + 1) + interfaceIndex];
    };
    auto sFlux = [&](int i, int interfaceIndex) -> Eigen::VectorXd& {
      return fluxAlongS[interfaceIndex * np1d + i];
    };
    const auto rMetricNormal = [&](int node) {
      return Eigen::Vector2d(mesh.ys()(node, element),
                             -mesh.xs()(node, element));
    };
    const auto sMetricNormal = [&](int node) {
      return Eigen::Vector2d(-mesh.yr()(node, element),
                             mesh.xr()(node, element));
    };

    for (int j = 0; j < np1d; ++j) {
      const int leftBoundaryNode = tensorNodeIndex(0, j, np1d);
      const Eigen::VectorXd leftBoundaryState =
          stateAtNode(state, leftBoundaryNode, element);
      rFlux(0, j) = equation.normalFlux(
          leftBoundaryState, rMetricNormal(leftBoundaryNode));
      validateFluxSize(rFlux(0, j), numVars,
                       "subcell FV r-boundary flux");

      for (int i = 1; i < np1d; ++i) {
        const int leftNode = tensorNodeIndex(i - 1, j, np1d);
        const int rightNode = tensorNodeIndex(i, j, np1d);
        const Eigen::VectorXd leftState =
            stateAtNode(state, leftNode, element);
        const Eigen::VectorXd rightState =
            stateAtNode(state, rightNode, element);
        const Eigen::Vector2d metricNormal =
            0.5 * (rMetricNormal(leftNode) + rMetricNormal(rightNode));
        rFlux(i, j) = numericalFlux.evaluate(
            equation, leftState, rightState, metricNormal);
        validateFluxSize(rFlux(i, j), numVars,
                         "subcell FV r-interface flux");
      }

      const int rightBoundaryNode =
          tensorNodeIndex(np1d - 1, j, np1d);
      const Eigen::VectorXd rightBoundaryState =
          stateAtNode(state, rightBoundaryNode, element);
      rFlux(np1d, j) = equation.normalFlux(
          rightBoundaryState, rMetricNormal(rightBoundaryNode));
      validateFluxSize(rFlux(np1d, j), numVars,
                       "subcell FV r-boundary flux");
    }

    for (int i = 0; i < np1d; ++i) {
      const int bottomBoundaryNode = tensorNodeIndex(i, 0, np1d);
      const Eigen::VectorXd bottomBoundaryState =
          stateAtNode(state, bottomBoundaryNode, element);
      sFlux(i, 0) = equation.normalFlux(
          bottomBoundaryState, sMetricNormal(bottomBoundaryNode));
      validateFluxSize(sFlux(i, 0), numVars,
                       "subcell FV s-boundary flux");

      for (int j = 1; j < np1d; ++j) {
        const int bottomNode = tensorNodeIndex(i, j - 1, np1d);
        const int topNode = tensorNodeIndex(i, j, np1d);
        const Eigen::VectorXd bottomState =
            stateAtNode(state, bottomNode, element);
        const Eigen::VectorXd topState =
            stateAtNode(state, topNode, element);
        const Eigen::Vector2d metricNormal =
            0.5 * (sMetricNormal(bottomNode) + sMetricNormal(topNode));
        sFlux(i, j) = numericalFlux.evaluate(
            equation, bottomState, topState, metricNormal);
        validateFluxSize(sFlux(i, j), numVars,
                         "subcell FV s-interface flux");
      }

      const int topBoundaryNode =
          tensorNodeIndex(i, np1d - 1, np1d);
      const Eigen::VectorXd topBoundaryState =
          stateAtNode(state, topBoundaryNode, element);
      sFlux(i, np1d) = equation.normalFlux(
          topBoundaryState, sMetricNormal(topBoundaryNode));
      validateFluxSize(sFlux(i, np1d), numVars,
                       "subcell FV s-boundary flux");
    }

    for (int j = 0; j < np1d; ++j) {
      for (int i = 0; i < np1d; ++i) {
        const int node = tensorNodeIndex(i, j, np1d);
        const Eigen::VectorXd fluxDifference =
            (rFlux(i + 1, j) - rFlux(i, j)) / weights1D(i) +
            (sFlux(i, j + 1) - sFlux(i, j)) / weights1D(j);
        const double jacobian = mesh.jacobians()(node, element);

        for (int variable = 0; variable < numVars; ++variable) {
          rhs.var(variable)(node, element) =
              -fluxDifference(variable) / jacobian;
        }
      }
    }
  }

  return rhs;
}

}  // namespace

Eigen::VectorXd CentralVolumeFlux2D::fluxX(
    const HyperbolicEquation2D& equation, const Eigen::VectorXd& leftState,
    const Eigen::VectorXd& rightState) const {
  return 0.5 * (equation.fluxX(leftState) + equation.fluxX(rightState));
}

Eigen::VectorXd CentralVolumeFlux2D::fluxY(
    const HyperbolicEquation2D& equation, const Eigen::VectorXd& leftState,
    const Eigen::VectorXd& rightState) const {
  return 0.5 * (equation.fluxY(leftState) + equation.fluxY(rightState));
}

Eigen::VectorXd EulerRanochaFlux2D::fluxX(
    const HyperbolicEquation2D& equation, const Eigen::VectorXd& leftState,
    const Eigen::VectorXd& rightState) const {
  return eulerRanochaFlux(requireEulerEquation(equation, "EulerRanochaFlux2D::fluxX"),
                          leftState, rightState, true);
}

Eigen::VectorXd EulerRanochaFlux2D::fluxY(
    const HyperbolicEquation2D& equation, const Eigen::VectorXd& leftState,
    const Eigen::VectorXd& rightState) const {
  return eulerRanochaFlux(requireEulerEquation(equation, "EulerRanochaFlux2D::fluxY"),
                          leftState, rightState, false);
}

Field2D VolumeIntegral2D::computeVolumeRHSWithMPIInterfaceFaces(
    const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
    const HyperbolicEquation2D& equation, const Field2D& state,
    const StaticLocalMesh2D& localMesh, MPI_Comm communicator) const {
  const MPIInterfaceExchangeCache2D exchangeCache(localMesh, reference,
                                                  communicator);
  return computeVolumeRHSWithMPIInterfaceFaces(
      reference, mesh, equation, state, localMesh, exchangeCache);
}

Field2D VolumeIntegral2D::computeVolumeRHSWithMPIInterfaceFaces(
    const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
    const HyperbolicEquation2D& equation, const Field2D& state,
    const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  (void)localMesh;
  (void)exchangeCache;
  return computeVolumeRHS(reference, mesh, equation, state);
}

Field2D StandardVolumeIntegral2D::computeVolumeRHS(
    const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
    const HyperbolicEquation2D& equation, const Field2D& state) const {
  validateShape(reference, mesh, equation, state);

  const int numVars = equation.numVars();
  const int np = reference.numNodes();
  const int numElements = mesh.numElements();
  const Eigen::MatrixXd& Dr = reference.differentiationMatrixR();
  const Eigen::MatrixXd& Ds = reference.differentiationMatrixS();

  std::vector<Eigen::MatrixXd> fluxXValues;
  std::vector<Eigen::MatrixXd> fluxYValues;
  fluxXValues.reserve(numVars);
  fluxYValues.reserve(numVars);
  for (int v = 0; v < numVars; ++v) {
    fluxXValues.emplace_back(np, numElements);
    fluxYValues.emplace_back(np, numElements);
  }

  for (int e = 0; e < numElements; ++e) {
    for (int i = 0; i < np; ++i) {
      const Eigen::VectorXd nodalState = stateAtNode(state, i, e);
      const Eigen::VectorXd fluxX = equation.fluxX(nodalState);
      const Eigen::VectorXd fluxY = equation.fluxY(nodalState);
      validateFluxSize(fluxX, numVars, "fluxX");
      validateFluxSize(fluxY, numVars, "fluxY");
      for (int v = 0; v < numVars; ++v) {
        fluxXValues[v](i, e) = fluxX(v);
        fluxYValues[v](i, e) = fluxY(v);
      }
    }
  }

  Field2D rhs(numVars, np, numElements);
  for (int v = 0; v < numVars; ++v) {
    const Eigen::MatrixXd dFluxXdr = Dr * fluxXValues[v];
    const Eigen::MatrixXd dFluxXds = Ds * fluxXValues[v];
    const Eigen::MatrixXd dFluxYdr = Dr * fluxYValues[v];
    const Eigen::MatrixXd dFluxYds = Ds * fluxYValues[v];

    rhs.var(v) =
        -(mesh.rx().array() * dFluxXdr.array() +
          mesh.sx().array() * dFluxXds.array() +
          mesh.ry().array() * dFluxYdr.array() +
          mesh.sy().array() * dFluxYds.array())
             .matrix();
  }

  return rhs;
}

FluxDifferencingVolumeIntegral2D::FluxDifferencingVolumeIntegral2D(
    std::shared_ptr<VolumeFlux2D> volumeFlux)
    : volumeFlux_(std::move(volumeFlux)) {
  if (!volumeFlux_) {
    throw std::invalid_argument(
        "FluxDifferencingVolumeIntegral2D requires a non-null volume flux.");
  }
}

std::string FluxDifferencingVolumeIntegral2D::name() const {
  return "FluxDifferencingVolumeIntegral2D(" + volumeFlux().name() + ")";
}

Field2D FluxDifferencingVolumeIntegral2D::computeVolumeRHS(
    const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
    const HyperbolicEquation2D& equation, const Field2D& state) const {
  validateShape(reference, mesh, equation, state);

  const int numVars = equation.numVars();
  const int np = reference.numNodes();
  const int numElements = mesh.numElements();
  const Eigen::MatrixXd& Dr = reference.differentiationMatrixR();
  const Eigen::MatrixXd& Ds = reference.differentiationMatrixS();

  Field2D rhs(numVars, np, numElements);
  rhs.setZero();

  for (int e = 0; e < numElements; ++e) {
    for (int i = 0; i < np; ++i) {
      const Eigen::VectorXd leftState = stateAtNode(state, i, e);
      Eigen::VectorXd contravariantDivergence =
          Eigen::VectorXd::Zero(numVars);

      const Eigen::Vector2d rMetricNormalLeft(mesh.ys()(i, e),
                                               -mesh.xs()(i, e));
      const Eigen::Vector2d sMetricNormalLeft(-mesh.yr()(i, e),
                                               mesh.xr()(i, e));

      for (int j = 0; j < np; ++j) {
        const Eigen::VectorXd rightState = stateAtNode(state, j, e);
        const Eigen::VectorXd fluxX =
            volumeFlux().fluxX(equation, leftState, rightState);
        const Eigen::VectorXd fluxY =
            volumeFlux().fluxY(equation, leftState, rightState);
        validateFluxSize(fluxX, numVars, "volume fluxX");
        validateFluxSize(fluxY, numVars, "volume fluxY");

        // Curvilinear split-form DGSEM uses a symmetric, two-point
        // contravariant flux. Average the scaled contravariant basis vectors
        // J a^1 = (y_s, -x_s) and J a^2 = (-y_r, x_r) between the two volume
        // nodes before projecting the physical two-point flux. This is the
        // metric treatment used by Trixi's curvilinear flux-differencing
        // kernel and is essential for the entropy argument when the discrete
        // metric identities hold.
        const Eigen::Vector2d rMetricNormalRight(mesh.ys()(j, e),
                                                  -mesh.xs()(j, e));
        const Eigen::Vector2d sMetricNormalRight(-mesh.yr()(j, e),
                                                  mesh.xr()(j, e));
        const Eigen::Vector2d rMetricNormal =
            0.5 * (rMetricNormalLeft + rMetricNormalRight);
        const Eigen::Vector2d sMetricNormal =
            0.5 * (sMetricNormalLeft + sMetricNormalRight);
        const Eigen::VectorXd contravariantFluxR =
            rMetricNormal(0) * fluxX + rMetricNormal(1) * fluxY;
        const Eigen::VectorXd contravariantFluxS =
            sMetricNormal(0) * fluxX + sMetricNormal(1) * fluxY;

        contravariantDivergence +=
            2.0 * (Dr(i, j) * contravariantFluxR +
                   Ds(i, j) * contravariantFluxS);
      }

      const double jacobian = mesh.jacobians()(i, e);
      if (!(jacobian > 0.0) || !std::isfinite(jacobian)) {
        throw std::invalid_argument(
            "FluxDifferencingVolumeIntegral2D requires positive finite "
            "Jacobians.");
      }
      for (int v = 0; v < numVars; ++v) {
        rhs.var(v)(i, e) = -contravariantDivergence(v) / jacobian;
      }
    }
  }

  return rhs;
}

VolumeIntegralShockCapturingHG2D::VolumeIntegralShockCapturingHG2D(
    HennemannGassnerShockIndicator2D indicator,
    std::shared_ptr<VolumeIntegral2D> highOrderVolumeIntegral,
    std::shared_ptr<HyperbolicNumericalFlux2D> lowOrderFlux)
    : indicator_(std::move(indicator)),
      highOrderVolumeIntegral_(std::move(highOrderVolumeIntegral)),
      lowOrderFlux_(std::move(lowOrderFlux)) {
  if (!highOrderVolumeIntegral_) {
    highOrderVolumeIntegral_ =
        std::make_shared<FluxDifferencingVolumeIntegral2D>(
            std::make_shared<EulerRanochaFlux2D>());
  }
  if (!lowOrderFlux_) {
    lowOrderFlux_ = std::make_shared<RusanovFlux2D>();
  }
}

std::string VolumeIntegralShockCapturingHG2D::name() const {
  return "VolumeIntegralShockCapturingHG2D(high=" +
         highOrderVolumeIntegral().name() + ", low=" + lowOrderFlux().name() +
         ", indicator=" + indicator().name() + ")";
}

Field2D VolumeIntegralShockCapturingHG2D::computeVolumeRHS(
    const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
    const HyperbolicEquation2D& equation, const Field2D& state) const {
  validateShape(reference, mesh, equation, state);

  const Eigen::VectorXd alpha = indicator_.computeAlpha(reference, mesh, equation, state);
  Field2D highOrderRhs =
      highOrderVolumeIntegral().computeVolumeRHS(reference, mesh, equation, state);

  if (alpha.maxCoeff() <= 0.0) {
    return highOrderRhs;
  }

  const Field2D lowOrderRhs =
      computeSubcellFiniteVolumeRHS(reference, mesh, equation, lowOrderFlux(), state);
  Field2D rhs = Field2D::zerosLike(highOrderRhs);

  for (int element = 0; element < mesh.numElements(); ++element) {
    const double alphaElement = alpha(element);
    const double highOrderWeight = 1.0 - alphaElement;
    for (int variable = 0; variable < equation.numVars(); ++variable) {
      rhs.var(variable).col(element) =
          highOrderWeight * highOrderRhs.var(variable).col(element) +
          alphaElement * lowOrderRhs.var(variable).col(element);
    }
  }

  return rhs;
}

Field2D VolumeIntegralShockCapturingHG2D::computeVolumeRHSWithMPIInterfaceFaces(
    const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
    const HyperbolicEquation2D& equation, const Field2D& state,
    const StaticLocalMesh2D& localMesh, MPI_Comm communicator) const {
  const MPIInterfaceExchangeCache2D exchangeCache(localMesh, reference,
                                                  communicator);
  return computeVolumeRHSWithMPIInterfaceFaces(
      reference, mesh, equation, state, localMesh, exchangeCache);
}

Field2D VolumeIntegralShockCapturingHG2D::computeVolumeRHSWithMPIInterfaceFaces(
    const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
    const HyperbolicEquation2D& equation, const Field2D& state,
    const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  validateShape(reference, mesh, equation, state);
  if (localMesh.numLocalElements() != mesh.numElements()) {
    throw std::invalid_argument(
        "VolumeIntegralShockCapturingHG2D MPI local mesh element count mismatch.");
  }

  const Eigen::VectorXd alpha = indicator_.computeAlphaWithMPIInterfaceFaces(
      reference, mesh, equation, state, localMesh, exchangeCache);
  Field2D highOrderRhs =
      highOrderVolumeIntegral().computeVolumeRHSWithMPIInterfaceFaces(
          reference, mesh, equation, state, localMesh, exchangeCache);

  if (alpha.maxCoeff() <= 0.0) {
    return highOrderRhs;
  }

  const Field2D lowOrderRhs =
      computeSubcellFiniteVolumeRHS(reference, mesh, equation, lowOrderFlux(), state);
  Field2D rhs = Field2D::zerosLike(highOrderRhs);

  for (int element = 0; element < mesh.numElements(); ++element) {
    const double alphaElement = alpha(element);
    const double highOrderWeight = 1.0 - alphaElement;
    for (int variable = 0; variable < equation.numVars(); ++variable) {
      rhs.var(variable).col(element) =
          highOrderWeight * highOrderRhs.var(variable).col(element) +
          alphaElement * lowOrderRhs.var(variable).col(element);
    }
  }

  return rhs;
}

}  // namespace dgsem
