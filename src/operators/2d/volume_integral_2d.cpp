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

  const double scale = std::max(std::abs(left), std::abs(right));
  if (std::abs(right - left) <= 1.0e-12 * scale) {
    return 0.5 * (left + right);
  }

  return (right - left) / (std::log(right) - std::log(left));
}

double inverseLogarithmicMean(double left, double right) {
  if (left <= 0.0 || right <= 0.0) {
    throw std::invalid_argument("inverseLogarithmicMean requires positive arguments.");
  }

  const double scale = std::max(std::abs(left), std::abs(right));
  if (std::abs(right - left) <= 1.0e-12 * scale) {
    return 1.0 / (0.5 * (left + right));
  }

  return (std::log(right) - std::log(left)) / (right - left);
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
  const Eigen::Vector2d unitX = Eigen::Vector2d::UnitX();
  const Eigen::Vector2d unitY = Eigen::Vector2d::UnitY();

  Field2D rhs(numVars, np, numElements);
  rhs.setZero();

  for (int element = 0; element < numElements; ++element) {
    std::vector<Eigen::VectorXd> fluxXAlongR((np1d + 1) * np1d);
    std::vector<Eigen::VectorXd> fluxYAlongR((np1d + 1) * np1d);
    std::vector<Eigen::VectorXd> fluxXAlongS(np1d * (np1d + 1));
    std::vector<Eigen::VectorXd> fluxYAlongS(np1d * (np1d + 1));

    auto xFluxR = [&](int interfaceIndex, int j) -> Eigen::VectorXd& {
      return fluxXAlongR[j * (np1d + 1) + interfaceIndex];
    };
    auto yFluxR = [&](int interfaceIndex, int j) -> Eigen::VectorXd& {
      return fluxYAlongR[j * (np1d + 1) + interfaceIndex];
    };
    auto xFluxS = [&](int i, int interfaceIndex) -> Eigen::VectorXd& {
      return fluxXAlongS[interfaceIndex * np1d + i];
    };
    auto yFluxS = [&](int i, int interfaceIndex) -> Eigen::VectorXd& {
      return fluxYAlongS[interfaceIndex * np1d + i];
    };

    for (int j = 0; j < np1d; ++j) {
      const Eigen::VectorXd leftBoundaryState =
          stateAtNode(state, tensorNodeIndex(0, j, np1d), element);
      xFluxR(0, j) = equation.fluxX(leftBoundaryState);
      yFluxR(0, j) = equation.fluxY(leftBoundaryState);
      validateFluxSize(xFluxR(0, j), numVars, "subcell FV r-boundary x flux");
      validateFluxSize(yFluxR(0, j), numVars, "subcell FV r-boundary y flux");

      for (int i = 1; i < np1d; ++i) {
        const Eigen::VectorXd leftState =
            stateAtNode(state, tensorNodeIndex(i - 1, j, np1d), element);
        const Eigen::VectorXd rightState =
            stateAtNode(state, tensorNodeIndex(i, j, np1d), element);
        xFluxR(i, j) =
            numericalFlux.evaluate(equation, leftState, rightState, unitX);
        yFluxR(i, j) =
            numericalFlux.evaluate(equation, leftState, rightState, unitY);
        validateFluxSize(xFluxR(i, j), numVars, "subcell FV r-interface x flux");
        validateFluxSize(yFluxR(i, j), numVars, "subcell FV r-interface y flux");
      }

      const Eigen::VectorXd rightBoundaryState =
          stateAtNode(state, tensorNodeIndex(np1d - 1, j, np1d), element);
      xFluxR(np1d, j) = equation.fluxX(rightBoundaryState);
      yFluxR(np1d, j) = equation.fluxY(rightBoundaryState);
      validateFluxSize(xFluxR(np1d, j), numVars, "subcell FV r-boundary x flux");
      validateFluxSize(yFluxR(np1d, j), numVars, "subcell FV r-boundary y flux");
    }

    for (int i = 0; i < np1d; ++i) {
      const Eigen::VectorXd bottomBoundaryState =
          stateAtNode(state, tensorNodeIndex(i, 0, np1d), element);
      xFluxS(i, 0) = equation.fluxX(bottomBoundaryState);
      yFluxS(i, 0) = equation.fluxY(bottomBoundaryState);
      validateFluxSize(xFluxS(i, 0), numVars, "subcell FV s-boundary x flux");
      validateFluxSize(yFluxS(i, 0), numVars, "subcell FV s-boundary y flux");

      for (int j = 1; j < np1d; ++j) {
        const Eigen::VectorXd bottomState =
            stateAtNode(state, tensorNodeIndex(i, j - 1, np1d), element);
        const Eigen::VectorXd topState =
            stateAtNode(state, tensorNodeIndex(i, j, np1d), element);
        xFluxS(i, j) =
            numericalFlux.evaluate(equation, bottomState, topState, unitX);
        yFluxS(i, j) =
            numericalFlux.evaluate(equation, bottomState, topState, unitY);
        validateFluxSize(xFluxS(i, j), numVars, "subcell FV s-interface x flux");
        validateFluxSize(yFluxS(i, j), numVars, "subcell FV s-interface y flux");
      }

      const Eigen::VectorXd topBoundaryState =
          stateAtNode(state, tensorNodeIndex(i, np1d - 1, np1d), element);
      xFluxS(i, np1d) = equation.fluxX(topBoundaryState);
      yFluxS(i, np1d) = equation.fluxY(topBoundaryState);
      validateFluxSize(xFluxS(i, np1d), numVars, "subcell FV s-boundary x flux");
      validateFluxSize(yFluxS(i, np1d), numVars, "subcell FV s-boundary y flux");
    }

    for (int j = 0; j < np1d; ++j) {
      for (int i = 0; i < np1d; ++i) {
        const int node = tensorNodeIndex(i, j, np1d);
        const Eigen::VectorXd fluxXDifferenceR =
            (xFluxR(i + 1, j) - xFluxR(i, j)) / weights1D(i);
        const Eigen::VectorXd fluxYDifferenceR =
            (yFluxR(i + 1, j) - yFluxR(i, j)) / weights1D(i);
        const Eigen::VectorXd fluxXDifferenceS =
            (xFluxS(i, j + 1) - xFluxS(i, j)) / weights1D(j);
        const Eigen::VectorXd fluxYDifferenceS =
            (yFluxS(i, j + 1) - yFluxS(i, j)) / weights1D(j);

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
      Eigen::VectorXd dFluxXdr = Eigen::VectorXd::Zero(numVars);
      Eigen::VectorXd dFluxXds = Eigen::VectorXd::Zero(numVars);
      Eigen::VectorXd dFluxYdr = Eigen::VectorXd::Zero(numVars);
      Eigen::VectorXd dFluxYds = Eigen::VectorXd::Zero(numVars);

      for (int j = 0; j < np; ++j) {
        const Eigen::VectorXd rightState = stateAtNode(state, j, e);
        const Eigen::VectorXd fluxX = volumeFlux().fluxX(equation, leftState, rightState);
        const Eigen::VectorXd fluxY = volumeFlux().fluxY(equation, leftState, rightState);
        validateFluxSize(fluxX, numVars, "volume fluxX");
        validateFluxSize(fluxY, numVars, "volume fluxY");

        dFluxXdr += 2.0 * Dr(i, j) * fluxX;
        dFluxXds += 2.0 * Ds(i, j) * fluxX;
        dFluxYdr += 2.0 * Dr(i, j) * fluxY;
        dFluxYds += 2.0 * Ds(i, j) * fluxY;
      }

      for (int v = 0; v < numVars; ++v) {
        rhs.var(v)(i, e) =
            -(mesh.rx()(i, e) * dFluxXdr(v) + mesh.sx()(i, e) * dFluxXds(v) +
              mesh.ry()(i, e) * dFluxYdr(v) + mesh.sy()(i, e) * dFluxYds(v));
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
