#include "dgsem/operators/2d/volume_integral_2d.hpp"

#include "dgsem/core/2d/mpi_interface_exchange_2d.hpp"
#include "dgsem/core/2d/quad/quad_geometry_2d.hpp"
#include "dgsem/equations/2d/euler_2d.hpp"
#include "dgsem/equations/2d/kpp_2d.hpp"
#include "dgsem/equations/2d/multicomponent_euler_2d.hpp"
#include "dgsem/equations/2d/nonconservative_equation_2d.hpp"
#include "dgsem/fluxes/2d/hyperbolic_numerical_flux_2d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace dgsem {
namespace {

class AdaptiveLeafMeshView2D final : public Mesh2D {
 public:
  AdaptiveLeafMeshView2D(const OrthonormalLegendre2D& reference,
                         const AdaptiveLeafGeometry2D& geometry)
      : reference_(&reference), elements_(&geometry.elements()) {
    topology_.numElements = geometry.layout().numElements();
    if (topology_.numElements >
        std::numeric_limits<int>::max() / reference.numNodes()) {
      throw std::overflow_error(
          "Adaptive leaf mesh view global node count exceeds int range.");
    }
    topology_.numGlobalNodes =
        topology_.numElements * reference.numNodes();
    topology_.numFaces = 0;
    topology_.numFacesPerElement = OrthonormalLegendre2D::kNumFaces;
    topology_.numFaceNodes = reference.numFaceNodes();
  }

  int numElements() const noexcept override {
    return topology_.numElements;
  }
  int numGlobalNodes() const noexcept override {
    return topology_.numGlobalNodes;
  }
  int numFaces() const noexcept override { return 0; }
  int numNodesPerElement() const noexcept override {
    return reference_->numNodes();
  }
  int numFaceNodes() const noexcept override {
    return reference_->numFaceNodes();
  }
  int numFacesPerElement() const noexcept override {
    return OrthonormalLegendre2D::kNumFaces;
  }
  const MeshTopology2D& topology() const noexcept override {
    return topology_;
  }

  const Eigen::MatrixXd& x() const noexcept override { return elements_->x; }
  const Eigen::MatrixXd& y() const noexcept override { return elements_->y; }
  const Eigen::MatrixXd& xr() const noexcept override {
    return elements_->xr;
  }
  const Eigen::MatrixXd& xs() const noexcept override {
    return elements_->xs;
  }
  const Eigen::MatrixXd& yr() const noexcept override {
    return elements_->yr;
  }
  const Eigen::MatrixXd& ys() const noexcept override {
    return elements_->ys;
  }
  const Eigen::MatrixXd& jacobians() const noexcept override {
    return elements_->jacobian;
  }
  const Eigen::MatrixXd& rx() const noexcept override {
    return elements_->rx;
  }
  const Eigen::MatrixXd& sx() const noexcept override {
    return elements_->sx;
  }
  const Eigen::MatrixXd& ry() const noexcept override {
    return elements_->ry;
  }
  const Eigen::MatrixXd& sy() const noexcept override {
    return elements_->sy;
  }
  const Eigen::MatrixXd& faceNodeX() const noexcept override {
    return elements_->faceNodeX;
  }
  const Eigen::MatrixXd& faceNodeY() const noexcept override {
    return elements_->faceNodeY;
  }
  const Eigen::MatrixXd& faceNormalsX() const noexcept override {
    return elements_->faceNormalsX;
  }
  const Eigen::MatrixXd& faceNormalsY() const noexcept override {
    return elements_->faceNormalsY;
  }
  const Eigen::MatrixXd& faceJacobians() const noexcept override {
    return elements_->faceJacobians;
  }
  FaceGeometry2D faceGeometry(int element, int localFace) const override {
    return extractQuadFaceGeometry2D(*elements_, element, localFace,
                                     reference_->numFaceNodes());
  }

 private:
  const OrthonormalLegendre2D* reference_ = nullptr;
  const ElementGeometryCache2D* elements_ = nullptr;
  MeshTopology2D topology_;
};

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

const MulticomponentEulerEquation2D& requireMulticomponentEulerEquation(
    const HyperbolicEquation2D& equation, const char* context) {
  const auto* multicomponent =
      dynamic_cast<const MulticomponentEulerEquation2D*>(&equation);
  if (multicomponent == nullptr) {
    throw std::logic_error(std::string(context) +
                           " requires MulticomponentEulerEquation2D.");
  }
  return *multicomponent;
}

const KPPEquation2D& requireKPPEquation(
    const HyperbolicEquation2D& equation, const char* context) {
  const auto* kpp = dynamic_cast<const KPPEquation2D*>(&equation);
  if (kpp == nullptr) {
    throw std::logic_error(std::string(context) +
                           " requires KPPEquation2D.");
  }
  return *kpp;
}

void validateKPPStates(const Eigen::VectorXd& leftState,
                       const Eigen::VectorXd& rightState,
                       const char* context) {
  if (leftState.size() != 1 || rightState.size() != 1 ||
      !std::isfinite(leftState(0)) || !std::isfinite(rightState(0))) {
    throw std::invalid_argument(std::string(context) +
                                " expects two finite scalar states.");
  }
}

double kppEntropyConservativeFlux(double left, double right,
                                  bool xDirection) {
  constexpr double kCoincidentStateTolerance = 1.0e-12;
  const double jump = right - left;
  if (std::abs(jump) <= kCoincidentStateTolerance) {
    return xDirection ? 0.5 * (std::sin(left) + std::sin(right))
                      : 0.5 * (std::cos(left) + std::cos(right));
  }
  return xDirection ? (std::cos(left) - std::cos(right)) / jump
                    : (std::sin(right) - std::sin(left)) / jump;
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

Eigen::VectorXd multicomponentEulerRanochaFlux(
    const MulticomponentEulerEquation2D& equation,
    const Eigen::VectorXd& leftState,
    const Eigen::VectorXd& rightState, bool xDirection) {
  if (leftState.size() != equation.numVars() ||
      rightState.size() != equation.numVars()) {
    throw std::invalid_argument(
        "Multicomponent Euler Ranocha flux state size mismatch.");
  }

  const int components = equation.numComponents();
  Eigen::VectorXd partialDensityLogMean(components);
  for (int component = 0; component < components; ++component) {
    partialDensityLogMean(component) = logarithmicMean(
        equation.partialDensity(leftState, component),
        equation.partialDensity(rightState, component));
  }

  const double densityLeft = equation.density(leftState);
  const double densityRight = equation.density(rightState);
  const double velocityXLeft = equation.velocityX(leftState);
  const double velocityXRight = equation.velocityX(rightState);
  const double velocityYLeft = equation.velocityY(leftState);
  const double velocityYRight = equation.velocityY(rightState);
  const double velocityXMean = 0.5 * (velocityXLeft + velocityXRight);
  const double velocityYMean = 0.5 * (velocityYLeft + velocityYRight);
  const double velocityProductMean =
      0.5 * (velocityXLeft * velocityXRight +
             velocityYLeft * velocityYRight);

  const double gammaMean =
      equation.totalGamma(0.5 * (leftState + rightState));
  const double pressureLeft = equation.pressure(leftState);
  const double pressureRight = equation.pressure(rightState);
  const double pressureMean = 0.5 * (pressureLeft + pressureRight);
  const double inverseRhoPressureMean =
      pressureLeft * pressureRight *
      inverseLogarithmicMean(densityLeft * pressureRight,
                             densityRight * pressureLeft);

  const double advectingVelocity =
      xDirection ? velocityXMean : velocityYMean;
  Eigen::VectorXd flux = Eigen::VectorXd::Zero(equation.numVars());
  double totalMassFlux = 0.0;
  for (int component = 0; component < components; ++component) {
    const double componentFlux =
        partialDensityLogMean(component) * advectingVelocity;
    flux(equation.partialDensityIndex(component)) = componentFlux;
    totalMassFlux += componentFlux;
  }

  flux(MulticomponentEulerEquation2D::kMomentumXIndex) =
      totalMassFlux * velocityXMean +
      (xDirection ? pressureMean : 0.0);
  flux(MulticomponentEulerEquation2D::kMomentumYIndex) =
      totalMassFlux * velocityYMean +
      (xDirection ? 0.0 : pressureMean);
  const double crossPressureWork =
      xDirection
          ? 0.5 * (pressureLeft * velocityXRight +
                   pressureRight * velocityXLeft)
          : 0.5 * (pressureLeft * velocityYRight +
                   pressureRight * velocityYLeft);
  flux(MulticomponentEulerEquation2D::kEnergyIndex) =
      totalMassFlux *
          (velocityProductMean +
           inverseRhoPressureMean / (gammaMean - 1.0)) +
      crossPressureWork;
  return flux;
}

bool isSupportedSubcellReconstruction(
    SubcellFiniteVolumeReconstruction2D reconstruction) {
  switch (reconstruction) {
    case SubcellFiniteVolumeReconstruction2D::kFirstOrder:
    case SubcellFiniteVolumeReconstruction2D::
        kMUSCLMonotonizedCentralPrimitiveInner:
      return true;
  }
  return false;
}

const char* subcellReconstructionName(
    SubcellFiniteVolumeReconstruction2D reconstruction) {
  switch (reconstruction) {
    case SubcellFiniteVolumeReconstruction2D::kFirstOrder:
      return "FirstOrder";
    case SubcellFiniteVolumeReconstruction2D::
        kMUSCLMonotonizedCentralPrimitiveInner:
      return "MUSCLMCPrimitiveInner";
  }
  return "Unknown";
}

double minmod(double leftSlope, double rightSlope) {
  if (leftSlope * rightSlope <= 0.0) {
    return 0.0;
  }
  return std::copysign(
      std::min(std::abs(leftSlope), std::abs(rightSlope)), leftSlope);
}

Eigen::Vector4d monotonizedCentral(const Eigen::Vector4d& leftSlope,
                                   const Eigen::Vector4d& rightSlope) {
  Eigen::Vector4d limited = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    const double commonSlope =
        minmod(leftSlope(variable), rightSlope(variable));
    limited(variable) =
        minmod(0.5 * (leftSlope(variable) + rightSlope(variable)),
               2.0 * commonSlope);
  }
  return limited;
}

std::pair<Eigen::VectorXd, Eigen::VectorXd>
reconstructMUSCLMCPrimitiveInner(
    const OrthonormalLegendre2D& reference,
    const EulerEquation2D& equation, const Eigen::VectorXd& leftLeftState,
    const Eigen::VectorXd& leftState, const Eigen::VectorXd& rightState,
    const Eigen::VectorXd& rightRightState, int interfaceIndex,
    const Eigen::VectorXd& subcellInterfaces) {
  const int numNodes1D = reference.numNodes1D();
  if (interfaceIndex < 1 || interfaceIndex >= numNodes1D ||
      subcellInterfaces.size() != numNodes1D - 1) {
    throw std::invalid_argument(
        "MUSCL-MC subcell reconstruction interface index mismatch.");
  }

  const Eigen::VectorXd& nodes = reference.nodes1D();
  const int leftIndex = interfaceIndex - 1;
  const int rightIndex = interfaceIndex;
  const Eigen::Vector4d primitiveLeftLeft =
      equation.conservativeToPrimitive(leftLeftState);
  const Eigen::Vector4d primitiveLeft =
      equation.conservativeToPrimitive(leftState);
  const Eigen::Vector4d primitiveRight =
      equation.conservativeToPrimitive(rightState);
  const Eigen::Vector4d primitiveRightRight =
      equation.conservativeToPrimitive(rightRightState);

  const Eigen::Vector4d middleSlope =
      (primitiveRight - primitiveLeft) /
      (nodes(rightIndex) - nodes(leftIndex));
  Eigen::Vector4d leftSlope = Eigen::Vector4d::Zero();
  if (leftIndex > 0) {
    const Eigen::Vector4d exteriorSlope =
        (primitiveLeft - primitiveLeftLeft) /
        (nodes(leftIndex) - nodes(leftIndex - 1));
    leftSlope = monotonizedCentral(exteriorSlope, middleSlope);
  }
  Eigen::Vector4d rightSlope = Eigen::Vector4d::Zero();
  if (rightIndex + 1 < numNodes1D) {
    const Eigen::Vector4d exteriorSlope =
        (primitiveRightRight - primitiveRight) /
        (nodes(rightIndex + 1) - nodes(rightIndex));
    rightSlope = monotonizedCentral(middleSlope, exteriorSlope);
  }

  const double interfaceCoordinate =
      subcellInterfaces(interfaceIndex - 1);
  const Eigen::Vector4d reconstructedLeft =
      primitiveLeft +
      leftSlope * (interfaceCoordinate - nodes(leftIndex));
  const Eigen::Vector4d reconstructedRight =
      primitiveRight +
      rightSlope * (interfaceCoordinate - nodes(rightIndex));
  const bool admissible =
      reconstructedLeft.allFinite() && reconstructedRight.allFinite() &&
      reconstructedLeft(0) > 0.0 && reconstructedRight(0) > 0.0 &&
      reconstructedLeft(3) > 0.0 && reconstructedRight(3) > 0.0;
  if (!admissible) {
    // This should not normally trigger for MC-limited positive primitive
    // nodal states. The local fallback prevents an invalid reconstructed
    // state from reaching the Riemann solver after roundoff-level failures.
    return {leftState, rightState};
  }
  return {equation.primitiveToConservative(
              reconstructedLeft(0), reconstructedLeft(1),
              reconstructedLeft(2), reconstructedLeft(3)),
          equation.primitiveToConservative(
              reconstructedRight(0), reconstructedRight(1),
              reconstructedRight(2), reconstructedRight(3))};
}

Field2D computeSubcellFiniteVolumeRHS(
    const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
    const HyperbolicEquation2D& equation,
    const HyperbolicNumericalFlux2D& numericalFlux,
    SubcellFiniteVolumeReconstruction2D reconstruction,
    const Field2D& state) {
  validateShape(reference, mesh, equation, state);

  if (!isSupportedSubcellReconstruction(reconstruction)) {
    throw std::invalid_argument(
        "Unsupported LGL subcell finite-volume reconstruction.");
  }
  const EulerEquation2D* reconstructionEquation = nullptr;
  if (reconstruction == SubcellFiniteVolumeReconstruction2D::
                            kMUSCLMonotonizedCentralPrimitiveInner) {
    reconstructionEquation = &requireEulerEquation(
        equation, "MUSCL-MC primitive subcell reconstruction");
  }

  const int numVars = equation.numVars();
  const int np = reference.numNodes();
  const int np1d = reference.numNodes1D();
  const int numElements = mesh.numElements();
  const Eigen::VectorXd& weights1D = reference.weights1D();
  Eigen::VectorXd subcellInterfaces(np1d - 1);
  double cumulativeWeight = -1.0;
  for (int interfaceIndex = 0; interfaceIndex < np1d - 1;
       ++interfaceIndex) {
    cumulativeWeight += weights1D(interfaceIndex);
    subcellInterfaces(interfaceIndex) = cumulativeWeight;
  }

  Field2D rhs(numVars, np, numElements);
  rhs.setZero();
  Field2D nonconservativeRhs(numVars, np, numElements);
  nonconservativeRhs.setZero();
  const auto* nonconservativeEquation =
      dynamic_cast<const NonconservativeEquation2D*>(&equation);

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
        Eigen::VectorXd leftState =
            stateAtNode(state, leftNode, element);
        Eigen::VectorXd rightState =
            stateAtNode(state, rightNode, element);
        if (reconstructionEquation != nullptr) {
          const int leftLeftNode =
              tensorNodeIndex(std::max(0, i - 2), j, np1d);
          const int rightRightNode =
              tensorNodeIndex(std::min(np1d - 1, i + 1), j, np1d);
          std::tie(leftState, rightState) =
              reconstructMUSCLMCPrimitiveInner(
                  reference, *reconstructionEquation,
                  stateAtNode(state, leftLeftNode, element), leftState,
                  rightState,
                  stateAtNode(state, rightRightNode, element), i,
                  subcellInterfaces);
        }
        const Eigen::Vector2d metricNormal =
            0.5 * (rMetricNormal(leftNode) + rMetricNormal(rightNode));
        rFlux(i, j) = numericalFlux.evaluate(
            equation, leftState, rightState, metricNormal);
        validateFluxSize(rFlux(i, j), numVars,
                         "subcell FV r-interface flux");
        if (nonconservativeEquation != nullptr) {
          const Eigen::VectorXd leftFluctuation =
              nonconservativeEquation->nonconservativeInterfaceFluctuation(
                  leftState, rightState, metricNormal);
          const Eigen::VectorXd rightFluctuation =
              nonconservativeEquation->nonconservativeInterfaceFluctuation(
                  rightState, leftState, -metricNormal);
          validateFluxSize(leftFluctuation, numVars,
                           "subcell FV left nonconservative fluctuation");
          validateFluxSize(rightFluctuation, numVars,
                           "subcell FV right nonconservative fluctuation");
          const double leftJacobian =
              mesh.jacobians()(leftNode, element);
          const double rightJacobian =
              mesh.jacobians()(rightNode, element);
          for (int variable = 0; variable < numVars; ++variable) {
            nonconservativeRhs.var(variable)(leftNode, element) -=
                leftFluctuation(variable) /
                (weights1D(i - 1) * leftJacobian);
            nonconservativeRhs.var(variable)(rightNode, element) -=
                rightFluctuation(variable) /
                (weights1D(i) * rightJacobian);
          }
        }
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
        Eigen::VectorXd bottomState =
            stateAtNode(state, bottomNode, element);
        Eigen::VectorXd topState =
            stateAtNode(state, topNode, element);
        if (reconstructionEquation != nullptr) {
          const int bottomBottomNode =
              tensorNodeIndex(i, std::max(0, j - 2), np1d);
          const int topTopNode =
              tensorNodeIndex(i, std::min(np1d - 1, j + 1), np1d);
          std::tie(bottomState, topState) =
              reconstructMUSCLMCPrimitiveInner(
                  reference, *reconstructionEquation,
                  stateAtNode(state, bottomBottomNode, element), bottomState,
                  topState, stateAtNode(state, topTopNode, element), j,
                  subcellInterfaces);
        }
        const Eigen::Vector2d metricNormal =
            0.5 * (sMetricNormal(bottomNode) + sMetricNormal(topNode));
        sFlux(i, j) = numericalFlux.evaluate(
            equation, bottomState, topState, metricNormal);
        validateFluxSize(sFlux(i, j), numVars,
                         "subcell FV s-interface flux");
        if (nonconservativeEquation != nullptr) {
          const Eigen::VectorXd bottomFluctuation =
              nonconservativeEquation->nonconservativeInterfaceFluctuation(
                  bottomState, topState, metricNormal);
          const Eigen::VectorXd topFluctuation =
              nonconservativeEquation->nonconservativeInterfaceFluctuation(
                  topState, bottomState, -metricNormal);
          validateFluxSize(bottomFluctuation, numVars,
                           "subcell FV bottom nonconservative fluctuation");
          validateFluxSize(topFluctuation, numVars,
                           "subcell FV top nonconservative fluctuation");
          const double bottomJacobian =
              mesh.jacobians()(bottomNode, element);
          const double topJacobian =
              mesh.jacobians()(topNode, element);
          for (int variable = 0; variable < numVars; ++variable) {
            nonconservativeRhs.var(variable)(bottomNode, element) -=
                bottomFluctuation(variable) /
                (weights1D(j - 1) * bottomJacobian);
            nonconservativeRhs.var(variable)(topNode, element) -=
                topFluctuation(variable) /
                (weights1D(j) * topJacobian);
          }
        }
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
              -fluxDifference(variable) / jacobian +
              nonconservativeRhs.var(variable)(node, element);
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

Eigen::VectorXd MulticomponentEulerRanochaFlux2D::fluxX(
    const HyperbolicEquation2D& equation,
    const Eigen::VectorXd& leftState,
    const Eigen::VectorXd& rightState) const {
  return multicomponentEulerRanochaFlux(
      requireMulticomponentEulerEquation(
          equation, "MulticomponentEulerRanochaFlux2D::fluxX"),
      leftState, rightState, true);
}

Eigen::VectorXd MulticomponentEulerRanochaFlux2D::fluxY(
    const HyperbolicEquation2D& equation,
    const Eigen::VectorXd& leftState,
    const Eigen::VectorXd& rightState) const {
  return multicomponentEulerRanochaFlux(
      requireMulticomponentEulerEquation(
          equation, "MulticomponentEulerRanochaFlux2D::fluxY"),
      leftState, rightState, false);
}

Eigen::VectorXd KPPEntropyConservativeFlux2D::fluxX(
    const HyperbolicEquation2D& equation,
    const Eigen::VectorXd& leftState,
    const Eigen::VectorXd& rightState) const {
  (void)requireKPPEquation(equation,
                           "KPPEntropyConservativeFlux2D::fluxX");
  validateKPPStates(leftState, rightState,
                    "KPPEntropyConservativeFlux2D::fluxX");
  Eigen::VectorXd flux(1);
  flux(0) = kppEntropyConservativeFlux(leftState(0), rightState(0), true);
  return flux;
}

Eigen::VectorXd KPPEntropyConservativeFlux2D::fluxY(
    const HyperbolicEquation2D& equation,
    const Eigen::VectorXd& leftState,
    const Eigen::VectorXd& rightState) const {
  (void)requireKPPEquation(equation,
                           "KPPEntropyConservativeFlux2D::fluxY");
  validateKPPStates(leftState, rightState,
                    "KPPEntropyConservativeFlux2D::fluxY");
  Eigen::VectorXd flux(1);
  flux(0) = kppEntropyConservativeFlux(leftState(0), rightState(0), false);
  return flux;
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

Field2D VolumeIntegral2D::computeAdaptiveVolumeRHS(
    const OrthonormalLegendre2D& reference,
    const AdaptiveLeafGeometry2D& geometry,
    const QuadForestConnectivity2D& connectivity,
    const HyperbolicEquation2D& equation,
    const Field2D& state) const {
  if (connectivity.numCoveredLeafFaces() !=
      4 * static_cast<std::size_t>(geometry.layout().numElements())) {
    throw std::invalid_argument(
        "Adaptive volume integral connectivity/geometry mismatch.");
  }
  const AdaptiveLeafMeshView2D mesh(reference, geometry);
  return computeVolumeRHS(reference, mesh, equation, state);
}

Field2D VolumeIntegral2D::computeDistributedAdaptiveVolumeRHS(
    const OrthonormalLegendre2D& reference, const Mesh2D& localMesh,
    const QuadForestConnectivity2D& localConnectivity,
    const HyperbolicEquation2D& equation, const Field2D& localState,
    const DistributedLeafDirectory2D& directory,
    const AdaptiveMPITraceExchangeCache2D& traceExchange) const {
  (void)localConnectivity;
  (void)directory;
  (void)traceExchange;
  return computeVolumeRHS(reference, localMesh, equation, localState);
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

SubcellFiniteVolumeIntegral2D::SubcellFiniteVolumeIntegral2D(
    std::shared_ptr<HyperbolicNumericalFlux2D> numericalFlux,
    SubcellFiniteVolumeReconstruction2D reconstruction)
    : numericalFlux_(std::move(numericalFlux)),
      reconstruction_(reconstruction) {
  if (!numericalFlux_) {
    numericalFlux_ = std::make_shared<RusanovFlux2D>();
  }
  if (!isSupportedSubcellReconstruction(reconstruction_)) {
    throw std::invalid_argument(
        "Unsupported SubcellFiniteVolumeIntegral2D reconstruction.");
  }
}

std::string SubcellFiniteVolumeIntegral2D::name() const {
  return "SubcellFiniteVolumeIntegral2D(flux=" + numericalFlux().name() +
         ", reconstruction=" +
         subcellReconstructionName(reconstruction_) + ")";
}

Field2D SubcellFiniteVolumeIntegral2D::computeVolumeRHS(
    const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
    const HyperbolicEquation2D& equation, const Field2D& state) const {
  return computeSubcellFiniteVolumeRHS(
      reference, mesh, equation, numericalFlux(), reconstruction_, state);
}

VolumeIntegralShockCapturingHG2D::VolumeIntegralShockCapturingHG2D(
    HennemannGassnerShockIndicator2D indicator,
    std::shared_ptr<VolumeIntegral2D> highOrderVolumeIntegral,
    std::shared_ptr<HyperbolicNumericalFlux2D> lowOrderFlux,
    std::shared_ptr<VolumeIntegral2D> defaultVolumeIntegral,
    SubcellFiniteVolumeReconstruction2D lowOrderReconstruction)
    : indicator_(std::move(indicator)),
      defaultVolumeIntegral_(std::move(defaultVolumeIntegral)),
      highOrderVolumeIntegral_(std::move(highOrderVolumeIntegral)),
      lowOrderFlux_(std::move(lowOrderFlux)),
      lowOrderReconstruction_(lowOrderReconstruction) {
  if (!highOrderVolumeIntegral_) {
    highOrderVolumeIntegral_ =
        std::make_shared<FluxDifferencingVolumeIntegral2D>(
            std::make_shared<EulerRanochaFlux2D>());
  }
  if (!lowOrderFlux_) {
    lowOrderFlux_ = std::make_shared<RusanovFlux2D>();
  }
  if (!defaultVolumeIntegral_) {
    defaultVolumeIntegral_ = highOrderVolumeIntegral_;
  }
  if (!isSupportedSubcellReconstruction(lowOrderReconstruction_)) {
    throw std::invalid_argument(
        "Unsupported HG low-order subcell FV reconstruction.");
  }
}

std::string VolumeIntegralShockCapturingHG2D::name() const {
  return "VolumeIntegralShockCapturingHG2D(default=" +
         defaultVolumeIntegral().name() + ", high=" +
         highOrderVolumeIntegral().name() + ", low=" + lowOrderFlux().name() +
         ", reconstruction=" +
         subcellReconstructionName(lowOrderReconstruction_) +
         ", indicator=" + indicator().name() + ")";
}

Field2D VolumeIntegralShockCapturingHG2D::computeVolumeRHS(
    const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
    const HyperbolicEquation2D& equation, const Field2D& state) const {
  validateShape(reference, mesh, equation, state);

  const Eigen::VectorXd alpha = indicator_.computeAlpha(reference, mesh, equation, state);
  Field2D defaultRhs = defaultVolumeIntegral().computeVolumeRHS(
      reference, mesh, equation, state);

  if (alpha.size() == 0 || alpha.maxCoeff() <= 0.0) {
    return defaultRhs;
  }

  Field2D highOrderRhs =
      defaultVolumeIntegral_.get() == highOrderVolumeIntegral_.get()
          ? defaultRhs
          : highOrderVolumeIntegral().computeVolumeRHS(
                reference, mesh, equation, state);
  const Field2D lowOrderRhs =
      computeSubcellFiniteVolumeRHS(reference, mesh, equation, lowOrderFlux(),
                                    lowOrderReconstruction_, state);
  Field2D rhs = Field2D::zerosLike(highOrderRhs);

  for (int element = 0; element < mesh.numElements(); ++element) {
    const double alphaElement = alpha(element);
    if (alphaElement <= 0.0) {
      for (int variable = 0; variable < equation.numVars(); ++variable) {
        rhs.var(variable).col(element) =
            defaultRhs.var(variable).col(element);
      }
      continue;
    }
    const double highOrderWeight = 1.0 - alphaElement;
    for (int variable = 0; variable < equation.numVars(); ++variable) {
      rhs.var(variable).col(element) =
          highOrderWeight * highOrderRhs.var(variable).col(element) +
          alphaElement * lowOrderRhs.var(variable).col(element);
    }
  }

  return rhs;
}

Field2D VolumeIntegralShockCapturingHG2D::computeAdaptiveVolumeRHS(
    const OrthonormalLegendre2D& reference,
    const AdaptiveLeafGeometry2D& geometry,
    const QuadForestConnectivity2D& connectivity,
    const HyperbolicEquation2D& equation,
    const Field2D& state) const {
  const AdaptiveLeafMeshView2D mesh(reference, geometry);
  validateShape(reference, mesh, equation, state);

  const Eigen::VectorXd alpha = indicator_.computeAlphaAdaptive(
      reference, geometry.layout(), connectivity, equation, state);
  Field2D defaultRhs = defaultVolumeIntegral().computeAdaptiveVolumeRHS(
      reference, geometry, connectivity, equation, state);

  if (alpha.size() == 0 || alpha.maxCoeff() <= 0.0) {
    return defaultRhs;
  }

  Field2D highOrderRhs =
      defaultVolumeIntegral_.get() == highOrderVolumeIntegral_.get()
          ? defaultRhs
          : highOrderVolumeIntegral().computeAdaptiveVolumeRHS(
                reference, geometry, connectivity, equation, state);
  const Field2D lowOrderRhs = computeSubcellFiniteVolumeRHS(
      reference, mesh, equation, lowOrderFlux(), lowOrderReconstruction_,
      state);
  Field2D rhs = Field2D::zerosLike(highOrderRhs);
  for (int element = 0; element < mesh.numElements(); ++element) {
    const double alphaElement = alpha(element);
    if (alphaElement <= 0.0) {
      for (int variable = 0; variable < equation.numVars(); ++variable) {
        rhs.var(variable).col(element) =
            defaultRhs.var(variable).col(element);
      }
      continue;
    }
    const double highOrderWeight = 1.0 - alphaElement;
    for (int variable = 0; variable < equation.numVars(); ++variable) {
      rhs.var(variable).col(element) =
          highOrderWeight * highOrderRhs.var(variable).col(element) +
          alphaElement * lowOrderRhs.var(variable).col(element);
    }
  }
  return rhs;
}

Field2D
VolumeIntegralShockCapturingHG2D::computeDistributedAdaptiveVolumeRHS(
    const OrthonormalLegendre2D& reference, const Mesh2D& localMesh,
    const QuadForestConnectivity2D& localConnectivity,
    const HyperbolicEquation2D& equation, const Field2D& localState,
    const DistributedLeafDirectory2D& directory,
    const AdaptiveMPITraceExchangeCache2D& traceExchange) const {
  validateShape(reference, localMesh, equation, localState);
  if (localMesh.numElements() != directory.numLocalLeaves()) {
    throw std::invalid_argument(
        "Distributed adaptive HG local mesh/directory mismatch.");
  }
  const Eigen::VectorXd alpha =
      indicator_.computeAlphaDistributedAdaptive(
          reference, localConnectivity, equation, localState, directory,
          traceExchange);
  Field2D defaultRhs = defaultVolumeIntegral().computeVolumeRHS(
      reference, localMesh, equation, localState);
  if (alpha.size() == 0 || alpha.maxCoeff() <= 0.0) {
    return defaultRhs;
  }
  Field2D highOrderRhs =
      defaultVolumeIntegral_.get() == highOrderVolumeIntegral_.get()
          ? defaultRhs
          : highOrderVolumeIntegral().computeVolumeRHS(
                reference, localMesh, equation, localState);
  const Field2D lowOrderRhs = computeSubcellFiniteVolumeRHS(
      reference, localMesh, equation, lowOrderFlux(),
      lowOrderReconstruction_, localState);
  Field2D rhs = Field2D::zerosLike(highOrderRhs);
  for (int element = 0; element < localMesh.numElements(); ++element) {
    const double lowOrderWeight = alpha(element);
    if (lowOrderWeight <= 0.0) {
      for (int variable = 0; variable < equation.numVars(); ++variable) {
        rhs.var(variable).col(element) =
            defaultRhs.var(variable).col(element);
      }
      continue;
    }
    const double highOrderWeight = 1.0 - lowOrderWeight;
    for (int variable = 0; variable < equation.numVars(); ++variable) {
      rhs.var(variable).col(element) =
          highOrderWeight * highOrderRhs.var(variable).col(element) +
          lowOrderWeight * lowOrderRhs.var(variable).col(element);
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
  Field2D defaultRhs =
      defaultVolumeIntegral().computeVolumeRHSWithMPIInterfaceFaces(
          reference, mesh, equation, state, localMesh, exchangeCache);

  if (alpha.size() == 0 || alpha.maxCoeff() <= 0.0) {
    return defaultRhs;
  }

  Field2D highOrderRhs =
      defaultVolumeIntegral_.get() == highOrderVolumeIntegral_.get()
          ? defaultRhs
          : highOrderVolumeIntegral().computeVolumeRHSWithMPIInterfaceFaces(
                reference, mesh, equation, state, localMesh, exchangeCache);
  const Field2D lowOrderRhs =
      computeSubcellFiniteVolumeRHS(reference, mesh, equation, lowOrderFlux(),
                                    lowOrderReconstruction_, state);
  Field2D rhs = Field2D::zerosLike(highOrderRhs);

  for (int element = 0; element < mesh.numElements(); ++element) {
    const double alphaElement = alpha(element);
    if (alphaElement <= 0.0) {
      for (int variable = 0; variable < equation.numVars(); ++variable) {
        rhs.var(variable).col(element) =
            defaultRhs.var(variable).col(element);
      }
      continue;
    }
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
