#include "dgsem/operators/3d/volume_integral_3d.hpp"

#include "dgsem/core/3d/mpi_interface_exchange_3d.hpp"
#include "dgsem/equations/3d/euler_3d.hpp"
#include "dgsem/equations/3d/nonconservative_equation_3d.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace dgsem {
namespace {

Eigen::VectorXd stateAtNode(const Field3D& field, int node, int element) {
  Eigen::VectorXd state(field.numVars());
  for (int variable = 0; variable < field.numVars(); ++variable) {
    state(variable) = field.var(variable)(node, element);
  }
  return state;
}

void validateMatrixShape(const Eigen::MatrixXd& matrix, int rows, int columns,
                         const char* name) {
  if (matrix.rows() != rows || matrix.cols() != columns) {
    throw std::invalid_argument(std::string("VolumeIntegral3D ") + name +
                                " shape mismatch.");
  }
}

void validateShape(const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
                   const HyperbolicEquation3D& equation,
                   const Field3D& state) {
  const int numNodes = reference.numNodes();
  const int numElements = mesh.numElements();
  if (mesh.numNodesPerElement() != numNodes ||
      state.numVars() != equation.numVars() ||
      state.numNodesPerElement() != numNodes ||
      state.numElements() != numElements) {
    throw std::invalid_argument(
        "VolumeIntegral3D state shape mismatch with reference, mesh, or "
        "equation.");
  }

  validateMatrixShape(mesh.jacobians(), numNodes, numElements, "Jacobian");
  validateMatrixShape(mesh.ja1x(), numNodes, numElements, "Ja1-x");
  validateMatrixShape(mesh.ja1y(), numNodes, numElements, "Ja1-y");
  validateMatrixShape(mesh.ja1z(), numNodes, numElements, "Ja1-z");
  validateMatrixShape(mesh.ja2x(), numNodes, numElements, "Ja2-x");
  validateMatrixShape(mesh.ja2y(), numNodes, numElements, "Ja2-y");
  validateMatrixShape(mesh.ja2z(), numNodes, numElements, "Ja2-z");
  validateMatrixShape(mesh.ja3x(), numNodes, numElements, "Ja3-x");
  validateMatrixShape(mesh.ja3y(), numNodes, numElements, "Ja3-y");
  validateMatrixShape(mesh.ja3z(), numNodes, numElements, "Ja3-z");
}

void validateFluxSize(const Eigen::VectorXd& flux, int expectedSize,
                      const char* name) {
  if (flux.size() != expectedSize) {
    throw std::logic_error(std::string("VolumeIntegral3D ") + name +
                           " size does not match equation numVars().");
  }
}

double positiveJacobian(const Mesh3D& mesh, int node, int element,
                        const char* context) {
  const double jacobian = mesh.jacobians()(node, element);
  if (!std::isfinite(jacobian) || !(jacobian > 0.0)) {
    throw std::invalid_argument(std::string(context) +
                                " requires positive finite Jacobians.");
  }
  return jacobian;
}

Eigen::Vector3d contravariantVector(const Mesh3D& mesh, int direction,
                                    int node, int element) {
  Eigen::Vector3d metric;
  if (direction == 0) {
    metric = {mesh.ja1x()(node, element), mesh.ja1y()(node, element),
              mesh.ja1z()(node, element)};
  } else if (direction == 1) {
    metric = {mesh.ja2x()(node, element), mesh.ja2y()(node, element),
              mesh.ja2z()(node, element)};
  } else {
    metric = {mesh.ja3x()(node, element), mesh.ja3y()(node, element),
              mesh.ja3z()(node, element)};
  }
  if (!metric.allFinite()) {
    throw std::invalid_argument(
        "VolumeIntegral3D requires finite contravariant metrics.");
  }
  return metric;
}

const EulerEquation3D& requireEulerEquation(
    const HyperbolicEquation3D& equation, const char* context) {
  const auto* euler = dynamic_cast<const EulerEquation3D*>(&equation);
  if (euler == nullptr) {
    throw std::logic_error(std::string(context) +
                           " requires EulerEquation3D.");
  }
  return *euler;
}

double logarithmicMean(double left, double right) {
  if (!std::isfinite(left) || !std::isfinite(right) || !(left > 0.0) ||
      !(right > 0.0)) {
    throw std::invalid_argument(
        "EulerRanochaFlux3D logarithmic mean requires positive finite "
        "arguments.");
  }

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
  if (!std::isfinite(left) || !std::isfinite(right) || !(left > 0.0) ||
      !(right > 0.0)) {
    throw std::invalid_argument(
        "EulerRanochaFlux3D inverse logarithmic mean requires positive "
        "finite arguments.");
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

EulerState3D eulerRanochaFlux(const EulerEquation3D& equation,
                              const Eigen::VectorXd& leftState,
                              const Eigen::VectorXd& rightState,
                              int direction) {
  const double rhoLeft = equation.density(leftState);
  const double rhoRight = equation.density(rightState);
  const Eigen::Vector3d velocityLeft = equation.velocity(leftState);
  const Eigen::Vector3d velocityRight = equation.velocity(rightState);
  const double pressureLeft = equation.pressure(leftState);
  const double pressureRight = equation.pressure(rightState);

  const double rhoMean = logarithmicMean(rhoLeft, rhoRight);
  const Eigen::Vector3d velocityMean =
      0.5 * (velocityLeft + velocityRight);
  const double pressureMean = 0.5 * (pressureLeft + pressureRight);
  const double velocityProductMean =
      0.5 * velocityLeft.dot(velocityRight);
  const double inverseRhoOverPressureMean =
      pressureLeft * pressureRight *
      inverseLogarithmicMean(rhoLeft * pressureRight,
                             rhoRight * pressureLeft);
  const double energyFactor =
      velocityProductMean +
      inverseRhoOverPressureMean / (equation.gamma() - 1.0);
  const double massFlux = rhoMean * velocityMean(direction);

  EulerState3D flux = EulerState3D::Zero();
  flux(EulerEquation3D::kDensityIndex) = massFlux;
  flux.segment<3>(EulerEquation3D::kMomentumXIndex) =
      massFlux * velocityMean;
  flux(EulerEquation3D::kMomentumXIndex + direction) += pressureMean;
  flux(EulerEquation3D::kEnergyIndex) =
      massFlux * energyFactor +
      0.5 * (pressureLeft * velocityRight(direction) +
             pressureRight * velocityLeft(direction));
  return flux;
}

Eigen::VectorXd twoPointContravariantFlux(
    const VolumeFlux3D& volumeFlux, const HyperbolicEquation3D& equation,
    const Eigen::VectorXd& leftState, const Eigen::VectorXd& rightState,
    const Eigen::Vector3d& metric) {
  const Eigen::VectorXd fluxX =
      volumeFlux.fluxX(equation, leftState, rightState);
  const Eigen::VectorXd fluxY =
      volumeFlux.fluxY(equation, leftState, rightState);
  const Eigen::VectorXd fluxZ =
      volumeFlux.fluxZ(equation, leftState, rightState);
  validateFluxSize(fluxX, equation.numVars(), "volume fluxX");
  validateFluxSize(fluxY, equation.numVars(), "volume fluxY");
  validateFluxSize(fluxZ, equation.numVars(), "volume fluxZ");
  return metric.x() * fluxX + metric.y() * fluxY + metric.z() * fluxZ;
}

bool isSupportedSubcellReconstruction(
    SubcellFiniteVolumeReconstruction3D reconstruction) {
  switch (reconstruction) {
    case SubcellFiniteVolumeReconstruction3D::kFirstOrder:
    case SubcellFiniteVolumeReconstruction3D::kMUSCLMinmodPrimitiveInner:
    case SubcellFiniteVolumeReconstruction3D::
        kMUSCLMonotonizedCentralPrimitiveInner:
      return true;
  }
  return false;
}

const char* subcellReconstructionName(
    SubcellFiniteVolumeReconstruction3D reconstruction) {
  switch (reconstruction) {
    case SubcellFiniteVolumeReconstruction3D::kFirstOrder:
      return "FirstOrder";
    case SubcellFiniteVolumeReconstruction3D::kMUSCLMinmodPrimitiveInner:
      return "MUSCLMinmodPrimitiveInner";
    case SubcellFiniteVolumeReconstruction3D::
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

EulerState3D limitedPrimitiveSlope(
    const EulerState3D& leftSlope, const EulerState3D& rightSlope,
    SubcellFiniteVolumeReconstruction3D reconstruction) {
  EulerState3D limited = EulerState3D::Zero();
  for (int variable = 0; variable < limited.size(); ++variable) {
    const double common = minmod(leftSlope(variable), rightSlope(variable));
    if (reconstruction == SubcellFiniteVolumeReconstruction3D::
                              kMUSCLMinmodPrimitiveInner) {
      limited(variable) = common;
    } else {
      limited(variable) = minmod(
          0.5 * (leftSlope(variable) + rightSlope(variable)),
          2.0 * common);
    }
  }
  return limited;
}

std::pair<Eigen::VectorXd, Eigen::VectorXd>
reconstructMUSCLPrimitiveInner(
    const OrthonormalLegendre3D& reference,
    const EulerEquation3D& equation, const Eigen::VectorXd& leftLeftState,
    const Eigen::VectorXd& leftState, const Eigen::VectorXd& rightState,
    const Eigen::VectorXd& rightRightState, int interfaceIndex,
    const Eigen::VectorXd& subcellInterfaces,
    SubcellFiniteVolumeReconstruction3D reconstruction) {
  const int numNodes1D = reference.numNodes1D();
  if (interfaceIndex < 1 || interfaceIndex >= numNodes1D ||
      subcellInterfaces.size() != numNodes1D - 1 ||
      reconstruction == SubcellFiniteVolumeReconstruction3D::kFirstOrder) {
    throw std::invalid_argument(
        "MUSCL 3D subcell reconstruction interface/configuration mismatch.");
  }

  const Eigen::VectorXd& nodes = reference.nodes1D();
  const int leftIndex = interfaceIndex - 1;
  const int rightIndex = interfaceIndex;
  const EulerState3D primitiveLeftLeft =
      equation.conservativeToPrimitive(leftLeftState);
  const EulerState3D primitiveLeft =
      equation.conservativeToPrimitive(leftState);
  const EulerState3D primitiveRight =
      equation.conservativeToPrimitive(rightState);
  const EulerState3D primitiveRightRight =
      equation.conservativeToPrimitive(rightRightState);

  const EulerState3D middleSlope =
      (primitiveRight - primitiveLeft) /
      (nodes(rightIndex) - nodes(leftIndex));
  EulerState3D leftSlope = EulerState3D::Zero();
  if (leftIndex > 0) {
    const EulerState3D exteriorSlope =
        (primitiveLeft - primitiveLeftLeft) /
        (nodes(leftIndex) - nodes(leftIndex - 1));
    leftSlope = limitedPrimitiveSlope(exteriorSlope, middleSlope,
                                      reconstruction);
  }
  EulerState3D rightSlope = EulerState3D::Zero();
  if (rightIndex + 1 < numNodes1D) {
    const EulerState3D exteriorSlope =
        (primitiveRightRight - primitiveRight) /
        (nodes(rightIndex + 1) - nodes(rightIndex));
    rightSlope = limitedPrimitiveSlope(middleSlope, exteriorSlope,
                                       reconstruction);
  }

  const double interfaceCoordinate =
      subcellInterfaces(interfaceIndex - 1);
  const EulerState3D reconstructedLeft =
      primitiveLeft +
      leftSlope * (interfaceCoordinate - nodes(leftIndex));
  const EulerState3D reconstructedRight =
      primitiveRight +
      rightSlope * (interfaceCoordinate - nodes(rightIndex));
  const bool admissible =
      reconstructedLeft.allFinite() && reconstructedRight.allFinite() &&
      reconstructedLeft(0) > 0.0 && reconstructedRight(0) > 0.0 &&
      reconstructedLeft(4) > 0.0 && reconstructedRight(4) > 0.0;
  if (!admissible) {
    return {leftState, rightState};
  }
  return {equation.primitiveToConservative(
              reconstructedLeft(0), reconstructedLeft(1),
              reconstructedLeft(2), reconstructedLeft(3),
              reconstructedLeft(4)),
          equation.primitiveToConservative(
              reconstructedRight(0), reconstructedRight(1),
              reconstructedRight(2), reconstructedRight(3),
              reconstructedRight(4))};
}

Field3D computeSubcellFiniteVolumeRHS(
    const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
    const HyperbolicEquation3D& equation,
    const HyperbolicNumericalFlux3D& numericalFlux,
    SubcellFiniteVolumeReconstruction3D reconstruction,
    const Field3D& state) {
  validateShape(reference, mesh, equation, state);

  if (!isSupportedSubcellReconstruction(reconstruction)) {
    throw std::invalid_argument(
        "Unsupported 3D LGL subcell finite-volume reconstruction.");
  }
  const EulerEquation3D* reconstructionEquation = nullptr;
  if (reconstruction != SubcellFiniteVolumeReconstruction3D::kFirstOrder) {
    reconstructionEquation = &requireEulerEquation(
        equation, "MUSCL primitive 3D subcell reconstruction");
  }

  const int numVars = equation.numVars();
  const int numNodes = reference.numNodes();
  const int numNodes1D = reference.numNodes1D();
  const int numElements = mesh.numElements();
  const Eigen::VectorXd& weights = reference.weights1D();
  const Eigen::MatrixXd& derivative =
      reference.differentiationMatrix1D();
  Eigen::VectorXd subcellInterfaces(numNodes1D - 1);
  double cumulativeWeight = -1.0;
  for (int interfaceIndex = 0; interfaceIndex < numNodes1D - 1;
       ++interfaceIndex) {
    cumulativeWeight += weights(interfaceIndex);
    subcellInterfaces(interfaceIndex) = cumulativeWeight;
  }

  Field3D rhs(numVars, numNodes, numElements);
  rhs.setZero();
  std::vector<Eigen::VectorXd> fluxR(
      (numNodes1D + 1) * numNodes1D * numNodes1D,
      Eigen::VectorXd(numVars));
  const auto* nonconservative=dynamic_cast<const NonconservativeEquation3D*>(&equation);
  Field3D products;
  if(nonconservative) products=Field3D::zerosLike(state);
  const auto addProducts=[&](int e,int leftNode,int rightNode,int leftIndex,int rightIndex,
      const Eigen::VectorXd& left,const Eigen::VectorXd& right,const Eigen::Vector3d& normal) {
    if(!nonconservative) return;
    const auto minus=numericalFlux.nonconservativeFluctuation(equation,left,right,normal);
    const auto plus=numericalFlux.nonconservativeFluctuation(equation,right,left,-normal);
    validateFluxSize(minus,numVars,"subcell minus fluctuation");
    validateFluxSize(plus,numVars,"subcell plus fluctuation");
    if(!minus.allFinite() || !plus.allFinite()) throw std::runtime_error("Nonfinite subcell fluctuation.");
    const double leftScale=1/(weights(leftIndex)*positiveJacobian(mesh,leftNode,e,"subcell product"));
    const double rightScale=1/(weights(rightIndex)*positiveJacobian(mesh,rightNode,e,"subcell product"));
    for(int v=0;v<numVars;++v) {
      products.var(v)(leftNode,e)-=leftScale*minus(v);
      products.var(v)(rightNode,e)-=rightScale*plus(v);
    }
  };
  std::vector<Eigen::VectorXd> fluxS(
      numNodes1D * (numNodes1D + 1) * numNodes1D,
      Eigen::VectorXd(numVars));
  std::vector<Eigen::VectorXd> fluxT(
      numNodes1D * numNodes1D * (numNodes1D + 1),
      Eigen::VectorXd(numVars));
  for (int element = 0; element < numElements; ++element) {
    const auto rFlux = [&](int interfaceIndex, int j,
                           int k) -> Eigen::VectorXd& {
      return fluxR[interfaceIndex +
                   (numNodes1D + 1) * (j + numNodes1D * k)];
    };
    const auto sFlux = [&](int i, int interfaceIndex,
                           int k) -> Eigen::VectorXd& {
      return fluxS[
          i + numNodes1D * (interfaceIndex + (numNodes1D + 1) * k)];
    };
    const auto tFlux = [&](int i, int j,
                           int interfaceIndex) -> Eigen::VectorXd& {
      return fluxT[
          i + numNodes1D * (j + numNodes1D * interfaceIndex)];
    };

    // The internal normals are the flux-difference form of the discrete
    // metric identities (Hennemann et al., equations (14) and (B.53)). For a
    // constant state their successive differences recover exactly w_i D Ja,
    // including on curved invariant-curl meshes.
    for (int k = 0; k < numNodes1D; ++k) {
      for (int j = 0; j < numNodes1D; ++j) {
        const int leftNode = reference.volumeNodeIndex(0, j, k);
        rFlux(0, j, k) = equation.normalFlux(
            stateAtNode(state, leftNode, element),
            contravariantVector(mesh, 0, leftNode, element));
        validateFluxSize(rFlux(0, j, k), numVars,
                         "subcell FV r-boundary flux");

        Eigen::Vector3d subcellNormal =
            contravariantVector(mesh, 0, leftNode, element);
        for (int i = 1; i < numNodes1D; ++i) {
          const int metricRow = i - 1;
          for (int q = 0; q < numNodes1D; ++q) {
            const int metricNode = reference.volumeNodeIndex(q, j, k);
            subcellNormal +=
                weights(metricRow) * derivative(metricRow, q) *
                contravariantVector(mesh, 0, metricNode, element);
          }
          if (!subcellNormal.allFinite()) {
            throw std::invalid_argument(
                "SubcellFiniteVolumeIntegral3D produced an invalid "
                "r-normal.");
          }
          const int leftInteriorNode =
              reference.volumeNodeIndex(i - 1, j, k);
          const int rightNode = reference.volumeNodeIndex(i, j, k);
          Eigen::VectorXd leftState =
              stateAtNode(state, leftInteriorNode, element);
          Eigen::VectorXd rightState =
              stateAtNode(state, rightNode, element);
          if (reconstructionEquation != nullptr) {
            const int leftLeftNode = reference.volumeNodeIndex(
                std::max(0, i - 2), j, k);
            const int rightRightNode = reference.volumeNodeIndex(
                std::min(numNodes1D - 1, i + 1), j, k);
            std::tie(leftState, rightState) =
                reconstructMUSCLPrimitiveInner(
                    reference, *reconstructionEquation,
                    stateAtNode(state, leftLeftNode, element), leftState,
                    rightState,
                    stateAtNode(state, rightRightNode, element), i,
                    subcellInterfaces, reconstruction);
          }
          rFlux(i, j, k) = numericalFlux.evaluate(
              equation, leftState, rightState, subcellNormal);
          validateFluxSize(rFlux(i, j, k), numVars,
                           "subcell FV r-interface flux");
          addProducts(element,leftInteriorNode,rightNode,i-1,i,leftState,rightState,subcellNormal);
        }

        const int rightNode =
            reference.volumeNodeIndex(numNodes1D - 1, j, k);
        rFlux(numNodes1D, j, k) = equation.normalFlux(
            stateAtNode(state, rightNode, element),
            contravariantVector(mesh, 0, rightNode, element));
        validateFluxSize(rFlux(numNodes1D, j, k), numVars,
                         "subcell FV r-boundary flux");
      }
    }

    for (int k = 0; k < numNodes1D; ++k) {
      for (int i = 0; i < numNodes1D; ++i) {
        const int bottomNode = reference.volumeNodeIndex(i, 0, k);
        sFlux(i, 0, k) = equation.normalFlux(
            stateAtNode(state, bottomNode, element),
            contravariantVector(mesh, 1, bottomNode, element));
        validateFluxSize(sFlux(i, 0, k), numVars,
                         "subcell FV s-boundary flux");

        Eigen::Vector3d subcellNormal =
            contravariantVector(mesh, 1, bottomNode, element);
        for (int j = 1; j < numNodes1D; ++j) {
          const int metricRow = j - 1;
          for (int q = 0; q < numNodes1D; ++q) {
            const int metricNode = reference.volumeNodeIndex(i, q, k);
            subcellNormal +=
                weights(metricRow) * derivative(metricRow, q) *
                contravariantVector(mesh, 1, metricNode, element);
          }
          if (!subcellNormal.allFinite()) {
            throw std::invalid_argument(
                "SubcellFiniteVolumeIntegral3D produced an invalid "
                "s-normal.");
          }
          const int lowerNode = reference.volumeNodeIndex(i, j - 1, k);
          const int upperNode = reference.volumeNodeIndex(i, j, k);
          Eigen::VectorXd lowerState =
              stateAtNode(state, lowerNode, element);
          Eigen::VectorXd upperState =
              stateAtNode(state, upperNode, element);
          if (reconstructionEquation != nullptr) {
            const int lowerLowerNode = reference.volumeNodeIndex(
                i, std::max(0, j - 2), k);
            const int upperUpperNode = reference.volumeNodeIndex(
                i, std::min(numNodes1D - 1, j + 1), k);
            std::tie(lowerState, upperState) =
                reconstructMUSCLPrimitiveInner(
                    reference, *reconstructionEquation,
                    stateAtNode(state, lowerLowerNode, element), lowerState,
                    upperState,
                    stateAtNode(state, upperUpperNode, element), j,
                    subcellInterfaces, reconstruction);
          }
          sFlux(i, j, k) = numericalFlux.evaluate(
              equation, lowerState, upperState, subcellNormal);
          validateFluxSize(sFlux(i, j, k), numVars,
                           "subcell FV s-interface flux");
          addProducts(element,lowerNode,upperNode,j-1,j,lowerState,upperState,subcellNormal);
        }

        const int topNode =
            reference.volumeNodeIndex(i, numNodes1D - 1, k);
        sFlux(i, numNodes1D, k) = equation.normalFlux(
            stateAtNode(state, topNode, element),
            contravariantVector(mesh, 1, topNode, element));
        validateFluxSize(sFlux(i, numNodes1D, k), numVars,
                         "subcell FV s-boundary flux");
      }
    }

    for (int j = 0; j < numNodes1D; ++j) {
      for (int i = 0; i < numNodes1D; ++i) {
        const int backNode = reference.volumeNodeIndex(i, j, 0);
        tFlux(i, j, 0) = equation.normalFlux(
            stateAtNode(state, backNode, element),
            contravariantVector(mesh, 2, backNode, element));
        validateFluxSize(tFlux(i, j, 0), numVars,
                         "subcell FV t-boundary flux");

        Eigen::Vector3d subcellNormal =
            contravariantVector(mesh, 2, backNode, element);
        for (int k = 1; k < numNodes1D; ++k) {
          const int metricRow = k - 1;
          for (int q = 0; q < numNodes1D; ++q) {
            const int metricNode = reference.volumeNodeIndex(i, j, q);
            subcellNormal +=
                weights(metricRow) * derivative(metricRow, q) *
                contravariantVector(mesh, 2, metricNode, element);
          }
          if (!subcellNormal.allFinite()) {
            throw std::invalid_argument(
                "SubcellFiniteVolumeIntegral3D produced an invalid "
                "t-normal.");
          }
          const int backInteriorNode =
              reference.volumeNodeIndex(i, j, k - 1);
          const int frontInteriorNode =
              reference.volumeNodeIndex(i, j, k);
          Eigen::VectorXd backState =
              stateAtNode(state, backInteriorNode, element);
          Eigen::VectorXd frontState =
              stateAtNode(state, frontInteriorNode, element);
          if (reconstructionEquation != nullptr) {
            const int backBackNode = reference.volumeNodeIndex(
                i, j, std::max(0, k - 2));
            const int frontFrontNode = reference.volumeNodeIndex(
                i, j, std::min(numNodes1D - 1, k + 1));
            std::tie(backState, frontState) =
                reconstructMUSCLPrimitiveInner(
                    reference, *reconstructionEquation,
                    stateAtNode(state, backBackNode, element), backState,
                    frontState,
                    stateAtNode(state, frontFrontNode, element), k,
                    subcellInterfaces, reconstruction);
          }
          tFlux(i, j, k) = numericalFlux.evaluate(
              equation, backState, frontState, subcellNormal);
          validateFluxSize(tFlux(i, j, k), numVars,
                           "subcell FV t-interface flux");
          addProducts(element,backInteriorNode,frontInteriorNode,k-1,k,backState,frontState,subcellNormal);
        }

        const int frontNode =
            reference.volumeNodeIndex(i, j, numNodes1D - 1);
        tFlux(i, j, numNodes1D) = equation.normalFlux(
            stateAtNode(state, frontNode, element),
            contravariantVector(mesh, 2, frontNode, element));
        validateFluxSize(tFlux(i, j, numNodes1D), numVars,
                         "subcell FV t-boundary flux");
      }
    }

    for (int k = 0; k < numNodes1D; ++k) {
      for (int j = 0; j < numNodes1D; ++j) {
        for (int i = 0; i < numNodes1D; ++i) {
          const int node = reference.volumeNodeIndex(i, j, k);
          const Eigen::VectorXd fluxDifference =
              (rFlux(i + 1, j, k) - rFlux(i, j, k)) / weights(i) +
              (sFlux(i, j + 1, k) - sFlux(i, j, k)) / weights(j) +
              (tFlux(i, j, k + 1) - tFlux(i, j, k)) / weights(k);
          const double jacobian = positiveJacobian(
              mesh, node, element, "SubcellFiniteVolumeIntegral3D");
          for (int variable = 0; variable < numVars; ++variable) {
            rhs.var(variable)(node, element) =
                -fluxDifference(variable) / jacobian +
                (nonconservative ? products.var(variable)(node,element):0.0);
          }
        }
      }
    }
  }
  return rhs;
}

}  // namespace

Eigen::VectorXd CentralVolumeFlux3D::fluxX(
    const HyperbolicEquation3D& equation, const Eigen::VectorXd& leftState,
    const Eigen::VectorXd& rightState) const {
  return 0.5 * (equation.fluxX(leftState) + equation.fluxX(rightState));
}

Eigen::VectorXd CentralVolumeFlux3D::fluxY(
    const HyperbolicEquation3D& equation, const Eigen::VectorXd& leftState,
    const Eigen::VectorXd& rightState) const {
  return 0.5 * (equation.fluxY(leftState) + equation.fluxY(rightState));
}

Eigen::VectorXd CentralVolumeFlux3D::fluxZ(
    const HyperbolicEquation3D& equation, const Eigen::VectorXd& leftState,
    const Eigen::VectorXd& rightState) const {
  return 0.5 * (equation.fluxZ(leftState) + equation.fluxZ(rightState));
}

Eigen::VectorXd EulerRanochaFlux3D::fluxX(
    const HyperbolicEquation3D& equation, const Eigen::VectorXd& leftState,
    const Eigen::VectorXd& rightState) const {
  return eulerRanochaFlux(
      requireEulerEquation(equation, "EulerRanochaFlux3D::fluxX"), leftState,
      rightState, 0);
}

Eigen::VectorXd EulerRanochaFlux3D::fluxY(
    const HyperbolicEquation3D& equation, const Eigen::VectorXd& leftState,
    const Eigen::VectorXd& rightState) const {
  return eulerRanochaFlux(
      requireEulerEquation(equation, "EulerRanochaFlux3D::fluxY"), leftState,
      rightState, 1);
}

Eigen::VectorXd EulerRanochaFlux3D::fluxZ(
    const HyperbolicEquation3D& equation, const Eigen::VectorXd& leftState,
    const Eigen::VectorXd& rightState) const {
  return eulerRanochaFlux(
      requireEulerEquation(equation, "EulerRanochaFlux3D::fluxZ"), leftState,
      rightState, 2);
}

Field3D VolumeIntegral3D::computeVolumeRHSWithMPIInterfaceFaces(
    const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
    const HyperbolicEquation3D& equation, const Field3D& state,
    const StaticLocalMesh3D& localMesh, MPI_Comm communicator) const {
  const MPIInterfaceExchangeCache3D exchangeCache(localMesh, reference,
                                                   communicator);
  return computeVolumeRHSWithMPIInterfaceFaces(
      reference, mesh, equation, state, localMesh, exchangeCache);
}

Field3D VolumeIntegral3D::computeVolumeRHSWithMPIInterfaceFaces(
    const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
    const HyperbolicEquation3D& equation, const Field3D& state,
    const StaticLocalMesh3D& localMesh,
    const MPIInterfaceExchangeCache3D& exchangeCache) const {
  Field3D rhs;
  mpiCollectiveTry(exchangeCache.communicator(), "3D MPI local volume", [&] {
    exchangeCache.validateFor(localMesh, reference);
    rhs = computeVolumeRHS(reference, mesh, equation, state);
  });
  return rhs;
}

Field3D StandardVolumeIntegral3D::computeVolumeRHS(
    const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
    const HyperbolicEquation3D& equation, const Field3D& state) const {
  validateShape(reference, mesh, equation, state);

  const int numVars = equation.numVars();
  const int numNodes = reference.numNodes();
  const int numNodes1D = reference.numNodes1D();
  const int numElements = mesh.numElements();
  const Eigen::MatrixXd& derivative =
      reference.differentiationMatrix1D();

  std::array<std::vector<Eigen::MatrixXd>, 3> contravariantFluxes;
  for (auto& directionalFluxes : contravariantFluxes) {
    directionalFluxes.reserve(numVars);
    for (int variable = 0; variable < numVars; ++variable) {
      directionalFluxes.emplace_back(
          Eigen::MatrixXd::Zero(numNodes, numElements));
    }
  }

  for (int element = 0; element < numElements; ++element) {
    for (int node = 0; node < numNodes; ++node) {
      (void)positiveJacobian(mesh, node, element,
                             "StandardVolumeIntegral3D");
      const Eigen::VectorXd nodalState = stateAtNode(state, node, element);
      const Eigen::VectorXd fluxX = equation.fluxX(nodalState);
      const Eigen::VectorXd fluxY = equation.fluxY(nodalState);
      const Eigen::VectorXd fluxZ = equation.fluxZ(nodalState);
      validateFluxSize(fluxX, numVars, "fluxX");
      validateFluxSize(fluxY, numVars, "fluxY");
      validateFluxSize(fluxZ, numVars, "fluxZ");

      for (int direction = 0; direction < 3; ++direction) {
        const Eigen::Vector3d metric =
            contravariantVector(mesh, direction, node, element);
        for (int variable = 0; variable < numVars; ++variable) {
          contravariantFluxes[direction][variable](node, element) =
              metric.x() * fluxX(variable) + metric.y() * fluxY(variable) +
              metric.z() * fluxZ(variable);
        }
      }
    }
  }

  Field3D rhs(numVars, numNodes, numElements);
  rhs.setZero();
  for (int element = 0; element < numElements; ++element) {
    for (int k = 0; k < numNodes1D; ++k) {
      for (int j = 0; j < numNodes1D; ++j) {
        for (int i = 0; i < numNodes1D; ++i) {
          const int node = reference.volumeNodeIndex(i, j, k);
          const double jacobian = positiveJacobian(
              mesh, node, element, "StandardVolumeIntegral3D");
          for (int variable = 0; variable < numVars; ++variable) {
            double divergence = 0.0;
            for (int q = 0; q < numNodes1D; ++q) {
              divergence +=
                  derivative(i, q) *
                      contravariantFluxes[0][variable](
                          reference.volumeNodeIndex(q, j, k), element) +
                  derivative(j, q) *
                      contravariantFluxes[1][variable](
                          reference.volumeNodeIndex(i, q, k), element) +
                  derivative(k, q) *
                      contravariantFluxes[2][variable](
                          reference.volumeNodeIndex(i, j, q), element);
            }
            rhs.var(variable)(node, element) = -divergence / jacobian;
          }
        }
      }
    }
  }
  return rhs;
}

FluxDifferencingVolumeIntegral3D::FluxDifferencingVolumeIntegral3D(
    std::shared_ptr<VolumeFlux3D> volumeFlux)
    : volumeFlux_(std::move(volumeFlux)) {
  if (!volumeFlux_) {
    throw std::invalid_argument(
        "FluxDifferencingVolumeIntegral3D requires a non-null volume flux.");
  }
}

std::string FluxDifferencingVolumeIntegral3D::name() const {
  return "FluxDifferencingVolumeIntegral3D(" + volumeFlux().name() + ")";
}

Field3D FluxDifferencingVolumeIntegral3D::computeVolumeRHS(
    const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
    const HyperbolicEquation3D& equation, const Field3D& state) const {
  validateShape(reference, mesh, equation, state);

  const int numVars = equation.numVars();
  const int numNodes = reference.numNodes();
  const int numNodes1D = reference.numNodes1D();
  const int numElements = mesh.numElements();
  const Eigen::MatrixXd& derivative =
      reference.differentiationMatrix1D();

  Field3D rhs(numVars, numNodes, numElements);
  rhs.setZero();
  for (int element = 0; element < numElements; ++element) {
    for (int k = 0; k < numNodes1D; ++k) {
      for (int j = 0; j < numNodes1D; ++j) {
        for (int i = 0; i < numNodes1D; ++i) {
          const int node = reference.volumeNodeIndex(i, j, k);
          const double jacobian = positiveJacobian(
              mesh, node, element, "FluxDifferencingVolumeIntegral3D");
          const Eigen::VectorXd leftState = stateAtNode(state, node, element);
          Eigen::VectorXd divergence = Eigen::VectorXd::Zero(numVars);

          for (int q = 0; q < numNodes1D; ++q) {
            const int rightNode = reference.volumeNodeIndex(q, j, k);
            const Eigen::VectorXd rightState =
                stateAtNode(state, rightNode, element);
            const Eigen::Vector3d metric =
                0.5 * (contravariantVector(mesh, 0, node, element) +
                       contravariantVector(mesh, 0, rightNode, element));
            divergence +=
                2.0 * derivative(i, q) *
                twoPointContravariantFlux(volumeFlux(), equation, leftState,
                                           rightState, metric);
          }
          for (int q = 0; q < numNodes1D; ++q) {
            const int rightNode = reference.volumeNodeIndex(i, q, k);
            const Eigen::VectorXd rightState =
                stateAtNode(state, rightNode, element);
            const Eigen::Vector3d metric =
                0.5 * (contravariantVector(mesh, 1, node, element) +
                       contravariantVector(mesh, 1, rightNode, element));
            divergence +=
                2.0 * derivative(j, q) *
                twoPointContravariantFlux(volumeFlux(), equation, leftState,
                                           rightState, metric);
          }
          for (int q = 0; q < numNodes1D; ++q) {
            const int rightNode = reference.volumeNodeIndex(i, j, q);
            const Eigen::VectorXd rightState =
                stateAtNode(state, rightNode, element);
            const Eigen::Vector3d metric =
                0.5 * (contravariantVector(mesh, 2, node, element) +
                       contravariantVector(mesh, 2, rightNode, element));
            divergence +=
                2.0 * derivative(k, q) *
                twoPointContravariantFlux(volumeFlux(), equation, leftState,
                                           rightState, metric);
          }

          for (int variable = 0; variable < numVars; ++variable) {
            rhs.var(variable)(node, element) =
                -divergence(variable) / jacobian;
          }
        }
      }
    }
  }
  return rhs;
}

SubcellFiniteVolumeIntegral3D::SubcellFiniteVolumeIntegral3D(
    std::shared_ptr<HyperbolicNumericalFlux3D> numericalFlux,
    SubcellFiniteVolumeReconstruction3D reconstruction)
    : numericalFlux_(std::move(numericalFlux)),
      reconstruction_(reconstruction) {
  if (!numericalFlux_) {
    numericalFlux_ = std::make_shared<RusanovFlux3D>();
  }
  if (!isSupportedSubcellReconstruction(reconstruction_)) {
    throw std::invalid_argument(
        "SubcellFiniteVolumeIntegral3D received an unsupported "
        "reconstruction.");
  }
}

std::string SubcellFiniteVolumeIntegral3D::name() const {
  return "SubcellFiniteVolumeIntegral3D(flux=" +
         numericalFlux().name() + ", reconstruction=" +
         subcellReconstructionName(reconstruction_) + ")";
}

Field3D SubcellFiniteVolumeIntegral3D::computeVolumeRHS(
    const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
    const HyperbolicEquation3D& equation, const Field3D& state) const {
  return computeSubcellFiniteVolumeRHS(reference, mesh, equation,
                                       numericalFlux(), reconstruction_,
                                       state);
}

VolumeIntegralShockCapturingHG3D::VolumeIntegralShockCapturingHG3D(
    HennemannGassnerShockIndicator3D indicator,
    std::shared_ptr<VolumeIntegral3D> highOrderVolumeIntegral,
    std::shared_ptr<HyperbolicNumericalFlux3D> lowOrderFlux,
    std::shared_ptr<VolumeIntegral3D> defaultVolumeIntegral,
    SubcellFiniteVolumeReconstruction3D lowOrderReconstruction,
    HybridVolumeMode3D mode)
    : indicator_(std::move(indicator)),
      defaultVolumeIntegral_(std::move(defaultVolumeIntegral)),
      highOrderVolumeIntegral_(std::move(highOrderVolumeIntegral)),
      lowOrderFlux_(std::move(lowOrderFlux)),
      lowOrderReconstruction_(lowOrderReconstruction),
      mode_(mode) {
  if (!highOrderVolumeIntegral_) {
    highOrderVolumeIntegral_ =
        std::make_shared<FluxDifferencingVolumeIntegral3D>(
            std::make_shared<EulerRanochaFlux3D>());
  }
  if (!lowOrderFlux_) {
    lowOrderFlux_ = std::make_shared<RusanovFlux3D>();
  }
  if (!defaultVolumeIntegral_) {
    defaultVolumeIntegral_ = highOrderVolumeIntegral_;
  }
  if (!isSupportedSubcellReconstruction(lowOrderReconstruction_)) {
    throw std::invalid_argument(
        "VolumeIntegralShockCapturingHG3D received an unsupported low-order "
        "reconstruction.");
  }
  if (mode_ != HybridVolumeMode3D::kIndicatorBlend &&
      mode_ != HybridVolumeMode3D::kFullFiniteVolume) {
    throw std::invalid_argument(
        "VolumeIntegralShockCapturingHG3D received an invalid mode.");
  }
}

std::string VolumeIntegralShockCapturingHG3D::name() const {
  return "VolumeIntegralShockCapturingHG3D(default=" +
         defaultVolumeIntegral().name() + ", high=" +
         highOrderVolumeIntegral().name() + ", low=" +
         lowOrderFlux().name() +
         ", reconstruction=" +
         subcellReconstructionName(lowOrderReconstruction_) + ", mode=" +
         (mode_ == HybridVolumeMode3D::kFullFiniteVolume
              ? "FullFiniteVolume"
              : "IndicatorBlend") +
         ", indicator=" + indicator().name() + ")";
}

Field3D VolumeIntegralShockCapturingHG3D::blend(
    const Eigen::VectorXd& alpha, const Field3D& defaultRhs,
    const Field3D& highOrderRhs, const Field3D& lowOrderRhs) const {
  defaultRhs.assertCompatible(
      highOrderRhs, "VolumeIntegralShockCapturingHG3D high-order RHS");
  defaultRhs.assertCompatible(
      lowOrderRhs, "VolumeIntegralShockCapturingHG3D low-order RHS");
  if (alpha.size() != defaultRhs.numElements()) {
    throw std::invalid_argument(
        "VolumeIntegralShockCapturingHG3D alpha size mismatch.");
  }

  Field3D rhs = Field3D::zerosLike(defaultRhs);
  for (int element = 0; element < defaultRhs.numElements(); ++element) {
    const double lowOrderWeight = alpha(element);
    if (!std::isfinite(lowOrderWeight) || lowOrderWeight < 0.0 ||
        lowOrderWeight > 1.0) {
      throw std::invalid_argument(
          "VolumeIntegralShockCapturingHG3D requires 0 <= alpha <= 1.");
    }
    for (int variable = 0; variable < defaultRhs.numVars(); ++variable) {
      if (lowOrderWeight <= 0.0) {
        rhs.var(variable).col(element) =
            defaultRhs.var(variable).col(element);
      } else {
        rhs.var(variable).col(element) =
            (1.0 - lowOrderWeight) *
                highOrderRhs.var(variable).col(element) +
            lowOrderWeight * lowOrderRhs.var(variable).col(element);
      }
    }
  }
  return rhs;
}

Field3D VolumeIntegralShockCapturingHG3D::computeVolumeRHS(
    const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
    const HyperbolicEquation3D& equation, const Field3D& state) const {
  Eigen::VectorXd weights;
  return computeVolumeRHSAndBlendingWeights(reference,mesh,equation,state,weights);
}

Field3D VolumeIntegralShockCapturingHG3D::computeVolumeRHSAndBlendingWeights(
    const OrthonormalLegendre3D& reference,const Mesh3D& mesh,
    const HyperbolicEquation3D& equation,const Field3D& state,Eigen::VectorXd& lowOrderWeights) const {
  validateShape(reference, mesh, equation, state);
  if (mode_ == HybridVolumeMode3D::kFullFiniteVolume) {
    lowOrderWeights=Eigen::VectorXd::Ones(mesh.numElements());
    return computeSubcellFiniteVolumeRHS(
        reference, mesh, equation, lowOrderFlux(),
        lowOrderReconstruction_, state);
  }
  lowOrderWeights=indicator_.computeAlpha(reference,mesh,equation,state);
  return computeVolumeRHSWithBlendingWeights(reference,mesh,equation,state,lowOrderWeights);
}

Field3D VolumeIntegralShockCapturingHG3D::computeVolumeRHSWithBlendingWeights(
    const OrthonormalLegendre3D& reference,const Mesh3D& mesh,
    const HyperbolicEquation3D& equation,const Field3D& state,
    const Eigen::VectorXd& alpha) const {
  validateShape(reference,mesh,equation,state);
  if(alpha.size()!=mesh.numElements() || !alpha.allFinite() ||
      (alpha.array()<0).any() || (alpha.array()>1).any())
    throw std::invalid_argument("HG3D external blending weights require one finite value in [0,1] per element.");
  if(mode_==HybridVolumeMode3D::kFullFiniteVolume && (alpha.array()!=1).any())
    throw std::invalid_argument("HG3D full-FV mode requires alpha=1 in every element.");
  if(alpha.size()>0 && alpha.minCoeff()==1)
    return computeSubcellFiniteVolumeRHS(reference,mesh,equation,lowOrderFlux(),lowOrderReconstruction_,state);
  Field3D defaultRhs = defaultVolumeIntegral().computeVolumeRHS(
      reference, mesh, equation, state);
  if (alpha.size() == 0 || alpha.maxCoeff() <= 0.0) {
    return defaultRhs;
  }

  Field3D highOrderRhs =
      defaultVolumeIntegral_.get() == highOrderVolumeIntegral_.get()
          ? defaultRhs
          : highOrderVolumeIntegral().computeVolumeRHS(
                reference, mesh, equation, state);
  const Field3D lowOrderRhs = computeSubcellFiniteVolumeRHS(
      reference, mesh, equation, lowOrderFlux(),
      lowOrderReconstruction_, state);
  return blend(alpha, defaultRhs, highOrderRhs, lowOrderRhs);
}

Field3D
VolumeIntegralShockCapturingHG3D::computeVolumeRHSWithMPIInterfaceFaces(
    const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
    const HyperbolicEquation3D& equation, const Field3D& state,
    const StaticLocalMesh3D& localMesh, MPI_Comm communicator) const {
  const MPIInterfaceExchangeCache3D exchangeCache(localMesh, reference,
                                                   communicator);
  return computeVolumeRHSWithMPIInterfaceFaces(
      reference, mesh, equation, state, localMesh, exchangeCache);
}

Field3D
VolumeIntegralShockCapturingHG3D::computeVolumeRHSWithMPIInterfaceFaces(
    const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
    const HyperbolicEquation3D& equation, const Field3D& state,
    const StaticLocalMesh3D& localMesh,
    const MPIInterfaceExchangeCache3D& exchangeCache) const {
  Eigen::VectorXd weights;
  return computeMPIVolumeRHSAndBlendingWeights(reference,mesh,equation,state,localMesh,exchangeCache,weights);
}

Field3D VolumeIntegralShockCapturingHG3D::computeMPIVolumeRHSAndBlendingWeights(
    const OrthonormalLegendre3D& reference,const Mesh3D& mesh,const HyperbolicEquation3D& equation,
    const Field3D& state,const StaticLocalMesh3D& localMesh,
    const MPIInterfaceExchangeCache3D& exchangeCache,Eigen::VectorXd& lowOrderWeights) const {
  const auto comm = exchangeCache.communicator();
  mpiCollectiveTry(comm, "HG3D MPI volume validation", [&] {
    validateShape(reference, mesh, equation, state);
    exchangeCache.validateFor(localMesh, reference);
    if (localMesh.meshPtr().get() != &mesh) {
      throw std::invalid_argument("VolumeIntegralShockCapturingHG3D MPI mesh mismatch.");
    }
  });

  if (mode_ == HybridVolumeMode3D::kFullFiniteVolume) {
    Field3D rhs;
    mpiCollectiveTry(comm, "HG3D MPI full FV volume", [&] {
      lowOrderWeights=Eigen::VectorXd::Ones(mesh.numElements());
      rhs = computeSubcellFiniteVolumeRHS(reference, mesh, equation,
          lowOrderFlux(), lowOrderReconstruction_, state);
    });
    return rhs;
  }

  lowOrderWeights=indicator_.computeAlphaWithMPIInterfaceFaces(
          reference, mesh, equation, state, localMesh, exchangeCache);
  const auto& alpha=lowOrderWeights;
  Field3D defaultRhs =
      defaultVolumeIntegral().computeVolumeRHSWithMPIInterfaceFaces(
          reference, mesh, equation, state, localMesh, exchangeCache);
  const bool localActive = alpha.size() > 0 && alpha.maxCoeff() > 0.0;
  // All ranks must enter a potentially communicating high-order strategy,
  // even when only another rank has troubled elements.
  if (mpiAllReduceMax(localActive ? 1.0 : 0.0, comm) == 0.0) {
    return defaultRhs;
  }

  Field3D highOrderRhs =
      defaultVolumeIntegral_.get() == highOrderVolumeIntegral_.get()
          ? defaultRhs
          : highOrderVolumeIntegral().computeVolumeRHSWithMPIInterfaceFaces(
                reference, mesh, equation, state, localMesh, exchangeCache);
  Field3D rhs;
  mpiCollectiveTry(comm, "HG3D MPI FV blending", [&] {
    if (!localActive) {
      rhs = std::move(defaultRhs);
      return;
    }
    const Field3D lowOrderRhs = computeSubcellFiniteVolumeRHS(
        reference, mesh, equation, lowOrderFlux(), lowOrderReconstruction_, state);
    rhs = blend(alpha, defaultRhs, highOrderRhs, lowOrderRhs);
  });
  return rhs;
}

}  // namespace dgsem
