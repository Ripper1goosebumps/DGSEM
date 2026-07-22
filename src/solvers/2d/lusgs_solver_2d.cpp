#include "dgsem/solvers/2d/lusgs_solver_2d.hpp"

#include "dgsem/boundaries/2d/hyperbolic_boundary_2d.hpp"
#include "dgsem/core/2d/mesh_cache_2d.hpp"
#include "dgsem/core/2d/mpi_interface_exchange_2d.hpp"
#include "dgsem/core/2d/static_local_mesh_2d.hpp"
#include "dgsem/equations/2d/equation_2d.hpp"
#include "dgsem/fluxes/2d/hyperbolic_numerical_flux_2d.hpp"
#include "dgsem/operators/2d/spatial_operator_2d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dgsem {
namespace {

struct LocalPointCoupling2D {
  int columnPoint = -1;
  Eigen::MatrixXd block;
};

struct RemotePointCoupling2D {
  int interfaceIndex = -1;
  int localFaceNode = -1;
  Eigen::MatrixXd block;
};

struct PointBlockLinearization2D {
  int numVars = 0;
  int numNodes = 0;
  int numElements = 0;
  std::vector<Eigen::MatrixXd> fluxJacobianX;
  std::vector<Eigen::MatrixXd> fluxJacobianY;
  std::vector<Eigen::MatrixXd> diagonalInverse;
  std::vector<std::vector<LocalPointCoupling2D>> localCouplings;
  std::vector<std::vector<RemotePointCoupling2D>> remoteCouplings;
  std::vector<double> pseudoTimeSteps;
};

int pointIndex(int element, int node, int numNodes) {
  return element * numNodes + node;
}

Eigen::VectorXd stateAtPoint(const Field2D& field, int node, int element) {
  Eigen::VectorXd value(field.numVars());
  for (int variable = 0; variable < field.numVars(); ++variable) {
    value(variable) = field.var(variable)(node, element);
  }
  return value;
}

void setPoint(Field2D& field, int node, int element,
              const Eigen::VectorXd& value) {
  if (value.size() != field.numVars()) {
    throw std::invalid_argument("LU-SGS point value size mismatch.");
  }
  for (int variable = 0; variable < field.numVars(); ++variable) {
    field.var(variable)(node, element) = value(variable);
  }
}

bool isMPIBoundaryName(const std::string& boundaryName) {
  return boundaryName.rfind("mpi_rank_", 0) == 0 ||
         boundaryName.rfind("mpi_periodic_rank_", 0) == 0;
}

void validateStateShape(const DGSpatialOperator2D& spatial,
                        const Field2D& state) {
  if (state.numVars() != spatial.numVariables() ||
      state.numNodesPerElement() != spatial.numNodesPerElement() ||
      state.numElements() != spatial.numElements()) {
    throw std::invalid_argument(
        "LUSGSSteadySolver2D state shape does not match the spatial operator.");
  }
}

void validateOptions(const LUSGSOptions2D& options) {
  if (!(options.cfl > 0.0) || !std::isfinite(options.cfl)) {
    throw std::invalid_argument("LU-SGS requires a positive finite CFL.");
  }
  if (!(options.relaxation > 0.0) || options.relaxation > 1.0 ||
      !std::isfinite(options.relaxation)) {
    throw std::invalid_argument("LU-SGS relaxation must lie in (0, 1].");
  }
  if (!(options.finiteDifferenceRelativeStep > 0.0) ||
      !std::isfinite(options.finiteDifferenceRelativeStep)) {
    throw std::invalid_argument(
        "LU-SGS finite-difference relative step must be positive and finite.");
  }
  if (!(options.minimumDiagonalShift > 0.0) ||
      !std::isfinite(options.minimumDiagonalShift)) {
    throw std::invalid_argument(
        "LU-SGS minimum diagonal shift must be positive and finite.");
  }
  if (options.maximumBacktracks < 0) {
    throw std::invalid_argument(
        "LU-SGS maximum backtracks must be non-negative.");
  }
}

using VectorFunction = std::function<Eigen::VectorXd(const Eigen::VectorXd&)>;

std::optional<Eigen::VectorXd> tryEvaluate(const VectorFunction& function,
                                           const Eigen::VectorXd& state) {
  try {
    Eigen::VectorXd value = function(state);
    if (value.size() == 0 || !value.allFinite()) {
      return std::nullopt;
    }
    return value;
  } catch (const std::exception&) {
    return std::nullopt;
  }
}

Eigen::MatrixXd finiteDifferenceJacobian(
    const VectorFunction& function, const Eigen::VectorXd& state,
    double relativeStep) {
  const std::optional<Eigen::VectorXd> base = tryEvaluate(function, state);
  if (!base.has_value()) {
    throw std::runtime_error(
        "LU-SGS could not evaluate a flux at the base state.");
  }

  Eigen::MatrixXd jacobian(base->size(), state.size());
  for (int column = 0; column < state.size(); ++column) {
    const double step = relativeStep * std::max(1.0, std::abs(state(column)));
    Eigen::VectorXd plusState = state;
    Eigen::VectorXd minusState = state;
    plusState(column) += step;
    minusState(column) -= step;
    const std::optional<Eigen::VectorXd> plus =
        tryEvaluate(function, plusState);
    const std::optional<Eigen::VectorXd> minus =
        tryEvaluate(function, minusState);

    if (plus.has_value() && minus.has_value()) {
      jacobian.col(column) = (*plus - *minus) / (2.0 * step);
    } else if (plus.has_value()) {
      jacobian.col(column) = (*plus - *base) / step;
    } else if (minus.has_value()) {
      jacobian.col(column) = (*base - *minus) / step;
    } else {
      throw std::runtime_error(
          "LU-SGS could not perturb a state while linearizing a flux.");
    }
  }
  return jacobian;
}

HyperbolicFaceGeometry2D makeBoundaryGeometry(
    const DGSpatialOperator2D& spatial,
    const BoundaryFaceCache2D& boundaryFace, int localNode) {
  const int faceRow =
      boundaryFace.localFace * spatial.numFaceNodes() + localNode;
  HyperbolicFaceGeometry2D geometry;
  geometry.boundaryName = boundaryFace.boundaryName;
  geometry.element = boundaryFace.element;
  geometry.localFace = boundaryFace.localFace;
  geometry.localNode = localNode;
  geometry.coordinate = Eigen::Vector2d(
      spatial.mesh().faceNodeX()(faceRow, boundaryFace.element),
      spatial.mesh().faceNodeY()(faceRow, boundaryFace.element));
  geometry.outwardNormal = Eigen::Vector2d(
      spatial.mesh().faceNormalsX()(faceRow, boundaryFace.element),
      spatial.mesh().faceNormalsY()(faceRow, boundaryFace.element));
  geometry.surfaceJacobian =
      spatial.mesh().faceJacobians()(faceRow, boundaryFace.element);
  return geometry;
}

double faceLiftScale(const DGSpatialOperator2D& spatial, int element,
                     int localFace, int localNode) {
  const int faceRow = localFace * spatial.numFaceNodes() + localNode;
  const int volumeNode =
      spatial.reference().faceNodeIndices()(localFace, localNode);
  return spatial.reference().liftMatrix()(volumeNode, faceRow) *
         spatial.mesh().faceJacobians()(faceRow, element) /
         spatial.mesh().jacobians()(volumeNode, element);
}

void addDiagonalBlock(PointBlockLinearization2D& linearization, int point,
                      const Eigen::MatrixXd& block) {
  linearization.diagonalInverse.at(point) += block;
}

void addLocalCoupling(PointBlockLinearization2D& linearization, int rowPoint,
                      int columnPoint, Eigen::MatrixXd block) {
  if (rowPoint == columnPoint) {
    addDiagonalBlock(linearization, rowPoint, block);
    return;
  }
  linearization.localCouplings.at(rowPoint).push_back(
      {columnPoint, std::move(block)});
}

void addInteriorFaceSide(
    const DGSpatialOperator2D& spatial, const LUSGSOptions2D& options,
    const Field2D& state, int element, int localFace, int localNode,
    int neighborElement, int neighborFace, int neighborLocalNode,
    PointBlockLinearization2D& linearization) {
  const int volumeNode =
      spatial.reference().faceNodeIndices()(localFace, localNode);
  const int neighborNode =
      spatial.reference().faceNodeIndices()(neighborFace, neighborLocalNode);
  const int rowPoint = pointIndex(element, volumeNode, linearization.numNodes);
  const int columnPoint =
      pointIndex(neighborElement, neighborNode, linearization.numNodes);
  const int faceRow = localFace * spatial.numFaceNodes() + localNode;
  const Eigen::Vector2d normal(
      spatial.mesh().faceNormalsX()(faceRow, element),
      spatial.mesh().faceNormalsY()(faceRow, element));
  const Eigen::VectorXd minusState = stateAtPoint(state, volumeNode, element);
  const Eigen::VectorXd plusState =
      stateAtPoint(state, neighborNode, neighborElement);
  const auto minusFunction = [&](const Eigen::VectorXd& perturbed) {
    return spatial.numericalFlux().evaluate(
        spatial.equation(), perturbed, plusState, normal);
  };
  const auto plusFunction = [&](const Eigen::VectorXd& perturbed) {
    return spatial.numericalFlux().evaluate(
        spatial.equation(), minusState, perturbed, normal);
  };
  const Eigen::MatrixXd numericalMinus = finiteDifferenceJacobian(
      minusFunction, minusState, options.finiteDifferenceRelativeStep);
  const Eigen::MatrixXd numericalPlus = finiteDifferenceJacobian(
      plusFunction, plusState, options.finiteDifferenceRelativeStep);
  const Eigen::MatrixXd normalFlux =
      normal(0) * linearization.fluxJacobianX.at(rowPoint) +
      normal(1) * linearization.fluxJacobianY.at(rowPoint);
  const double scale =
      faceLiftScale(spatial, element, localFace, localNode);
  addDiagonalBlock(linearization, rowPoint,
                   scale * (numericalMinus - normalFlux));
  addLocalCoupling(linearization, rowPoint, columnPoint,
                   scale * numericalPlus);
}

void addRemoteFaceSide(
    const DGSpatialOperator2D& spatial, const LUSGSOptions2D& options,
    const Field2D& state, const Eigen::MatrixXd& ghostState,
    int interfaceIndex, int element, int localFace, int localNode,
    PointBlockLinearization2D& linearization) {
  const int volumeNode =
      spatial.reference().faceNodeIndices()(localFace, localNode);
  const int rowPoint = pointIndex(element, volumeNode, linearization.numNodes);
  const int faceRow = localFace * spatial.numFaceNodes() + localNode;
  const Eigen::Vector2d normal(
      spatial.mesh().faceNormalsX()(faceRow, element),
      spatial.mesh().faceNormalsY()(faceRow, element));
  const Eigen::VectorXd minusState = stateAtPoint(state, volumeNode, element);
  const Eigen::VectorXd plusState = ghostState.row(localNode).transpose();
  const auto minusFunction = [&](const Eigen::VectorXd& perturbed) {
    return spatial.numericalFlux().evaluate(
        spatial.equation(), perturbed, plusState, normal);
  };
  const auto plusFunction = [&](const Eigen::VectorXd& perturbed) {
    return spatial.numericalFlux().evaluate(
        spatial.equation(), minusState, perturbed, normal);
  };
  const Eigen::MatrixXd numericalMinus = finiteDifferenceJacobian(
      minusFunction, minusState, options.finiteDifferenceRelativeStep);
  const Eigen::MatrixXd numericalPlus = finiteDifferenceJacobian(
      plusFunction, plusState, options.finiteDifferenceRelativeStep);
  const Eigen::MatrixXd normalFlux =
      normal(0) * linearization.fluxJacobianX.at(rowPoint) +
      normal(1) * linearization.fluxJacobianY.at(rowPoint);
  const double scale =
      faceLiftScale(spatial, element, localFace, localNode);
  addDiagonalBlock(linearization, rowPoint,
                   scale * (numericalMinus - normalFlux));
  linearization.remoteCouplings.at(rowPoint).push_back(
      {interfaceIndex, localNode, scale * numericalPlus});
}

void addBoundaryFaceSide(
    const DGSpatialOperator2D& spatial, const LUSGSOptions2D& options,
    const Field2D& state, double time,
    const BoundaryFaceCache2D& boundaryFace, int localNode,
    PointBlockLinearization2D& linearization) {
  const int element = boundaryFace.element;
  const int localFace = boundaryFace.localFace;
  const int volumeNode =
      spatial.reference().faceNodeIndices()(localFace, localNode);
  const int rowPoint = pointIndex(element, volumeNode, linearization.numNodes);
  const HyperbolicFaceGeometry2D geometry =
      makeBoundaryGeometry(spatial, boundaryFace, localNode);
  const Eigen::VectorXd interiorState =
      stateAtPoint(state, volumeNode, element);
  const auto boundaryFluxFunction = [&](const Eigen::VectorXd& perturbed) {
    return spatial.hyperbolicBoundary().numericalFlux(
        spatial.equation(), spatial.numericalFlux(), geometry, perturbed,
        time);
  };
  const Eigen::MatrixXd numericalFlux = finiteDifferenceJacobian(
      boundaryFluxFunction, interiorState,
      options.finiteDifferenceRelativeStep);
  const Eigen::MatrixXd normalFlux =
      geometry.outwardNormal(0) *
          linearization.fluxJacobianX.at(rowPoint) +
      geometry.outwardNormal(1) *
          linearization.fluxJacobianY.at(rowPoint);
  const double scale =
      faceLiftScale(spatial, element, localFace, localNode);
  addDiagonalBlock(linearization, rowPoint,
                   scale * (numericalFlux - normalFlux));
}

Eigen::MatrixXd invertDiagonalBlock(Eigen::MatrixXd diagonal,
                                    double minimumShift) {
  const Eigen::MatrixXd identity =
      Eigen::MatrixXd::Identity(diagonal.rows(), diagonal.cols());
  double shift = minimumShift *
                 std::max(1.0, diagonal.cwiseAbs().maxCoeff());
  for (int attempt = 0; attempt < 8; ++attempt) {
    Eigen::FullPivLU<Eigen::MatrixXd> factorization(diagonal);
    if (factorization.isInvertible()) {
      Eigen::MatrixXd inverse = factorization.solve(identity);
      if (inverse.allFinite()) {
        return inverse;
      }
    }
    diagonal += shift * identity;
    shift *= 10.0;
  }
  throw std::runtime_error(
      "LU-SGS encountered a singular point diagonal block.");
}

PointBlockLinearization2D buildLinearization(
    const DGSpatialOperator2D& spatial, const LUSGSOptions2D& options,
    const Field2D& state, double time,
    const StaticLocalMesh2D* localMesh,
    const std::vector<Eigen::MatrixXd>* ghostStates) {
  PointBlockLinearization2D result;
  result.numVars = spatial.numVariables();
  result.numNodes = spatial.numNodesPerElement();
  result.numElements = spatial.numElements();
  const int numPoints = result.numNodes * result.numElements;
  const Eigen::MatrixXd zero =
      Eigen::MatrixXd::Zero(result.numVars, result.numVars);
  result.fluxJacobianX.assign(numPoints, zero);
  result.fluxJacobianY.assign(numPoints, zero);
  result.diagonalInverse.assign(numPoints, zero);
  result.localCouplings.resize(numPoints);
  result.remoteCouplings.resize(numPoints);
  result.pseudoTimeSteps.assign(numPoints, 0.0);

  const double spectralScale =
      static_cast<double>(2 * spatial.reference().degree() + 1);
  for (int element = 0; element < result.numElements; ++element) {
    for (int node = 0; node < result.numNodes; ++node) {
      const int point = pointIndex(element, node, result.numNodes);
      const Eigen::VectorXd value = stateAtPoint(state, node, element);
      result.fluxJacobianX[point] = finiteDifferenceJacobian(
          [&](const Eigen::VectorXd& perturbed) {
            return spatial.equation().fluxX(perturbed);
          },
          value, options.finiteDifferenceRelativeStep);
      result.fluxJacobianY[point] = finiteDifferenceJacobian(
          [&](const Eigen::VectorXd& perturbed) {
            return spatial.equation().fluxY(perturbed);
          },
          value, options.finiteDifferenceRelativeStep);

      const Eigen::Vector2d rDirection(spatial.mesh().rx()(node, element),
                                       spatial.mesh().ry()(node, element));
      const Eigen::Vector2d sDirection(spatial.mesh().sx()(node, element),
                                       spatial.mesh().sy()(node, element));
      const double transport = 0.5 *
          (spatial.equation().maxWaveSpeed(value, value, rDirection) +
           spatial.equation().maxWaveSpeed(value, value, sDirection));
      if (!(transport > 0.0) || !std::isfinite(transport)) {
        throw std::runtime_error(
            "LU-SGS requires a positive finite nodal transport scale.");
      }
      const double pseudoDt = options.cfl / (spectralScale * transport);
      result.pseudoTimeSteps[point] = pseudoDt;
      result.diagonalInverse[point] =
          (1.0 / pseudoDt) *
          Eigen::MatrixXd::Identity(result.numVars, result.numVars);
    }
  }

  const Eigen::MatrixXd& derivativeR =
      spatial.reference().differentiationMatrixR();
  const Eigen::MatrixXd& derivativeS =
      spatial.reference().differentiationMatrixS();
  for (int element = 0; element < result.numElements; ++element) {
    for (int rowNode = 0; rowNode < result.numNodes; ++rowNode) {
      const int rowPoint = pointIndex(element, rowNode, result.numNodes);
      const int columnPoint = rowPoint;
      const Eigen::MatrixXd volumeDiagonal =
          derivativeR(rowNode, rowNode) *
              (spatial.mesh().rx()(rowNode, element) *
                   result.fluxJacobianX[columnPoint] +
               spatial.mesh().ry()(rowNode, element) *
                   result.fluxJacobianY[columnPoint]) +
          derivativeS(rowNode, rowNode) *
              (spatial.mesh().sx()(rowNode, element) *
                   result.fluxJacobianX[columnPoint] +
               spatial.mesh().sy()(rowNode, element) *
                   result.fluxJacobianY[columnPoint]);
      addDiagonalBlock(result, rowPoint, volumeDiagonal);
    }
  }

  for (const InterfaceCache2D& interfaceFace :
       spatial.meshCache().interfaces) {
    for (int localNode = 0; localNode < spatial.numFaceNodes(); ++localNode) {
      const int secondaryLocalNode =
          interfaceFace.matchedSecondaryNode(localNode);
      addInteriorFaceSide(
          spatial, options, state, interfaceFace.primaryElement,
          interfaceFace.primaryLocalFace, localNode,
          interfaceFace.secondaryElement, interfaceFace.secondaryLocalFace,
          secondaryLocalNode, result);
      addInteriorFaceSide(
          spatial, options, state, interfaceFace.secondaryElement,
          interfaceFace.secondaryLocalFace, secondaryLocalNode,
          interfaceFace.primaryElement, interfaceFace.primaryLocalFace,
          localNode, result);
    }
  }

  for (const BoundaryFaceCache2D& boundaryFace :
       spatial.meshCache().boundaryFaces) {
    if (localMesh != nullptr && isMPIBoundaryName(boundaryFace.boundaryName)) {
      continue;
    }
    for (int localNode = 0; localNode < spatial.numFaceNodes(); ++localNode) {
      addBoundaryFaceSide(spatial, options, state, time, boundaryFace,
                          localNode, result);
    }
  }

  if (localMesh != nullptr) {
    if (ghostStates == nullptr ||
        ghostStates->size() != localMesh->mpiInterfaceFaces().size()) {
      throw std::invalid_argument(
          "LU-SGS MPI ghost state count does not match interface faces.");
    }
    for (int interfaceIndex = 0;
         interfaceIndex <
         static_cast<int>(localMesh->mpiInterfaceFaces().size());
         ++interfaceIndex) {
      const StaticMeshMPIInterfaceFace2D& interfaceFace =
          localMesh->mpiInterfaceFaces()[interfaceIndex];
      const Eigen::MatrixXd& ghostState = ghostStates->at(interfaceIndex);
      if (ghostState.rows() != spatial.numFaceNodes() ||
          ghostState.cols() != spatial.numVariables()) {
        throw std::invalid_argument(
            "LU-SGS MPI ghost state has an unexpected shape.");
      }
      for (int localNode = 0; localNode < spatial.numFaceNodes();
           ++localNode) {
        addRemoteFaceSide(
            spatial, options, state, ghostState, interfaceIndex,
            interfaceFace.localElement, interfaceFace.localFaceInElement,
            localNode, result);
      }
    }
  }

  for (int point = 0; point < numPoints; ++point) {
    result.diagonalInverse[point] = invertDiagonalBlock(
        std::move(result.diagonalInverse[point]),
        options.minimumDiagonalShift);
  }
  return result;
}

Eigen::MatrixXd volumeCouplingBlock(
    const DGSpatialOperator2D& spatial,
    const PointBlockLinearization2D& linearization, int element,
    int rowNode, int columnNode) {
  const int columnPoint =
      pointIndex(element, columnNode, linearization.numNodes);
  return spatial.reference().differentiationMatrixR()(rowNode, columnNode) *
             (spatial.mesh().rx()(rowNode, element) *
                  linearization.fluxJacobianX[columnPoint] +
              spatial.mesh().ry()(rowNode, element) *
                  linearization.fluxJacobianY[columnPoint]) +
         spatial.reference().differentiationMatrixS()(rowNode, columnNode) *
             (spatial.mesh().sx()(rowNode, element) *
                  linearization.fluxJacobianX[columnPoint] +
              spatial.mesh().sy()(rowNode, element) *
                  linearization.fluxJacobianY[columnPoint]);
}

Field2D forwardSweep(const DGSpatialOperator2D& spatial,
                     const PointBlockLinearization2D& linearization,
                     const Field2D& residual) {
  Field2D forward(linearization.numVars, linearization.numNodes,
                  linearization.numElements);
  forward.setZero();
  for (int element = 0; element < linearization.numElements; ++element) {
    for (int rowNode = 0; rowNode < linearization.numNodes; ++rowNode) {
      const int rowPoint =
          pointIndex(element, rowNode, linearization.numNodes);
      Eigen::VectorXd rightHandSide =
          stateAtPoint(residual, rowNode, element);
      for (int columnNode = 0; columnNode < rowNode; ++columnNode) {
        rightHandSide -=
            volumeCouplingBlock(spatial, linearization, element, rowNode,
                                columnNode) *
            stateAtPoint(forward, columnNode, element);
      }
      for (const LocalPointCoupling2D& coupling :
           linearization.localCouplings[rowPoint]) {
        if (coupling.columnPoint >= rowPoint) {
          continue;
        }
        const int columnElement =
            coupling.columnPoint / linearization.numNodes;
        const int columnNode =
            coupling.columnPoint % linearization.numNodes;
        rightHandSide -=
            coupling.block * stateAtPoint(forward, columnNode, columnElement);
      }
      setPoint(forward, rowNode, element,
               linearization.diagonalInverse[rowPoint] * rightHandSide);
    }
  }
  return forward;
}

Field2D backwardSweep(
    const DGSpatialOperator2D& spatial,
    const PointBlockLinearization2D& linearization,
    const Field2D& forward,
    const std::vector<Eigen::MatrixXd>* remoteForward) {
  Field2D correction = forward;
  for (int element = linearization.numElements - 1; element >= 0; --element) {
    for (int rowNode = linearization.numNodes - 1; rowNode >= 0; --rowNode) {
      const int rowPoint =
          pointIndex(element, rowNode, linearization.numNodes);
      Eigen::VectorXd upperAction =
          Eigen::VectorXd::Zero(linearization.numVars);
      for (int columnNode = rowNode + 1;
           columnNode < linearization.numNodes; ++columnNode) {
        upperAction +=
            volumeCouplingBlock(spatial, linearization, element, rowNode,
                                columnNode) *
            stateAtPoint(correction, columnNode, element);
      }
      for (const LocalPointCoupling2D& coupling :
           linearization.localCouplings[rowPoint]) {
        if (coupling.columnPoint <= rowPoint) {
          continue;
        }
        const int columnElement =
            coupling.columnPoint / linearization.numNodes;
        const int columnNode =
            coupling.columnPoint % linearization.numNodes;
        upperAction +=
            coupling.block *
            stateAtPoint(correction, columnNode, columnElement);
      }
      for (const RemotePointCoupling2D& coupling :
           linearization.remoteCouplings[rowPoint]) {
        if (remoteForward == nullptr ||
            coupling.interfaceIndex < 0 ||
            coupling.interfaceIndex >=
                static_cast<int>(remoteForward->size())) {
          throw std::logic_error(
              "LU-SGS backward sweep is missing a remote forward value.");
        }
        const Eigen::MatrixXd& ghost =
            remoteForward->at(coupling.interfaceIndex);
        upperAction += coupling.block *
                       ghost.row(coupling.localFaceNode).transpose();
      }
      const Eigen::VectorXd value =
          stateAtPoint(forward, rowNode, element) -
          linearization.diagonalInverse[rowPoint] * upperAction;
      setPoint(correction, rowNode, element, value);
    }
  }
  return correction;
}

bool locallyAdmissible(const Field2D& state, const Field2D& correction,
                       double relaxation,
                       const LUSGSStateAdmissibility2D& admissibility) {
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const Eigen::VectorXd trial =
          stateAtPoint(state, node, element) +
          relaxation * stateAtPoint(correction, node, element);
      if (!trial.allFinite() || (admissibility && !admissibility(trial))) {
        return false;
      }
    }
  }
  return true;
}

LUSGSIterationResult2D applyCorrection(
    Field2D& state, const Field2D& correction,
    const PointBlockLinearization2D& linearization,
    const LUSGSOptions2D& options, MPI_Comm communicator,
    bool useCollectiveAdmissibility) {
  double relaxation = options.relaxation;
  bool accepted = false;
  for (int backtrack = 0; backtrack <= options.maximumBacktracks;
       ++backtrack) {
    const bool localAccepted = locallyAdmissible(
        state, correction, relaxation, options.stateIsAdmissible);
    accepted = localAccepted;
    if (useCollectiveAdmissibility) {
      accepted = mpiAllReduceMin(localAccepted ? 1.0 : 0.0, communicator) >
                 0.5;
    }
    if (accepted) {
      break;
    }
    relaxation *= 0.5;
  }
  if (!accepted) {
    throw std::runtime_error(
        "LU-SGS could not find an admissible relaxed correction.");
  }

  double maximumCorrection = 0.0;
  for (int variable = 0; variable < state.numVars(); ++variable) {
    maximumCorrection = std::max(
        maximumCorrection, correction.var(variable).cwiseAbs().maxCoeff());
    state.var(variable) += relaxation * correction.var(variable);
  }
  if (useCollectiveAdmissibility) {
    maximumCorrection = mpiAllReduceMax(maximumCorrection, communicator);
  }

  const auto minmax = std::minmax_element(
      linearization.pseudoTimeSteps.begin(),
      linearization.pseudoTimeSteps.end());
  double minimumDt = *minmax.first;
  double maximumDt = *minmax.second;
  if (useCollectiveAdmissibility) {
    minimumDt = mpiAllReduceMin(minimumDt, communicator);
    maximumDt = mpiAllReduceMax(maximumDt, communicator);
  }

  LUSGSIterationResult2D result;
  result.cfl = options.cfl;
  result.minimumLocalPseudoTimeStep = minimumDt;
  result.maximumLocalPseudoTimeStep = maximumDt;
  result.appliedRelaxation = relaxation;
  result.maximumAbsoluteCorrection = relaxation * maximumCorrection;
  return result;
}

}  // namespace

LUSGSSteadySolver2D::LUSGSSteadySolver2D(
    const DGSpatialOperator2D& spatial, LUSGSOptions2D options)
    : spatial_(&spatial), options_(std::move(options)) {
  validateOptions(options_);
}

void LUSGSSteadySolver2D::setCfl(double cfl) {
  LUSGSOptions2D candidate = options_;
  candidate.cfl = cfl;
  validateOptions(candidate);
  options_.cfl = cfl;
}

void LUSGSSteadySolver2D::setRelaxation(double relaxation) {
  LUSGSOptions2D candidate = options_;
  candidate.relaxation = relaxation;
  validateOptions(candidate);
  options_.relaxation = relaxation;
}

LUSGSIterationResult2D LUSGSSteadySolver2D::iterate(
    Field2D& state, double time) const {
  validateStateShape(spatialOperator(), state);
  const Field2D residual = spatialOperator().computeHyperbolicRHS(state, time);
  const PointBlockLinearization2D linearization = buildLinearization(
      spatialOperator(), options_, state, time, nullptr, nullptr);
  const Field2D forward =
      forwardSweep(spatialOperator(), linearization, residual);
  const Field2D correction =
      backwardSweep(spatialOperator(), linearization, forward, nullptr);
  return applyCorrection(state, correction, linearization, options_,
                         MPI_COMM_WORLD, false);
}

LUSGSIterationResult2D
LUSGSSteadySolver2D::iterateWithMPIInterfaceFaces(
    Field2D& state, double time, const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  validateStateShape(spatialOperator(), state);
  if (localMesh.numLocalElements() != spatialOperator().numElements()) {
    throw std::invalid_argument(
        "LU-SGS local mesh element count does not match the spatial operator.");
  }
  const Field2D residual =
      spatialOperator().computeHyperbolicRHSWithMPIInterfaceFaces(
          state, time, localMesh, exchangeCache);
  const std::vector<Eigen::MatrixXd> ghostStates =
      exchangeCache.exchangeFaceStates(state);
  const PointBlockLinearization2D linearization = buildLinearization(
      spatialOperator(), options_, state, time, &localMesh, &ghostStates);
  const Field2D forward =
      forwardSweep(spatialOperator(), linearization, residual);
  const std::vector<Eigen::MatrixXd> remoteForward =
      exchangeCache.exchangeFaceStates(forward);
  const Field2D correction = backwardSweep(
      spatialOperator(), linearization, forward, &remoteForward);
  return applyCorrection(state, correction, linearization, options_,
                         exchangeCache.communicator(), true);
}

}  // namespace dgsem
