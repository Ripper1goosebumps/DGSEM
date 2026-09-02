#include "dgsem/operators/2d/adaptive_br1_parabolic_operator_2d.hpp"

#include "dgsem/operators/2d/parabolic_local_kernels_2d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dgsem {
namespace {

Eigen::VectorXd fieldAtNode(
    const AdaptiveField2D& field, int node, int element) {
  Eigen::VectorXd values(field.numVars());
  for (int variable = 0; variable < field.numVars(); ++variable) {
    values(variable) = field.var(variable)(node, element);
  }
  return values;
}

Eigen::VectorXd fieldAtNode(
    const Field2D& field, int node, int element) {
  Eigen::VectorXd values(field.numVars());
  for (int variable = 0; variable < field.numVars(); ++variable) {
    values(variable) = field.var(variable)(node, element);
  }
  return values;
}

void validateTraceSize(const Eigen::VectorXd& trace, int expectedSize,
                       const char* context) {
  if (trace.size() != expectedSize) {
    throw std::logic_error(
        std::string(context) + ": trace size mismatch.");
  }
}

Eigen::MatrixXd reverseRows(const Eigen::MatrixXd& values) {
  Eigen::MatrixXd reversed(values.rows(), values.cols());
  for (int row = 0; row < values.rows(); ++row) {
    reversed.row(row) = values.row(values.rows() - 1 - row);
  }
  return reversed;
}

}  // namespace

AdaptiveBR1ParabolicOperator2D::AdaptiveBR1ParabolicOperator2D(
    OrthonormalLegendre2D reference,
    std::shared_ptr<CompressibleViscousDiffusionModel2D> diffusion)
    : AdaptiveBR1ParabolicOperator2D(
          std::move(reference), std::move(diffusion),
          std::make_shared<ParabolicBoundaryRegistry2D>()) {}

AdaptiveBR1ParabolicOperator2D::AdaptiveBR1ParabolicOperator2D(
    OrthonormalLegendre2D reference,
    std::shared_ptr<CompressibleViscousDiffusionModel2D> diffusion,
    std::shared_ptr<ParabolicBoundaryCondition2D> parabolicBoundary)
    : reference_(std::move(reference)),
      diffusion_(std::move(diffusion)),
      parabolicBoundary_(std::move(parabolicBoundary)),
      mortarTransfer_(reference_) {
  if (!diffusion_) {
    throw std::invalid_argument(
        "AdaptiveBR1ParabolicOperator2D requires a non-null diffusion "
        "model.");
  }
  if (!parabolicBoundary_) {
    throw std::invalid_argument(
        "AdaptiveBR1ParabolicOperator2D requires a non-null parabolic "
        "boundary.");
  }
  parabolicBoundary_->validateForDiffusion(*diffusion_);
}

void AdaptiveBR1ParabolicOperator2D::validateStateAndGeometry(
    const AdaptiveField2D& conservativeState,
    const AdaptiveLeafGeometry2D& geometry) const {
  if (conservativeState.numVars() != numVariables() ||
      conservativeState.numNodesPerElement() != numNodesPerElement()) {
    throw std::invalid_argument(
        "Adaptive BR1 conservative field shape mismatch.");
  }
  if (conservativeState.layout() != geometry.layout()) {
    throw std::invalid_argument(
        "Adaptive BR1 state/geometry layout mismatch.");
  }
  const ElementGeometryCache2D& elements = geometry.elements();
  if (elements.x.rows() != numNodesPerElement() ||
      elements.x.cols() != conservativeState.numElements()) {
    throw std::invalid_argument(
        "Adaptive BR1 geometry shape mismatch.");
  }
}

void AdaptiveBR1ParabolicOperator2D::validateConnectivity(
    const AdaptiveField2D& conservativeState,
    const QuadForestConnectivity2D& connectivity) const {
  if (connectivity.numCoveredLeafFaces() !=
      static_cast<std::size_t>(
          OrthonormalLegendre2D::kNumFaces *
          conservativeState.numElements())) {
    throw std::invalid_argument(
        "Adaptive BR1 connectivity/layout mismatch.");
  }
}

AdaptiveField2D
AdaptiveBR1ParabolicOperator2D::computeGradientVariables(
    const AdaptiveField2D& conservativeState) const {
  if (conservativeState.numVars() != numVariables() ||
      conservativeState.numNodesPerElement() != numNodesPerElement()) {
    throw std::invalid_argument(
        "Adaptive BR1 conservative field shape mismatch.");
  }
  AdaptiveField2D result(
      numGradientVariables(), numNodesPerElement(),
      conservativeState.layout());
  result.values() = computeNavierStokesGradientVariables2D(
      diffusion(), conservativeState.values());
  return result;
}

ParabolicGradient2D
AdaptiveBR1ParabolicOperator2D::computeVolumeGradient(
    const AdaptiveField2D& conservativeState,
    const AdaptiveLeafGeometry2D& geometry) const {
  validateStateAndGeometry(conservativeState, geometry);
  const AdaptiveField2D gradientVariables =
      computeGradientVariables(conservativeState);
  return computeBR1VolumeGradient2D(
      reference(), gradientVariables.values(), geometry.elements());
}

ParabolicGradient2D AdaptiveBR1ParabolicOperator2D::computeGradient(
    const AdaptiveField2D& conservativeState,
    const AdaptiveLeafGeometry2D& geometry,
    const QuadForestConnectivity2D& connectivity,
    double time) const {
  validateStateAndGeometry(conservativeState, geometry);
  validateConnectivity(conservativeState, connectivity);
  const AdaptiveField2D gradientVariables =
      computeGradientVariables(conservativeState);
  return computeGradientFromVariables(
      gradientVariables, geometry, connectivity, time);
}

ParabolicGradient2D
AdaptiveBR1ParabolicOperator2D::computeGradientFromVariables(
    const AdaptiveField2D& gradientVariables,
    const AdaptiveLeafGeometry2D& geometry,
    const QuadForestConnectivity2D& connectivity,
    double time) const {
  if (gradientVariables.numVars() != numGradientVariables() ||
      gradientVariables.numNodesPerElement() != numNodesPerElement() ||
      gradientVariables.layout() != geometry.layout()) {
    throw std::invalid_argument(
        "Adaptive BR1 gradient-variable field shape mismatch.");
  }

  const int numGradientVariablesValue = numGradientVariables();
  const int numFaceNodesValue = numFaceNodes();
  const int numElementsValue = gradientVariables.numElements();
  const int numFaceRows =
      OrthonormalLegendre2D::kNumFaces * numFaceNodesValue;
  const Eigen::MatrixXi& faceNodeIndices =
      reference().faceNodeIndices();
  const ElementGeometryCache2D& elements = geometry.elements();

  ParabolicGradient2D gradient = computeBR1VolumeGradient2D(
      reference(), gradientVariables.values(), elements);
  std::vector<Eigen::MatrixXd> faceDeltasX;
  std::vector<Eigen::MatrixXd> faceDeltasY;
  faceDeltasX.reserve(
      static_cast<std::size_t>(numGradientVariablesValue));
  faceDeltasY.reserve(
      static_cast<std::size_t>(numGradientVariablesValue));
  for (int variable = 0; variable < numGradientVariablesValue;
       ++variable) {
    faceDeltasX.emplace_back(
        Eigen::MatrixXd::Zero(numFaceRows, numElementsValue));
    faceDeltasY.emplace_back(
        Eigen::MatrixXd::Zero(numFaceRows, numElementsValue));
  }

  const auto addGradientDelta =
      [&](int element, int localFace, int localNode,
          const Eigen::VectorXd& interiorVariables,
          const Eigen::VectorXd& numericalTrace) {
        validateTraceSize(
            interiorVariables, numGradientVariablesValue,
            "Adaptive BR1 interior gradient");
        validateTraceSize(
            numericalTrace, numGradientVariablesValue,
            "Adaptive BR1 numerical gradient");
        const int faceRow =
            localFace * numFaceNodesValue + localNode;
        const int volumeNode =
            faceNodeIndices(localFace, localNode);
        const double surfaceJacobian =
            elements.faceJacobians(faceRow, element);
        const double volumeJacobian =
            elements.jacobian(volumeNode, element);
        if (!(surfaceJacobian > 0.0) ||
            !std::isfinite(surfaceJacobian) ||
            !(volumeJacobian > 0.0) ||
            !std::isfinite(volumeJacobian)) {
          throw std::invalid_argument(
              "Adaptive BR1 gradient lifting requires positive finite "
              "geometry.");
        }
        const Eigen::Vector2d normal(
            elements.faceNormalsX(faceRow, element),
            elements.faceNormalsY(faceRow, element));
        const double liftScale =
            surfaceJacobian / volumeJacobian;
        for (int variable = 0;
             variable < numGradientVariablesValue; ++variable) {
          const double jump =
              numericalTrace(variable) - interiorVariables(variable);
          faceDeltasX[static_cast<std::size_t>(variable)](
              faceRow, element) =
              jump * normal(0) * liftScale;
          faceDeltasY[static_cast<std::size_t>(variable)](
              faceRow, element) =
              jump * normal(1) * liftScale;
        }
      };

  for (const AdaptiveInterface2D& interface :
       connectivity.interfaces) {
    const int primaryElement =
        gradientVariables.elementIndex(interface.primary.cell);
    const int secondaryElement =
        gradientVariables.elementIndex(interface.secondary.cell);
    for (int primaryNode = 0;
         primaryNode < numFaceNodesValue; ++primaryNode) {
      const int secondaryNode =
          interface.secondaryNodesReversed
              ? numFaceNodesValue - 1 - primaryNode
              : primaryNode;
      const int primaryVolumeNode =
          faceNodeIndices(interface.primary.localFace, primaryNode);
      const int secondaryVolumeNode =
          faceNodeIndices(interface.secondary.localFace, secondaryNode);
      const Eigen::VectorXd primaryVariables = fieldAtNode(
          gradientVariables, primaryVolumeNode, primaryElement);
      const Eigen::VectorXd secondaryVariables = fieldAtNode(
          gradientVariables, secondaryVolumeNode, secondaryElement);
      const Eigen::VectorXd numericalTrace =
          0.5 * (primaryVariables + secondaryVariables);
      addGradientDelta(
          primaryElement, interface.primary.localFace, primaryNode,
          primaryVariables, numericalTrace);
      addGradientDelta(
          secondaryElement, interface.secondary.localFace, secondaryNode,
          secondaryVariables, numericalTrace);
    }
  }

  for (const AdaptiveBoundaryFace2D& boundary :
       connectivity.boundaryFaces) {
    const int element =
        gradientVariables.elementIndex(boundary.face.cell);
    const int localFace = boundary.face.localFace;
    for (int localNode = 0;
         localNode < numFaceNodesValue; ++localNode) {
      const int volumeNode =
          faceNodeIndices(localFace, localNode);
      const Eigen::VectorXd interiorVariables =
          fieldAtNode(gradientVariables, volumeNode, element);
      const int faceRow =
          localFace * numFaceNodesValue + localNode;
      ParabolicFaceGeometry2D faceGeometry;
      faceGeometry.boundaryName = boundary.boundaryName;
      faceGeometry.element = element;
      faceGeometry.localFace = localFace;
      faceGeometry.localNode = localNode;
      faceGeometry.coordinate = Eigen::Vector2d(
          elements.faceNodeX(faceRow, element),
          elements.faceNodeY(faceRow, element));
      faceGeometry.outwardNormal = Eigen::Vector2d(
          elements.faceNormalsX(faceRow, element),
          elements.faceNormalsY(faceRow, element));
      faceGeometry.surfaceJacobian =
          elements.faceJacobians(faceRow, element);
      const Eigen::VectorXd numericalTrace =
          parabolicBoundary().boundaryGradientVariables(
              diffusion(), faceGeometry, interiorVariables, time);
      addGradientDelta(
          element, localFace, localNode, interiorVariables,
          numericalTrace);
    }
  }

  for (const AdaptiveMortar2D& mortar :
       connectivity.mortars) {
    const int coarseElement =
        gradientVariables.elementIndex(mortar.coarse.cell);
    Eigen::MatrixXd coarseFaceVariables(
        numFaceNodesValue, numGradientVariablesValue);
    for (int coarseNode = 0;
         coarseNode < numFaceNodesValue; ++coarseNode) {
      const int coarseVolumeNode =
          faceNodeIndices(mortar.coarse.localFace, coarseNode);
      coarseFaceVariables.row(coarseNode) =
          fieldAtNode(
              gradientVariables, coarseVolumeNode, coarseElement)
              .transpose();
    }

    std::array<Eigen::MatrixXd, 2> numericalTraces = {
        Eigen::MatrixXd(
            numFaceNodesValue, numGradientVariablesValue),
        Eigen::MatrixXd(
            numFaceNodesValue, numGradientVariablesValue)};
    for (int half = 0; half < 2; ++half) {
      const Eigen::MatrixXd& forward =
          half == 0 ? mortarTransfer_.forwardLower()
                    : mortarTransfer_.forwardUpper();
      const Eigen::MatrixXd coarseVariablesOnHalf =
          forward * coarseFaceVariables;
      const AdaptiveFace2D& fineFace =
          mortar.fineFaces[static_cast<std::size_t>(half)];
      const int fineElement =
          gradientVariables.elementIndex(fineFace.cell);
      for (int alignedNode = 0;
           alignedNode < numFaceNodesValue; ++alignedNode) {
        const int fineNode =
            mortar.fineNodesReversed
                ? numFaceNodesValue - 1 - alignedNode
                : alignedNode;
        const int fineVolumeNode =
            faceNodeIndices(fineFace.localFace, fineNode);
        const Eigen::VectorXd fineVariables =
            fieldAtNode(
                gradientVariables, fineVolumeNode, fineElement);
        const Eigen::VectorXd coarseVariables =
            coarseVariablesOnHalf.row(alignedNode).transpose();
        const Eigen::VectorXd numericalTrace =
            0.5 * (fineVariables + coarseVariables);
        numericalTraces[static_cast<std::size_t>(half)]
            .row(alignedNode) = numericalTrace.transpose();
        addGradientDelta(
            fineElement, fineFace.localFace, fineNode,
            fineVariables, numericalTrace);
      }
    }

    // Trixi's parabolic gradient mortar maps the two state-like traces back
    // without the sign and factor used by metric fluxes. The reverse
    // operators already contain the half-interval integration weights.
    const Eigen::MatrixXd coarseNumericalTrace =
        mortarTransfer_.reverseLower() * numericalTraces[0] +
        mortarTransfer_.reverseUpper() * numericalTraces[1];
    for (int coarseNode = 0;
         coarseNode < numFaceNodesValue; ++coarseNode) {
      const int coarseVolumeNode =
          faceNodeIndices(mortar.coarse.localFace, coarseNode);
      addGradientDelta(
          coarseElement, mortar.coarse.localFace, coarseNode,
          fieldAtNode(
              gradientVariables, coarseVolumeNode, coarseElement),
          coarseNumericalTrace.row(coarseNode).transpose());
    }
  }

  const Eigen::MatrixXd& lift = reference().liftMatrix();
  for (int variable = 0;
       variable < numGradientVariablesValue; ++variable) {
    gradient.dWdx().var(variable) +=
        lift * faceDeltasX[static_cast<std::size_t>(variable)];
    gradient.dWdy().var(variable) +=
        lift * faceDeltasY[static_cast<std::size_t>(variable)];
  }
  return gradient;
}

ParabolicGradient2D
AdaptiveBR1ParabolicOperator2D::computeDistributedGradient(
    const Field2D& localConservativeState,
    const AdaptiveLeafGeometry2D& globalGeometry,
    const QuadForestConnectivity2D& globalConnectivity,
    const DistributedLeafDirectory2D& directory,
    const AdaptiveMPITraceExchangeCache2D& traceExchange,
    double time) const {
  const DistributedAdaptiveMeshStorage2D localMesh(
      globalGeometry, globalConnectivity, directory);
  return computeDistributedGradient(
      localConservativeState, localMesh, directory, traceExchange, time);
}

ParabolicGradient2D
AdaptiveBR1ParabolicOperator2D::computeDistributedGradient(
    const Field2D& localConservativeState,
    const DistributedAdaptiveMeshStorage2D& localMesh,
    const DistributedLeafDirectory2D& directory,
    const AdaptiveMPITraceExchangeCache2D& traceExchange,
    double time) const {
  if (&traceExchange.directory() != &directory ||
      traceExchange.rank() != directory.rank() ||
      traceExchange.size() != directory.size()) {
    throw std::invalid_argument(
        "Distributed adaptive BR1 trace cache/directory mismatch.");
  }
  localMesh.validate(directory);
  if (directory.numLocalLeaves() == 0) {
    if (!localConservativeState.empty()) {
      throw std::invalid_argument(
          "Distributed adaptive BR1 expected an empty local field.");
    }
    return {};
  }
  if (localConservativeState.numVars() != numVariables() ||
      localConservativeState.numNodesPerElement() !=
          numNodesPerElement() ||
      localConservativeState.numElements() !=
          directory.numLocalLeaves()) {
    throw std::invalid_argument(
        "Distributed adaptive BR1 conservative field shape mismatch.");
  }
  const Field2D localGradientVariables =
      computeNavierStokesGradientVariables2D(
          diffusion(), localConservativeState);
  return computeDistributedGradientFromVariables(
      localGradientVariables, localMesh, directory, traceExchange, time);
}

ParabolicGradient2D
AdaptiveBR1ParabolicOperator2D::
    computeDistributedGradientFromVariables(
        const Field2D& localGradientVariables,
        const DistributedAdaptiveMeshStorage2D& localMesh,
        const DistributedLeafDirectory2D& directory,
        const AdaptiveMPITraceExchangeCache2D& traceExchange,
        double time) const {
  if (localGradientVariables.numVars() != numGradientVariables() ||
      localGradientVariables.numNodesPerElement() !=
          numNodesPerElement() ||
      localGradientVariables.numElements() !=
          directory.numLocalLeaves()) {
    throw std::invalid_argument(
        "Distributed adaptive BR1 gradient-variable field shape mismatch.");
  }

  const int ngv = numGradientVariables();
  const int nfp = numFaceNodes();
  const int faceRows = OrthonormalLegendre2D::kNumFaces * nfp;
  const Eigen::MatrixXi& faceNodeIndices =
      reference().faceNodeIndices();
  const ElementGeometryCache2D& elements =
      localMesh.ownedGeometry();
  ParabolicGradient2D gradient = computeBR1VolumeGradient2D(
      reference(), localGradientVariables, elements);

  std::vector<Eigen::MatrixXd> faceDeltasX;
  std::vector<Eigen::MatrixXd> faceDeltasY;
  faceDeltasX.reserve(static_cast<std::size_t>(ngv));
  faceDeltasY.reserve(static_cast<std::size_t>(ngv));
  for (int variable = 0; variable < ngv; ++variable) {
    faceDeltasX.emplace_back(Eigen::MatrixXd::Zero(
        faceRows, directory.numLocalLeaves()));
    faceDeltasY.emplace_back(Eigen::MatrixXd::Zero(
        faceRows, directory.numLocalLeaves()));
  }

  const auto addGradientDelta =
      [&](int element, int localFace, int localNode,
          const Eigen::VectorXd& interiorVariables,
          const Eigen::VectorXd& numericalTrace) {
        validateTraceSize(
            interiorVariables, ngv,
            "Distributed adaptive BR1 interior gradient");
        validateTraceSize(
            numericalTrace, ngv,
            "Distributed adaptive BR1 numerical gradient");
        const int faceRow = localFace * nfp + localNode;
        const int volumeNode =
            faceNodeIndices(localFace, localNode);
        const double surfaceJacobian =
            elements.faceJacobians(faceRow, element);
        const double volumeJacobian =
            elements.jacobian(volumeNode, element);
        if (!(surfaceJacobian > 0.0) ||
            !std::isfinite(surfaceJacobian) ||
            !(volumeJacobian > 0.0) ||
            !std::isfinite(volumeJacobian)) {
          throw std::invalid_argument(
              "Distributed adaptive BR1 gradient lifting requires "
              "positive finite geometry.");
        }
        const Eigen::Vector2d normal(
            elements.faceNormalsX(faceRow, element),
            elements.faceNormalsY(faceRow, element));
        const double liftScale =
            surfaceJacobian / volumeJacobian;
        for (int variable = 0; variable < ngv; ++variable) {
          const double jump =
              numericalTrace(variable) - interiorVariables(variable);
          faceDeltasX[static_cast<std::size_t>(variable)](
              faceRow, element) =
              jump * normal(0) * liftScale;
          faceDeltasY[static_cast<std::size_t>(variable)](
              faceRow, element) =
              jump * normal(1) * liftScale;
        }
      };

  const std::vector<Eigen::MatrixXd> remoteVariables =
      traceExchange.exchangeFaceStates(localGradientVariables);
  std::map<std::pair<AdaptiveFace2D, AdaptiveFace2D>, int>
      remoteRelationByFaces;
  for (int relationIndex = 0;
       relationIndex < traceExchange.numRemoteRelations();
       ++relationIndex) {
    const DistributedLeafNeighbor2D& neighbor =
        directory.remoteNeighbors()[
            static_cast<std::size_t>(relationIndex)];
    remoteRelationByFaces.emplace(
        std::make_pair(neighbor.localFace, neighbor.remoteFace),
        relationIndex);
    if (neighbor.relation !=
        DistributedLeafFaceRelation2D::kConforming) {
      continue;
    }
    const int localElement =
        directory.localIndex(neighbor.localFace.cell);
    const int localFace = neighbor.localFace.localFace;
    const Eigen::MatrixXd& remote =
        remoteVariables[static_cast<std::size_t>(relationIndex)];
    for (int localNode = 0; localNode < nfp; ++localNode) {
      const int volumeNode =
          faceNodeIndices(localFace, localNode);
      const Eigen::VectorXd interior =
          fieldAtNode(
              localGradientVariables, volumeNode, localElement);
      addGradientDelta(
          localElement, localFace, localNode, interior,
          0.5 * (interior + remote.row(localNode).transpose()));
    }
  }

  for (const AdaptiveInterface2D& interface :
       localMesh.connectivity().interfaces) {
    if (!directory.owns(interface.primary.cell) ||
        !directory.owns(interface.secondary.cell)) {
      continue;
    }
    const int primaryElement =
        directory.localIndex(interface.primary.cell);
    const int secondaryElement =
        directory.localIndex(interface.secondary.cell);
    for (int primaryNode = 0; primaryNode < nfp; ++primaryNode) {
      const int secondaryNode =
          interface.secondaryNodesReversed
              ? nfp - 1 - primaryNode
              : primaryNode;
      const int primaryVolumeNode =
          faceNodeIndices(interface.primary.localFace, primaryNode);
      const int secondaryVolumeNode =
          faceNodeIndices(interface.secondary.localFace, secondaryNode);
      const Eigen::VectorXd primaryVariables =
          fieldAtNode(localGradientVariables, primaryVolumeNode,
                      primaryElement);
      const Eigen::VectorXd secondaryVariables =
          fieldAtNode(localGradientVariables, secondaryVolumeNode,
                      secondaryElement);
      const Eigen::VectorXd numericalTrace =
          0.5 * (primaryVariables + secondaryVariables);
      addGradientDelta(
          primaryElement, interface.primary.localFace, primaryNode,
          primaryVariables, numericalTrace);
      addGradientDelta(
          secondaryElement, interface.secondary.localFace,
          secondaryNode, secondaryVariables, numericalTrace);
    }
  }

  for (const AdaptiveBoundaryFace2D& boundary :
       localMesh.connectivity().boundaryFaces) {
    if (!directory.owns(boundary.face.cell)) {
      continue;
    }
    const int element = directory.localIndex(boundary.face.cell);
    const int localFace = boundary.face.localFace;
    for (int localNode = 0; localNode < nfp; ++localNode) {
      const int volumeNode =
          faceNodeIndices(localFace, localNode);
      const Eigen::VectorXd interiorVariables =
          fieldAtNode(
              localGradientVariables, volumeNode, element);
      const int faceRow = localFace * nfp + localNode;
      ParabolicFaceGeometry2D faceGeometry;
      faceGeometry.boundaryName = boundary.boundaryName;
      faceGeometry.element = element;
      faceGeometry.localFace = localFace;
      faceGeometry.localNode = localNode;
      faceGeometry.coordinate = Eigen::Vector2d(
          elements.faceNodeX(faceRow, element),
          elements.faceNodeY(faceRow, element));
      faceGeometry.outwardNormal = Eigen::Vector2d(
          elements.faceNormalsX(faceRow, element),
          elements.faceNormalsY(faceRow, element));
      faceGeometry.surfaceJacobian =
          elements.faceJacobians(faceRow, element);
      const Eigen::VectorXd numericalTrace =
          parabolicBoundary().boundaryGradientVariables(
              diffusion(), faceGeometry, interiorVariables, time);
      addGradientDelta(
          element, localFace, localNode, interiorVariables,
          numericalTrace);
    }
  }

  for (const AdaptiveMortar2D& mortar :
       localMesh.connectivity().mortars) {
    const int coarseOwner = directory.ownerOf(mortar.coarse.cell);
    const bool ownsCoarse = coarseOwner == directory.rank();
    const int coarseElement =
        ownsCoarse ? directory.localIndex(mortar.coarse.cell) : -1;
    Eigen::MatrixXd coarseFaceVariables;
    Eigen::MatrixXd coarseNumericalTrace =
        Eigen::MatrixXd::Zero(nfp, ngv);
    if (ownsCoarse) {
      coarseFaceVariables.resize(nfp, ngv);
      for (int coarseNode = 0; coarseNode < nfp; ++coarseNode) {
        const int coarseVolumeNode =
            faceNodeIndices(mortar.coarse.localFace, coarseNode);
        coarseFaceVariables.row(coarseNode) =
            fieldAtNode(
                localGradientVariables, coarseVolumeNode,
                coarseElement)
                .transpose();
      }
    }

    for (int half = 0; half < 2; ++half) {
      const AdaptiveFace2D& fineFace =
          mortar.fineFaces[static_cast<std::size_t>(half)];
      const int fineOwner = directory.ownerOf(fineFace.cell);
      const bool ownsFine = fineOwner == directory.rank();
      const Eigen::MatrixXd& forward =
          half == 0 ? mortarTransfer_.forwardLower()
                    : mortarTransfer_.forwardUpper();
      const Eigen::MatrixXd& reverse =
          half == 0 ? mortarTransfer_.reverseLower()
                    : mortarTransfer_.reverseUpper();

      if (coarseOwner == fineOwner) {
        if (!ownsCoarse) {
          continue;
        }
        const int fineElement =
            directory.localIndex(fineFace.cell);
        const Eigen::MatrixXd coarseOnHalf =
            forward * coarseFaceVariables;
        Eigen::MatrixXd numericalOnHalf(nfp, ngv);
        for (int alignedNode = 0; alignedNode < nfp;
             ++alignedNode) {
          const int fineNode =
              mortar.fineNodesReversed
                  ? nfp - 1 - alignedNode
                  : alignedNode;
          const int fineVolumeNode =
              faceNodeIndices(fineFace.localFace, fineNode);
          const Eigen::VectorXd fineVariables =
              fieldAtNode(localGradientVariables, fineVolumeNode,
                          fineElement);
          const Eigen::VectorXd numericalTrace =
              0.5 *
              (fineVariables +
               coarseOnHalf.row(alignedNode).transpose());
          numericalOnHalf.row(alignedNode) =
              numericalTrace.transpose();
          addGradientDelta(
              fineElement, fineFace.localFace, fineNode,
              fineVariables, numericalTrace);
        }
        coarseNumericalTrace += reverse * numericalOnHalf;
      } else if (ownsFine) {
        const int relationIndex = remoteRelationByFaces.at(
            std::make_pair(fineFace, mortar.coarse));
        const int fineElement =
            directory.localIndex(fineFace.cell);
        const Eigen::MatrixXd& coarseOnFineGrid =
            remoteVariables[static_cast<std::size_t>(relationIndex)];
        for (int fineNode = 0; fineNode < nfp; ++fineNode) {
          const int fineVolumeNode =
              faceNodeIndices(fineFace.localFace, fineNode);
          const Eigen::VectorXd fineVariables =
              fieldAtNode(localGradientVariables, fineVolumeNode,
                          fineElement);
          addGradientDelta(
              fineElement, fineFace.localFace, fineNode,
              fineVariables,
              0.5 *
                  (fineVariables +
                   coarseOnFineGrid.row(fineNode).transpose()));
        }
      } else if (ownsCoarse) {
        const int relationIndex = remoteRelationByFaces.at(
            std::make_pair(mortar.coarse, fineFace));
        const Eigen::MatrixXd coarseOnHalf =
            forward * coarseFaceVariables;
        const Eigen::MatrixXd numericalOnHalf =
            0.5 *
            (coarseOnHalf +
             remoteVariables[
                 static_cast<std::size_t>(relationIndex)]);
        coarseNumericalTrace += reverse * numericalOnHalf;
      }
    }

    if (ownsCoarse) {
      for (int coarseNode = 0; coarseNode < nfp; ++coarseNode) {
        const int coarseVolumeNode =
            faceNodeIndices(mortar.coarse.localFace, coarseNode);
        addGradientDelta(
            coarseElement, mortar.coarse.localFace, coarseNode,
            fieldAtNode(localGradientVariables, coarseVolumeNode,
                        coarseElement),
            coarseNumericalTrace.row(coarseNode).transpose());
      }
    }
  }

  const Eigen::MatrixXd& lift = reference().liftMatrix();
  for (int variable = 0; variable < ngv; ++variable) {
    gradient.dWdx().var(variable) +=
        lift * faceDeltasX[static_cast<std::size_t>(variable)];
    gradient.dWdy().var(variable) +=
        lift * faceDeltasY[static_cast<std::size_t>(variable)];
  }
  return gradient;
}

AdaptiveField2D AdaptiveBR1ParabolicOperator2D::computeParabolicRHS(
    const AdaptiveField2D& conservativeState,
    const AdaptiveLeafGeometry2D& geometry,
    const QuadForestConnectivity2D& connectivity,
    double time) const {
  validateStateAndGeometry(conservativeState, geometry);
  validateConnectivity(conservativeState, connectivity);

  const AdaptiveField2D gradientVariables =
      computeGradientVariables(conservativeState);
  const ParabolicGradient2D gradient =
      computeGradientFromVariables(
          gradientVariables, geometry, connectivity, time);
  const ViscousFluxField2D viscousFluxes =
      computeNavierStokesViscousFluxes2D(
          diffusion(), gradientVariables.values(), gradient);
  Field2D rhs = computeViscousVolumeDivergence2D(
      reference(), viscousFluxes, geometry.elements());

  const int numVariablesValue = numVariables();
  const int numFaceNodesValue = numFaceNodes();
  const int numElementsValue = conservativeState.numElements();
  const int numFaceRows =
      OrthonormalLegendre2D::kNumFaces * numFaceNodesValue;
  const Eigen::MatrixXi& faceNodeIndices =
      reference().faceNodeIndices();
  const ElementGeometryCache2D& elements = geometry.elements();

  std::vector<Eigen::MatrixXd> faceFluxDeltas;
  faceFluxDeltas.reserve(
      static_cast<std::size_t>(numVariablesValue));
  for (int variable = 0; variable < numVariablesValue; ++variable) {
    faceFluxDeltas.emplace_back(
        Eigen::MatrixXd::Zero(numFaceRows, numElementsValue));
  }

  const auto physicalNormalFlux =
      [&](int element, int volumeNode,
          const Eigen::Vector2d& normal) {
        Eigen::VectorXd result(numVariablesValue);
        for (int variable = 0; variable < numVariablesValue;
             ++variable) {
          result(variable) =
              normal(0) *
                  viscousFluxes.fluxX.var(variable)(
                      volumeNode, element) +
              normal(1) *
                  viscousFluxes.fluxY.var(variable)(
                      volumeNode, element);
        }
        return result;
      };

  const auto addMetricDivergenceDelta =
      [&](int element, int localFace, int localNode,
          const Eigen::VectorXd& numericalMetricFlux) {
        validateTraceSize(
            numericalMetricFlux, numVariablesValue,
            "Adaptive BR1 numerical viscous metric flux");
        const int faceRow =
            localFace * numFaceNodesValue + localNode;
        const int volumeNode =
            faceNodeIndices(localFace, localNode);
        const double surfaceJacobian =
            elements.faceJacobians(faceRow, element);
        const double volumeJacobian =
            elements.jacobian(volumeNode, element);
        if (!(surfaceJacobian > 0.0) ||
            !std::isfinite(surfaceJacobian) ||
            !(volumeJacobian > 0.0) ||
            !std::isfinite(volumeJacobian)) {
          throw std::invalid_argument(
              "Adaptive BR1 divergence lifting requires positive finite "
              "geometry.");
        }
        const Eigen::Vector2d normal(
            elements.faceNormalsX(faceRow, element),
            elements.faceNormalsY(faceRow, element));
        const Eigen::VectorXd interiorMetricFlux =
            surfaceJacobian *
            physicalNormalFlux(element, volumeNode, normal);
        for (int variable = 0; variable < numVariablesValue;
             ++variable) {
          faceFluxDeltas[static_cast<std::size_t>(variable)](
              faceRow, element) =
              (numericalMetricFlux(variable) -
               interiorMetricFlux(variable)) /
              volumeJacobian;
        }
      };

  for (const AdaptiveInterface2D& interface :
       connectivity.interfaces) {
    const int primaryElement =
        conservativeState.elementIndex(interface.primary.cell);
    const int secondaryElement =
        conservativeState.elementIndex(interface.secondary.cell);
    for (int primaryNode = 0;
         primaryNode < numFaceNodesValue; ++primaryNode) {
      const int secondaryNode =
          interface.secondaryNodesReversed
              ? numFaceNodesValue - 1 - primaryNode
              : primaryNode;
      const int primaryVolumeNode =
          faceNodeIndices(interface.primary.localFace, primaryNode);
      const int secondaryVolumeNode =
          faceNodeIndices(interface.secondary.localFace, secondaryNode);
      const int primaryFaceRow =
          interface.primary.localFace * numFaceNodesValue +
          primaryNode;
      const Eigen::Vector2d primaryNormal(
          elements.faceNormalsX(primaryFaceRow, primaryElement),
          elements.faceNormalsY(primaryFaceRow, primaryElement));
      const Eigen::VectorXd primaryNormalFlux =
          physicalNormalFlux(
              primaryElement, primaryVolumeNode, primaryNormal);
      const Eigen::VectorXd secondaryNormalFlux =
          physicalNormalFlux(
              secondaryElement, secondaryVolumeNode, primaryNormal);
      const Eigen::VectorXd primaryMetricFlux =
          elements.faceJacobians(primaryFaceRow, primaryElement) *
          (0.5 * (primaryNormalFlux + secondaryNormalFlux));
      addMetricDivergenceDelta(
          primaryElement, interface.primary.localFace, primaryNode,
          primaryMetricFlux);
      addMetricDivergenceDelta(
          secondaryElement, interface.secondary.localFace, secondaryNode,
          -primaryMetricFlux);
    }
  }

  for (const AdaptiveBoundaryFace2D& boundary :
       connectivity.boundaryFaces) {
    const int element =
        conservativeState.elementIndex(boundary.face.cell);
    const int localFace = boundary.face.localFace;
    for (int localNode = 0;
         localNode < numFaceNodesValue; ++localNode) {
      const int faceRow =
          localFace * numFaceNodesValue + localNode;
      const int volumeNode =
          faceNodeIndices(localFace, localNode);
      ParabolicFaceGeometry2D faceGeometry;
      faceGeometry.boundaryName = boundary.boundaryName;
      faceGeometry.element = element;
      faceGeometry.localFace = localFace;
      faceGeometry.localNode = localNode;
      faceGeometry.coordinate = Eigen::Vector2d(
          elements.faceNodeX(faceRow, element),
          elements.faceNodeY(faceRow, element));
      faceGeometry.outwardNormal = Eigen::Vector2d(
          elements.faceNormalsX(faceRow, element),
          elements.faceNormalsY(faceRow, element));
      faceGeometry.surfaceJacobian =
          elements.faceJacobians(faceRow, element);
      const Eigen::VectorXd boundaryFlux =
          parabolicBoundary().normalViscousFlux(
              diffusion(), faceGeometry,
              fieldAtNode(
                  gradientVariables, volumeNode, element),
              fieldAtNode(
                  gradient.dWdx(), volumeNode, element),
              fieldAtNode(
                  gradient.dWdy(), volumeNode, element),
              time);
      validateTraceSize(
          boundaryFlux, numVariablesValue,
          "Adaptive BR1 boundary viscous flux");
      addMetricDivergenceDelta(
          element, localFace, localNode,
          faceGeometry.surfaceJacobian * boundaryFlux);
    }
  }

  for (const AdaptiveMortar2D& mortar :
       connectivity.mortars) {
    const int coarseElement =
        conservativeState.elementIndex(mortar.coarse.cell);
    Eigen::MatrixXd coarseFluxX(
        numFaceNodesValue, numVariablesValue);
    Eigen::MatrixXd coarseFluxY(
        numFaceNodesValue, numVariablesValue);
    for (int coarseNode = 0;
         coarseNode < numFaceNodesValue; ++coarseNode) {
      const int coarseVolumeNode =
          faceNodeIndices(mortar.coarse.localFace, coarseNode);
      coarseFluxX.row(coarseNode) =
          fieldAtNode(
              viscousFluxes.fluxX, coarseVolumeNode, coarseElement)
              .transpose();
      coarseFluxY.row(coarseNode) =
          fieldAtNode(
              viscousFluxes.fluxY, coarseVolumeNode, coarseElement)
              .transpose();
    }

    std::array<Eigen::MatrixXd, 2> fineMetricFluxes = {
        Eigen::MatrixXd(numFaceNodesValue, numVariablesValue),
        Eigen::MatrixXd(numFaceNodesValue, numVariablesValue)};
    for (int half = 0; half < 2; ++half) {
      const Eigen::MatrixXd& forward =
          half == 0 ? mortarTransfer_.forwardLower()
                    : mortarTransfer_.forwardUpper();
      const Eigen::MatrixXd coarseFluxXOnHalf =
          forward * coarseFluxX;
      const Eigen::MatrixXd coarseFluxYOnHalf =
          forward * coarseFluxY;
      const AdaptiveFace2D& fineFace =
          mortar.fineFaces[static_cast<std::size_t>(half)];
      const int fineElement =
          conservativeState.elementIndex(fineFace.cell);
      for (int alignedNode = 0;
           alignedNode < numFaceNodesValue; ++alignedNode) {
        const int fineNode =
            mortar.fineNodesReversed
                ? numFaceNodesValue - 1 - alignedNode
                : alignedNode;
        const int fineFaceRow =
            fineFace.localFace * numFaceNodesValue + fineNode;
        const int fineVolumeNode =
            faceNodeIndices(fineFace.localFace, fineNode);
        const Eigen::Vector2d fineNormal(
            elements.faceNormalsX(fineFaceRow, fineElement),
            elements.faceNormalsY(fineFaceRow, fineElement));
        Eigen::VectorXd coarseNormalFlux(numVariablesValue);
        for (int variable = 0; variable < numVariablesValue;
             ++variable) {
          coarseNormalFlux(variable) =
              fineNormal(0) *
                  coarseFluxXOnHalf(alignedNode, variable) +
              fineNormal(1) *
                  coarseFluxYOnHalf(alignedNode, variable);
        }
        const Eigen::VectorXd fineNormalFlux =
            physicalNormalFlux(
                fineElement, fineVolumeNode, fineNormal);
        const Eigen::VectorXd fineMetricFlux =
            elements.faceJacobians(fineFaceRow, fineElement) *
            (0.5 * (fineNormalFlux + coarseNormalFlux));
        fineMetricFluxes[static_cast<std::size_t>(half)]
            .row(alignedNode) = fineMetricFlux.transpose();
        addMetricDivergenceDelta(
            fineElement, fineFace.localFace, fineNode,
            fineMetricFlux);
      }
    }

    // Fine metric normals point out of the fine elements. Reverse projection
    // already integrates each half; -2 converts their direction and
    // half-face metric scale to the coarse outward metric flux.
    const Eigen::MatrixXd coarseMetricFlux =
        -2.0 *
        (mortarTransfer_.reverseLower() * fineMetricFluxes[0] +
         mortarTransfer_.reverseUpper() * fineMetricFluxes[1]);
    for (int coarseNode = 0;
         coarseNode < numFaceNodesValue; ++coarseNode) {
      addMetricDivergenceDelta(
          coarseElement, mortar.coarse.localFace, coarseNode,
          coarseMetricFlux.row(coarseNode).transpose());
    }
  }

  const Eigen::MatrixXd& lift = reference().liftMatrix();
  for (int variable = 0; variable < numVariablesValue; ++variable) {
    rhs.var(variable) +=
        lift * faceFluxDeltas[static_cast<std::size_t>(variable)];
  }
  AdaptiveField2D result(
      numVariablesValue, numNodesPerElement(),
      conservativeState.layout());
  result.values() = std::move(rhs);
  return result;
}

Field2D AdaptiveBR1ParabolicOperator2D::computeDistributedParabolicRHS(
    const Field2D& localConservativeState,
    const AdaptiveLeafGeometry2D& globalGeometry,
    const QuadForestConnectivity2D& globalConnectivity,
    const DistributedLeafDirectory2D& directory,
    const AdaptiveMPITraceExchangeCache2D& traceExchange,
    double time) const {
  const DistributedAdaptiveMeshStorage2D localMesh(
      globalGeometry, globalConnectivity, directory);
  return computeDistributedParabolicRHS(
      localConservativeState, localMesh, directory, traceExchange, time);
}

Field2D AdaptiveBR1ParabolicOperator2D::computeDistributedParabolicRHS(
    const Field2D& localConservativeState,
    const DistributedAdaptiveMeshStorage2D& localMesh,
    const DistributedLeafDirectory2D& directory,
    const AdaptiveMPITraceExchangeCache2D& traceExchange,
    double time) const {
  if (&traceExchange.directory() != &directory ||
      traceExchange.rank() != directory.rank() ||
      traceExchange.size() != directory.size()) {
    throw std::invalid_argument(
        "Distributed adaptive BR1 trace cache/directory mismatch.");
  }
  localMesh.validate(directory);
  if (directory.numLocalLeaves() == 0) {
    if (!localConservativeState.empty()) {
      throw std::invalid_argument(
          "Distributed adaptive BR1 expected an empty local field.");
    }
    return {};
  }
  if (localConservativeState.numVars() != numVariables() ||
      localConservativeState.numNodesPerElement() !=
          numNodesPerElement() ||
      localConservativeState.numElements() !=
          directory.numLocalLeaves()) {
    throw std::invalid_argument(
        "Distributed adaptive BR1 conservative field shape mismatch.");
  }

  const Field2D localGradientVariables =
      computeNavierStokesGradientVariables2D(
          diffusion(), localConservativeState);
  const ParabolicGradient2D gradient =
      computeDistributedGradientFromVariables(
          localGradientVariables, localMesh, directory, traceExchange,
          time);
  const ViscousFluxField2D viscousFluxes =
      computeNavierStokesViscousFluxes2D(
          diffusion(), localGradientVariables, gradient);
  const ElementGeometryCache2D& elements =
      localMesh.ownedGeometry();
  Field2D rhs = computeViscousVolumeDivergence2D(
      reference(), viscousFluxes, elements);

  const int nv = numVariables();
  const int nfp = numFaceNodes();
  const int faceRows = OrthonormalLegendre2D::kNumFaces * nfp;
  const Eigen::MatrixXi& faceNodeIndices =
      reference().faceNodeIndices();
  std::vector<Eigen::MatrixXd> faceFluxDeltas;
  faceFluxDeltas.reserve(static_cast<std::size_t>(nv));
  for (int variable = 0; variable < nv; ++variable) {
    faceFluxDeltas.emplace_back(Eigen::MatrixXd::Zero(
        faceRows, directory.numLocalLeaves()));
  }

  const auto physicalNormalFlux =
      [&](int element, int volumeNode,
          const Eigen::Vector2d& normal) {
        Eigen::VectorXd result(nv);
        for (int variable = 0; variable < nv; ++variable) {
          result(variable) =
              normal(0) *
                  viscousFluxes.fluxX.var(variable)(
                      volumeNode, element) +
              normal(1) *
                  viscousFluxes.fluxY.var(variable)(
                      volumeNode, element);
        }
        return result;
      };

  const auto addMetricDivergenceDelta =
      [&](int element, int localFace, int localNode,
          const Eigen::VectorXd& numericalMetricFlux) {
        validateTraceSize(
            numericalMetricFlux, nv,
            "Distributed adaptive BR1 numerical viscous metric flux");
        const int faceRow = localFace * nfp + localNode;
        const int volumeNode =
            faceNodeIndices(localFace, localNode);
        const double surfaceJacobian =
            elements.faceJacobians(faceRow, element);
        const double volumeJacobian =
            elements.jacobian(volumeNode, element);
        if (!(surfaceJacobian > 0.0) ||
            !std::isfinite(surfaceJacobian) ||
            !(volumeJacobian > 0.0) ||
            !std::isfinite(volumeJacobian)) {
          throw std::invalid_argument(
              "Distributed adaptive BR1 divergence lifting requires "
              "positive finite geometry.");
        }
        const Eigen::Vector2d normal(
            elements.faceNormalsX(faceRow, element),
            elements.faceNormalsY(faceRow, element));
        const Eigen::VectorXd interiorMetricFlux =
            surfaceJacobian *
            physicalNormalFlux(element, volumeNode, normal);
        for (int variable = 0; variable < nv; ++variable) {
          faceFluxDeltas[static_cast<std::size_t>(variable)](
              faceRow, element) =
              (numericalMetricFlux(variable) -
               interiorMetricFlux(variable)) /
              volumeJacobian;
        }
      };

  // Phase B exchanges both Cartesian physical viscous fluxes in one trace
  // payload. Coarse traces are projected onto the requested mortar half by
  // AdaptiveMPITraceExchangeCache2D before they reach a fine owner.
  Field2D packedViscousFlux(
      2 * nv, numNodesPerElement(), directory.numLocalLeaves());
  for (int variable = 0; variable < nv; ++variable) {
    packedViscousFlux.var(variable) =
        viscousFluxes.fluxX.var(variable);
    packedViscousFlux.var(nv + variable) =
        viscousFluxes.fluxY.var(variable);
  }
  const std::vector<Eigen::MatrixXd> remotePhysicalFluxes =
      traceExchange.exchangeFaceStates(packedViscousFlux);

  std::vector<Eigen::MatrixXd> locallyComputedRemoteFluxes(
      static_cast<std::size_t>(
          traceExchange.numRemoteRelations()));
  for (int relationIndex = 0;
       relationIndex < traceExchange.numRemoteRelations();
       ++relationIndex) {
    if (!traceExchange.ownsAuthoritativeFlux(relationIndex)) {
      continue;
    }
    const DistributedLeafNeighbor2D& neighbor =
        directory.remoteNeighbors()[
            static_cast<std::size_t>(relationIndex)];
    const int localElement =
        directory.localIndex(neighbor.localFace.cell);
    const int localFace = neighbor.localFace.localFace;
    const Eigen::MatrixXd& remote =
        remotePhysicalFluxes[static_cast<std::size_t>(relationIndex)];
    if (remote.rows() != nfp || remote.cols() != 2 * nv) {
      throw std::invalid_argument(
          "Distributed adaptive BR1 remote viscous trace shape "
          "mismatch.");
    }
    Eigen::MatrixXd metricFlux(nfp, nv);
    for (int localNode = 0; localNode < nfp; ++localNode) {
      const int faceRow = localFace * nfp + localNode;
      const int volumeNode =
          faceNodeIndices(localFace, localNode);
      const Eigen::Vector2d normal(
          elements.faceNormalsX(faceRow, localElement),
          elements.faceNormalsY(faceRow, localElement));
      Eigen::VectorXd remoteNormalFlux(nv);
      for (int variable = 0; variable < nv; ++variable) {
        remoteNormalFlux(variable) =
            normal(0) * remote(localNode, variable) +
            normal(1) * remote(localNode, nv + variable);
      }
      metricFlux.row(localNode) =
          (elements.faceJacobians(faceRow, localElement) *
           0.5 *
           (physicalNormalFlux(
                localElement, volumeNode, normal) +
            remoteNormalFlux))
              .transpose();
    }
    locallyComputedRemoteFluxes[
        static_cast<std::size_t>(relationIndex)] =
        std::move(metricFlux);
  }
  const std::vector<Eigen::MatrixXd> remoteRelationFluxes =
      traceExchange.exchangeAuthoritativeFluxes(
          locallyComputedRemoteFluxes, nv);

  std::map<std::pair<AdaptiveFace2D, AdaptiveFace2D>, int>
      remoteRelationByFaces;
  for (int relationIndex = 0;
       relationIndex < traceExchange.numRemoteRelations();
       ++relationIndex) {
    const DistributedLeafNeighbor2D& neighbor =
        directory.remoteNeighbors()[
            static_cast<std::size_t>(relationIndex)];
    remoteRelationByFaces.emplace(
        std::make_pair(neighbor.localFace, neighbor.remoteFace),
        relationIndex);
    if (neighbor.relation !=
        DistributedLeafFaceRelation2D::kConforming) {
      continue;
    }
    const int localElement =
        directory.localIndex(neighbor.localFace.cell);
    const Eigen::MatrixXd& metricFlux =
        remoteRelationFluxes[static_cast<std::size_t>(relationIndex)];
    for (int localNode = 0; localNode < nfp; ++localNode) {
      addMetricDivergenceDelta(
          localElement, neighbor.localFace.localFace, localNode,
          metricFlux.row(localNode).transpose());
    }
  }

  for (const AdaptiveInterface2D& interface :
       localMesh.connectivity().interfaces) {
    if (!directory.owns(interface.primary.cell) ||
        !directory.owns(interface.secondary.cell)) {
      continue;
    }
    const int primaryElement =
        directory.localIndex(interface.primary.cell);
    const int secondaryElement =
        directory.localIndex(interface.secondary.cell);
    for (int primaryNode = 0; primaryNode < nfp; ++primaryNode) {
      const int secondaryNode =
          interface.secondaryNodesReversed
              ? nfp - 1 - primaryNode
              : primaryNode;
      const int primaryVolumeNode =
          faceNodeIndices(interface.primary.localFace, primaryNode);
      const int secondaryVolumeNode =
          faceNodeIndices(interface.secondary.localFace, secondaryNode);
      const int primaryFaceRow =
          interface.primary.localFace * nfp + primaryNode;
      const Eigen::Vector2d primaryNormal(
          elements.faceNormalsX(primaryFaceRow, primaryElement),
          elements.faceNormalsY(primaryFaceRow, primaryElement));
      const Eigen::VectorXd primaryMetricFlux =
          elements.faceJacobians(primaryFaceRow, primaryElement) *
          0.5 *
          (physicalNormalFlux(
               primaryElement, primaryVolumeNode, primaryNormal) +
           physicalNormalFlux(
               secondaryElement, secondaryVolumeNode, primaryNormal));
      addMetricDivergenceDelta(
          primaryElement, interface.primary.localFace, primaryNode,
          primaryMetricFlux);
      addMetricDivergenceDelta(
          secondaryElement, interface.secondary.localFace,
          secondaryNode, -primaryMetricFlux);
    }
  }

  for (const AdaptiveBoundaryFace2D& boundary :
       localMesh.connectivity().boundaryFaces) {
    if (!directory.owns(boundary.face.cell)) {
      continue;
    }
    const int element = directory.localIndex(boundary.face.cell);
    const int localFace = boundary.face.localFace;
    for (int localNode = 0; localNode < nfp; ++localNode) {
      const int faceRow = localFace * nfp + localNode;
      const int volumeNode =
          faceNodeIndices(localFace, localNode);
      ParabolicFaceGeometry2D faceGeometry;
      faceGeometry.boundaryName = boundary.boundaryName;
      faceGeometry.element = element;
      faceGeometry.localFace = localFace;
      faceGeometry.localNode = localNode;
      faceGeometry.coordinate = Eigen::Vector2d(
          elements.faceNodeX(faceRow, element),
          elements.faceNodeY(faceRow, element));
      faceGeometry.outwardNormal = Eigen::Vector2d(
          elements.faceNormalsX(faceRow, element),
          elements.faceNormalsY(faceRow, element));
      faceGeometry.surfaceJacobian =
          elements.faceJacobians(faceRow, element);
      const Eigen::VectorXd boundaryFlux =
          parabolicBoundary().normalViscousFlux(
              diffusion(), faceGeometry,
              fieldAtNode(
                  localGradientVariables, volumeNode, element),
              fieldAtNode(gradient.dWdx(), volumeNode, element),
              fieldAtNode(gradient.dWdy(), volumeNode, element),
              time);
      validateTraceSize(
          boundaryFlux, nv,
          "Distributed adaptive BR1 boundary viscous flux");
      addMetricDivergenceDelta(
          element, localFace, localNode,
          faceGeometry.surfaceJacobian * boundaryFlux);
    }
  }

  for (const AdaptiveMortar2D& mortar :
       localMesh.connectivity().mortars) {
    const int coarseOwner = directory.ownerOf(mortar.coarse.cell);
    const bool ownsCoarse = coarseOwner == directory.rank();
    const int coarseElement =
        ownsCoarse ? directory.localIndex(mortar.coarse.cell) : -1;
    Eigen::MatrixXd coarseFluxX;
    Eigen::MatrixXd coarseFluxY;
    Eigen::MatrixXd coarseMetricFlux =
        Eigen::MatrixXd::Zero(nfp, nv);
    if (ownsCoarse) {
      coarseFluxX.resize(nfp, nv);
      coarseFluxY.resize(nfp, nv);
      for (int coarseNode = 0; coarseNode < nfp; ++coarseNode) {
        const int coarseVolumeNode =
            faceNodeIndices(mortar.coarse.localFace, coarseNode);
        coarseFluxX.row(coarseNode) =
            fieldAtNode(
                viscousFluxes.fluxX, coarseVolumeNode,
                coarseElement)
                .transpose();
        coarseFluxY.row(coarseNode) =
            fieldAtNode(
                viscousFluxes.fluxY, coarseVolumeNode,
                coarseElement)
                .transpose();
      }
    }

    for (int half = 0; half < 2; ++half) {
      const AdaptiveFace2D& fineFace =
          mortar.fineFaces[static_cast<std::size_t>(half)];
      const int fineOwner = directory.ownerOf(fineFace.cell);
      const bool ownsFine = fineOwner == directory.rank();
      const Eigen::MatrixXd& forward =
          half == 0 ? mortarTransfer_.forwardLower()
                    : mortarTransfer_.forwardUpper();
      const Eigen::MatrixXd& reverse =
          half == 0 ? mortarTransfer_.reverseLower()
                    : mortarTransfer_.reverseUpper();
      Eigen::MatrixXd coarseOutwardHalf;

      if (coarseOwner == fineOwner) {
        if (!ownsCoarse) {
          continue;
        }
        const int fineElement =
            directory.localIndex(fineFace.cell);
        const Eigen::MatrixXd coarseFluxXOnHalf =
            forward * coarseFluxX;
        const Eigen::MatrixXd coarseFluxYOnHalf =
            forward * coarseFluxY;
        Eigen::MatrixXd fineMetricFlux(nfp, nv);
        for (int alignedNode = 0; alignedNode < nfp;
             ++alignedNode) {
          const int fineNode =
              mortar.fineNodesReversed
                  ? nfp - 1 - alignedNode
                  : alignedNode;
          const int fineFaceRow =
              fineFace.localFace * nfp + fineNode;
          const int fineVolumeNode =
              faceNodeIndices(fineFace.localFace, fineNode);
          const Eigen::Vector2d fineNormal(
              elements.faceNormalsX(fineFaceRow, fineElement),
              elements.faceNormalsY(fineFaceRow, fineElement));
          Eigen::VectorXd coarseNormalFlux(nv);
          for (int variable = 0; variable < nv; ++variable) {
            coarseNormalFlux(variable) =
                fineNormal(0) *
                    coarseFluxXOnHalf(alignedNode, variable) +
                fineNormal(1) *
                    coarseFluxYOnHalf(alignedNode, variable);
          }
          const Eigen::VectorXd metricFlux =
              elements.faceJacobians(fineFaceRow, fineElement) *
              0.5 *
              (physicalNormalFlux(
                   fineElement, fineVolumeNode, fineNormal) +
               coarseNormalFlux);
          fineMetricFlux.row(fineNode) =
              metricFlux.transpose();
          addMetricDivergenceDelta(
              fineElement, fineFace.localFace, fineNode,
              metricFlux);
        }
        coarseOutwardHalf =
            -(mortar.fineNodesReversed
                  ? reverseRows(fineMetricFlux)
                  : fineMetricFlux);
      } else if (ownsFine) {
        const int relationIndex = remoteRelationByFaces.at(
            std::make_pair(fineFace, mortar.coarse));
        const int fineElement =
            directory.localIndex(fineFace.cell);
        const Eigen::MatrixXd& fineMetricFlux =
            remoteRelationFluxes[
                static_cast<std::size_t>(relationIndex)];
        for (int fineNode = 0; fineNode < nfp; ++fineNode) {
          addMetricDivergenceDelta(
              fineElement, fineFace.localFace, fineNode,
              fineMetricFlux.row(fineNode).transpose());
        }
      } else if (ownsCoarse) {
        const int relationIndex = remoteRelationByFaces.at(
            std::make_pair(mortar.coarse, fineFace));
        coarseOutwardHalf =
            remoteRelationFluxes[
                static_cast<std::size_t>(relationIndex)];
      }

      if (ownsCoarse && coarseOutwardHalf.size() != 0) {
        coarseMetricFlux += 2.0 * reverse * coarseOutwardHalf;
      }
    }

    if (ownsCoarse) {
      for (int coarseNode = 0; coarseNode < nfp; ++coarseNode) {
        addMetricDivergenceDelta(
            coarseElement, mortar.coarse.localFace, coarseNode,
            coarseMetricFlux.row(coarseNode).transpose());
      }
    }
  }

  const Eigen::MatrixXd& lift = reference().liftMatrix();
  for (int variable = 0; variable < nv; ++variable) {
    rhs.var(variable) +=
        lift * faceFluxDeltas[static_cast<std::size_t>(variable)];
  }
  return rhs;
}

AdaptiveField2D
AdaptiveBR1ParabolicOperator2D::computeVolumeParabolicRHS(
    const AdaptiveField2D& conservativeState,
    const AdaptiveLeafGeometry2D& geometry) const {
  validateStateAndGeometry(conservativeState, geometry);
  const AdaptiveField2D gradientVariables =
      computeGradientVariables(conservativeState);
  const ParabolicGradient2D gradient =
      computeBR1VolumeGradient2D(
          reference(), gradientVariables.values(), geometry.elements());
  const ViscousFluxField2D viscousFluxes =
      computeNavierStokesViscousFluxes2D(
          diffusion(), gradientVariables.values(), gradient);

  AdaptiveField2D result(
      numVariables(), numNodesPerElement(),
      conservativeState.layout());
  result.values() = computeViscousVolumeDivergence2D(
      reference(), viscousFluxes, geometry.elements());
  return result;
}

double AdaptiveBR1ParabolicOperator2D::estimateParabolicDt(
    const AdaptiveField2D& conservativeState,
    const AdaptiveLeafGeometry2D& geometry,
    double cflParabolic) const {
  validateStateAndGeometry(conservativeState, geometry);
  return estimateParabolicDt2D(
      reference(), diffusion(), conservativeState.values(),
      geometry.elements(), cflParabolic);
}

double
AdaptiveBR1ParabolicOperator2D::estimateDistributedParabolicDt(
    const Field2D& localConservativeState,
    const ElementGeometryCache2D& localGeometry,
    const DistributedLeafDirectory2D& directory,
    double cflParabolic, MPI_Comm communicator) const {
#if DGSEM_USE_MPI
  int communicatorRank = 0;
  int communicatorSize = 1;
  if (MPI_Comm_rank(communicator, &communicatorRank) != MPI_SUCCESS ||
      MPI_Comm_size(communicator, &communicatorSize) != MPI_SUCCESS) {
    throw std::runtime_error(
        "Distributed adaptive BR1 CFL could not query its "
        "communicator.");
  }
#else
  const int communicatorRank = 0;
  const int communicatorSize = 1;
#endif
  if (communicatorRank != directory.rank() ||
      communicatorSize != directory.size()) {
    throw std::invalid_argument(
        "Distributed adaptive BR1 CFL communicator/directory "
        "mismatch.");
  }
  if (!(cflParabolic > 0.0) ||
      !std::isfinite(cflParabolic)) {
    throw std::invalid_argument(
        "Distributed adaptive BR1 CFL requires finite "
        "cflParabolic > 0.");
  }
  if (localGeometry.rx.cols() != directory.numLocalLeaves() ||
      localGeometry.ry.cols() != directory.numLocalLeaves() ||
      localGeometry.sx.cols() != directory.numLocalLeaves() ||
      localGeometry.sy.cols() != directory.numLocalLeaves()) {
    throw std::invalid_argument(
        "Distributed adaptive BR1 CFL local geometry column "
        "mismatch.");
  }
  double localDt = std::numeric_limits<double>::infinity();
  if (directory.numLocalLeaves() == 0) {
    if (!localConservativeState.empty()) {
      throw std::invalid_argument(
          "Distributed adaptive BR1 CFL expected an empty local "
          "field.");
    }
  } else {
    if (localConservativeState.numVars() != numVariables() ||
        localConservativeState.numNodesPerElement() !=
            numNodesPerElement() ||
        localConservativeState.numElements() !=
            directory.numLocalLeaves()) {
      throw std::invalid_argument(
          "Distributed adaptive BR1 CFL local state shape mismatch.");
    }
    localDt = estimateParabolicDt2D(
        reference(), diffusion(), localConservativeState,
        localGeometry, cflParabolic);
  }
  return mpiAllReduceMin(localDt, communicator);
}

}  // namespace dgsem
