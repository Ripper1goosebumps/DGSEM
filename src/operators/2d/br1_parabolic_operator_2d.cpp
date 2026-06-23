#include "dgsem/operators/2d/br1_parabolic_operator_2d.hpp"

#include "dgsem/core/2d/mpi_interface_exchange_2d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dgsem {
namespace {

Eigen::VectorXd fieldAtNode(const Field2D& field, int node, int element) {
  Eigen::VectorXd values = Eigen::VectorXd::Zero(field.numVars());
  for (int v = 0; v < field.numVars(); ++v) {
    values(v) = field.var(v)(node, element);
  }
  return values;
}

Eigen::VectorXd matrixRow(const Eigen::MatrixXd& matrix, int row) {
  Eigen::VectorXd values = Eigen::VectorXd::Zero(matrix.cols());
  for (int v = 0; v < matrix.cols(); ++v) {
    values(v) = matrix(row, v);
  }
  return values;
}

void validateFluxSize(const Eigen::VectorXd& flux, int expectedSize,
                      const char* context) {
  if (flux.size() != expectedSize) {
    throw std::logic_error(std::string(context) + ": flux size mismatch.");
  }
}

bool isMPIBoundaryName(const std::string& boundaryName) {
  return boundaryName.rfind("mpi_rank_", 0) == 0 ||
         boundaryName.rfind("mpi_periodic_rank_", 0) == 0;
}

}  // namespace

BR1ParabolicOperator2D::BR1ParabolicOperator2D(
    OrthonormalLegendre2D reference, std::shared_ptr<Mesh2D> mesh,
    std::shared_ptr<CompressibleNavierStokesDiffusion2D> diffusion)
    : BR1ParabolicOperator2D(
          std::move(reference), std::move(mesh), std::move(diffusion),
          std::make_shared<ParabolicBoundaryRegistry2D>()) {}

BR1ParabolicOperator2D::BR1ParabolicOperator2D(
    OrthonormalLegendre2D reference, std::shared_ptr<Mesh2D> mesh,
    std::shared_ptr<CompressibleNavierStokesDiffusion2D> diffusion,
    std::shared_ptr<ParabolicBoundaryCondition2D> parabolicBoundary)
    : reference_(std::move(reference)),
      mesh_(std::move(mesh)),
      diffusion_(std::move(diffusion)),
      parabolicBoundary_(std::move(parabolicBoundary)) {
  if (!mesh_) {
    throw std::invalid_argument("BR1ParabolicOperator2D requires a non-null mesh.");
  }
  if (!diffusion_) {
    throw std::invalid_argument(
        "BR1ParabolicOperator2D requires a non-null diffusion model.");
  }
  if (!parabolicBoundary_) {
    throw std::invalid_argument(
        "BR1ParabolicOperator2D requires a non-null parabolic boundary.");
  }
  if (mesh_->numNodesPerElement() != reference_.numNodes()) {
    throw std::invalid_argument(
        "BR1ParabolicOperator2D mesh/reference mismatch in nodes per element.");
  }
  if (mesh_->numFaceNodes() != reference_.numFaceNodes()) {
    throw std::invalid_argument(
        "BR1ParabolicOperator2D mesh/reference mismatch in face nodes.");
  }

  meshCache_ = buildMeshComputationCache2D(mesh_->topology());
  parabolicBoundary_->validateForDiffusion(*diffusion_);
}

void BR1ParabolicOperator2D::validateConservativeField(
    const Field2D& conservativeState) const {
  if (conservativeState.numVars() != numVariables() ||
      conservativeState.numNodesPerElement() != numNodesPerElement() ||
      conservativeState.numElements() != numElements()) {
    throw std::invalid_argument(
        "BR1ParabolicOperator2D conservative field shape mismatch.");
  }
}

void BR1ParabolicOperator2D::validateGradientVariableField(
    const Field2D& gradientVariables) const {
  if (gradientVariables.numVars() != numGradientVariables() ||
      gradientVariables.numNodesPerElement() != numNodesPerElement() ||
      gradientVariables.numElements() != numElements()) {
    throw std::invalid_argument(
        "BR1ParabolicOperator2D gradient-variable field shape mismatch.");
  }
}

ParabolicFaceGeometry2D BR1ParabolicOperator2D::boundaryFaceGeometry(
    const BoundaryFaceCache2D& boundaryCache, int localNode) const {
  const int element = boundaryCache.element;
  const int localFace = boundaryCache.localFace;
  const int faceRow = localFace * numFaceNodes() + localNode;
  ParabolicFaceGeometry2D geometry;
  geometry.boundaryName = boundaryCache.boundaryName;
  geometry.element = element;
  geometry.localFace = localFace;
  geometry.localNode = localNode;
  geometry.coordinate =
      Eigen::Vector2d(mesh_->faceNodeX()(faceRow, element),
                      mesh_->faceNodeY()(faceRow, element));
  geometry.outwardNormal =
      Eigen::Vector2d(mesh_->faceNormalsX()(faceRow, element),
                      mesh_->faceNormalsY()(faceRow, element));
  geometry.surfaceJacobian = mesh_->faceJacobians()(faceRow, element);
  return geometry;
}

Field2D BR1ParabolicOperator2D::computeGradientVariables(
    const Field2D& conservativeState) const {
  validateConservativeField(conservativeState);

  Field2D gradientVariables(numGradientVariables(), numNodesPerElement(),
                            numElements());

  for (int element = 0; element < numElements(); ++element) {
    for (int node = 0; node < numNodesPerElement(); ++node) {
      const Eigen::VectorXd conservative =
          fieldAtNode(conservativeState, node, element);
      const Eigen::Vector4d variables =
          diffusion().gradientVariables(conservative);
      for (int v = 0; v < numGradientVariables(); ++v) {
        gradientVariables.var(v)(node, element) = variables(v);
      }
    }
  }

  return gradientVariables;
}

double BR1ParabolicOperator2D::estimateParabolicDt(
    const Field2D& conservativeState, double cflParabolic) const {
  validateConservativeField(conservativeState);
  if (cflParabolic <= 0.0) {
    throw std::invalid_argument(
        "BR1ParabolicOperator2D::estimateParabolicDt requires cfl > 0.");
  }

  const double n = static_cast<double>(reference_.degree() + 1);
  const double spectralScale = n * n * n * n;
  double maxDiffusiveScale = 0.0;

  for (int element = 0; element < numElements(); ++element) {
    for (int node = 0; node < numNodesPerElement(); ++node) {
      const Eigen::VectorXd conservative =
          fieldAtNode(conservativeState, node, element);
      const double diffusivity = diffusion().maxDiffusivity(conservative);
      const double rMetricSquared =
          mesh_->rx()(node, element) * mesh_->rx()(node, element) +
          mesh_->ry()(node, element) * mesh_->ry()(node, element);
      const double sMetricSquared =
          mesh_->sx()(node, element) * mesh_->sx()(node, element) +
          mesh_->sy()(node, element) * mesh_->sy()(node, element);
      const double diffusiveScale =
          0.25 * diffusivity * (rMetricSquared + sMetricSquared);
      maxDiffusiveScale = std::max(maxDiffusiveScale, diffusiveScale);
    }
  }

  if (maxDiffusiveScale == 0.0) {
    return std::numeric_limits<double>::infinity();
  }

  return cflParabolic / (spectralScale * maxDiffusiveScale);
}

ParabolicGradient2D BR1ParabolicOperator2D::computeGradient(
    const Field2D& conservativeState) const {
  return computeGradient(conservativeState, 0.0);
}

ParabolicGradient2D BR1ParabolicOperator2D::computeGradient(
    const Field2D& conservativeState, double time) const {
  const Field2D gradientVariables =
      computeGradientVariables(conservativeState);
  return computeGradientFromVariables(gradientVariables, time);
}

ParabolicGradient2D BR1ParabolicOperator2D::computeGradientWithMPIInterfaceFaces(
    const Field2D& conservativeState, const StaticLocalMesh2D& localMesh,
    MPI_Comm communicator) const {
  return computeGradientWithMPIInterfaceFaces(conservativeState, 0.0,
                                              localMesh, communicator);
}

ParabolicGradient2D BR1ParabolicOperator2D::computeGradientWithMPIInterfaceFaces(
    const Field2D& conservativeState, double time,
    const StaticLocalMesh2D& localMesh, MPI_Comm communicator) const {
  const MPIInterfaceExchangeCache2D exchangeCache(localMesh, reference_,
                                                  communicator);
  return computeGradientWithMPIInterfaceFaces(conservativeState, time,
                                              localMesh, exchangeCache);
}

ParabolicGradient2D BR1ParabolicOperator2D::computeGradientWithMPIInterfaceFaces(
    const Field2D& conservativeState, const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  return computeGradientWithMPIInterfaceFaces(conservativeState, 0.0,
                                              localMesh, exchangeCache);
}

ParabolicGradient2D BR1ParabolicOperator2D::computeGradientWithMPIInterfaceFaces(
    const Field2D& conservativeState, double time,
    const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  validateConservativeField(conservativeState);
  if (localMesh.numLocalElements() != numElements()) {
    throw std::invalid_argument(
        "BR1ParabolicOperator2D MPI gradient local mesh element count mismatch.");
  }

  const Field2D gradientVariables =
      computeGradientVariables(conservativeState);
  return computeGradientFromVariablesWithMPIInterfaceFaces(
      gradientVariables, time, localMesh, exchangeCache);
}

ParabolicGradient2D BR1ParabolicOperator2D::computeGradientFromVariables(
    const Field2D& gradientVariables, double time) const {
  (void)time;
  validateGradientVariableField(gradientVariables);

  const int numGradientVars = numGradientVariables();
  const int np = numNodesPerElement();
  const int nfp = numFaceNodes();
  const int K = numElements();
  const int faceRows = OrthonormalLegendre2D::kNumFaces * nfp;

  const Eigen::MatrixXd& Dr = reference_.differentiationMatrixR();
  const Eigen::MatrixXd& Ds = reference_.differentiationMatrixS();
  const Eigen::MatrixXd& LIFT = reference_.liftMatrix();
  const Eigen::MatrixXi& faceNodeIndices = reference_.faceNodeIndices();

  ParabolicGradient2D gradient(numGradientVars, np, K);
  for (int v = 0; v < numGradientVars; ++v) {
    const Eigen::MatrixXd dWdr = Dr * gradientVariables.var(v);
    const Eigen::MatrixXd dWds = Ds * gradientVariables.var(v);
    gradient.dWdx().var(v) =
        (mesh_->rx().array() * dWdr.array() +
         mesh_->sx().array() * dWds.array())
            .matrix();
    gradient.dWdy().var(v) =
        (mesh_->ry().array() * dWdr.array() +
         mesh_->sy().array() * dWds.array())
            .matrix();
  }

  std::vector<Eigen::MatrixXd> faceDeltasX;
  std::vector<Eigen::MatrixXd> faceDeltasY;
  faceDeltasX.reserve(numGradientVars);
  faceDeltasY.reserve(numGradientVars);
  for (int v = 0; v < numGradientVars; ++v) {
    faceDeltasX.emplace_back(Eigen::MatrixXd::Zero(faceRows, K));
    faceDeltasY.emplace_back(Eigen::MatrixXd::Zero(faceRows, K));
  }

  const auto addGradientDelta =
      [&](int element, int localFace, int localNode, int volumeNode,
          const Eigen::VectorXd& interiorVariables,
          const Eigen::VectorXd& faceVariables) {
        const int faceRow = localFace * nfp + localNode;
        const Eigen::Vector2d normal(mesh_->faceNormalsX()(faceRow, element),
                                     mesh_->faceNormalsY()(faceRow, element));
        const double liftScale =
            mesh_->faceJacobians()(faceRow, element) /
            mesh_->jacobians()(volumeNode, element);
        for (int v = 0; v < numGradientVars; ++v) {
          const double jump = faceVariables(v) - interiorVariables(v);
          faceDeltasX[v](faceRow, element) = jump * normal(0) * liftScale;
          faceDeltasY[v](faceRow, element) = jump * normal(1) * liftScale;
        }
      };

  for (int interfaceIndex = 0;
       interfaceIndex < static_cast<int>(meshCache_.interfaces.size());
       ++interfaceIndex) {
    const InterfaceCache2D& interfaceCache = meshCache_.interfaces[interfaceIndex];
    const int primaryElement = interfaceCache.primaryElement;
    const int secondaryElement = interfaceCache.secondaryElement;
    const int primaryFace = interfaceCache.primaryLocalFace;
    const int secondaryFace = interfaceCache.secondaryLocalFace;

    for (int localNode = 0; localNode < nfp; ++localNode) {
      const int primaryNode = faceNodeIndices(primaryFace, localNode);
      const int secondaryLocalNode =
          interfaceCache.matchedSecondaryNode(localNode);
      const int secondaryNode = faceNodeIndices(secondaryFace, secondaryLocalNode);

      const Eigen::VectorXd primaryVariables =
          fieldAtNode(gradientVariables, primaryNode, primaryElement);
      const Eigen::VectorXd secondaryVariables =
          fieldAtNode(gradientVariables, secondaryNode, secondaryElement);
      const Eigen::VectorXd faceVariables =
          0.5 * (primaryVariables + secondaryVariables);

      addGradientDelta(primaryElement, primaryFace, localNode, primaryNode,
                       primaryVariables, faceVariables);
      addGradientDelta(secondaryElement, secondaryFace, secondaryLocalNode,
                       secondaryNode, secondaryVariables, faceVariables);
    }
  }

  for (int boundaryIndex = 0;
       boundaryIndex < static_cast<int>(meshCache_.boundaryFaces.size());
       ++boundaryIndex) {
    const BoundaryFaceCache2D& boundaryCache =
        meshCache_.boundaryFaces[boundaryIndex];
    const int element = boundaryCache.element;
    const int localFace = boundaryCache.localFace;
    for (int localNode = 0; localNode < nfp; ++localNode) {
      const int volumeNode = faceNodeIndices(localFace, localNode);
      const Eigen::VectorXd interiorVariables =
          fieldAtNode(gradientVariables, volumeNode, element);
      const ParabolicFaceGeometry2D geometry =
          boundaryFaceGeometry(boundaryCache, localNode);
      const Eigen::VectorXd faceVariables =
          parabolicBoundary().boundaryGradientVariables(
              diffusion(), geometry, interiorVariables, time);

      addGradientDelta(element, localFace, localNode, volumeNode,
                       interiorVariables, faceVariables);
    }
  }

  for (int v = 0; v < numGradientVars; ++v) {
    gradient.dWdx().var(v) += LIFT * faceDeltasX[v];
    gradient.dWdy().var(v) += LIFT * faceDeltasY[v];
  }

  return gradient;
}

ParabolicGradient2D
BR1ParabolicOperator2D::computeGradientFromVariablesWithMPIInterfaceFaces(
    const Field2D& gradientVariables, double time,
    const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  validateGradientVariableField(gradientVariables);

  const std::vector<Eigen::MatrixXd> ghostFaceVariables =
      exchangeMPIInterfaceFaceField2D(gradientVariables, exchangeCache);
  if (ghostFaceVariables.size() != localMesh.mpiInterfaceFaces().size()) {
    throw std::invalid_argument(
        "BR1ParabolicOperator2D MPI gradient ghost variable count mismatch.");
  }

  const int numGradientVars = numGradientVariables();
  const int np = numNodesPerElement();
  const int nfp = numFaceNodes();
  const int K = numElements();
  const int faceRows = OrthonormalLegendre2D::kNumFaces * nfp;

  const Eigen::MatrixXd& Dr = reference_.differentiationMatrixR();
  const Eigen::MatrixXd& Ds = reference_.differentiationMatrixS();
  const Eigen::MatrixXd& LIFT = reference_.liftMatrix();
  const Eigen::MatrixXi& faceNodeIndices = reference_.faceNodeIndices();

  ParabolicGradient2D gradient(numGradientVars, np, K);
  for (int v = 0; v < numGradientVars; ++v) {
    const Eigen::MatrixXd dWdr = Dr * gradientVariables.var(v);
    const Eigen::MatrixXd dWds = Ds * gradientVariables.var(v);
    gradient.dWdx().var(v) =
        (mesh_->rx().array() * dWdr.array() +
         mesh_->sx().array() * dWds.array())
            .matrix();
    gradient.dWdy().var(v) =
        (mesh_->ry().array() * dWdr.array() +
         mesh_->sy().array() * dWds.array())
            .matrix();
  }

  std::vector<Eigen::MatrixXd> faceDeltasX;
  std::vector<Eigen::MatrixXd> faceDeltasY;
  faceDeltasX.reserve(numGradientVars);
  faceDeltasY.reserve(numGradientVars);
  for (int v = 0; v < numGradientVars; ++v) {
    faceDeltasX.emplace_back(Eigen::MatrixXd::Zero(faceRows, K));
    faceDeltasY.emplace_back(Eigen::MatrixXd::Zero(faceRows, K));
  }

  const auto addGradientDelta =
      [&](int element, int localFace, int localNode, int volumeNode,
          const Eigen::VectorXd& interiorVariables,
          const Eigen::VectorXd& faceVariables) {
        const int faceRow = localFace * nfp + localNode;
        const Eigen::Vector2d normal(mesh_->faceNormalsX()(faceRow, element),
                                     mesh_->faceNormalsY()(faceRow, element));
        const double liftScale =
            mesh_->faceJacobians()(faceRow, element) /
            mesh_->jacobians()(volumeNode, element);
        for (int v = 0; v < numGradientVars; ++v) {
          const double jump = faceVariables(v) - interiorVariables(v);
          faceDeltasX[v](faceRow, element) = jump * normal(0) * liftScale;
          faceDeltasY[v](faceRow, element) = jump * normal(1) * liftScale;
        }
      };

  for (int interfaceIndex = 0;
       interfaceIndex < static_cast<int>(meshCache_.interfaces.size());
       ++interfaceIndex) {
    const InterfaceCache2D& interfaceCache =
        meshCache_.interfaces[interfaceIndex];
    const int primaryElement = interfaceCache.primaryElement;
    const int secondaryElement = interfaceCache.secondaryElement;
    const int primaryFace = interfaceCache.primaryLocalFace;
    const int secondaryFace = interfaceCache.secondaryLocalFace;

    for (int localNode = 0; localNode < nfp; ++localNode) {
      const int primaryNode = faceNodeIndices(primaryFace, localNode);
      const int secondaryLocalNode =
          interfaceCache.matchedSecondaryNode(localNode);
      const int secondaryNode =
          faceNodeIndices(secondaryFace, secondaryLocalNode);

      const Eigen::VectorXd primaryVariables =
          fieldAtNode(gradientVariables, primaryNode, primaryElement);
      const Eigen::VectorXd secondaryVariables =
          fieldAtNode(gradientVariables, secondaryNode, secondaryElement);
      const Eigen::VectorXd faceVariables =
          0.5 * (primaryVariables + secondaryVariables);

      addGradientDelta(primaryElement, primaryFace, localNode, primaryNode,
                       primaryVariables, faceVariables);
      addGradientDelta(secondaryElement, secondaryFace, secondaryLocalNode,
                       secondaryNode, secondaryVariables, faceVariables);
    }
  }

  for (int boundaryIndex = 0;
       boundaryIndex < static_cast<int>(meshCache_.boundaryFaces.size());
       ++boundaryIndex) {
    const BoundaryFaceCache2D& boundaryCache =
        meshCache_.boundaryFaces[boundaryIndex];
    if (isMPIBoundaryName(boundaryCache.boundaryName)) {
      continue;
    }
    const int element = boundaryCache.element;
    const int localFace = boundaryCache.localFace;
    for (int localNode = 0; localNode < nfp; ++localNode) {
      const int volumeNode = faceNodeIndices(localFace, localNode);
      const Eigen::VectorXd interiorVariables =
          fieldAtNode(gradientVariables, volumeNode, element);
      const ParabolicFaceGeometry2D geometry =
          boundaryFaceGeometry(boundaryCache, localNode);
      const Eigen::VectorXd faceVariables =
          parabolicBoundary().boundaryGradientVariables(
              diffusion(), geometry, interiorVariables, time);

      addGradientDelta(element, localFace, localNode, volumeNode,
                       interiorVariables, faceVariables);
    }
  }

  for (int interfaceIndex = 0;
       interfaceIndex < static_cast<int>(localMesh.mpiInterfaceFaces().size());
       ++interfaceIndex) {
    const StaticMeshMPIInterfaceFace2D& interfaceFace =
        localMesh.mpiInterfaceFaces()[interfaceIndex];
    const Eigen::MatrixXd& ghostVariables =
        ghostFaceVariables[interfaceIndex];
    if (ghostVariables.rows() != nfp ||
        ghostVariables.cols() != numGradientVars) {
      throw std::invalid_argument(
          "BR1ParabolicOperator2D MPI gradient ghost variable shape mismatch.");
    }

    const int element = interfaceFace.localElement;
    const int localFace = interfaceFace.localFaceInElement;
    for (int localNode = 0; localNode < nfp; ++localNode) {
      const int volumeNode = faceNodeIndices(localFace, localNode);
      const Eigen::VectorXd interiorVariables =
          fieldAtNode(gradientVariables, volumeNode, element);
      Eigen::VectorXd neighborVariables(numGradientVars);
      for (int v = 0; v < numGradientVars; ++v) {
        neighborVariables(v) = ghostVariables(localNode, v);
      }
      const Eigen::VectorXd faceVariables =
          0.5 * (interiorVariables + neighborVariables);

      addGradientDelta(element, localFace, localNode, volumeNode,
                       interiorVariables, faceVariables);
    }
  }

  for (int v = 0; v < numGradientVars; ++v) {
    gradient.dWdx().var(v) += LIFT * faceDeltasX[v];
    gradient.dWdy().var(v) += LIFT * faceDeltasY[v];
  }

  return gradient;
}

Field2D BR1ParabolicOperator2D::computeParabolicRHS(
    const Field2D& conservativeState) const {
  return computeParabolicRHS(conservativeState, 0.0);
}

Field2D BR1ParabolicOperator2D::computeParabolicRHS(
    const Field2D& conservativeState, double time) const {
  validateConservativeField(conservativeState);

  const Field2D gradientVariables =
      computeGradientVariables(conservativeState);
  const ParabolicGradient2D gradient =
      computeGradientFromVariables(gradientVariables, time);

  const int numVars = numVariables();
  const int np = numNodesPerElement();
  const int nfp = numFaceNodes();
  const int K = numElements();
  const int faceRows = OrthonormalLegendre2D::kNumFaces * nfp;

  const Eigen::MatrixXd& Dr = reference_.differentiationMatrixR();
  const Eigen::MatrixXd& Ds = reference_.differentiationMatrixS();
  const Eigen::MatrixXd& LIFT = reference_.liftMatrix();
  const Eigen::MatrixXi& faceNodeIndices = reference_.faceNodeIndices();

  std::vector<Eigen::MatrixXd> fluxXValues;
  std::vector<Eigen::MatrixXd> fluxYValues;
  fluxXValues.reserve(numVars);
  fluxYValues.reserve(numVars);
  for (int v = 0; v < numVars; ++v) {
    fluxXValues.emplace_back(np, K);
    fluxYValues.emplace_back(np, K);
  }

  for (int element = 0; element < K; ++element) {
    for (int node = 0; node < np; ++node) {
      const Eigen::VectorXd variables =
          fieldAtNode(gradientVariables, node, element);
      const Eigen::VectorXd dWdx = fieldAtNode(gradient.dWdx(), node, element);
      const Eigen::VectorXd dWdy = fieldAtNode(gradient.dWdy(), node, element);
      const Eigen::VectorXd fluxX =
          diffusion().viscousFluxX(variables, dWdx, dWdy);
      const Eigen::VectorXd fluxY =
          diffusion().viscousFluxY(variables, dWdx, dWdy);
      validateFluxSize(fluxX, numVars,
                       "BR1ParabolicOperator2D::computeParabolicRHS fluxX");
      validateFluxSize(fluxY, numVars,
                       "BR1ParabolicOperator2D::computeParabolicRHS fluxY");
      for (int v = 0; v < numVars; ++v) {
        fluxXValues[v](node, element) = fluxX(v);
        fluxYValues[v](node, element) = fluxY(v);
      }
    }
  }

  Field2D rhs(numVars, np, K);
  for (int v = 0; v < numVars; ++v) {
    const Eigen::MatrixXd dFluxXdr = Dr * fluxXValues[v];
    const Eigen::MatrixXd dFluxXds = Ds * fluxXValues[v];
    const Eigen::MatrixXd dFluxYdr = Dr * fluxYValues[v];
    const Eigen::MatrixXd dFluxYds = Ds * fluxYValues[v];
    rhs.var(v) =
        (mesh_->rx().array() * dFluxXdr.array() +
         mesh_->sx().array() * dFluxXds.array() +
         mesh_->ry().array() * dFluxYdr.array() +
         mesh_->sy().array() * dFluxYds.array())
            .matrix();
  }

  std::vector<Eigen::MatrixXd> faceFluxDeltas;
  faceFluxDeltas.reserve(numVars);
  for (int v = 0; v < numVars; ++v) {
    faceFluxDeltas.emplace_back(Eigen::MatrixXd::Zero(faceRows, K));
  }

  const auto addDivergenceDelta =
      [&](int element, int localFace, int localNode, int volumeNode,
          const Eigen::VectorXd& variables, const Eigen::VectorXd& dWdx,
          const Eigen::VectorXd& dWdy,
          const Eigen::VectorXd& numericalNormalFlux) {
        const int faceRow = localFace * nfp + localNode;
        const Eigen::Vector2d normal(mesh_->faceNormalsX()(faceRow, element),
                                     mesh_->faceNormalsY()(faceRow, element));
        const Eigen::VectorXd interiorNormalFlux =
            diffusion().normalViscousFlux(variables, dWdx, dWdy, normal);
        validateFluxSize(interiorNormalFlux, numVars,
                         "BR1ParabolicOperator2D interior normal flux");
        const double liftScale =
            mesh_->faceJacobians()(faceRow, element) /
            mesh_->jacobians()(volumeNode, element);
        for (int v = 0; v < numVars; ++v) {
          faceFluxDeltas[v](faceRow, element) =
              (numericalNormalFlux(v) - interiorNormalFlux(v)) * liftScale;
        }
      };

  for (int interfaceIndex = 0;
       interfaceIndex < static_cast<int>(meshCache_.interfaces.size());
       ++interfaceIndex) {
    const InterfaceCache2D& interfaceCache = meshCache_.interfaces[interfaceIndex];
    const int primaryElement = interfaceCache.primaryElement;
    const int secondaryElement = interfaceCache.secondaryElement;
    const int primaryFace = interfaceCache.primaryLocalFace;
    const int secondaryFace = interfaceCache.secondaryLocalFace;

    for (int localNode = 0; localNode < nfp; ++localNode) {
      const int primaryFaceRow = primaryFace * nfp + localNode;
      const int primaryNode = faceNodeIndices(primaryFace, localNode);
      const int secondaryLocalNode =
          interfaceCache.matchedSecondaryNode(localNode);
      const int secondaryNode = faceNodeIndices(secondaryFace, secondaryLocalNode);

      const Eigen::VectorXd primaryVariables =
          fieldAtNode(gradientVariables, primaryNode, primaryElement);
      const Eigen::VectorXd secondaryVariables =
          fieldAtNode(gradientVariables, secondaryNode, secondaryElement);
      const Eigen::VectorXd primaryDwdx =
          fieldAtNode(gradient.dWdx(), primaryNode, primaryElement);
      const Eigen::VectorXd primaryDwdy =
          fieldAtNode(gradient.dWdy(), primaryNode, primaryElement);
      const Eigen::VectorXd secondaryDwdx =
          fieldAtNode(gradient.dWdx(), secondaryNode, secondaryElement);
      const Eigen::VectorXd secondaryDwdy =
          fieldAtNode(gradient.dWdy(), secondaryNode, secondaryElement);

      const Eigen::Vector2d primaryNormal(
          mesh_->faceNormalsX()(primaryFaceRow, primaryElement),
          mesh_->faceNormalsY()(primaryFaceRow, primaryElement));
      const Eigen::VectorXd primaryNormalFlux =
          diffusion().normalViscousFlux(primaryVariables, primaryDwdx,
                                        primaryDwdy, primaryNormal);
      const Eigen::VectorXd secondaryNormalFluxInPrimaryDirection =
          diffusion().normalViscousFlux(secondaryVariables, secondaryDwdx,
                                        secondaryDwdy, primaryNormal);
      const Eigen::VectorXd interfaceFlux =
          0.5 * (primaryNormalFlux + secondaryNormalFluxInPrimaryDirection);
      validateFluxSize(interfaceFlux, numVars,
                       "BR1ParabolicOperator2D interface flux");

      addDivergenceDelta(primaryElement, primaryFace, localNode, primaryNode,
                         primaryVariables, primaryDwdx, primaryDwdy,
                         interfaceFlux);
      addDivergenceDelta(secondaryElement, secondaryFace, secondaryLocalNode,
                         secondaryNode, secondaryVariables, secondaryDwdx,
                         secondaryDwdy, -interfaceFlux);
    }
  }

  for (int boundaryIndex = 0;
       boundaryIndex < static_cast<int>(meshCache_.boundaryFaces.size());
       ++boundaryIndex) {
    const BoundaryFaceCache2D& boundaryCache =
        meshCache_.boundaryFaces[boundaryIndex];
    const int element = boundaryCache.element;
    const int localFace = boundaryCache.localFace;
    for (int localNode = 0; localNode < nfp; ++localNode) {
      const int volumeNode = faceNodeIndices(localFace, localNode);
      const Eigen::VectorXd variables =
          fieldAtNode(gradientVariables, volumeNode, element);
      const Eigen::VectorXd dWdx =
          fieldAtNode(gradient.dWdx(), volumeNode, element);
      const Eigen::VectorXd dWdy =
          fieldAtNode(gradient.dWdy(), volumeNode, element);
      const ParabolicFaceGeometry2D geometry =
          boundaryFaceGeometry(boundaryCache, localNode);
      const Eigen::VectorXd boundaryFlux =
          parabolicBoundary().normalViscousFlux(
              diffusion(), geometry, variables, dWdx, dWdy, time);
      validateFluxSize(boundaryFlux, numVars,
                       "BR1ParabolicOperator2D boundary flux");

      addDivergenceDelta(element, localFace, localNode, volumeNode, variables,
                         dWdx, dWdy, boundaryFlux);
    }
  }

  for (int v = 0; v < numVars; ++v) {
    rhs.var(v) += LIFT * faceFluxDeltas[v];
  }

  return rhs;
}

Field2D BR1ParabolicOperator2D::computeParabolicRHSWithMPIInterfaceFaces(
    const Field2D& conservativeState, const StaticLocalMesh2D& localMesh,
    MPI_Comm communicator) const {
  return computeParabolicRHSWithMPIInterfaceFaces(conservativeState, 0.0,
                                                  localMesh, communicator);
}

Field2D BR1ParabolicOperator2D::computeParabolicRHSWithMPIInterfaceFaces(
    const Field2D& conservativeState, double time,
    const StaticLocalMesh2D& localMesh, MPI_Comm communicator) const {
  const MPIInterfaceExchangeCache2D exchangeCache(localMesh, reference_,
                                                  communicator);
  return computeParabolicRHSWithMPIInterfaceFaces(conservativeState, time,
                                                  localMesh, exchangeCache);
}

Field2D BR1ParabolicOperator2D::computeParabolicRHSWithMPIInterfaceFaces(
    const Field2D& conservativeState, const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  return computeParabolicRHSWithMPIInterfaceFaces(conservativeState, 0.0,
                                                  localMesh, exchangeCache);
}

Field2D BR1ParabolicOperator2D::computeParabolicRHSWithMPIInterfaceFaces(
    const Field2D& conservativeState, double time,
    const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  validateConservativeField(conservativeState);
  if (localMesh.numLocalElements() != numElements()) {
    throw std::invalid_argument(
        "BR1ParabolicOperator2D MPI parabolic RHS local mesh element count mismatch.");
  }

  const Field2D gradientVariables =
      computeGradientVariables(conservativeState);
  const ParabolicGradient2D gradient =
      computeGradientFromVariablesWithMPIInterfaceFaces(
          gradientVariables, time, localMesh, exchangeCache);

  const std::vector<Eigen::MatrixXd> ghostFaceVariables =
      exchangeMPIInterfaceFaceField2D(gradientVariables, exchangeCache);
  const std::vector<Eigen::MatrixXd> ghostFaceDwdx =
      exchangeMPIInterfaceFaceField2D(gradient.dWdx(), exchangeCache);
  const std::vector<Eigen::MatrixXd> ghostFaceDwdy =
      exchangeMPIInterfaceFaceField2D(gradient.dWdy(), exchangeCache);
  if (ghostFaceVariables.size() != localMesh.mpiInterfaceFaces().size() ||
      ghostFaceDwdx.size() != localMesh.mpiInterfaceFaces().size() ||
      ghostFaceDwdy.size() != localMesh.mpiInterfaceFaces().size()) {
    throw std::invalid_argument(
        "BR1ParabolicOperator2D MPI parabolic RHS ghost face count mismatch.");
  }

  const int numVars = numVariables();
  const int numGradientVars = numGradientVariables();
  const int np = numNodesPerElement();
  const int nfp = numFaceNodes();
  const int K = numElements();
  const int faceRows = OrthonormalLegendre2D::kNumFaces * nfp;

  const Eigen::MatrixXd& Dr = reference_.differentiationMatrixR();
  const Eigen::MatrixXd& Ds = reference_.differentiationMatrixS();
  const Eigen::MatrixXd& LIFT = reference_.liftMatrix();
  const Eigen::MatrixXi& faceNodeIndices = reference_.faceNodeIndices();

  std::vector<Eigen::MatrixXd> fluxXValues;
  std::vector<Eigen::MatrixXd> fluxYValues;
  fluxXValues.reserve(numVars);
  fluxYValues.reserve(numVars);
  for (int v = 0; v < numVars; ++v) {
    fluxXValues.emplace_back(np, K);
    fluxYValues.emplace_back(np, K);
  }

  for (int element = 0; element < K; ++element) {
    for (int node = 0; node < np; ++node) {
      const Eigen::VectorXd variables =
          fieldAtNode(gradientVariables, node, element);
      const Eigen::VectorXd dWdx = fieldAtNode(gradient.dWdx(), node, element);
      const Eigen::VectorXd dWdy = fieldAtNode(gradient.dWdy(), node, element);
      const Eigen::VectorXd fluxX =
          diffusion().viscousFluxX(variables, dWdx, dWdy);
      const Eigen::VectorXd fluxY =
          diffusion().viscousFluxY(variables, dWdx, dWdy);
      validateFluxSize(
          fluxX, numVars,
          "BR1ParabolicOperator2D::computeParabolicRHSWithMPIInterfaceFaces fluxX");
      validateFluxSize(
          fluxY, numVars,
          "BR1ParabolicOperator2D::computeParabolicRHSWithMPIInterfaceFaces fluxY");
      for (int v = 0; v < numVars; ++v) {
        fluxXValues[v](node, element) = fluxX(v);
        fluxYValues[v](node, element) = fluxY(v);
      }
    }
  }

  Field2D rhs(numVars, np, K);
  for (int v = 0; v < numVars; ++v) {
    const Eigen::MatrixXd dFluxXdr = Dr * fluxXValues[v];
    const Eigen::MatrixXd dFluxXds = Ds * fluxXValues[v];
    const Eigen::MatrixXd dFluxYdr = Dr * fluxYValues[v];
    const Eigen::MatrixXd dFluxYds = Ds * fluxYValues[v];
    rhs.var(v) =
        (mesh_->rx().array() * dFluxXdr.array() +
         mesh_->sx().array() * dFluxXds.array() +
         mesh_->ry().array() * dFluxYdr.array() +
         mesh_->sy().array() * dFluxYds.array())
            .matrix();
  }

  std::vector<Eigen::MatrixXd> faceFluxDeltas;
  faceFluxDeltas.reserve(numVars);
  for (int v = 0; v < numVars; ++v) {
    faceFluxDeltas.emplace_back(Eigen::MatrixXd::Zero(faceRows, K));
  }

  const auto addDivergenceDelta =
      [&](int element, int localFace, int localNode, int volumeNode,
          const Eigen::VectorXd& variables, const Eigen::VectorXd& dWdx,
          const Eigen::VectorXd& dWdy,
          const Eigen::VectorXd& numericalNormalFlux) {
        const int faceRow = localFace * nfp + localNode;
        const Eigen::Vector2d normal(mesh_->faceNormalsX()(faceRow, element),
                                     mesh_->faceNormalsY()(faceRow, element));
        const Eigen::VectorXd interiorNormalFlux =
            diffusion().normalViscousFlux(variables, dWdx, dWdy, normal);
        validateFluxSize(interiorNormalFlux, numVars,
                         "BR1ParabolicOperator2D MPI interior normal flux");
        const double liftScale =
            mesh_->faceJacobians()(faceRow, element) /
            mesh_->jacobians()(volumeNode, element);
        for (int v = 0; v < numVars; ++v) {
          faceFluxDeltas[v](faceRow, element) =
              (numericalNormalFlux(v) - interiorNormalFlux(v)) * liftScale;
        }
      };

  for (int interfaceIndex = 0;
       interfaceIndex < static_cast<int>(meshCache_.interfaces.size());
       ++interfaceIndex) {
    const InterfaceCache2D& interfaceCache =
        meshCache_.interfaces[interfaceIndex];
    const int primaryElement = interfaceCache.primaryElement;
    const int secondaryElement = interfaceCache.secondaryElement;
    const int primaryFace = interfaceCache.primaryLocalFace;
    const int secondaryFace = interfaceCache.secondaryLocalFace;

    for (int localNode = 0; localNode < nfp; ++localNode) {
      const int primaryFaceRow = primaryFace * nfp + localNode;
      const int primaryNode = faceNodeIndices(primaryFace, localNode);
      const int secondaryLocalNode =
          interfaceCache.matchedSecondaryNode(localNode);
      const int secondaryNode =
          faceNodeIndices(secondaryFace, secondaryLocalNode);

      const Eigen::VectorXd primaryVariables =
          fieldAtNode(gradientVariables, primaryNode, primaryElement);
      const Eigen::VectorXd secondaryVariables =
          fieldAtNode(gradientVariables, secondaryNode, secondaryElement);
      const Eigen::VectorXd primaryDwdx =
          fieldAtNode(gradient.dWdx(), primaryNode, primaryElement);
      const Eigen::VectorXd primaryDwdy =
          fieldAtNode(gradient.dWdy(), primaryNode, primaryElement);
      const Eigen::VectorXd secondaryDwdx =
          fieldAtNode(gradient.dWdx(), secondaryNode, secondaryElement);
      const Eigen::VectorXd secondaryDwdy =
          fieldAtNode(gradient.dWdy(), secondaryNode, secondaryElement);

      const Eigen::Vector2d primaryNormal(
          mesh_->faceNormalsX()(primaryFaceRow, primaryElement),
          mesh_->faceNormalsY()(primaryFaceRow, primaryElement));
      const Eigen::VectorXd primaryNormalFlux =
          diffusion().normalViscousFlux(primaryVariables, primaryDwdx,
                                        primaryDwdy, primaryNormal);
      const Eigen::VectorXd secondaryNormalFluxInPrimaryDirection =
          diffusion().normalViscousFlux(secondaryVariables, secondaryDwdx,
                                        secondaryDwdy, primaryNormal);
      const Eigen::VectorXd interfaceFlux =
          0.5 * (primaryNormalFlux + secondaryNormalFluxInPrimaryDirection);
      validateFluxSize(interfaceFlux, numVars,
                       "BR1ParabolicOperator2D MPI local interface flux");

      addDivergenceDelta(primaryElement, primaryFace, localNode, primaryNode,
                         primaryVariables, primaryDwdx, primaryDwdy,
                         interfaceFlux);
      addDivergenceDelta(secondaryElement, secondaryFace, secondaryLocalNode,
                         secondaryNode, secondaryVariables, secondaryDwdx,
                         secondaryDwdy, -interfaceFlux);
    }
  }

  for (int boundaryIndex = 0;
       boundaryIndex < static_cast<int>(meshCache_.boundaryFaces.size());
       ++boundaryIndex) {
    const BoundaryFaceCache2D& boundaryCache =
        meshCache_.boundaryFaces[boundaryIndex];
    if (isMPIBoundaryName(boundaryCache.boundaryName)) {
      continue;
    }
    const int element = boundaryCache.element;
    const int localFace = boundaryCache.localFace;
    for (int localNode = 0; localNode < nfp; ++localNode) {
      const int volumeNode = faceNodeIndices(localFace, localNode);
      const Eigen::VectorXd variables =
          fieldAtNode(gradientVariables, volumeNode, element);
      const Eigen::VectorXd dWdx =
          fieldAtNode(gradient.dWdx(), volumeNode, element);
      const Eigen::VectorXd dWdy =
          fieldAtNode(gradient.dWdy(), volumeNode, element);
      const ParabolicFaceGeometry2D geometry =
          boundaryFaceGeometry(boundaryCache, localNode);
      const Eigen::VectorXd boundaryFlux =
          parabolicBoundary().normalViscousFlux(
              diffusion(), geometry, variables, dWdx, dWdy, time);
      validateFluxSize(boundaryFlux, numVars,
                       "BR1ParabolicOperator2D MPI boundary flux");

      addDivergenceDelta(element, localFace, localNode, volumeNode, variables,
                         dWdx, dWdy, boundaryFlux);
    }
  }

  for (int interfaceIndex = 0;
       interfaceIndex < static_cast<int>(localMesh.mpiInterfaceFaces().size());
       ++interfaceIndex) {
    const StaticMeshMPIInterfaceFace2D& interfaceFace =
        localMesh.mpiInterfaceFaces()[interfaceIndex];
    const Eigen::MatrixXd& ghostVariables =
        ghostFaceVariables[interfaceIndex];
    const Eigen::MatrixXd& ghostDwdx = ghostFaceDwdx[interfaceIndex];
    const Eigen::MatrixXd& ghostDwdy = ghostFaceDwdy[interfaceIndex];
    if (ghostVariables.rows() != nfp ||
        ghostDwdx.rows() != nfp ||
        ghostDwdy.rows() != nfp ||
        ghostVariables.cols() != numGradientVars ||
        ghostDwdx.cols() != numGradientVars ||
        ghostDwdy.cols() != numGradientVars) {
      throw std::invalid_argument(
          "BR1ParabolicOperator2D MPI parabolic RHS ghost face shape mismatch.");
    }

    const int element = interfaceFace.localElement;
    const int localFace = interfaceFace.localFaceInElement;
    for (int localNode = 0; localNode < nfp; ++localNode) {
      const int faceRow = localFace * nfp + localNode;
      const int volumeNode = faceNodeIndices(localFace, localNode);
      const Eigen::VectorXd variables =
          fieldAtNode(gradientVariables, volumeNode, element);
      const Eigen::VectorXd dWdx =
          fieldAtNode(gradient.dWdx(), volumeNode, element);
      const Eigen::VectorXd dWdy =
          fieldAtNode(gradient.dWdy(), volumeNode, element);
      const Eigen::VectorXd neighborVariables =
          matrixRow(ghostVariables, localNode);
      const Eigen::VectorXd neighborDwdx =
          matrixRow(ghostDwdx, localNode);
      const Eigen::VectorXd neighborDwdy =
          matrixRow(ghostDwdy, localNode);

      const Eigen::Vector2d normal(mesh_->faceNormalsX()(faceRow, element),
                                   mesh_->faceNormalsY()(faceRow, element));
      const Eigen::VectorXd interiorNormalFlux =
          diffusion().normalViscousFlux(variables, dWdx, dWdy, normal);
      const Eigen::VectorXd neighborNormalFlux =
          diffusion().normalViscousFlux(neighborVariables, neighborDwdx,
                                        neighborDwdy, normal);
      const Eigen::VectorXd interfaceFlux =
          0.5 * (interiorNormalFlux + neighborNormalFlux);
      validateFluxSize(interfaceFlux, numVars,
                       "BR1ParabolicOperator2D MPI interface flux");

      addDivergenceDelta(element, localFace, localNode, volumeNode, variables,
                         dWdx, dWdy, interfaceFlux);
    }
  }

  for (int v = 0; v < numVars; ++v) {
    rhs.var(v) += LIFT * faceFluxDeltas[v];
  }

  return rhs;
}

}  // namespace dgsem
