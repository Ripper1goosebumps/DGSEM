#include "dgsem/operators/2d/spatial_operator_2d.hpp"

#include "dgsem/utils/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace dgsem {
namespace {

int structuredElementIndex(int i, int j, int numElementsX) {
  return j * numElementsX + i;
}

Eigen::VectorXd stateAtNode(const Field2D& field, int node, int element) {
  Eigen::VectorXd state = Eigen::VectorXd::Zero(field.numVars());
  for (int v = 0; v < field.numVars(); ++v) {
    state(v) = field.var(v)(node, element);
  }
  return state;
}

}  // namespace

DGSpatialOperator2D::DGSpatialOperator2D(
    OrthonormalLegendre2D reference, std::shared_ptr<Mesh2D> mesh,
    std::shared_ptr<HyperbolicEquation2D> hyperbolicEquation,
    std::shared_ptr<HyperbolicNumericalFlux2D> numericalFlux,
    std::shared_ptr<HyperbolicBoundaryCondition2D> hyperbolicBoundary,
    std::shared_ptr<VolumeIntegral2D> volumeIntegral)
    : reference_(std::move(reference)),
      mesh_(std::move(mesh)),
      hyperbolicEquation_(std::move(hyperbolicEquation)),
      numericalFlux_(std::move(numericalFlux)),
      hyperbolicBoundary_(std::move(hyperbolicBoundary)),
      volumeIntegral_(std::move(volumeIntegral)) {
  if (!mesh_) {
    throw std::invalid_argument("DGSpatialOperator2D requires a non-null mesh.");
  }
  if (!hyperbolicEquation_) {
    throw std::invalid_argument(
        "DGSpatialOperator2D requires a non-null hyperbolic equation.");
  }
  if (!numericalFlux_) {
    throw std::invalid_argument(
        "DGSpatialOperator2D requires a non-null numerical flux.");
  }
  if (!hyperbolicBoundary_) {
    throw std::invalid_argument(
        "DGSpatialOperator2D requires a non-null hyperbolic boundary.");
  }
  if (!volumeIntegral_) {
    throw std::invalid_argument(
        "DGSpatialOperator2D requires a non-null volume integral.");
  }
  if (mesh_->numNodesPerElement() != reference_.numNodes()) {
    throw std::invalid_argument(
        "DGSpatialOperator2D mesh/reference mismatch in nodes per element.");
  }
  if (mesh_->numFaceNodes() != reference_.numFaceNodes()) {
    throw std::invalid_argument(
        "DGSpatialOperator2D mesh/reference mismatch in face nodes.");
  }

  meshCache_ = buildMeshComputationCache2D(mesh_->topology());
  hyperbolicBoundary_->validateForEquation(equation());
}

Field2D DGSpatialOperator2D::sample(
    const std::function<Eigen::VectorXd(double, double)>& initializer) const {
  Field2D U(numVariables(), numNodesPerElement(), numElements());

  for (int e = 0; e < numElements(); ++e) {
    for (int i = 0; i < numNodesPerElement(); ++i) {
      const Eigen::VectorXd state =
          initializer(physicalNodesX()(i, e), physicalNodesY()(i, e));
      if (state.size() != numVariables()) {
        throw std::invalid_argument(
            "Initializer state size mismatch with DGSpatialOperator2D numVariables().");
      }
      for (int v = 0; v < numVariables(); ++v) {
        U.var(v)(i, e) = state(v);
      }
    }
  }

  return U;
}

Field2D DGSpatialOperator2D::sampleScalar(
    const std::function<double(double, double)>& initializer) const {
  if (numVariables() != 1) {
    throw std::logic_error(
        "DGSpatialOperator2D::sampleScalar can only be used for scalar states.");
  }

  return sample([&](double x, double y) {
    Eigen::VectorXd state(1);
    state(0) = initializer(x, y);
    return state;
  });
}

void DGSpatialOperator2D::validateField(const Field2D& U) const {
  if (U.numVars() != numVariables() ||
      U.numNodesPerElement() != numNodesPerElement() ||
      U.numElements() != numElements()) {
    throw std::invalid_argument(
        "Field2D shape mismatch: expected [numVars, Np, K] from operator config.");
  }
}

std::pair<int, int> DGSpatialOperator2D::periodicNeighborFace(int element,
                                                              int localFace) const {
  const auto* structuredMesh = dynamic_cast<const CartesianQuadMesh2D*>(mesh_.get());
  if (!structuredMesh) {
    throw std::logic_error(
        "Periodic boundary pairing currently requires CartesianQuadMesh2D.");
  }

  const int numElementsX = structuredMesh->numElementsX();
  const int numElementsY = structuredMesh->numElementsY();
  const int ex = element % numElementsX;
  const int ey = element / numElementsX;

  switch (localFace) {
    case OrthonormalLegendre2D::kLeftFace:
      return {structuredElementIndex(numElementsX - 1, ey, numElementsX),
              OrthonormalLegendre2D::kRightFace};
    case OrthonormalLegendre2D::kRightFace:
      return {structuredElementIndex(0, ey, numElementsX),
              OrthonormalLegendre2D::kLeftFace};
    case OrthonormalLegendre2D::kBottomFace:
      return {structuredElementIndex(ex, numElementsY - 1, numElementsX),
              OrthonormalLegendre2D::kTopFace};
    case OrthonormalLegendre2D::kTopFace:
      return {structuredElementIndex(ex, 0, numElementsX),
              OrthonormalLegendre2D::kBottomFace};
    default:
      throw std::out_of_range("Unknown localFace in periodicNeighborFace.");
  }
}

HyperbolicFaceGeometry2D DGSpatialOperator2D::boundaryFaceGeometry(int element, int localFace,
                                                                   int localNode) const {
  const int faceRow = localFace * numFaceNodes() + localNode;
  HyperbolicFaceGeometry2D geometry;
  geometry.boundaryTag =
      static_cast<Mesh2D::BoundaryTag>(mesh_->boundaryTags()(localFace, element));
  geometry.element = element;
  geometry.localFace = localFace;
  geometry.localNode = localNode;
  geometry.coordinate =
      Eigen::Vector2d(mesh_->faceNodeX()(faceRow, element), mesh_->faceNodeY()(faceRow, element));
  geometry.outwardNormal = Eigen::Vector2d(mesh_->faceNormalsX()(faceRow, element),
                                           mesh_->faceNormalsY()(faceRow, element));
  geometry.surfaceJacobian = mesh_->faceJacobians()(faceRow, element);
  return geometry;
}

double DGSpatialOperator2D::estimateHyperbolicDt(const Field2D& state,
                                                 double cfl) const {
  validateField(state);
  if (cfl <= 0.0) {
    throw std::invalid_argument("estimateHyperbolicDt requires cfl > 0.");
  }

  const double spectralScale = static_cast<double>(2 * reference_.degree() + 1);
  double maxTransportScale = 0.0;

#ifdef DGSEM_USE_OPENMP
#pragma omp parallel for schedule(static) reduction(max : maxTransportScale)
#endif
  for (int e = 0; e < numElements(); ++e) {
    for (int i = 0; i < numNodesPerElement(); ++i) {
      const Eigen::VectorXd nodalState = stateAtNode(state, i, e);
      const Eigen::Vector2d rDirection(mesh_->rx()(i, e), mesh_->ry()(i, e));
      const Eigen::Vector2d sDirection(mesh_->sx()(i, e), mesh_->sy()(i, e));
      const double waveSpeedR =
          equation().maxWaveSpeed(nodalState, nodalState, rDirection);
      const double waveSpeedS =
          equation().maxWaveSpeed(nodalState, nodalState, sDirection);
      maxTransportScale =
          std::max(maxTransportScale, 0.5 * (waveSpeedR + waveSpeedS));
    }
  }

  if (maxTransportScale == 0.0) {
    return std::numeric_limits<double>::infinity();
  }

  return cfl / (spectralScale * maxTransportScale);
}

Field2D DGSpatialOperator2D::computeHyperbolicRHS(const Field2D& U) const {
  return computeHyperbolicRHS(U, 0.0);
}

Field2D DGSpatialOperator2D::computeHyperbolicRHS(const Field2D& U,
                                                  double time) const {
  validateField(U);

  const int np = numNodesPerElement();
  const int nfp = numFaceNodes();
  const int K = numElements();
  const int faceRows = OrthonormalLegendre2D::kNumFaces * nfp;

  const Eigen::MatrixXd& LIFT = reference_.liftMatrix();
  const Eigen::MatrixXi& faceNodeIndices = reference_.faceNodeIndices();

  Field2D rhs = volumeIntegral().computeVolumeRHS(reference_, *mesh_, equation(), U);

  std::vector<Eigen::MatrixXd> faceFluxDeltas;
  faceFluxDeltas.reserve(numVariables());
  for (int v = 0; v < numVariables(); ++v) {
    faceFluxDeltas.emplace_back(Eigen::MatrixXd::Zero(faceRows, K));
  }

  const auto addFaceDelta = [&](int element, int localFace, int localNode,
                                int volumeNode, const Eigen::VectorXd& state,
                                const Eigen::VectorXd& numericalFlux) {
    const int faceRow = localFace * nfp + localNode;
    const Eigen::Vector2d normal(mesh_->faceNormalsX()(faceRow, element),
                                 mesh_->faceNormalsY()(faceRow, element));
    const Eigen::VectorXd interiorNormalFlux = equation().normalFlux(state, normal);
    const double liftScale =
        mesh_->faceJacobians()(faceRow, element) / mesh_->jacobians()(volumeNode, element);
    for (int v = 0; v < numVariables(); ++v) {
      faceFluxDeltas[v](faceRow, element) =
          (numericalFlux(v) - interiorNormalFlux(v)) * liftScale;
    }
  };

  DGSEM_OMP_PARALLEL_FOR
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
      const int secondaryLocalNode = interfaceCache.matchedSecondaryNode(localNode);
      const int secondaryNode = faceNodeIndices(secondaryFace, secondaryLocalNode);

      const Eigen::VectorXd primaryState = stateAtNode(U, primaryNode, primaryElement);
      const Eigen::VectorXd secondaryState = stateAtNode(U, secondaryNode, secondaryElement);
      const Eigen::Vector2d primaryNormal(mesh_->faceNormalsX()(primaryFaceRow, primaryElement),
                                          mesh_->faceNormalsY()(primaryFaceRow, primaryElement));
      const Eigen::VectorXd interfaceFlux =
          numericalFlux().evaluate(equation(), primaryState, secondaryState, primaryNormal);

      addFaceDelta(primaryElement, primaryFace, localNode, primaryNode, primaryState,
                   interfaceFlux);
      addFaceDelta(secondaryElement, secondaryFace, secondaryLocalNode, secondaryNode,
                   secondaryState, -interfaceFlux);
    }
  }

  DGSEM_OMP_PARALLEL_FOR
  for (int boundaryIndex = 0;
       boundaryIndex < static_cast<int>(meshCache_.boundaryFaces.size());
       ++boundaryIndex) {
    const BoundaryFaceCache2D& boundaryCache = meshCache_.boundaryFaces[boundaryIndex];
    const int element = boundaryCache.element;
    const int localFace = boundaryCache.localFace;

    for (int localNode = 0; localNode < nfp; ++localNode) {
      const int faceRow = localFace * nfp + localNode;
      const int interiorNode = faceNodeIndices(localFace, localNode);
      const Eigen::VectorXd minusState = stateAtNode(U, interiorNode, element);
      Eigen::VectorXd plusState = Eigen::VectorXd::Zero(numVariables());

      if (hyperbolicBoundary().isPeriodic()) {
        const auto [neighborElement, neighborFace] =
            periodicNeighborFace(element, localFace);
        const int exteriorNode = faceNodeIndices(neighborFace, localNode);
        plusState = stateAtNode(U, exteriorNode, neighborElement);
      } else {
        plusState = hyperbolicBoundary().exteriorState(
            equation(), boundaryFaceGeometry(element, localFace, localNode), minusState,
            time);
      }

      const Eigen::Vector2d normal(mesh_->faceNormalsX()(faceRow, element),
                                   mesh_->faceNormalsY()(faceRow, element));
      const Eigen::VectorXd faceNumericalFlux =
          numericalFlux().evaluate(equation(), minusState, plusState, normal);

      addFaceDelta(element, localFace, localNode, interiorNode, minusState,
                   faceNumericalFlux);
    }
  }

  for (int v = 0; v < numVariables(); ++v) {
    rhs.var(v) -= LIFT * faceFluxDeltas[v];
  }

  return rhs;
}

}  // namespace dgsem
