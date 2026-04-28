#include "dgsem/operators/2d/spatial_operator_2d.hpp"

#include "dgsem/utils/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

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

  const auto* structuredMesh = dynamic_cast<const CartesianQuadMesh2D*>(mesh_.get());
  if (!structuredMesh) {
    throw std::logic_error(
        "estimateHyperbolicDt currently requires CartesianQuadMesh2D.");
  }

  const double spectralScale = static_cast<double>(2 * reference_.degree() + 1);
  const Eigen::Vector2d normalX = Eigen::Vector2d::UnitX();
  const Eigen::Vector2d normalY = Eigen::Vector2d::UnitY();
  double maxWaveSpeedX = 0.0;
  double maxWaveSpeedY = 0.0;

#ifdef DGSEM_USE_OPENMP
#pragma omp parallel for schedule(static) reduction(max : maxWaveSpeedX, maxWaveSpeedY)
#endif
  for (int e = 0; e < numElements(); ++e) {
    for (int i = 0; i < numNodesPerElement(); ++i) {
      const Eigen::VectorXd nodalState = stateAtNode(state, i, e);
      maxWaveSpeedX =
          std::max(maxWaveSpeedX, equation().maxWaveSpeed(nodalState, nodalState, normalX));
      maxWaveSpeedY =
          std::max(maxWaveSpeedY, equation().maxWaveSpeed(nodalState, nodalState, normalY));
    }
  }

  const double transportScale =
      maxWaveSpeedX / structuredMesh->dx() + maxWaveSpeedY / structuredMesh->dy();
  if (transportScale == 0.0) {
    return std::numeric_limits<double>::infinity();
  }

  return cfl / (spectralScale * transportScale);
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

  for (int v = 0; v < numVariables(); ++v) {
    Eigen::MatrixXd faceFluxDelta = Eigen::MatrixXd::Zero(faceRows, K);
    DGSEM_OMP_PARALLEL_FOR
    for (int e = 0; e < K; ++e) {
      for (int localFace = 0; localFace < OrthonormalLegendre2D::kNumFaces; ++localFace) {
        int neighborElement = mesh_->faceNeighbors()(localFace, e);
        int neighborFace = mesh_->faceNeighborFaces()(localFace, e);
        const bool isBoundaryFace = (neighborElement < 0);

        for (int localNode = 0; localNode < nfp; ++localNode) {
          const int faceRow = localFace * nfp + localNode;
          const int interiorNode = faceNodeIndices(localFace, localNode);
          const Eigen::VectorXd minusState = stateAtNode(U, interiorNode, e);
          Eigen::VectorXd plusState = Eigen::VectorXd::Zero(numVariables());

          if (isBoundaryFace) {
            if (hyperbolicBoundary().isPeriodic()) {
              std::tie(neighborElement, neighborFace) = periodicNeighborFace(e, localFace);
              const int exteriorNode =
                  faceNodeIndices(neighborFace, localNode);
              plusState = stateAtNode(U, exteriorNode, neighborElement);
            } else {
              plusState = hyperbolicBoundary().exteriorState(
                  equation(), boundaryFaceGeometry(e, localFace, localNode), minusState,
                  time);
            }
          } else {
            const int matchedLocalNode =
                mesh_->faceNodeMatching(e, localFace, localNode);
            const int exteriorNode = faceNodeIndices(neighborFace, matchedLocalNode);
            plusState = stateAtNode(U, exteriorNode, neighborElement);
          }

          const Eigen::Vector2d normal(mesh_->faceNormalsX()(faceRow, e),
                                       mesh_->faceNormalsY()(faceRow, e));
          const Eigen::VectorXd interiorNormalFlux = equation().normalFlux(minusState, normal);
          const Eigen::VectorXd faceNumericalFlux =
              numericalFlux().evaluate(equation(), minusState, plusState, normal);
          const double liftScale =
              mesh_->faceJacobians()(faceRow, e) / mesh_->jacobians()(interiorNode, e);

          faceFluxDelta(faceRow, e) =
              (faceNumericalFlux(v) - interiorNormalFlux(v)) * liftScale;
        }
      }
    }

    rhs.var(v) -= LIFT * faceFluxDelta;
  }

  return rhs;
}

}  // namespace dgsem
