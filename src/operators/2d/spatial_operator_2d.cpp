#include "dgsem/operators/2d/spatial_operator_2d.hpp"

#include "dgsem/core/2d/mpi_interface_exchange_2d.hpp"
#include "dgsem/equations/2d/nonconservative_equation_2d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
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

bool isMPIBoundaryName(const std::string& boundaryName) {
  return boundaryName.rfind("mpi_rank_", 0) == 0 ||
         boundaryName.rfind("mpi_periodic_rank_", 0) == 0;
}

}  // namespace

DGSpatialOperator2D::DGSpatialOperator2D(
    OrthonormalLegendre2D reference, std::shared_ptr<Mesh2D> mesh,
    std::shared_ptr<HyperbolicEquation2D> hyperbolicEquation,
    std::shared_ptr<HyperbolicNumericalFlux2D> numericalFlux,
    std::shared_ptr<HyperbolicBoundaryRegistry2D> hyperbolicBoundary,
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

void DGSpatialOperator2D::validateVariableIndex(int variable,
                                                const char* context) const {
  if (variable < 0 || variable >= numVariables()) {
    throw std::out_of_range(std::string(context) +
                            " variable index out of range.");
  }
}

double DGSpatialOperator2D::weightedVariableSquareIntegral(
    const Field2D& field, int variable) const {
  validateField(field);
  validateVariableIndex(variable,
                        "DGSpatialOperator2D::weightedVariableSquareIntegral");

  double integral = 0.0;
  for (int element = 0; element < numElements(); ++element) {
    for (int node = 0; node < numNodesPerElement(); ++node) {
      const double weight =
          reference_.weights()(node) * mesh_->jacobians()(node, element);
      const double value = field.var(variable)(node, element);
      integral += weight * value * value;
    }
  }
  return integral;
}

double DGSpatialOperator2D::domainAreaIntegral() const {
  double area = 0.0;
  for (int element = 0; element < numElements(); ++element) {
    for (int node = 0; node < numNodesPerElement(); ++node) {
      area += reference_.weights()(node) * mesh_->jacobians()(node, element);
    }
  }
  return area;
}

HyperbolicFaceGeometry2D DGSpatialOperator2D::boundaryFaceGeometry(
    const BoundaryFaceCache2D& boundaryCache, int localNode) const {
  const int element = boundaryCache.element;
  const int localFace = boundaryCache.localFace;
  const int faceRow = localFace * numFaceNodes() + localNode;
  HyperbolicFaceGeometry2D geometry;
  geometry.boundaryName = boundaryCache.boundaryName;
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

double DGSpatialOperator2D::estimateGlobalHyperbolicDt(
    const Field2D& state, double cfl, MPI_Comm communicator) const {
  const double localDt = estimateHyperbolicDt(state, cfl);
  return mpiAllReduceMin(localDt, communicator);
}

double DGSpatialOperator2D::variableL2Norm(const Field2D& field,
                                           int variable) const {
  const double integral = weightedVariableSquareIntegral(field, variable);
  const double area = domainAreaIntegral();
  if (area <= 0.0) {
    throw std::runtime_error(
        "DGSpatialOperator2D::variableL2Norm requires positive area.");
  }
  return std::sqrt(integral / area);
}

double DGSpatialOperator2D::globalVariableL2Norm(
    const Field2D& field, int variable, MPI_Comm communicator) const {
  const double localIntegral =
      weightedVariableSquareIntegral(field, variable);
  const double localArea = domainAreaIntegral();
  const double globalIntegral = mpiAllReduceSum(localIntegral, communicator);
  const double globalArea = mpiAllReduceSum(localArea, communicator);
  if (globalArea <= 0.0) {
    throw std::runtime_error(
        "DGSpatialOperator2D::globalVariableL2Norm requires positive global area.");
  }
  return std::sqrt(globalIntegral / globalArea);
}

Field2D DGSpatialOperator2D::computeHyperbolicRHS(const Field2D& U) const {
  return computeHyperbolicRHS(U, 0.0);
}

Field2D DGSpatialOperator2D::computeHyperbolicRHS(const Field2D& U,
                                                  double time) const {
  return computeHyperbolicRHS(U, time, HyperbolicBoundaryAssembly2D::kAll);
}

Field2D DGSpatialOperator2D::computeHyperbolicRHSWithInteriorFaces(
    const Field2D& U) const {
  return computeHyperbolicRHSWithInteriorFaces(U, 0.0);
}

Field2D DGSpatialOperator2D::computeHyperbolicRHSWithInteriorFaces(
    const Field2D& U, double time) const {
  return computeHyperbolicRHS(U, time, HyperbolicBoundaryAssembly2D::kNone);
}

Field2D DGSpatialOperator2D::computeHyperbolicRHSWithMPIInterfaceFaces(
    const Field2D& U, const StaticLocalMesh2D& localMesh,
    MPI_Comm communicator) const {
  return computeHyperbolicRHSWithMPIInterfaceFaces(U, 0.0, localMesh,
                                                   communicator);
}

Field2D DGSpatialOperator2D::computeHyperbolicRHSWithMPIInterfaceFaces(
    const Field2D& U, double time, const StaticLocalMesh2D& localMesh,
    MPI_Comm communicator) const {
  const MPIInterfaceExchangeCache2D exchangeCache(localMesh, reference_,
                                                  communicator);
  return computeHyperbolicRHSWithMPIInterfaceFaces(
      U, time, localMesh, exchangeCache);
}

Field2D DGSpatialOperator2D::computeHyperbolicRHSWithMPIInterfaceFaces(
    const Field2D& U, const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  return computeHyperbolicRHSWithMPIInterfaceFaces(U, 0.0, localMesh,
                                                   exchangeCache);
}

Field2D DGSpatialOperator2D::computeHyperbolicRHSWithMPIInterfaceFaces(
    const Field2D& U, double time, const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  validateField(U);
  if (localMesh.numLocalElements() != numElements()) {
    throw std::invalid_argument(
        "DGSpatialOperator2D MPI RHS local mesh element count mismatch.");
  }

  Field2D rhs = volumeIntegral().computeVolumeRHSWithMPIInterfaceFaces(
      reference_, *mesh_, equation(), U, localMesh, exchangeCache);
  rhs = computeHyperbolicRHSFromVolume(
      U, time, HyperbolicBoundaryAssembly2D::kPhysicalOnly, std::move(rhs));
  const std::vector<Eigen::MatrixXd> ghostFaceStates =
      exchangeMPIInterfaceFaceStates2D(U, exchangeCache);
  if (ghostFaceStates.size() != localMesh.mpiInterfaceFaces().size()) {
    throw std::invalid_argument(
        "DGSpatialOperator2D MPI RHS ghost state count mismatch.");
  }

  const int nfp = numFaceNodes();
  const int K = numElements();
  const int faceRows = OrthonormalLegendre2D::kNumFaces * nfp;
  const Eigen::MatrixXd& LIFT = reference_.liftMatrix();
  const Eigen::MatrixXi& faceNodeIndices = reference_.faceNodeIndices();

  std::vector<Eigen::MatrixXd> faceFluxDeltas;
  faceFluxDeltas.reserve(numVariables());
  for (int v = 0; v < numVariables(); ++v) {
    faceFluxDeltas.emplace_back(Eigen::MatrixXd::Zero(faceRows, K));
  }
  const auto* nonconservativeEquation =
      dynamic_cast<const NonconservativeEquation2D*>(&equation());

  for (int interfaceIndex = 0;
       interfaceIndex < static_cast<int>(localMesh.mpiInterfaceFaces().size());
       ++interfaceIndex) {
    const StaticMeshMPIInterfaceFace2D& interfaceFace =
        localMesh.mpiInterfaceFaces()[interfaceIndex];
    const Eigen::MatrixXd& ghostState = ghostFaceStates[interfaceIndex];
    if (ghostState.rows() != nfp || ghostState.cols() != numVariables()) {
      throw std::invalid_argument(
          "DGSpatialOperator2D MPI RHS ghost state shape mismatch.");
    }

    const int element = interfaceFace.localElement;
    const int localFace = interfaceFace.localFaceInElement;
    for (int localNode = 0; localNode < nfp; ++localNode) {
      const int faceRow = localFace * nfp + localNode;
      const int interiorNode = faceNodeIndices(localFace, localNode);
      const Eigen::VectorXd minusState = stateAtNode(U, interiorNode, element);
      Eigen::VectorXd plusState(numVariables());
      for (int v = 0; v < numVariables(); ++v) {
        plusState(v) = ghostState(localNode, v);
      }

      const Eigen::Vector2d normal(mesh_->faceNormalsX()(faceRow, element),
                                   mesh_->faceNormalsY()(faceRow, element));
      const Eigen::VectorXd interfaceFlux =
          numericalFlux().evaluate(equation(), minusState, plusState, normal);
      const Eigen::VectorXd interiorNormalFlux =
          equation().normalFlux(minusState, normal);
      const double liftScale =
          mesh_->faceJacobians()(faceRow, element) /
          mesh_->jacobians()(interiorNode, element);
      for (int v = 0; v < numVariables(); ++v) {
        faceFluxDeltas[v](faceRow, element) =
            (interfaceFlux(v) - interiorNormalFlux(v)) * liftScale;
      }
      if (nonconservativeEquation != nullptr) {
        const Eigen::VectorXd fluctuation =
            nonconservativeEquation->nonconservativeInterfaceFluctuation(
                minusState, plusState, normal);
        if (fluctuation.size() != numVariables()) {
          throw std::logic_error(
              "Static MPI nonconservative fluctuation size mismatch.");
        }
        for (int v = 0; v < numVariables(); ++v) {
          faceFluxDeltas[v](faceRow, element) +=
              fluctuation(v) * liftScale;
        }
      }
    }
  }

  for (int v = 0; v < numVariables(); ++v) {
    rhs.var(v) -= LIFT * faceFluxDeltas[v];
  }

  return rhs;
}

Field2D DGSpatialOperator2D::computeHyperbolicRHS(
    const Field2D& U, double time,
    HyperbolicBoundaryAssembly2D boundaryAssembly) const {
  validateField(U);

  Field2D rhs = volumeIntegral().computeVolumeRHS(reference_, *mesh_, equation(), U);
  return computeHyperbolicRHSFromVolume(U, time, boundaryAssembly, std::move(rhs));
}

Field2D DGSpatialOperator2D::computeHyperbolicRHSFromVolume(
    const Field2D& U, double time,
    HyperbolicBoundaryAssembly2D boundaryAssembly, Field2D rhs) const {
  validateField(U);
  if (rhs.numVars() != numVariables() ||
      rhs.numNodesPerElement() != numNodesPerElement() ||
      rhs.numElements() != numElements()) {
    throw std::invalid_argument(
        "DGSpatialOperator2D volume RHS shape mismatch.");
  }

  const int nfp = numFaceNodes();
  const int K = numElements();
  const int faceRows = OrthonormalLegendre2D::kNumFaces * nfp;

  const Eigen::MatrixXd& LIFT = reference_.liftMatrix();
  const Eigen::MatrixXi& faceNodeIndices = reference_.faceNodeIndices();

  std::vector<Eigen::MatrixXd> faceFluxDeltas;
  faceFluxDeltas.reserve(numVariables());
  for (int v = 0; v < numVariables(); ++v) {
    faceFluxDeltas.emplace_back(Eigen::MatrixXd::Zero(faceRows, K));
  }
  const auto* nonconservativeEquation =
      dynamic_cast<const NonconservativeEquation2D*>(&equation());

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

  const auto addNonconservativeDelta =
      [&](int element, int localFace, int localNode, int volumeNode,
          const Eigen::VectorXd& interiorState,
          const Eigen::VectorXd& exteriorState) {
        if (nonconservativeEquation == nullptr) {
          return;
        }
        const int faceRow = localFace * nfp + localNode;
        const Eigen::Vector2d normal(
            mesh_->faceNormalsX()(faceRow, element),
            mesh_->faceNormalsY()(faceRow, element));
        const Eigen::VectorXd fluctuation =
            nonconservativeEquation->nonconservativeInterfaceFluctuation(
                interiorState, exteriorState, normal);
        if (fluctuation.size() != numVariables()) {
          throw std::logic_error(
              "Static nonconservative fluctuation size mismatch.");
        }
        const double liftScale =
            mesh_->faceJacobians()(faceRow, element) /
            mesh_->jacobians()(volumeNode, element);
        for (int v = 0; v < numVariables(); ++v) {
          faceFluxDeltas[v](faceRow, element) +=
              fluctuation(v) * liftScale;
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
      addNonconservativeDelta(
          primaryElement, primaryFace, localNode, primaryNode,
          primaryState, secondaryState);
      addNonconservativeDelta(
          secondaryElement, secondaryFace, secondaryLocalNode,
          secondaryNode, secondaryState, primaryState);
    }
  }

  if (boundaryAssembly != HyperbolicBoundaryAssembly2D::kNone) {
    for (int boundaryIndex = 0;
         boundaryIndex < static_cast<int>(meshCache_.boundaryFaces.size());
         ++boundaryIndex) {
      const BoundaryFaceCache2D& boundaryCache =
          meshCache_.boundaryFaces[boundaryIndex];
      if (boundaryAssembly ==
              HyperbolicBoundaryAssembly2D::kPhysicalOnly &&
          isMPIBoundaryName(boundaryCache.boundaryName)) {
        continue;
      }
      const int element = boundaryCache.element;
      const int localFace = boundaryCache.localFace;

      for (int localNode = 0; localNode < nfp; ++localNode) {
        const int interiorNode = faceNodeIndices(localFace, localNode);
        const Eigen::VectorXd minusState = stateAtNode(U, interiorNode, element);
        const HyperbolicFaceGeometry2D faceGeometry =
            boundaryFaceGeometry(boundaryCache, localNode);
        const Eigen::VectorXd faceNumericalFlux =
            hyperbolicBoundary().numericalFlux(
                equation(), numericalFlux(), faceGeometry, minusState, time);

        addFaceDelta(element, localFace, localNode, interiorNode, minusState,
                     faceNumericalFlux);
        if (nonconservativeEquation != nullptr) {
          const Eigen::VectorXd plusState =
              hyperbolicBoundary().exteriorState(
                  equation(), faceGeometry, minusState, time);
          addNonconservativeDelta(
              element, localFace, localNode, interiorNode,
              minusState, plusState);
        }
      }
    }
  }

  for (int v = 0; v < numVariables(); ++v) {
    rhs.var(v) -= LIFT * faceFluxDeltas[v];
  }

  return rhs;
}

}  // namespace dgsem
