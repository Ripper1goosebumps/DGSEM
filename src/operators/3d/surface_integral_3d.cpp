#include "dgsem/operators/3d/surface_integral_3d.hpp"

#include "dgsem/core/3d/static_local_mesh_3d.hpp"
#include "dgsem/core/3d/mpi_interface_exchange_3d.hpp"
#include "dgsem/equations/3d/nonconservative_equation_3d.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>

namespace dgsem {
namespace {

constexpr double kGeometryTolerance = 2.0e-11;
// Independently reconstructed curvilinear metrics on the two sides of a
// conforming face accumulate slightly different roundoff. Keep this check
// strict enough to detect an incorrectly oriented face while allowing
// portable double-precision results from different compiler FP models.
constexpr double kInterfaceGeometryTolerance = 2.0e-9;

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
    throw std::invalid_argument(std::string("SurfaceIntegral3D ") + name +
                                " shape mismatch.");
  }
}

void validateFieldShape(const Field3D& field, int numVars, int numNodes,
                        int numElements, const char* name) {
  if (field.numVars() != numVars ||
      field.numNodesPerElement() != numNodes ||
      field.numElements() != numElements) {
    throw std::invalid_argument(std::string("SurfaceIntegral3D ") + name +
                                " shape mismatch.");
  }
}

void validateInputs(const OrthonormalLegendre3D& reference,
                    const Mesh3D& mesh,
                    const HyperbolicEquation3D& equation,
                    const Field3D& state, const Field3D& rhs) {
  const int numNodes = reference.numNodes();
  const int numFaceNodes = reference.numFaceNodes();
  const int numElements = mesh.numElements();
  const int numFaceRows = OrthonormalLegendre3D::kNumFaces * numFaceNodes;
  if (mesh.numNodesPerElement() != numNodes ||
      mesh.numFaceNodes() != numFaceNodes ||
      mesh.numFacesPerElement() != OrthonormalLegendre3D::kNumFaces) {
    throw std::invalid_argument(
        "SurfaceIntegral3D reference and mesh dimensions do not match.");
  }
  validateFieldShape(state, equation.numVars(), numNodes, numElements,
                     "state");
  validateFieldShape(rhs, equation.numVars(), numNodes, numElements, "RHS");
  validateMatrixShape(mesh.jacobians(), numNodes, numElements, "Jacobian");
  validateMatrixShape(mesh.faceNodeX(), numFaceRows, numElements,
                      "face x-coordinate");
  validateMatrixShape(mesh.faceNodeY(), numFaceRows, numElements,
                      "face y-coordinate");
  validateMatrixShape(mesh.faceNodeZ(), numFaceRows, numElements,
                      "face z-coordinate");
  validateMatrixShape(mesh.faceNormalsX(), numFaceRows, numElements,
                      "face normal x");
  validateMatrixShape(mesh.faceNormalsY(), numFaceRows, numElements,
                      "face normal y");
  validateMatrixShape(mesh.faceNormalsZ(), numFaceRows, numElements,
                      "face normal z");
  validateMatrixShape(mesh.faceJacobians(), numFaceRows, numElements,
                      "face Jacobian");
  validateMatrixShape(mesh.faceScaledNormalsX(), numFaceRows, numElements,
                      "scaled face normal x");
  validateMatrixShape(mesh.faceScaledNormalsY(), numFaceRows, numElements,
                      "scaled face normal y");
  validateMatrixShape(mesh.faceScaledNormalsZ(), numFaceRows, numElements,
                      "scaled face normal z");
}

void validateElementFace(const Mesh3D& mesh, int element, int localFace,
                         const char* context) {
  if (element < 0 || element >= mesh.numElements()) {
    throw std::out_of_range(std::string(context) +
                            ": element index out of range.");
  }
  if (localFace < 0 ||
      localFace >= OrthonormalLegendre3D::kNumFaces) {
    throw std::out_of_range(std::string(context) +
                            ": local face index out of range.");
  }
}

void validateFlux(const Eigen::VectorXd& flux, int numVars,
                  const char* context) {
  if (flux.size() != numVars || !flux.allFinite()) {
    throw std::logic_error(std::string(context) +
                           " returned an invalid numerical flux.");
  }
}

Eigen::Vector3d coordinateAt(const Mesh3D& mesh, int faceRow, int element) {
  const Eigen::Vector3d coordinate(mesh.faceNodeX()(faceRow, element),
                                   mesh.faceNodeY()(faceRow, element),
                                   mesh.faceNodeZ()(faceRow, element));
  if (!coordinate.allFinite()) {
    throw std::invalid_argument(
        "SurfaceIntegral3D requires finite face coordinates.");
  }
  return coordinate;
}

Eigen::Vector3d normalAt(const Mesh3D& mesh, int faceRow, int element) {
  const Eigen::Vector3d normal(mesh.faceNormalsX()(faceRow, element),
                               mesh.faceNormalsY()(faceRow, element),
                               mesh.faceNormalsZ()(faceRow, element));
  if (!normal.allFinite() ||
      std::abs(normal.norm() - 1.0) > kGeometryTolerance) {
    throw std::invalid_argument(
        "SurfaceIntegral3D requires finite unit face normals.");
  }
  return normal;
}

double surfaceJacobianAt(const Mesh3D& mesh, int faceRow, int element);
double scaledTolerance(double firstScale, double secondScale);

Eigen::Vector3d scaledNormalAt(const Mesh3D& mesh, int faceRow,
                               int element) {
  const Eigen::Vector3d scaledNormal(
      mesh.faceScaledNormalsX()(faceRow, element),
      mesh.faceScaledNormalsY()(faceRow, element),
      mesh.faceScaledNormalsZ()(faceRow, element));
  const double surfaceJacobian = scaledNormal.norm();
  if (!scaledNormal.allFinite() || !std::isfinite(surfaceJacobian) ||
      !(surfaceJacobian > 0.0)) {
    throw std::invalid_argument(
        "SurfaceIntegral3D requires finite nonzero scaled face normals.");
  }
  const Eigen::Vector3d storedNormal = normalAt(mesh, faceRow, element);
  if ((storedNormal - scaledNormal / surfaceJacobian).norm() >
      kGeometryTolerance) {
    throw std::invalid_argument(
        "SurfaceIntegral3D neighboring face normals are not opposite or "
        "are inconsistent with scaled face metrics.");
  }
  const double storedSurfaceJacobian =
      surfaceJacobianAt(mesh, faceRow, element);
  if (std::abs(storedSurfaceJacobian - surfaceJacobian) >
      scaledTolerance(storedSurfaceJacobian, surfaceJacobian)) {
    throw std::invalid_argument(
        "SurfaceIntegral3D neighboring surface Jacobians do not match the "
        "scaled face metrics.");
  }
  return scaledNormal;
}

double surfaceJacobianAt(const Mesh3D& mesh, int faceRow, int element) {
  const double surfaceJacobian = mesh.faceJacobians()(faceRow, element);
  if (!std::isfinite(surfaceJacobian) || !(surfaceJacobian > 0.0)) {
    throw std::invalid_argument(
        "SurfaceIntegral3D requires positive finite surface Jacobians.");
  }
  return surfaceJacobian;
}

double volumeJacobianAt(const Mesh3D& mesh, int node, int element) {
  const double jacobian = mesh.jacobians()(node, element);
  if (!std::isfinite(jacobian) || !(jacobian > 0.0)) {
    throw std::invalid_argument(
        "SurfaceIntegral3D requires positive finite volume Jacobians.");
  }
  return jacobian;
}

double scaledTolerance(double firstScale, double secondScale = 0.0) {
  return kGeometryTolerance *
         std::max({1.0, std::abs(firstScale), std::abs(secondScale)});
}

bool isMPIBoundaryName(const std::string& boundaryName) {
  return boundaryName.rfind("mpi_rank_", 0) == 0 ||
         boundaryName.rfind("mpi_periodic_rank_", 0) == 0;
}

void validateInterfaceGeometry(const Eigen::Vector3d& primaryCoordinate,
                               const Eigen::Vector3d& secondaryCoordinate,
                               const Eigen::Vector3d& translation,
                               const Eigen::Vector3d& primaryScaledNormal,
                               const Eigen::Vector3d& secondaryScaledNormal) {
  if (!translation.allFinite()) {
    throw std::invalid_argument(
        "SurfaceIntegral3D interface translation must be finite.");
  }
  const double coordinateScale =
      std::max(primaryCoordinate.norm(), secondaryCoordinate.norm());
  if ((secondaryCoordinate - primaryCoordinate - translation).norm() >
      scaledTolerance(coordinateScale, translation.norm())) {
    throw std::invalid_argument(
        "SurfaceIntegral3D neighboring face coordinates do not match.");
  }
  const double scale = std::max(
      {1.0, primaryScaledNormal.norm(), secondaryScaledNormal.norm()});
  const double normalMismatch =
      (primaryScaledNormal + secondaryScaledNormal).norm();
  if (normalMismatch > kInterfaceGeometryTolerance * scale) {
    std::ostringstream message;
    message << "SurfaceIntegral3D neighboring face normals are not "
               "opposite (mismatch="
            << normalMismatch << ", tolerance="
            << kInterfaceGeometryTolerance * scale << ", primary=["
            << primaryScaledNormal.transpose() << "], secondary=["
            << secondaryScaledNormal.transpose() << "]).";
    throw std::invalid_argument(message.str());
  }
}

void addFaceCorrection(const OrthonormalLegendre3D& reference,
                       const Mesh3D& mesh,
                       const HyperbolicEquation3D& equation,
                       int element, int localFace, int volumeNode,
                       const Eigen::VectorXd& state,
                       const Eigen::VectorXd& numericalFlux,
                       const Eigen::Vector3d& scaledNormal,
                       Field3D& rhs) {
  const double surfaceJacobian = scaledNormal.norm();
  const Eigen::Vector3d normal = scaledNormal / surfaceJacobian;
  const Eigen::VectorXd interiorFlux = equation.normalFlux(state, normal);
  validateFlux(interiorFlux, equation.numVars(),
               "HyperbolicEquation3D::normalFlux");
  const double scale = reference.faceLiftScale(localFace) *
                       surfaceJacobian /
                       volumeJacobianAt(mesh, volumeNode, element);
  for (int variable = 0; variable < equation.numVars(); ++variable) {
    rhs.var(variable)(volumeNode, element) -=
        scale * (numericalFlux(variable) - interiorFlux(variable));
  }
}

void addNonconservativeCorrection(const NonconservativeEquation3D* equation,
    const HyperbolicEquation3D& generic,const HyperbolicNumericalFlux3D& numericalFlux,
    const OrthonormalLegendre3D& reference,const Mesh3D& mesh,int element,int face,int node,
    const Eigen::VectorXd& minus,const Eigen::VectorXd& plus,const Eigen::Vector3d& scaledNormal,Field3D& rhs) {
  if(!equation) return;
  const double surface=scaledNormal.norm();
  const auto fluctuation=numericalFlux.nonconservativeFluctuation(generic,minus,plus,scaledNormal/surface);
  validateFlux(fluctuation,minus.size(),"NonconservativeEquation3D::interfaceFluctuation");
  const double scale=reference.faceLiftScale(face)*surface/volumeJacobianAt(mesh,node,element);
  for(int v=0;v<rhs.numVars();++v) rhs.var(v)(node,element)-=scale*fluctuation(v);
}

}  // namespace

Field3D HyperbolicSurfaceIntegral3D::computeSurfaceRHS(
    const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
    const MeshComputationCache3D& meshCache,
    const HyperbolicEquation3D& equation,
    const HyperbolicNumericalFlux3D& numericalFlux,
    const HyperbolicBoundaryRegistry3D& boundaryRegistry,
    const Field3D& state, double time) const {
  Field3D rhs = Field3D::zerosLike(state);
  addSurfaceRHS(reference, mesh, meshCache, equation, numericalFlux,
                boundaryRegistry, state, rhs, time);
  return rhs;
}

void HyperbolicSurfaceIntegral3D::addSurfaceRHS(
    const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
    const MeshComputationCache3D& meshCache,
    const HyperbolicEquation3D& equation,
    const HyperbolicNumericalFlux3D& numericalFlux,
    const HyperbolicBoundaryRegistry3D& boundaryRegistry,
    const Field3D& state, Field3D& rhs, double time,
    HyperbolicBoundaryAssembly3D boundaryAssembly) const {
  validateInputs(reference, mesh, equation, state, rhs);
  boundaryRegistry.validateForEquation(equation);
  const auto* nonconservative=dynamic_cast<const NonconservativeEquation3D*>(&equation);

  const int numFaceNodes = reference.numFaceNodes();
  const Eigen::MatrixXi& faceNodeIndices = reference.faceNodeIndices();

  for (const InterfaceCache3D& interfaceCache : meshCache.interfaces) {
    const int primaryElement = interfaceCache.primaryElement;
    const int secondaryElement = interfaceCache.secondaryElement;
    const int primaryFace = interfaceCache.primaryLocalFace;
    const int secondaryFace = interfaceCache.secondaryLocalFace;
    validateElementFace(mesh, primaryElement, primaryFace,
                        "SurfaceIntegral3D primary interface");
    validateElementFace(mesh, secondaryElement, secondaryFace,
                        "SurfaceIntegral3D secondary interface");

    for (int primaryLocalNode = 0; primaryLocalNode < numFaceNodes;
         ++primaryLocalNode) {
      const int primaryU = primaryLocalNode % reference.numNodes1D();
      const int primaryV = primaryLocalNode / reference.numNodes1D();
      const int secondaryLocalNode = interfaceCache.matchedSecondaryNode(
          primaryU, primaryV, reference.numNodes1D());
      const int primaryFaceRow =
          primaryFace * numFaceNodes + primaryLocalNode;
      const int secondaryFaceRow =
          secondaryFace * numFaceNodes + secondaryLocalNode;
      const int primaryNode =
          faceNodeIndices(primaryFace, primaryLocalNode);
      const int secondaryNode =
          faceNodeIndices(secondaryFace, secondaryLocalNode);

      const Eigen::Vector3d primaryCoordinate =
          coordinateAt(mesh, primaryFaceRow, primaryElement);
      const Eigen::Vector3d secondaryCoordinate =
          coordinateAt(mesh, secondaryFaceRow, secondaryElement);
      const Eigen::Vector3d primaryScaledNormal =
          scaledNormalAt(mesh, primaryFaceRow, primaryElement);
      const Eigen::Vector3d secondaryScaledNormal =
          scaledNormalAt(mesh, secondaryFaceRow, secondaryElement);
      validateInterfaceGeometry(
          primaryCoordinate, secondaryCoordinate, interfaceCache.translation,
          primaryScaledNormal, secondaryScaledNormal);
      const Eigen::Vector3d primaryNormal = primaryScaledNormal.normalized();

      const Eigen::VectorXd primaryState =
          stateAtNode(state, primaryNode, primaryElement);
      const Eigen::VectorXd secondaryState =
          stateAtNode(state, secondaryNode, secondaryElement);
      const Eigen::VectorXd interfaceFlux = numericalFlux.evaluate(
          equation, primaryState, secondaryState, primaryNormal);
      validateFlux(interfaceFlux, equation.numVars(),
                   "HyperbolicNumericalFlux3D::evaluate");

      addFaceCorrection(reference, mesh, equation, primaryElement,
                        primaryFace, primaryNode, primaryState, interfaceFlux,
                        primaryScaledNormal, rhs);
      addFaceCorrection(reference, mesh, equation, secondaryElement,
                        secondaryFace, secondaryNode, secondaryState,
                        -interfaceFlux, -primaryScaledNormal, rhs);
      addNonconservativeCorrection(nonconservative,equation,numericalFlux,reference,mesh,primaryElement,primaryFace,primaryNode,
          primaryState,secondaryState,primaryScaledNormal,rhs);
      addNonconservativeCorrection(nonconservative,equation,numericalFlux,reference,mesh,secondaryElement,secondaryFace,secondaryNode,
          secondaryState,primaryState,-primaryScaledNormal,rhs);
    }
  }

  for (const BoundaryFaceCache3D& boundaryCache :
       meshCache.boundaryFaces) {
    if (boundaryAssembly == HyperbolicBoundaryAssembly3D::kNone ||
        (boundaryAssembly == HyperbolicBoundaryAssembly3D::kPhysicalOnly &&
         isMPIBoundaryName(boundaryCache.boundaryName))) {
      continue;
    }
    const int element = boundaryCache.element;
    const int localFace = boundaryCache.localFace;
    validateElementFace(mesh, element, localFace,
                        "SurfaceIntegral3D boundary");
    if (boundaryCache.boundaryName.empty()) {
      throw std::invalid_argument(
          "SurfaceIntegral3D boundary face has no boundary name.");
    }

    for (int localNode = 0; localNode < numFaceNodes; ++localNode) {
      const int faceRow = localFace * numFaceNodes + localNode;
      const int volumeNode = faceNodeIndices(localFace, localNode);
      const Eigen::VectorXd interiorState =
          stateAtNode(state, volumeNode, element);
      const Eigen::Vector3d coordinate =
          coordinateAt(mesh, faceRow, element);
      const Eigen::Vector3d scaledNormal =
          scaledNormalAt(mesh, faceRow, element);
      const double surfaceJacobian = scaledNormal.norm();
      const Eigen::Vector3d normal = scaledNormal / surfaceJacobian;
      HyperbolicFaceGeometry3D faceGeometry;
      faceGeometry.boundaryName = boundaryCache.boundaryName;
      faceGeometry.element = element;
      faceGeometry.localFace = localFace;
      faceGeometry.localNode = localNode;
      faceGeometry.coordinate = coordinate;
      faceGeometry.outwardNormal = normal;
      faceGeometry.surfaceJacobian = surfaceJacobian;
      const Eigen::VectorXd boundaryFlux = boundaryRegistry.numericalFlux(
          equation, numericalFlux, faceGeometry, interiorState, time);
      validateFlux(boundaryFlux, equation.numVars(),
                   "HyperbolicBoundaryCondition3D::numericalFlux");
      addFaceCorrection(reference, mesh, equation, element, localFace,
                        volumeNode, interiorState, boundaryFlux, scaledNormal,
                        rhs);
      if(nonconservative) {
        const auto exterior=boundaryRegistry.exteriorState(equation,faceGeometry,interiorState,time);
        addNonconservativeCorrection(nonconservative,equation,numericalFlux,reference,mesh,element,localFace,volumeNode,
            interiorState,exterior,scaledNormal,rhs);
      }
    }
  }
}

void HyperbolicSurfaceIntegral3D::addMPIInterfaceRHS(
    const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
    const HyperbolicEquation3D& equation,
    const HyperbolicNumericalFlux3D& numericalFlux,
    const StaticLocalMesh3D& localMesh,
    const MPIInterfaceExchangeCache3D& exchangeCache,
    const std::vector<Eigen::MatrixXd>& ghostFaceStates,
    const Field3D& state, Field3D& rhs) const {
  validateInputs(reference, mesh, equation, state, rhs);
  if (localMesh.numLocalElements() != mesh.numElements() ||
      ghostFaceStates.size() != localMesh.mpiInterfaceFaces().size() ||
      exchangeCache.canonicalScaledNormals().size() !=
          localMesh.mpiInterfaceFaces().size()) {
    throw std::invalid_argument(
        "SurfaceIntegral3D MPI interface dimensions mismatch.");
  }

  const int numFaceNodes = reference.numFaceNodes();
  const auto* nonconservative=dynamic_cast<const NonconservativeEquation3D*>(&equation);
  const Eigen::MatrixXi& faceNodeIndices = reference.faceNodeIndices();
  for (int interfaceIndex = 0;
       interfaceIndex <
       static_cast<int>(localMesh.mpiInterfaceFaces().size());
       ++interfaceIndex) {
    const StaticMeshMPIInterfaceFace3D& interfaceFace =
        localMesh.mpiInterfaceFaces()[interfaceIndex];
    const Eigen::MatrixXd& ghostState = ghostFaceStates[interfaceIndex];
    const Eigen::MatrixXd& canonicalScaledNormals =
        exchangeCache.canonicalScaledNormals()[interfaceIndex];
    if (ghostState.rows() != numFaceNodes ||
        ghostState.cols() != equation.numVars() ||
        canonicalScaledNormals.rows() != numFaceNodes ||
        canonicalScaledNormals.cols() != 3) {
      throw std::invalid_argument(
          "SurfaceIntegral3D MPI ghost state shape mismatch.");
    }
    const int element = interfaceFace.localElement;
    const int localFace = interfaceFace.localFaceInElement;
    validateElementFace(mesh, element, localFace,
                        "SurfaceIntegral3D MPI interface");
    for (int localNode = 0; localNode < numFaceNodes; ++localNode) {
      const int faceRow = localFace * numFaceNodes + localNode;
      const int volumeNode = faceNodeIndices(localFace, localNode);
      const Eigen::VectorXd interiorState =
          stateAtNode(state, volumeNode, element);
      const Eigen::VectorXd exteriorState =
          ghostState.row(localNode).transpose();
      (void)scaledNormalAt(mesh, faceRow, element);
      const Eigen::Vector3d scaledNormal =
          canonicalScaledNormals.row(localNode).transpose();
      const double surfaceJacobian = scaledNormal.norm();
      if (!scaledNormal.allFinite() || !(surfaceJacobian > 0.0)) {
        throw std::invalid_argument(
            "SurfaceIntegral3D invalid canonical MPI face metric.");
      }
      Eigen::VectorXd interfaceFlux;
      if (interfaceFace.ownsCanonicalMetric) {
        interfaceFlux = numericalFlux.evaluate(
            equation, interiorState, exteriorState,
            scaledNormal / surfaceJacobian);
      } else {
        // Evaluate in the canonical owner's orientation on both ranks. This
        // gives both sides the same states, normal, and operation ordering;
        // the non-owner only changes the final sign for its outward flux.
        interfaceFlux = -numericalFlux.evaluate(
            equation, exteriorState, interiorState,
            -scaledNormal / surfaceJacobian);
      }
      validateFlux(interfaceFlux, equation.numVars(),
                   "HyperbolicNumericalFlux3D::evaluate(MPI)");
      addFaceCorrection(reference, mesh, equation, element, localFace,
                        volumeNode, interiorState, interfaceFlux, scaledNormal,
                        rhs);
      // This product belongs to the LOCAL minus state. Unlike the conservative
      // flux, do not negate the canonical owner's product for the other rank.
      addNonconservativeCorrection(nonconservative,equation,numericalFlux,reference,mesh,element,localFace,volumeNode,
          interiorState,exteriorState,scaledNormal,rhs);
    }
  }
}

}  // namespace dgsem
