#include "dgsem/core/2d/quad/curvilinear_quad_mesh_2d.hpp"

#include "dgsem/core/2d/quad/quad_geometry_2d.hpp"

#include <stdexcept>
#include <utility>

namespace dgsem {

CurvilinearQuadMesh2D::CurvilinearQuadMesh2D(
    CurvilinearQuadMeshData2D data, const OrthonormalLegendre2D& reference)
    : numNodesPerElement_(reference.numNodes()),
      numFaceNodes_(reference.numFaceNodes()),
      data_(std::move(data)) {
  if (data_.topology.empty()) {
    topology_ = UnstructuredQuadTopologyBuilder2D::build(
        data_.cornerPoints, data_.elements, data_.boundaryEdges,
        reference.numFaceNodes());
  } else {
    topology_ = data_.topology;
    topology_.numFaceNodes = reference.numFaceNodes();
  }
  validateTopology();
  geometry_ = buildCurvilinearQuadGeometry2D(data_, topology_, reference);
}

CurvilinearQuadMesh2D::CurvilinearQuadMesh2D(
    CurvilinearQuadMeshData2D data, MeshTopology2D topology,
    const OrthonormalLegendre2D& reference)
    : numNodesPerElement_(reference.numNodes()),
      numFaceNodes_(reference.numFaceNodes()),
      data_(std::move(data)),
      topology_(std::move(topology)) {
  validateTopology();
  geometry_ = buildCurvilinearQuadGeometry2D(data_, topology_, reference);
}

int CurvilinearQuadMesh2D::numElements() const noexcept {
  return topology_.numElements;
}

int CurvilinearQuadMesh2D::numGlobalNodes() const noexcept {
  return topology_.numGlobalNodes;
}

int CurvilinearQuadMesh2D::numFaces() const noexcept { return topology_.numFaces; }

FaceGeometry2D CurvilinearQuadMesh2D::faceGeometry(int element,
                                                   int localFace) const {
  return extractQuadFaceGeometry2D(geometry_, element, localFace, numFaceNodes_);
}

void CurvilinearQuadMesh2D::validateTopology() const {
  if (topology_.numElements < 1 || topology_.numGlobalNodes < 4 ||
      topology_.numFaces < 1) {
    throw std::invalid_argument("CurvilinearQuadMesh2D requires a non-empty topology.");
  }
  if (topology_.numFacesPerElement != OrthonormalLegendre2D::kNumFaces) {
    throw std::invalid_argument("CurvilinearQuadMesh2D requires quadrilateral topology.");
  }
  if (topology_.numFaceNodes != numFaceNodes_) {
    throw std::invalid_argument(
        "CurvilinearQuadMesh2D topology/reference face-node mismatch.");
  }
  if (topology_.elementToNode.rows() != 4 ||
      topology_.elementToNode.cols() != topology_.numElements) {
    throw std::invalid_argument("CurvilinearQuadMesh2D elementToNode shape mismatch.");
  }
  if (static_cast<int>(data_.cornerPoints.size()) != topology_.numGlobalNodes) {
    throw std::invalid_argument("CurvilinearQuadMesh2D data/topology point count mismatch.");
  }
}

}  // namespace dgsem
