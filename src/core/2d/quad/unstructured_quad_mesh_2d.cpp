#include "dgsem/core/2d/quad/unstructured_quad_mesh_2d.hpp"

#include <stdexcept>
#include <utility>

namespace dgsem {

UnstructuredQuadMesh2D::UnstructuredQuadMesh2D(
    const std::vector<MeshPoint2D>& points,
    const std::vector<QuadElementNodes2D>& elements,
    const std::vector<QuadBoundaryEdge2D>& boundaryEdges,
    const OrthonormalLegendre2D& reference)
    : UnstructuredQuadMesh2D(
          UnstructuredQuadTopologyBuilder2D::build(points, elements, boundaryEdges,
                                                   reference.numFaceNodes()),
          reference) {}

UnstructuredQuadMesh2D::UnstructuredQuadMesh2D(
    MeshTopology2D topology, const OrthonormalLegendre2D& reference)
    : numNodesPerElement_(reference.numNodes()),
      numFaceNodes_(reference.numFaceNodes()),
      topology_(std::move(topology)) {
  validateTopology();
  geometry_ = buildStraightSidedQuadGeometry2D(topology_, reference);
}

int UnstructuredQuadMesh2D::numElements() const noexcept { return topology_.numElements; }

int UnstructuredQuadMesh2D::numGlobalNodes() const noexcept {
  return topology_.numGlobalNodes;
}

int UnstructuredQuadMesh2D::numFaces() const noexcept { return topology_.numFaces; }

FaceGeometry2D UnstructuredQuadMesh2D::faceGeometry(int element, int localFace) const {
  return extractQuadFaceGeometry2D(geometry_, element, localFace, numFaceNodes_);
}

void UnstructuredQuadMesh2D::validateTopology() const {
  if (topology_.numElements < 1 || topology_.numGlobalNodes < 4 || topology_.numFaces < 1) {
    throw std::invalid_argument("UnstructuredQuadMesh2D requires a non-empty topology.");
  }
  if (topology_.numFacesPerElement != OrthonormalLegendre2D::kNumFaces) {
    throw std::invalid_argument("UnstructuredQuadMesh2D requires quadrilateral topology.");
  }
  if (topology_.numFaceNodes != numFaceNodes_) {
    throw std::invalid_argument("UnstructuredQuadMesh2D topology/reference face-node mismatch.");
  }
  if (topology_.elementToNode.rows() != 4 ||
      topology_.elementToNode.cols() != topology_.numElements) {
    throw std::invalid_argument("UnstructuredQuadMesh2D elementToNode shape mismatch.");
  }
}

}  // namespace dgsem
