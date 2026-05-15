#include "dgsem/core/2d/quad/cartesian_quad_mesh_2d.hpp"

namespace dgsem {

CartesianQuadMesh2D::CartesianQuadMesh2D(double xMin, double xMax, double yMin, double yMax,
                                         int numElementsX, int numElementsY,
                                         const OrthonormalLegendre2D& reference)
    : xMin_(xMin),
      xMax_(xMax),
      yMin_(yMin),
      yMax_(yMax),
      numElementsX_(numElementsX),
      numElementsY_(numElementsY),
      numNodesPerElement_(reference.numNodes()),
      numFaceNodes_(reference.numFaceNodes()),
      dx_(0.0),
      dy_(0.0) {
  topology_ = CartesianQuadMeshGenerator2D::buildTopology(xMin_, xMax_, yMin_, yMax_,
                                                          numElementsX_, numElementsY_,
                                                          numFaceNodes_);
  dx_ = (xMax_ - xMin_) / static_cast<double>(numElementsX_);
  dy_ = (yMax_ - yMin_) / static_cast<double>(numElementsY_);
  geometry_ = buildStraightSidedQuadGeometry2D(topology_, reference);
}

int CartesianQuadMesh2D::numElements() const noexcept { return topology_.numElements; }

int CartesianQuadMesh2D::numGlobalNodes() const noexcept { return topology_.numGlobalNodes; }

int CartesianQuadMesh2D::numFaces() const noexcept { return topology_.numFaces; }

FaceGeometry2D CartesianQuadMesh2D::faceGeometry(int element, int localFace) const {
  return extractQuadFaceGeometry2D(geometry_, element, localFace, numFaceNodes_);
}

}  // namespace dgsem
