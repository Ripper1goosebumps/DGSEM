#include "dgsem/core/2d/quad/cartesian_quad_mesh_2d.hpp"

#include "dgsem/core/2d/quad/quad_topology_builder_2d.hpp"

#include <string>

namespace dgsem {
namespace {

void renameBoundaryFaces(MeshTopology2D& topology, const std::string& oldBoundaryName,
                         const std::string& newBoundaryName) {
  for (int face = 0; face < topology.numFaces; ++face) {
    if (topology.faceBoundaryNames[face] == oldBoundaryName) {
      topology.faceBoundaryNames[face] = newBoundaryName;
    }
  }
}

void addCartesianPeriodicFaces(MeshTopology2D& topology, double xLength, double yLength,
                               const CartesianPeriodicFaces2D& periodicFaces) {
  if (periodicFaces.x) {
    renameBoundaryFaces(topology, "left", "periodic_x_minus");
    renameBoundaryFaces(topology, "right", "periodic_x_plus");
    UnstructuredQuadTopologyBuilder2D::addPeriodicFacePairsByTranslation(
        topology, "periodic_x_minus", "periodic_x_plus", Eigen::Vector2d(xLength, 0.0));
  }

  if (periodicFaces.y) {
    renameBoundaryFaces(topology, "bottom", "periodic_y_minus");
    renameBoundaryFaces(topology, "top", "periodic_y_plus");
    UnstructuredQuadTopologyBuilder2D::addPeriodicFacePairsByTranslation(
        topology, "periodic_y_minus", "periodic_y_plus", Eigen::Vector2d(0.0, yLength));
  }
}

}  // namespace

CartesianQuadMesh2D::CartesianQuadMesh2D(double xMin, double xMax, double yMin, double yMax,
                                         int numElementsX, int numElementsY,
                                         const OrthonormalLegendre2D& reference,
                                         CartesianPeriodicFaces2D periodicFaces)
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
  addCartesianPeriodicFaces(topology_, xMax_ - xMin_, yMax_ - yMin_, periodicFaces);
  geometry_ = buildStraightSidedQuadGeometry2D(topology_, reference);
}

int CartesianQuadMesh2D::numElements() const noexcept { return topology_.numElements; }

int CartesianQuadMesh2D::numGlobalNodes() const noexcept { return topology_.numGlobalNodes; }

int CartesianQuadMesh2D::numFaces() const noexcept { return topology_.numFaces; }

FaceGeometry2D CartesianQuadMesh2D::faceGeometry(int element, int localFace) const {
  return extractQuadFaceGeometry2D(geometry_, element, localFace, numFaceNodes_);
}

}  // namespace dgsem
