#include "dgsem/core/3d/hexa/cartesian_hex_mesh_3d.hpp"

#include <stdexcept>
#include <string>

namespace dgsem {
namespace {

int xFaceIndex(int i, int j, int k, int numElementsX, int numElementsY) {
  return i + (numElementsX + 1) * (j + numElementsY * k);
}

int yFaceIndex(int i, int j, int k, int numElementsX, int numElementsY,
               int numXFaces) {
  return numXFaces + i + numElementsX * (j + (numElementsY + 1) * k);
}

int zFaceIndex(int i, int j, int k, int numElementsX, int numElementsY,
               int numXFaces, int numYFaces) {
  return numXFaces + numYFaces + i + numElementsX * (j + numElementsY * k);
}

void renameBoundaryFace(MeshTopology3D& topology, int face,
                        const std::string& expectedName,
                        const std::string& periodicName) {
  if (face < 0 || face >= topology.numFaces ||
      topology.faceBoundaryNames[face] != expectedName) {
    throw std::logic_error("Cartesian periodic face indexing is inconsistent.");
  }
  topology.faceBoundaryNames[face] = periodicName;
}

void addPeriodicPair(MeshTopology3D& topology, int primaryFace,
                     int secondaryFace, int primaryElement,
                     int secondaryElement, int primaryLocalFace,
                     int secondaryLocalFace, const Eigen::Vector3d& translation) {
  PeriodicFacePair3D pair;
  pair.primaryFace = primaryFace;
  pair.secondaryFace = secondaryFace;
  pair.primaryElement = primaryElement;
  pair.secondaryElement = secondaryElement;
  pair.primaryLocalFace = primaryLocalFace;
  pair.secondaryLocalFace = secondaryLocalFace;
  pair.translation = translation;
  topology.periodicFacePairs.push_back(pair);
}

void addCartesianPeriodicFaces(MeshTopology3D& topology, int numElementsX,
                               int numElementsY, int numElementsZ,
                               double xLength, double yLength, double zLength,
                               const CartesianPeriodicFaces3D& periodicFaces) {
  const int numXFaces = (numElementsX + 1) * numElementsY * numElementsZ;
  const int numYFaces = numElementsX * (numElementsY + 1) * numElementsZ;

  if (periodicFaces.x) {
    for (int k = 0; k < numElementsZ; ++k) {
      for (int j = 0; j < numElementsY; ++j) {
        const int minusFace = xFaceIndex(0, j, k, numElementsX, numElementsY);
        const int plusFace =
            xFaceIndex(numElementsX, j, k, numElementsX, numElementsY);
        renameBoundaryFace(topology, minusFace, "left", "periodic_x_minus");
        renameBoundaryFace(topology, plusFace, "right", "periodic_x_plus");
        addPeriodicPair(topology, minusFace, plusFace,
                        topology.faceToElement(1, minusFace),
                        topology.faceToElement(0, plusFace),
                        OrthonormalLegendre3D::kLeftFace,
                        OrthonormalLegendre3D::kRightFace,
                        Eigen::Vector3d(xLength, 0.0, 0.0));
      }
    }
  }

  if (periodicFaces.y) {
    for (int k = 0; k < numElementsZ; ++k) {
      for (int i = 0; i < numElementsX; ++i) {
        const int minusFace =
            yFaceIndex(i, 0, k, numElementsX, numElementsY, numXFaces);
        const int plusFace = yFaceIndex(i, numElementsY, k, numElementsX,
                                        numElementsY, numXFaces);
        renameBoundaryFace(topology, minusFace, "bottom", "periodic_y_minus");
        renameBoundaryFace(topology, plusFace, "top", "periodic_y_plus");
        addPeriodicPair(topology, minusFace, plusFace,
                        topology.faceToElement(1, minusFace),
                        topology.faceToElement(0, plusFace),
                        OrthonormalLegendre3D::kBottomFace,
                        OrthonormalLegendre3D::kTopFace,
                        Eigen::Vector3d(0.0, yLength, 0.0));
      }
    }
  }

  if (periodicFaces.z) {
    for (int j = 0; j < numElementsY; ++j) {
      for (int i = 0; i < numElementsX; ++i) {
        const int minusFace = zFaceIndex(i, j, 0, numElementsX, numElementsY,
                                         numXFaces, numYFaces);
        const int plusFace = zFaceIndex(i, j, numElementsZ, numElementsX,
                                        numElementsY, numXFaces, numYFaces);
        renameBoundaryFace(topology, minusFace, "back", "periodic_z_minus");
        renameBoundaryFace(topology, plusFace, "front", "periodic_z_plus");
        addPeriodicPair(topology, minusFace, plusFace,
                        topology.faceToElement(1, minusFace),
                        topology.faceToElement(0, plusFace),
                        OrthonormalLegendre3D::kBackFace,
                        OrthonormalLegendre3D::kFrontFace,
                        Eigen::Vector3d(0.0, 0.0, zLength));
      }
    }
  }
}

}  // namespace

CartesianHexMesh3D::CartesianHexMesh3D(
    double xMin, double xMax, double yMin, double yMax, double zMin,
    double zMax, int numElementsX, int numElementsY, int numElementsZ,
    const OrthonormalLegendre3D& reference,
    CartesianPeriodicFaces3D periodicFaces)
    : xMin_(xMin),
      xMax_(xMax),
      yMin_(yMin),
      yMax_(yMax),
      zMin_(zMin),
      zMax_(zMax),
      numElementsX_(numElementsX),
      numElementsY_(numElementsY),
      numElementsZ_(numElementsZ),
      numNodesPerElement_(reference.numNodes()),
      numFaceNodes_(reference.numFaceNodes()) {
  topology_ = CartesianHexMeshGenerator3D::buildTopology(
      xMin_, xMax_, yMin_, yMax_, zMin_, zMax_, numElementsX_,
      numElementsY_, numElementsZ_, numFaceNodes_);
  dx_ = (xMax_ - xMin_) / static_cast<double>(numElementsX_);
  dy_ = (yMax_ - yMin_) / static_cast<double>(numElementsY_);
  dz_ = (zMax_ - zMin_) / static_cast<double>(numElementsZ_);
  addCartesianPeriodicFaces(topology_, numElementsX_, numElementsY_,
                            numElementsZ_, xMax_ - xMin_, yMax_ - yMin_,
                            zMax_ - zMin_, periodicFaces);
  geometry_ = buildStraightSidedHexGeometry3D(topology_, reference);
}

int CartesianHexMesh3D::numElements() const noexcept {
  return topology_.numElements;
}

int CartesianHexMesh3D::numGlobalNodes() const noexcept {
  return topology_.numGlobalNodes;
}

int CartesianHexMesh3D::numFaces() const noexcept { return topology_.numFaces; }

FaceGeometry3D CartesianHexMesh3D::faceGeometry(int element,
                                                int localFace) const {
  return extractHexFaceGeometry3D(geometry_, element, localFace,
                                  numFaceNodes_);
}

}  // namespace dgsem
