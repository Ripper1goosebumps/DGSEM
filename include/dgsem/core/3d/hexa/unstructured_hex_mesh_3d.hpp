#pragma once

#include "dgsem/core/3d/hexa/hex_topology_builder_3d.hpp"
#include "dgsem/core/3d/mesh_3d.hpp"
#include "dgsem/core/3d/reference_element_3d.hpp"

#include <Eigen/Dense>

#include <vector>

namespace dgsem {

// A conforming external hexahedron mesh. Topology is independent of geometry;
// geometry may be straight-sided or represented by an element-local tensor
// LGL polynomial whose degree is independent of the solution degree.
class UnstructuredHexMesh3D final : public Mesh3D {
 public:
  UnstructuredHexMesh3D(
      const std::vector<MeshPoint3D>& points,
      const std::vector<HexElementNodes3D>& elements,
      const std::vector<HexBoundaryFace3D>& boundaryFaces,
      const OrthonormalLegendre3D& reference);

  UnstructuredHexMesh3D(MeshTopology3D topology,
                        const OrthonormalLegendre3D& reference);

  UnstructuredHexMesh3D(
      MeshTopology3D topology, const Eigen::MatrixXd& geometryX,
      const Eigen::MatrixXd& geometryY, const Eigen::MatrixXd& geometryZ,
      const OrthonormalLegendre3D& geometryReference,
      const OrthonormalLegendre3D& solutionReference,
      double faceCoordinateTolerance = 2.0e-10);

  int numElements() const noexcept override { return topology_.numElements; }
  int numGlobalNodes() const noexcept override {
    return topology_.numGlobalNodes;
  }
  int numFaces() const noexcept override { return topology_.numFaces; }
  int numNodesPerElement() const noexcept override {
    return numNodesPerElement_;
  }
  int numFaceNodes() const noexcept override { return numFaceNodes_; }
  int numFacesPerElement() const noexcept override {
    return OrthonormalLegendre3D::kNumFaces;
  }
  int geometryDegree() const noexcept { return geometryDegree_; }

  const MeshTopology3D& topology() const noexcept override {
    return topology_;
  }

#define DGSEM_UNSTRUCTURED_HEX_ACCESSOR(method, member)                    \
  const Eigen::MatrixXd& method() const noexcept override {                \
    return geometry_.member;                                               \
  }
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(x, x)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(y, y)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(z, z)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(xr, xr)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(xs, xs)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(xt, xt)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(yr, yr)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(ys, ys)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(yt, yt)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(zr, zr)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(zs, zs)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(zt, zt)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(jacobians, jacobian)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(rx, rx)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(sx, sx)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(tx, tx)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(ry, ry)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(sy, sy)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(ty, ty)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(rz, rz)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(sz, sz)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(tz, tz)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(ja1x, ja1x)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(ja1y, ja1y)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(ja1z, ja1z)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(ja2x, ja2x)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(ja2y, ja2y)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(ja2z, ja2z)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(ja3x, ja3x)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(ja3y, ja3y)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(ja3z, ja3z)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(faceNodeX, faceNodeX)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(faceNodeY, faceNodeY)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(faceNodeZ, faceNodeZ)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(faceNormalsX, faceNormalsX)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(faceNormalsY, faceNormalsY)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(faceNormalsZ, faceNormalsZ)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(faceJacobians, faceJacobians)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(faceScaledNormalsX, faceScaledNormalsX)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(faceScaledNormalsY, faceScaledNormalsY)
  DGSEM_UNSTRUCTURED_HEX_ACCESSOR(faceScaledNormalsZ, faceScaledNormalsZ)
#undef DGSEM_UNSTRUCTURED_HEX_ACCESSOR

  FaceGeometry3D faceGeometry(int element, int localFace) const override;

 private:
  void validateTopology() const;

  int geometryDegree_ = 1;
  int numNodesPerElement_ = 0;
  int numFaceNodes_ = 0;
  MeshTopology3D topology_;
  ElementGeometryCache3D geometry_;
};

}  // namespace dgsem
