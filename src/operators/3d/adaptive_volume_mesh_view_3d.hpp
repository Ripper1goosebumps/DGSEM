#pragma once

#include "dgsem/core/3d/amr/adaptive_leaf_data_3d.hpp"
#include "dgsem/core/3d/mesh_3d.hpp"
#include "dgsem/core/3d/reference_element_3d.hpp"
#include <stdexcept>

// Internal geometry-only adapter. No conforming face topology is fabricated.
namespace dgsem::detail {
class AdaptiveVolumeMeshView3D final : public Mesh3D {
 public:
  AdaptiveVolumeMeshView3D(const OrthonormalLegendre3D& ref,
                           const AdaptiveLeafGeometry3D& geometry)
      : ref_(ref), g_(geometry.elements()) {
    topology_.numElements = geometry.layout().numElements();
    topology_.numFacesPerElement = 6;
    topology_.numFaceNodes = ref.numFaceNodes();
  }
  int numElements() const noexcept override { return topology_.numElements; }
  int numGlobalNodes() const noexcept override { return 0; }
  int numFaces() const noexcept override { return 0; }
  int numNodesPerElement() const noexcept override { return ref_.numNodes(); }
  int numFaceNodes() const noexcept override { return ref_.numFaceNodes(); }
  int numFacesPerElement() const noexcept override { return 6; }
  const MeshTopology3D& topology() const noexcept override { return topology_; }
  // clang-format off
#define VOLUME_VIEW(name, field) \
  const Eigen::MatrixXd& name() const noexcept override { return g_.field; }
  VOLUME_VIEW(x,x)
  VOLUME_VIEW(y,y)
  VOLUME_VIEW(z,z)
  VOLUME_VIEW(xr,xr)
  VOLUME_VIEW(xs,xs)
  VOLUME_VIEW(xt,xt)
  VOLUME_VIEW(yr,yr)
  VOLUME_VIEW(ys,ys)
  VOLUME_VIEW(yt,yt)
  VOLUME_VIEW(zr,zr)
  VOLUME_VIEW(zs,zs)
  VOLUME_VIEW(zt,zt)
  VOLUME_VIEW(jacobians,jacobian)
  VOLUME_VIEW(rx,rx)
  VOLUME_VIEW(sx,sx)
  VOLUME_VIEW(tx,tx)
  VOLUME_VIEW(ry,ry)
  VOLUME_VIEW(sy,sy)
  VOLUME_VIEW(ty,ty)
  VOLUME_VIEW(rz,rz)
  VOLUME_VIEW(sz,sz)
  VOLUME_VIEW(tz,tz)
  VOLUME_VIEW(ja1x,ja1x)
  VOLUME_VIEW(ja1y,ja1y)
  VOLUME_VIEW(ja1z,ja1z)
  VOLUME_VIEW(ja2x,ja2x)
  VOLUME_VIEW(ja2y,ja2y)
  VOLUME_VIEW(ja2z,ja2z)
  VOLUME_VIEW(ja3x,ja3x)
  VOLUME_VIEW(ja3y,ja3y)
  VOLUME_VIEW(ja3z,ja3z)
  VOLUME_VIEW(faceNodeX,faceNodeX)
  VOLUME_VIEW(faceNodeY,faceNodeY)
  VOLUME_VIEW(faceNodeZ,faceNodeZ)
  VOLUME_VIEW(faceNormalsX,faceNormalsX)
  VOLUME_VIEW(faceNormalsY,faceNormalsY)
  VOLUME_VIEW(faceNormalsZ,faceNormalsZ)
  VOLUME_VIEW(faceJacobians,faceJacobians)
  VOLUME_VIEW(faceScaledNormalsX,faceScaledNormalsX)
  VOLUME_VIEW(faceScaledNormalsY,faceScaledNormalsY)
  VOLUME_VIEW(faceScaledNormalsZ,faceScaledNormalsZ)
#undef VOLUME_VIEW
  // clang-format on
  FaceGeometry3D faceGeometry(int, int) const override {
    throw std::logic_error(
        "Volume-only adaptive mesh view has no conforming face topology.");
  }

 private:
  const OrthonormalLegendre3D& ref_;
  const ElementGeometryCache3D& g_;
  MeshTopology3D topology_;
};
} // namespace dgsem::detail
