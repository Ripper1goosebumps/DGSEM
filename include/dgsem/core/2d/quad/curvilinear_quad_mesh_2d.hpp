#pragma once

#include "dgsem/core/2d/mesh_2d.hpp"
#include "dgsem/core/2d/quad/curvilinear_quad_geometry_2d.hpp"
#include "dgsem/core/2d/quad/curvilinear_quad_mesh_data_2d.hpp"
#include "dgsem/core/2d/quad/quad_topology_builder_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"

#include <Eigen/Dense>

namespace dgsem {

class CurvilinearQuadMesh2D final : public Mesh2D {
 public:
  CurvilinearQuadMesh2D(CurvilinearQuadMeshData2D data,
                        const OrthonormalLegendre2D& reference);
  CurvilinearQuadMesh2D(CurvilinearQuadMeshData2D data, MeshTopology2D topology,
                        const OrthonormalLegendre2D& reference);

  int numElements() const noexcept override;
  int numGlobalNodes() const noexcept override;
  int numFaces() const noexcept override;
  int numNodesPerElement() const noexcept override { return numNodesPerElement_; }
  int numFaceNodes() const noexcept override { return numFaceNodes_; }
  int numFacesPerElement() const noexcept override { return OrthonormalLegendre2D::kNumFaces; }

  const MeshTopology2D& topology() const noexcept override { return topology_; }
  const CurvilinearQuadMeshData2D& data() const noexcept { return data_; }

  const Eigen::MatrixXd& x() const noexcept override { return geometry_.x; }
  const Eigen::MatrixXd& y() const noexcept override { return geometry_.y; }
  const Eigen::MatrixXd& xr() const noexcept override { return geometry_.xr; }
  const Eigen::MatrixXd& xs() const noexcept override { return geometry_.xs; }
  const Eigen::MatrixXd& yr() const noexcept override { return geometry_.yr; }
  const Eigen::MatrixXd& ys() const noexcept override { return geometry_.ys; }
  const Eigen::MatrixXd& jacobians() const noexcept override { return geometry_.jacobian; }
  const Eigen::MatrixXd& rx() const noexcept override { return geometry_.rx; }
  const Eigen::MatrixXd& sx() const noexcept override { return geometry_.sx; }
  const Eigen::MatrixXd& ry() const noexcept override { return geometry_.ry; }
  const Eigen::MatrixXd& sy() const noexcept override { return geometry_.sy; }
  const Eigen::MatrixXd& faceNodeX() const noexcept override { return geometry_.faceNodeX; }
  const Eigen::MatrixXd& faceNodeY() const noexcept override { return geometry_.faceNodeY; }
  const Eigen::MatrixXd& faceNormalsX() const noexcept override { return geometry_.faceNormalsX; }
  const Eigen::MatrixXd& faceNormalsY() const noexcept override { return geometry_.faceNormalsY; }
  const Eigen::MatrixXd& faceJacobians() const noexcept override { return geometry_.faceJacobians; }
  FaceGeometry2D faceGeometry(int element, int localFace) const override;

 private:
  void validateTopology() const;

  int numNodesPerElement_ = 0;
  int numFaceNodes_ = 0;
  CurvilinearQuadMeshData2D data_;
  MeshTopology2D topology_;
  ElementGeometryCache2D geometry_;
};

}  // namespace dgsem
