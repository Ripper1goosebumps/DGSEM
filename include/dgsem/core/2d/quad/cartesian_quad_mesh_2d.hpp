#pragma once

#include "dgsem/core/2d/mesh_2d.hpp"
#include "dgsem/core/2d/quad/quad_geometry_2d.hpp"
#include "dgsem/core/2d/quad/quad_mesh_generator_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"

#include <Eigen/Dense>

namespace dgsem {

struct CartesianPeriodicFaces2D {
  bool x = false;
  bool y = false;
};

class CartesianQuadMesh2D final : public Mesh2D {
 public:
  CartesianQuadMesh2D(double xMin, double xMax, double yMin, double yMax,
                      int numElementsX, int numElementsY,
                      const OrthonormalLegendre2D& reference,
                      CartesianPeriodicFaces2D periodicFaces = {});

  int numElements() const noexcept override;
  int numGlobalNodes() const noexcept override;
  int numFaces() const noexcept override;
  int numNodesPerElement() const noexcept override { return numNodesPerElement_; }
  int numFaceNodes() const noexcept override { return numFaceNodes_; }
  int numFacesPerElement() const noexcept override { return OrthonormalLegendre2D::kNumFaces; }

  int numElementsX() const noexcept { return numElementsX_; }
  int numElementsY() const noexcept { return numElementsY_; }
  double xMin() const noexcept { return xMin_; }
  double xMax() const noexcept { return xMax_; }
  double yMin() const noexcept { return yMin_; }
  double yMax() const noexcept { return yMax_; }
  double dx() const noexcept { return dx_; }
  double dy() const noexcept { return dy_; }

  const MeshTopology2D& topology() const noexcept override { return topology_; }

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
  double xMin_ = 0.0;
  double xMax_ = 0.0;
  double yMin_ = 0.0;
  double yMax_ = 0.0;
  int numElementsX_ = 0;
  int numElementsY_ = 0;
  int numNodesPerElement_ = 0;
  int numFaceNodes_ = 0;
  double dx_ = 0.0;
  double dy_ = 0.0;

  MeshTopology2D topology_;
  ElementGeometryCache2D geometry_;
};

}  // namespace dgsem
