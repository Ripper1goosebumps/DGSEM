#pragma once

#include "dgsem/core/2d/mesh_geometry_2d.hpp"
#include "dgsem/core/2d/mesh_topology_2d.hpp"

#include <Eigen/Dense>

#include <string>
#include <vector>

namespace dgsem {

class Mesh2D {
 public:
  virtual ~Mesh2D() = default;

  virtual int numElements() const noexcept = 0;
  virtual int numGlobalNodes() const noexcept = 0;
  virtual int numFaces() const noexcept = 0;
  virtual int numNodesPerElement() const noexcept = 0;
  virtual int numFaceNodes() const noexcept = 0;
  virtual int numFacesPerElement() const noexcept = 0;
  virtual const MeshTopology2D& topology() const noexcept = 0;

  const Eigen::VectorXd& nodeX() const noexcept { return topology().nodeX; }
  const Eigen::VectorXd& nodeY() const noexcept { return topology().nodeY; }
  const Eigen::MatrixXi& elementToNode() const noexcept { return topology().elementToNode; }
  const Eigen::MatrixXi& faceToNode() const noexcept { return topology().faceToNode; }
  const Eigen::MatrixXi& faceToElement() const noexcept { return topology().faceToElement; }
  const Eigen::MatrixXi& elementToFace() const noexcept { return topology().elementToFace; }
  const std::vector<std::string>& faceBoundaryNames() const noexcept {
    return topology().faceBoundaryNames;
  }

  virtual const Eigen::MatrixXd& x() const noexcept = 0;
  virtual const Eigen::MatrixXd& y() const noexcept = 0;
  virtual const Eigen::MatrixXd& xr() const noexcept = 0;
  virtual const Eigen::MatrixXd& xs() const noexcept = 0;
  virtual const Eigen::MatrixXd& yr() const noexcept = 0;
  virtual const Eigen::MatrixXd& ys() const noexcept = 0;
  virtual const Eigen::MatrixXd& jacobians() const noexcept = 0;
  virtual const Eigen::MatrixXd& rx() const noexcept = 0;
  virtual const Eigen::MatrixXd& sx() const noexcept = 0;
  virtual const Eigen::MatrixXd& ry() const noexcept = 0;
  virtual const Eigen::MatrixXd& sy() const noexcept = 0;
  virtual const Eigen::MatrixXd& faceNodeX() const noexcept = 0;
  virtual const Eigen::MatrixXd& faceNodeY() const noexcept = 0;
  virtual const Eigen::MatrixXd& faceNormalsX() const noexcept = 0;
  virtual const Eigen::MatrixXd& faceNormalsY() const noexcept = 0;
  virtual const Eigen::MatrixXd& faceJacobians() const noexcept = 0;
  virtual FaceGeometry2D faceGeometry(int element, int localFace) const = 0;
};

}  // namespace dgsem

#include "dgsem/core/2d/quad/cartesian_quad_mesh_2d.hpp"
#include "dgsem/core/2d/quad/curvilinear_quad_mesh_2d.hpp"
#include "dgsem/core/2d/quad/unstructured_quad_mesh_2d.hpp"
