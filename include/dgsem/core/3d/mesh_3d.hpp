#pragma once

#include "dgsem/core/3d/mesh_geometry_3d.hpp"
#include "dgsem/core/3d/mesh_topology_3d.hpp"

#include <Eigen/Dense>

#include <string>
#include <vector>

namespace dgsem {

class Mesh3D {
 public:
  virtual ~Mesh3D() = default;

  virtual int numElements() const noexcept = 0;
  virtual int numGlobalNodes() const noexcept = 0;
  virtual int numFaces() const noexcept = 0;
  virtual int numNodesPerElement() const noexcept = 0;
  virtual int numFaceNodes() const noexcept = 0;
  virtual int numFacesPerElement() const noexcept = 0;
  virtual const MeshTopology3D& topology() const noexcept = 0;

  const Eigen::VectorXd& nodeX() const noexcept { return topology().nodeX; }
  const Eigen::VectorXd& nodeY() const noexcept { return topology().nodeY; }
  const Eigen::VectorXd& nodeZ() const noexcept { return topology().nodeZ; }
  const Eigen::MatrixXi& elementToNode() const noexcept { return topology().elementToNode; }
  const Eigen::MatrixXi& faceToNode() const noexcept { return topology().faceToNode; }
  const Eigen::MatrixXi& faceToElement() const noexcept { return topology().faceToElement; }
  const Eigen::MatrixXi& elementToFace() const noexcept { return topology().elementToFace; }
  const std::vector<std::string>& faceBoundaryNames() const noexcept {
    return topology().faceBoundaryNames;
  }

  virtual const Eigen::MatrixXd& x() const noexcept = 0;
  virtual const Eigen::MatrixXd& y() const noexcept = 0;
  virtual const Eigen::MatrixXd& z() const noexcept = 0;
  virtual const Eigen::MatrixXd& xr() const noexcept = 0;
  virtual const Eigen::MatrixXd& xs() const noexcept = 0;
  virtual const Eigen::MatrixXd& xt() const noexcept = 0;
  virtual const Eigen::MatrixXd& yr() const noexcept = 0;
  virtual const Eigen::MatrixXd& ys() const noexcept = 0;
  virtual const Eigen::MatrixXd& yt() const noexcept = 0;
  virtual const Eigen::MatrixXd& zr() const noexcept = 0;
  virtual const Eigen::MatrixXd& zs() const noexcept = 0;
  virtual const Eigen::MatrixXd& zt() const noexcept = 0;
  virtual const Eigen::MatrixXd& jacobians() const noexcept = 0;
  virtual const Eigen::MatrixXd& rx() const noexcept = 0;
  virtual const Eigen::MatrixXd& sx() const noexcept = 0;
  virtual const Eigen::MatrixXd& tx() const noexcept = 0;
  virtual const Eigen::MatrixXd& ry() const noexcept = 0;
  virtual const Eigen::MatrixXd& sy() const noexcept = 0;
  virtual const Eigen::MatrixXd& ty() const noexcept = 0;
  virtual const Eigen::MatrixXd& rz() const noexcept = 0;
  virtual const Eigen::MatrixXd& sz() const noexcept = 0;
  virtual const Eigen::MatrixXd& tz() const noexcept = 0;
  virtual const Eigen::MatrixXd& ja1x() const noexcept = 0;
  virtual const Eigen::MatrixXd& ja1y() const noexcept = 0;
  virtual const Eigen::MatrixXd& ja1z() const noexcept = 0;
  virtual const Eigen::MatrixXd& ja2x() const noexcept = 0;
  virtual const Eigen::MatrixXd& ja2y() const noexcept = 0;
  virtual const Eigen::MatrixXd& ja2z() const noexcept = 0;
  virtual const Eigen::MatrixXd& ja3x() const noexcept = 0;
  virtual const Eigen::MatrixXd& ja3y() const noexcept = 0;
  virtual const Eigen::MatrixXd& ja3z() const noexcept = 0;
  virtual const Eigen::MatrixXd& faceNodeX() const noexcept = 0;
  virtual const Eigen::MatrixXd& faceNodeY() const noexcept = 0;
  virtual const Eigen::MatrixXd& faceNodeZ() const noexcept = 0;
  virtual const Eigen::MatrixXd& faceNormalsX() const noexcept = 0;
  virtual const Eigen::MatrixXd& faceNormalsY() const noexcept = 0;
  virtual const Eigen::MatrixXd& faceNormalsZ() const noexcept = 0;
  virtual const Eigen::MatrixXd& faceJacobians() const noexcept = 0;
  virtual const Eigen::MatrixXd& faceScaledNormalsX() const noexcept = 0;
  virtual const Eigen::MatrixXd& faceScaledNormalsY() const noexcept = 0;
  virtual const Eigen::MatrixXd& faceScaledNormalsZ() const noexcept = 0;
  virtual FaceGeometry3D faceGeometry(int element, int localFace) const = 0;
};

}  // namespace dgsem

#include "dgsem/core/3d/hexa/cartesian_hex_mesh_3d.hpp"
