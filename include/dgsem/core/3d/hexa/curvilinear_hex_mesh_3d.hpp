#pragma once

#include "dgsem/core/3d/hexa/cartesian_hex_mesh_3d.hpp"
#include "dgsem/core/3d/hexa/curvilinear_hex_geometry_3d.hpp"
#include "dgsem/core/3d/mesh_3d.hpp"
#include "dgsem/core/3d/reference_element_3d.hpp"

#include <Eigen/Dense>

#include <functional>

namespace dgsem {

// Maps the global logical cube [-1, 1]^3 to physical space.
using CurvilinearHexMapping3D =
    std::function<Eigen::Vector3d(double, double, double)>;

// Structured, conforming high-order hexahedral mesh. The supplied global
// mapping is sampled independently in every logical Cartesian cell. The
// isoparametric constructor samples at solution LGL nodes, following Trixi's
// StructuredMesh data flow; the mixed-degree constructor first fixes a
// geometry polynomial on its own LGL grid.
class CurvilinearHexMesh3D final : public Mesh3D {
 public:
  CurvilinearHexMesh3D(
      int numElementsX, int numElementsY, int numElementsZ,
      const OrthonormalLegendre3D& reference,
      CurvilinearHexMapping3D mapping,
      CartesianPeriodicFaces3D periodicFaces = {});

  // Subparametric/superparametric variant. The mapping is first represented
  // on `geometryReference` and then evaluated on the solution nodes in
  // `solutionReference`. The legacy constructor above remains isoparametric.
  CurvilinearHexMesh3D(
      int numElementsX, int numElementsY, int numElementsZ,
      const OrthonormalLegendre3D& solutionReference,
      const OrthonormalLegendre3D& geometryReference,
      CurvilinearHexMapping3D mapping,
      CartesianPeriodicFaces3D periodicFaces = {});

  int numElements() const noexcept override;
  int numGlobalNodes() const noexcept override;
  int numFaces() const noexcept override;
  int numNodesPerElement() const noexcept override {
    return numNodesPerElement_;
  }
  int numFaceNodes() const noexcept override { return numFaceNodes_; }
  int numFacesPerElement() const noexcept override {
    return OrthonormalLegendre3D::kNumFaces;
  }

  int numElementsX() const noexcept { return numElementsX_; }
  int numElementsY() const noexcept { return numElementsY_; }
  int numElementsZ() const noexcept { return numElementsZ_; }
  int geometryDegree() const noexcept { return geometryDegree_; }
  const CurvilinearHexMapping3D& mapping() const noexcept { return mapping_; }
  const CartesianPeriodicFaces3D& periodicFaces() const noexcept {
    return periodicFaces_;
  }

  const MeshTopology3D& topology() const noexcept override {
    return topology_;
  }

  const Eigen::MatrixXd& x() const noexcept override { return geometry_.x; }
  const Eigen::MatrixXd& y() const noexcept override { return geometry_.y; }
  const Eigen::MatrixXd& z() const noexcept override { return geometry_.z; }
  const Eigen::MatrixXd& xr() const noexcept override { return geometry_.xr; }
  const Eigen::MatrixXd& xs() const noexcept override { return geometry_.xs; }
  const Eigen::MatrixXd& xt() const noexcept override { return geometry_.xt; }
  const Eigen::MatrixXd& yr() const noexcept override { return geometry_.yr; }
  const Eigen::MatrixXd& ys() const noexcept override { return geometry_.ys; }
  const Eigen::MatrixXd& yt() const noexcept override { return geometry_.yt; }
  const Eigen::MatrixXd& zr() const noexcept override { return geometry_.zr; }
  const Eigen::MatrixXd& zs() const noexcept override { return geometry_.zs; }
  const Eigen::MatrixXd& zt() const noexcept override { return geometry_.zt; }
  const Eigen::MatrixXd& jacobians() const noexcept override {
    return geometry_.jacobian;
  }
  const Eigen::MatrixXd& rx() const noexcept override { return geometry_.rx; }
  const Eigen::MatrixXd& sx() const noexcept override { return geometry_.sx; }
  const Eigen::MatrixXd& tx() const noexcept override { return geometry_.tx; }
  const Eigen::MatrixXd& ry() const noexcept override { return geometry_.ry; }
  const Eigen::MatrixXd& sy() const noexcept override { return geometry_.sy; }
  const Eigen::MatrixXd& ty() const noexcept override { return geometry_.ty; }
  const Eigen::MatrixXd& rz() const noexcept override { return geometry_.rz; }
  const Eigen::MatrixXd& sz() const noexcept override { return geometry_.sz; }
  const Eigen::MatrixXd& tz() const noexcept override { return geometry_.tz; }
  const Eigen::MatrixXd& ja1x() const noexcept override {
    return geometry_.ja1x;
  }
  const Eigen::MatrixXd& ja1y() const noexcept override {
    return geometry_.ja1y;
  }
  const Eigen::MatrixXd& ja1z() const noexcept override {
    return geometry_.ja1z;
  }
  const Eigen::MatrixXd& ja2x() const noexcept override {
    return geometry_.ja2x;
  }
  const Eigen::MatrixXd& ja2y() const noexcept override {
    return geometry_.ja2y;
  }
  const Eigen::MatrixXd& ja2z() const noexcept override {
    return geometry_.ja2z;
  }
  const Eigen::MatrixXd& ja3x() const noexcept override {
    return geometry_.ja3x;
  }
  const Eigen::MatrixXd& ja3y() const noexcept override {
    return geometry_.ja3y;
  }
  const Eigen::MatrixXd& ja3z() const noexcept override {
    return geometry_.ja3z;
  }
  const Eigen::MatrixXd& faceNodeX() const noexcept override {
    return geometry_.faceNodeX;
  }
  const Eigen::MatrixXd& faceNodeY() const noexcept override {
    return geometry_.faceNodeY;
  }
  const Eigen::MatrixXd& faceNodeZ() const noexcept override {
    return geometry_.faceNodeZ;
  }
  const Eigen::MatrixXd& faceNormalsX() const noexcept override {
    return geometry_.faceNormalsX;
  }
  const Eigen::MatrixXd& faceNormalsY() const noexcept override {
    return geometry_.faceNormalsY;
  }
  const Eigen::MatrixXd& faceNormalsZ() const noexcept override {
    return geometry_.faceNormalsZ;
  }
  const Eigen::MatrixXd& faceJacobians() const noexcept override {
    return geometry_.faceJacobians;
  }
  const Eigen::MatrixXd& faceScaledNormalsX() const noexcept override {
    return geometry_.faceScaledNormalsX;
  }
  const Eigen::MatrixXd& faceScaledNormalsY() const noexcept override {
    return geometry_.faceScaledNormalsY;
  }
  const Eigen::MatrixXd& faceScaledNormalsZ() const noexcept override {
    return geometry_.faceScaledNormalsZ;
  }
  FaceGeometry3D faceGeometry(int element, int localFace) const override;

 private:
  int numElementsX_ = 0;
  int numElementsY_ = 0;
  int numElementsZ_ = 0;
  int geometryDegree_ = 0;
  int numNodesPerElement_ = 0;
  int numFaceNodes_ = 0;
  CurvilinearHexMapping3D mapping_;
  CartesianPeriodicFaces3D periodicFaces_;
  MeshTopology3D topology_;
  ElementGeometryCache3D geometry_;
};

}  // namespace dgsem
