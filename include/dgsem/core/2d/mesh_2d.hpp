#pragma once

#include "dgsem/core/2d/reference_element_2d.hpp"

#include <Eigen/Dense>

namespace dgsem {

struct MeshTopology2D {
  int numElements = 0;
  int numGlobalNodes = 0;
  int numFaces = 0;
  int numFacesPerElement = 0;
  int numFaceNodes = 0;

  Eigen::VectorXd nodeX;
  Eigen::VectorXd nodeY;
  Eigen::MatrixXi elementToNode;
  Eigen::MatrixXi faceToNode;
  Eigen::MatrixXi faceToElement;
  Eigen::VectorXi faceBoundaryTags;
  Eigen::MatrixXi elementToFace;
  Eigen::MatrixXi faceNeighbors;
  Eigen::MatrixXi faceNeighborFaces;
  Eigen::MatrixXi faceNodeMatchings;
  Eigen::MatrixXi faceNodeOrientations;
  Eigen::MatrixXi boundaryTags;

  bool empty() const noexcept { return numElements == 0; }
};

struct FaceGeometry2D {
  Eigen::VectorXd x;
  Eigen::VectorXd y;
  Eigen::VectorXd nx;
  Eigen::VectorXd ny;
  Eigen::VectorXd sJ;
};

class Mesh2D {
 public:
  enum BoundaryTag {
    kInteriorBoundary = 0,
    kLeftBoundary = 1,
    kRightBoundary = 2,
    kBottomBoundary = 3,
    kTopBoundary = 4,
  };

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
  const Eigen::VectorXi& faceBoundaryTags() const noexcept { return topology().faceBoundaryTags; }
  const Eigen::MatrixXi& elementToFace() const noexcept { return topology().elementToFace; }
  const Eigen::MatrixXi& faceNeighbors() const noexcept { return topology().faceNeighbors; }
  const Eigen::MatrixXi& faceNeighborFaces() const noexcept {
    return topology().faceNeighborFaces;
  }
  const Eigen::MatrixXi& faceNodeMatchings() const noexcept {
    return topology().faceNodeMatchings;
  }
  const Eigen::MatrixXi& faceNodeOrientations() const noexcept {
    return topology().faceNodeOrientations;
  }
  const Eigen::MatrixXi& boundaryTags() const noexcept { return topology().boundaryTags; }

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

  int faceNodeMatching(int element, int localFace, int localNode) const noexcept {
    return faceNodeMatchings()(localFace * numFaceNodes() + localNode, element);
  }

  int faceNodeOrientation(int element, int localFace) const noexcept {
    return faceNodeOrientations()(localFace, element);
  }

  bool faceNodesAreReversed(int element, int localFace) const noexcept {
    return faceNodeOrientation(element, localFace) < 0;
  }
};

class CartesianQuadMeshGenerator2D {
 public:
  static MeshTopology2D buildTopology(double xMin, double xMax, double yMin, double yMax,
                                      int numElementsX, int numElementsY, int numFaceNodes);
};

class CartesianQuadMesh2D final : public Mesh2D {
 public:
  CartesianQuadMesh2D(double xMin, double xMax, double yMin, double yMax,
                      int numElementsX, int numElementsY,
                      const OrthonormalLegendre2D& reference);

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

  const Eigen::MatrixXd& x() const noexcept override { return x_; }
  const Eigen::MatrixXd& y() const noexcept override { return y_; }
  const Eigen::MatrixXd& xr() const noexcept override { return xr_; }
  const Eigen::MatrixXd& xs() const noexcept override { return xs_; }
  const Eigen::MatrixXd& yr() const noexcept override { return yr_; }
  const Eigen::MatrixXd& ys() const noexcept override { return ys_; }
  const Eigen::MatrixXd& jacobians() const noexcept override { return J_; }
  const Eigen::MatrixXd& rx() const noexcept override { return rx_; }
  const Eigen::MatrixXd& sx() const noexcept override { return sx_; }
  const Eigen::MatrixXd& ry() const noexcept override { return ry_; }
  const Eigen::MatrixXd& sy() const noexcept override { return sy_; }
  const Eigen::MatrixXd& faceNodeX() const noexcept override { return faceNodeX_; }
  const Eigen::MatrixXd& faceNodeY() const noexcept override { return faceNodeY_; }
  const Eigen::MatrixXd& faceNormalsX() const noexcept override { return faceNormalsX_; }
  const Eigen::MatrixXd& faceNormalsY() const noexcept override { return faceNormalsY_; }
  const Eigen::MatrixXd& faceJacobians() const noexcept override { return faceJacobians_; }
  FaceGeometry2D faceGeometry(int element, int localFace) const override;

 private:
  void buildPhysicalGeometry(const OrthonormalLegendre2D& reference);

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

  Eigen::MatrixXd x_;
  Eigen::MatrixXd y_;
  Eigen::MatrixXd xr_;
  Eigen::MatrixXd xs_;
  Eigen::MatrixXd yr_;
  Eigen::MatrixXd ys_;
  Eigen::MatrixXd J_;
  Eigen::MatrixXd rx_;
  Eigen::MatrixXd sx_;
  Eigen::MatrixXd ry_;
  Eigen::MatrixXd sy_;
  Eigen::MatrixXd faceNodeX_;
  Eigen::MatrixXd faceNodeY_;
  Eigen::MatrixXd faceNormalsX_;
  Eigen::MatrixXd faceNormalsY_;
  Eigen::MatrixXd faceJacobians_;
};

}  // namespace dgsem
