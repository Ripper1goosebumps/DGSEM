#pragma once

#include <Eigen/Dense>

namespace dgsem {

struct FaceGeometry2D {
  Eigen::VectorXd x;
  Eigen::VectorXd y;
  Eigen::VectorXd nx;
  Eigen::VectorXd ny;
  Eigen::VectorXd sJ;
};

struct ElementGeometryCache2D {
  Eigen::MatrixXd x;
  Eigen::MatrixXd y;
  Eigen::MatrixXd xr;
  Eigen::MatrixXd xs;
  Eigen::MatrixXd yr;
  Eigen::MatrixXd ys;
  Eigen::MatrixXd jacobian;
  Eigen::MatrixXd rx;
  Eigen::MatrixXd sx;
  Eigen::MatrixXd ry;
  Eigen::MatrixXd sy;
  Eigen::MatrixXd faceNodeX;
  Eigen::MatrixXd faceNodeY;
  Eigen::MatrixXd faceNormalsX;
  Eigen::MatrixXd faceNormalsY;
  Eigen::MatrixXd faceJacobians;

  bool empty() const noexcept { return x.size() == 0; }
};

}  // namespace dgsem
