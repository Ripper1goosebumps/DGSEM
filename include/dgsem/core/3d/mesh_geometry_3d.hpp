#pragma once

#include <Eigen/Dense>

namespace dgsem {

struct FaceGeometry3D {
  Eigen::VectorXd x;
  Eigen::VectorXd y;
  Eigen::VectorXd z;
  Eigen::VectorXd nx;
  Eigen::VectorXd ny;
  Eigen::VectorXd nz;
  Eigen::VectorXd sJ;
  // Outward scaled normal sJ * n. This is the authoritative face metric;
  // unit normals and surface Jacobians are retained as derived views for
  // numerical fluxes, boundary conditions, and output.
  Eigen::VectorXd scaledNormalX;
  Eigen::VectorXd scaledNormalY;
  Eigen::VectorXd scaledNormalZ;
};

struct ElementGeometryCache3D {
  Eigen::MatrixXd x;
  Eigen::MatrixXd y;
  Eigen::MatrixXd z;

  Eigen::MatrixXd xr;
  Eigen::MatrixXd xs;
  Eigen::MatrixXd xt;
  Eigen::MatrixXd yr;
  Eigen::MatrixXd ys;
  Eigen::MatrixXd yt;
  Eigen::MatrixXd zr;
  Eigen::MatrixXd zs;
  Eigen::MatrixXd zt;

  Eigen::MatrixXd jacobian;

  // Inverse mapping metrics. The first letter is the reference coordinate;
  // the second is the physical coordinate, e.g. sx = ds/dx.
  Eigen::MatrixXd rx;
  Eigen::MatrixXd sx;
  Eigen::MatrixXd tx;
  Eigen::MatrixXd ry;
  Eigen::MatrixXd sy;
  Eigen::MatrixXd ty;
  Eigen::MatrixXd rz;
  Eigen::MatrixXd sz;
  Eigen::MatrixXd tz;

  // Scaled contravariant vectors Ja^1, Ja^2, Ja^3.
  Eigen::MatrixXd ja1x;
  Eigen::MatrixXd ja1y;
  Eigen::MatrixXd ja1z;
  Eigen::MatrixXd ja2x;
  Eigen::MatrixXd ja2y;
  Eigen::MatrixXd ja2z;
  Eigen::MatrixXd ja3x;
  Eigen::MatrixXd ja3y;
  Eigen::MatrixXd ja3z;

  Eigen::MatrixXd faceNodeX;
  Eigen::MatrixXd faceNodeY;
  Eigen::MatrixXd faceNodeZ;
  Eigen::MatrixXd faceNormalsX;
  Eigen::MatrixXd faceNormalsY;
  Eigen::MatrixXd faceNormalsZ;
  Eigen::MatrixXd faceJacobians;
  Eigen::MatrixXd faceScaledNormalsX;
  Eigen::MatrixXd faceScaledNormalsY;
  Eigen::MatrixXd faceScaledNormalsZ;

  bool empty() const noexcept { return x.size() == 0; }
};

}  // namespace dgsem
