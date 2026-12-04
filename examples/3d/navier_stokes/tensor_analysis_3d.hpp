#pragma once

#include <Eigen/Dense>

namespace dgsem::examples::ns3d {

// O(m^3) scratch, never a dense m^3-by-n^3 interpolation matrix.
inline Eigen::VectorXd interpolate(const Eigen::VectorXd& u, const Eigen::MatrixXd& p) {
  const int n=p.cols(), m=p.rows();
  Eigen::VectorXd r(m*n*n), s(m*m*n), result(m*m*m);
  for (int k=0; k<n; ++k) for (int j=0; j<n; ++j) for (int i=0; i<m; ++i) {
    double value=0;
    for (int l=0; l<n; ++l) value+=p(i,l)*u(l+n*(j+n*k));
    r(i+m*(j+n*k))=value;
  }
  for (int k=0; k<n; ++k) for (int j=0; j<m; ++j) for (int i=0; i<m; ++i) {
    double value=0;
    for (int l=0; l<n; ++l) value+=p(j,l)*r(i+m*(l+n*k));
    s(i+m*(j+m*k))=value;
  }
  for (int k=0; k<m; ++k) for (int j=0; j<m; ++j) for (int i=0; i<m; ++i) {
    double value=0;
    for (int l=0; l<n; ++l) value+=p(k,l)*s(i+m*(j+m*l));
    result(i+m*(j+m*k))=value;
  }
  return result;
}

}  // namespace dgsem::examples::ns3d
