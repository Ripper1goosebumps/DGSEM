#include "dgsem/core/1d/mesh_1d.hpp"

#include <Eigen/Dense>

#include <stdexcept>

namespace dgsem {

Eigen::RowVectorXd Mesh1D::elementCenters() const {
  const int K = numElements();
  return 0.5 * (edges().head(K) + edges().tail(K)).transpose();
}

Eigen::MatrixXd Mesh1D::physicalNodes(const Eigen::VectorXd& referenceNodes) const {
  if (referenceNodes.size() < 1) {
    throw std::invalid_argument("referenceNodes must contain at least 1 point.");
  }

  Eigen::MatrixXd X = referenceNodes * jacobians().transpose();
  X.rowwise() += elementCenters();
  return X;
}

SegmentMesh1D::SegmentMesh1D(double xLeft, double xRight, int numElements) {
  if (numElements < 1) {
    throw std::invalid_argument("numElements must be >= 1.");
  }
  if (xRight <= xLeft) {
    throw std::invalid_argument("Require xRight > xLeft.");
  }

  Eigen::VectorXd edges(numElements + 1);
  const double h = (xRight - xLeft) / static_cast<double>(numElements);
  for (int i = 0; i <= numElements; ++i) {
    edges(i) = xLeft + h * static_cast<double>(i);
  }
  buildFromEdges(edges);
}

SegmentMesh1D::SegmentMesh1D(const Eigen::VectorXd& edges) { buildFromEdges(edges); }

void SegmentMesh1D::buildFromEdges(const Eigen::VectorXd& edges) {
  if (edges.size() < 2) {
    throw std::invalid_argument("edges must contain at least two points.");
  }

  for (int i = 0; i + 1 < edges.size(); ++i) {
    if (edges(i + 1) <= edges(i)) {
      throw std::invalid_argument("Mesh edges must be strictly increasing.");
    }
  }

  numElements_ = static_cast<int>(edges.size()) - 1;
  edges_ = edges;

  dx_ = edges_.tail(numElements_) - edges_.head(numElements_);
  J_ = 0.5 * dx_;
  rx_ = J_.cwiseInverse();
}

}  // namespace dgsem
