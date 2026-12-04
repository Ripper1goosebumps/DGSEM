#pragma once

#include "dgsem/core/3d/amr/adaptive_leaf_data_3d.hpp"
#include "dgsem/core/3d/reference_element_3d.hpp"

#include <array>

namespace dgsem {

// Tensor-product parent/child transfer operators following Trixi's
// LobattoLegendreAdaptorL2: forward operators interpolate to either half of
// [-1, 1], while reverse operators use a Gauss-node discrete L2 projection.
class DGSEMAMRTransfer3D final {
 public:
  explicit DGSEMAMRTransfer3D(const OrthonormalLegendre3D& reference);

  int numNodes1D() const noexcept { return numNodes1D_; }
  int numNodes3D() const noexcept {
    return numNodes1D_ * numNodes1D_ * numNodes1D_;
  }

  const Eigen::MatrixXd& forwardLower() const noexcept { return forwardLower_; }
  const Eigen::MatrixXd& forwardUpper() const noexcept { return forwardUpper_; }
  const Eigen::MatrixXd& reverseLower() const noexcept { return reverseLower_; }
  const Eigen::MatrixXd& reverseUpper() const noexcept { return reverseUpper_; }

  Eigen::VectorXd
  prolongToChild(const Eigen::Ref<const Eigen::VectorXd>& parentValues,
                 OctChild3D child) const;
  Eigen::VectorXd
  prolongFromAncestor(const Eigen::Ref<const Eigen::VectorXd>& ancestorValues,
                      const CellId3D& ancestor,
                      const CellId3D& descendant) const;
  Eigen::VectorXd
  restrictFromChildren(const std::array<Eigen::VectorXd, 8>& childValues) const;

  // Transfer all variables between two complete forest leaf partitions.
  // Unchanged cells are copied, descendants are recursively prolonged, and
  // ancestors are recursively restricted from complete eight-child families.
  AdaptiveField3D transfer(const AdaptiveField3D& oldField,
                           const OctForest3D& newForest) const;

  // Geometry-aware conservative transfer. Following Trixi's curved-mesh
  // path, transfer the root-reference weighted quantity
  //     8^level * J_leaf * u
  // and divide by the corresponding new factor afterwards.
  AdaptiveField3D
  transferConservative(const AdaptiveField3D& oldField,
                       const AdaptiveLeafGeometry3D& oldGeometry,
                       const OctForest3D& newForest,
                       const AdaptiveLeafGeometry3D& newGeometry) const;

 private:
  Eigen::VectorXd
  applyTensorProduct(const Eigen::Ref<const Eigen::VectorXd>& values,
                     const Eigen::MatrixXd& operatorR,
                     const Eigen::MatrixXd& operatorS,
                     const Eigen::MatrixXd& operatorT) const;

  int numNodes1D_ = 0;
  Eigen::MatrixXd forwardLower_;
  Eigen::MatrixXd forwardUpper_;
  Eigen::MatrixXd reverseLower_;
  Eigen::MatrixXd reverseUpper_;
};

} // namespace dgsem
