#pragma once

#include "dgsem/core/2d/amr/adaptive_leaf_data_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"

#include <array>

namespace dgsem {

// Tensor-product parent/child transfer operators following Trixi's
// LobattoLegendreAdaptorL2: forward operators interpolate to either half of
// [-1, 1], while reverse operators use a Gauss-node discrete L2 projection.
class DGSEMAMRTransfer2D final {
 public:
  explicit DGSEMAMRTransfer2D(
      const OrthonormalLegendre2D& reference);

  int numNodes1D() const noexcept { return numNodes1D_; }
  int numNodes2D() const noexcept { return numNodes1D_ * numNodes1D_; }

  const Eigen::MatrixXd& forwardLower() const noexcept {
    return forwardLower_;
  }
  const Eigen::MatrixXd& forwardUpper() const noexcept {
    return forwardUpper_;
  }
  const Eigen::MatrixXd& reverseLower() const noexcept {
    return reverseLower_;
  }
  const Eigen::MatrixXd& reverseUpper() const noexcept {
    return reverseUpper_;
  }

  Eigen::VectorXd prolongToChild(
      const Eigen::Ref<const Eigen::VectorXd>& parentValues,
      QuadChild2D child) const;
  Eigen::VectorXd prolongFromAncestor(
      const Eigen::Ref<const Eigen::VectorXd>& ancestorValues,
      const CellId2D& ancestor, const CellId2D& descendant) const;
  Eigen::VectorXd restrictFromChildren(
      const std::array<Eigen::VectorXd, 4>& childValues) const;

  // Transfer all variables between two complete forest leaf partitions.
  // Unchanged cells are copied, descendants are recursively prolonged, and
  // ancestors are recursively restricted from complete child families.
  AdaptiveField2D transfer(const AdaptiveField2D& oldField,
                           const QuadForest2D& newForest) const;

  // Geometry-aware conservative transfer. Following Trixi's curved-mesh
  // path, transfer the root-reference weighted quantity
  //     4^level * J_leaf * u
  // and divide by the corresponding new factor afterwards.
  AdaptiveField2D transferConservative(
      const AdaptiveField2D& oldField,
      const AdaptiveLeafGeometry2D& oldGeometry,
      const QuadForest2D& newForest,
      const AdaptiveLeafGeometry2D& newGeometry) const;

 private:
  Eigen::VectorXd applyTensorProduct(
      const Eigen::Ref<const Eigen::VectorXd>& values,
      const Eigen::MatrixXd& operatorR,
      const Eigen::MatrixXd& operatorS) const;

  int numNodes1D_ = 0;
  Eigen::MatrixXd forwardLower_;
  Eigen::MatrixXd forwardUpper_;
  Eigen::MatrixXd reverseLower_;
  Eigen::MatrixXd reverseUpper_;
};

}  // namespace dgsem
