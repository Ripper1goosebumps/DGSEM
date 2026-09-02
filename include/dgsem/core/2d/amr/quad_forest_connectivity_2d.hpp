#pragma once

#include "dgsem/core/2d/amr/adaptive_leaf_data_2d.hpp"
#include "dgsem/core/2d/amr/quad_forest_2d.hpp"
#include "dgsem/core/2d/mesh_cache_2d.hpp"

#include <array>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace dgsem {

// A local face of a stable adaptive cell ID. localFace uses
// OrthonormalLegendre2D::FaceId.
struct AdaptiveFace2D {
  CellId2D cell;
  int localFace = -1;

  friend bool operator==(const AdaptiveFace2D& lhs,
                         const AdaptiveFace2D& rhs) noexcept {
    return lhs.cell == rhs.cell && lhs.localFace == rhs.localFace;
  }

  friend bool operator!=(const AdaptiveFace2D& lhs,
                         const AdaptiveFace2D& rhs) noexcept {
    return !(lhs == rhs);
  }

  friend bool operator<(const AdaptiveFace2D& lhs,
                        const AdaptiveFace2D& rhs) noexcept {
    if (lhs.cell != rhs.cell) {
      return lhs.cell < rhs.cell;
    }
    return lhs.localFace < rhs.localFace;
  }
};

struct AdaptiveInterface2D {
  AdaptiveFace2D primary;
  AdaptiveFace2D secondary;
  bool secondaryNodesReversed = false;
  bool periodic = false;
};

struct AdaptiveBoundaryFace2D {
  AdaptiveFace2D face;
  std::string boundaryName;
};

// A 2:1 nonconforming interface. fineFaces[0] and fineFaces[1] are ordered
// along the coarse face's local nodal direction. coarseIsPrimary records which
// side inherited the root interface's primary role.
struct AdaptiveMortar2D {
  AdaptiveFace2D coarse;
  std::array<AdaptiveFace2D, 2> fineFaces;
  bool coarseIsPrimary = false;
  bool fineNodesReversed = false;
  bool periodic = false;
};

struct QuadForestConnectivity2D {
  std::vector<AdaptiveInterface2D> interfaces;
  std::vector<AdaptiveBoundaryFace2D> boundaryFaces;
  std::vector<AdaptiveMortar2D> mortars;

  // Count leaf-local faces represented by this connectivity. A conforming
  // interface owns two faces, a boundary owns one, and a 2:1 mortar owns
  // three.
  std::size_t numCoveredLeafFaces() const noexcept {
    return 2 * interfaces.size() + boundaryFaces.size() +
           3 * mortars.size();
  }
};

struct BalancedRefinementResult2D {
  std::vector<CellId2D> requestedRefinedParents;
  std::vector<CellId2D> balanceRefinedParents;

  bool meshChanged() const noexcept {
    return !requestedRefinedParents.empty() ||
           !balanceRefinedParents.empty();
  }
};

struct BalancedCoarseningResult2D {
  std::vector<CellId2D> coarsenedParents;
  std::vector<CellId2D> skippedParents;

  bool meshChanged() const noexcept { return !coarsenedParents.empty(); }
};

// Builds leaf-level connectivity on top of an immutable conforming coarse
// quadrilateral topology. Refinement inside each root is resolved from Morton
// coordinates; root-to-root and periodic orientation is inherited from
// MeshComputationCache2D.
class QuadForestConnectivityBuilder2D final {
 public:
  explicit QuadForestConnectivityBuilder2D(
      const MeshTopology2D& rootTopology);

  std::size_t numRoots() const noexcept { return numRoots_; }

  // The forest must satisfy face-wise 2:1 balance. A level jump greater than
  // one is diagnosed here and will be handled by the balance layer.
  QuadForestConnectivity2D build(const QuadForest2D& forest) const;
  QuadForestConnectivity2D build(
      const AdaptiveLeafLayout2D& layout) const;

  // Build only records touching leaves selected by ownsLeaf. This is the
  // transaction-time publication primitive used by distributed AMR: every
  // owned face is represented exactly once, while remote mortar siblings are
  // retained only as topology references.
  QuadForestConnectivity2D buildLocal(
      const AdaptiveLeafLayout2D& layout,
      const std::function<bool(const CellId2D&)>& ownsLeaf) const;

  bool isTwoToOneBalanced(const QuadForest2D& forest) const;
  bool isTwoToOneBalanced(const AdaptiveLeafLayout2D& layout) const;

  // Return the unique coarse leaves that must be refined in the next
  // face-wise 2:1 balancing sweep. This read-only primitive is shared by the
  // serial and distributed balance drivers so root-interface orientation and
  // periodic-neighbor handling cannot diverge between them.
  std::vector<CellId2D> requiredBalanceRefinements(
      const QuadForest2D& forest) const;
  std::vector<CellId2D> requiredBalanceRefinements(
      const AdaptiveLeafLayout2D& layout) const;

  // Iteratively refine the coarser side of every face-neighbor level jump,
  // matching Trixi's refine_unbalanced! followed by rebalance! structure.
  // The operation is atomic: max-level failure leaves forest unchanged.
  std::vector<CellId2D> enforceTwoToOneBalance(
      QuadForest2D& forest,
      int maxLevel = CellId2D::kMaxLevel) const;

  BalancedRefinementResult2D refineBalanced(
      QuadForest2D& forest, const std::vector<CellId2D>& requestedLeafCells,
      int maxLevel = CellId2D::kMaxLevel) const;
  BalancedRefinementResult2D refineBalanced(
      QuadForest2D& forest, const CellId2D& requestedLeafCell,
      int maxLevel = CellId2D::kMaxLevel) const;

  // Process requested parents deepest first. A structurally valid coarsening
  // that would violate face-wise 2:1 balance is skipped rather than repaired
  // by unrelated refinement.
  BalancedCoarseningResult2D coarsenBalanced(
      QuadForest2D& forest, const std::vector<CellId2D>& requestedParentCells,
      int minLevel = 0) const;
  BalancedCoarseningResult2D coarsenBalanced(
      QuadForest2D& forest, const CellId2D& requestedParentCell,
      int minLevel = 0) const;

  // Forest-free topology transaction used by distributed AMR. The layout is
  // replaced atomically only after every accepted coarsening preserves a
  // complete leaf partition and face-wise 2:1 balance.
  BalancedCoarseningResult2D coarsenBalanced(
      AdaptiveLeafLayout2D& layout,
      const std::vector<CellId2D>& requestedParentCells,
      int minLevel = 0) const;

 private:
  std::size_t numRoots_ = 0;
  MeshComputationCache2D rootConnectivity_;
};

}  // namespace dgsem
