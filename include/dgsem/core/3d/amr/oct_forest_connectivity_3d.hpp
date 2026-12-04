#pragma once
#include "dgsem/core/3d/amr/adaptive_leaf_data_3d.hpp"
#include "dgsem/core/3d/mesh_cache_3d.hpp"
#include <array>
#include <functional>
#include <string>

namespace dgsem {
struct AdaptiveFace3D {
  CellId3D cell;
  int localFace = -1;
  friend bool operator==(const AdaptiveFace3D& a, const AdaptiveFace3D& b) {
    return a.cell == b.cell && a.localFace == b.localFace;
  }
  friend bool operator<(const AdaptiveFace3D& a, const AdaptiveFace3D& b) {
    return a.cell != b.cell ? a.cell < b.cell : a.localFace < b.localFace;
  }
};
struct AdaptiveInterface3D {
  AdaptiveFace3D primary, secondary;
  FacePermutation3D secondaryPermutation;
  Eigen::Vector3d translation = Eigen::Vector3d::Zero();
  bool periodic = false;
};
struct AdaptiveBoundaryFace3D {
  AdaptiveFace3D face;
  std::string boundaryName;
};
struct AdaptiveMortar3D {
  AdaptiveFace3D coarse;
  // Position = u_bit + 2*v_bit in the COARSE face's parameter frame.
  std::array<AdaptiveFace3D, 4> fineFaces;
  // Maps the coarse-frame local subface coordinates to each fine face.
  std::array<FacePermutation3D, 4> finePermutations;
  bool coarseIsPrimary = false;
  Eigen::Vector3d coarseToFineTranslation = Eigen::Vector3d::Zero();
  bool periodic = false;
};
struct OctForestConnectivity3D {
  std::vector<AdaptiveInterface3D> interfaces;
  std::vector<AdaptiveBoundaryFace3D> boundaryFaces;
  std::vector<AdaptiveMortar3D> mortars;
  std::uint64_t numCoveredLeafFaces() const noexcept {
    return 2ULL * interfaces.size() + boundaryFaces.size() +
           5ULL * mortars.size();
  }
};
struct BalancedRefinementResult3D {
  std::vector<CellId3D> requestedRefinedParents, balanceRefinedParents;
  bool meshChanged() const noexcept {
    return !requestedRefinedParents.empty() || !balanceRefinedParents.empty();
  }
};
struct BalancedCoarseningResult3D {
  std::vector<CellId3D> coarsenedParents, skippedParents;
  bool meshChanged() const noexcept { return !coarsenedParents.empty(); }
};

// Root topology is small and immutable. Leaf matching uses integer dyadic
// rectangles, not physical-coordinate tolerances or quadratic face searches.
class OctForestConnectivityBuilder3D final {
 public:
  explicit OctForestConnectivityBuilder3D(const MeshTopology3D& rootTopology);
  std::size_t numRoots() const noexcept { return numRoots_; }
  OctForestConnectivity3D build(const OctForest3D& forest) const;
  OctForestConnectivity3D build(const AdaptiveLeafLayout3D& layout) const;
  // knownLeaves can be a partial owned + face-ghost + topology-halo set. Only
  // owned faces are required to have neighbors. A relevant mortar requires
  // all four fine stable IDs, but unrelated remote faces need no neighbors.
  OctForestConnectivity3D
  buildLocal(const AdaptiveLeafLayout3D& knownLeaves,
             const std::function<bool(const CellId3D&)>& ownsLeaf) const;
  // At most six exact-leaf candidates (coarser, equal, four finer) across
  // one face. Root permutations/periodic links are applied in logical space.
  std::vector<AdaptiveFace3D> candidateNeighbors(const AdaptiveFace3D&) const;
  bool isTwoToOneBalanced(const OctForest3D& forest) const;
  std::vector<CellId3D>
  requiredBalanceRefinements(const OctForest3D& forest) const;
  std::vector<CellId3D>
  enforceTwoToOneBalance(OctForest3D& forest,
                         int maxLevel = CellId3D::kMaxLevel) const;
  BalancedRefinementResult3D
  refineBalanced(OctForest3D& forest, const std::vector<CellId3D>& requested,
                 int maxLevel = CellId3D::kMaxLevel) const;
  BalancedRefinementResult3D
  refineBalanced(OctForest3D& forest, const CellId3D& requested,
                 int maxLevel = CellId3D::kMaxLevel) const {
    return refineBalanced(forest, std::vector<CellId3D>{requested}, maxLevel);
  }
  BalancedCoarseningResult3D
  coarsenBalanced(OctForest3D& forest, const std::vector<CellId3D>& parents,
                  int minLevel = 0) const;

 private:
  std::size_t numRoots_;
  MeshComputationCache3D roots_;
};
} // namespace dgsem
