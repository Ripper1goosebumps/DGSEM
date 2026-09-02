#pragma once

#include "dgsem/core/2d/amr/cell_id_2d.hpp"

#include <array>
#include <cstddef>
#include <map>
#include <optional>
#include <vector>

namespace dgsem {

// Hierarchical storage for a forest of complete quadtrees. Like Trixi's
// SerialTree, every cell is either a leaf or owns all four children, and cells
// are exposed in depth-first order.
//
// The unbalanced operations intentionally do not enforce the 2:1 rule. That
// rule requires face-neighbor information from the adaptive connectivity layer
// and will wrap these primitives in the next implementation step.
class QuadForest2D final {
 public:
  explicit QuadForest2D(std::size_t numRoots);

  std::size_t numRoots() const noexcept { return roots_.size(); }
  std::size_t numCells() const noexcept { return cells_.size(); }
  std::size_t numLeaves() const noexcept { return numLeaves_; }

  const std::vector<CellId2D>& rootCells() const noexcept { return roots_; }
  std::vector<CellId2D> cells() const;
  std::vector<CellId2D> leafCells() const;

  bool contains(const CellId2D& cell) const noexcept;
  bool isLeaf(const CellId2D& cell) const;
  bool hasChildren(const CellId2D& cell) const;
  std::optional<CellId2D> parent(const CellId2D& cell) const;
  std::array<CellId2D, 4> children(const CellId2D& cell) const;

  int minimumLeafLevel() const noexcept;
  int maximumLeafLevel() const noexcept;

  bool canRefine(const CellId2D& cell,
                 int maxLevel = CellId2D::kMaxLevel) const noexcept;
  bool canCoarsen(const CellId2D& parentCell,
                  int minLevel = 0) const noexcept;

  // Refine existing leaf cells by one level without enforcing 2:1 balance.
  // The request is validated as a whole before the forest is changed.
  std::vector<CellId2D> refineUnbalanced(
      const std::vector<CellId2D>& leafCells,
      int maxLevel = CellId2D::kMaxLevel);
  std::vector<CellId2D> refineUnbalanced(
      const CellId2D& leafCell, int maxLevel = CellId2D::kMaxLevel);

  // Coarsen parent cells whose complete set of four children are leaves.
  // Requests are processed from deepest to shallowest, matching Trixi's
  // one-level hierarchy semantics while allowing an explicitly requested
  // multi-level collapse in one atomic batch.
  std::vector<CellId2D> coarsenUnbalanced(
      const std::vector<CellId2D>& parentCells, int minLevel = 0);
  std::vector<CellId2D> coarsenUnbalanced(const CellId2D& parentCell,
                                          int minLevel = 0);

  // Refine every leaf below targetLevel. This is balanced within each root by
  // construction and is mainly useful for initial meshes and tests.
  std::vector<CellId2D> refineUniformly(int targetLevel);

  // Throw std::logic_error if a hierarchy invariant is violated.
  void validate() const;

 private:
  struct CellRecord {
    bool hasChildren = false;
  };

  using CellStorage = std::map<CellId2D, CellRecord>;

  static std::array<CellId2D, 4> derivedChildren(const CellId2D& cell);
  static std::vector<CellId2D> sortedUnique(
      const std::vector<CellId2D>& cells);

  const CellRecord& requireCell(const CellId2D& cell,
                                const char* operation) const;

  std::vector<CellId2D> roots_;
  CellStorage cells_;
  std::size_t numLeaves_ = 0;
};

}  // namespace dgsem
