#pragma once

#include "dgsem/core/3d/amr/cell_id_3d.hpp"

#include <array>
#include <cstddef>
#include <map>
#include <optional>
#include <vector>

namespace dgsem {

// Hierarchical storage for a forest of complete octrees. Like Trixi's
// SerialTree, every cell is either a leaf or owns all eight children, and cells
// are exposed in depth-first order.
//
// The unbalanced operations intentionally do not enforce the 2:1 rule. That
// rule requires face-neighbor information from the adaptive connectivity layer
// and will wrap these primitives in the next implementation step.
class OctForest3D final {
 public:
  explicit OctForest3D(std::size_t numRoots);

  std::size_t numRoots() const noexcept { return roots_.size(); }
  std::size_t numCells() const noexcept { return cells_.size(); }
  std::size_t numLeaves() const noexcept { return numLeaves_; }

  const std::vector<CellId3D>& rootCells() const noexcept { return roots_; }
  std::vector<CellId3D> cells() const;
  std::vector<CellId3D> leafCells() const;

  bool contains(const CellId3D& cell) const noexcept;
  bool isLeaf(const CellId3D& cell) const;
  bool hasChildren(const CellId3D& cell) const;
  std::optional<CellId3D> parent(const CellId3D& cell) const;
  std::array<CellId3D, 8> children(const CellId3D& cell) const;

  int minimumLeafLevel() const noexcept;
  int maximumLeafLevel() const noexcept;

  bool canRefine(const CellId3D& cell,
                 int maxLevel = CellId3D::kMaxLevel) const noexcept;
  bool canCoarsen(const CellId3D& parentCell, int minLevel = 0) const noexcept;

  // Refine existing leaf cells by one level without enforcing 2:1 balance.
  // The request is validated as a whole before the forest is changed.
  std::vector<CellId3D> refineUnbalanced(const std::vector<CellId3D>& leafCells,
                                         int maxLevel = CellId3D::kMaxLevel);
  std::vector<CellId3D> refineUnbalanced(const CellId3D& leafCell,
                                         int maxLevel = CellId3D::kMaxLevel);

  // Coarsen parent cells whose complete set of eight children are leaves.
  // Requests are processed from deepest to shallowest, matching Trixi's
  // one-level hierarchy semantics while allowing an explicitly requested
  // multi-level collapse in one atomic batch.
  std::vector<CellId3D>
  coarsenUnbalanced(const std::vector<CellId3D>& parentCells, int minLevel = 0);
  std::vector<CellId3D> coarsenUnbalanced(const CellId3D& parentCell,
                                          int minLevel = 0);

  // Refine every leaf below targetLevel. This is balanced within each root by
  // construction and is mainly useful for initial meshes and tests.
  std::vector<CellId3D> refineUniformly(int targetLevel);

  // Throw std::logic_error if a hierarchy invariant is violated.
  void validate() const;

 private:
  struct CellRecord {
    bool hasChildren = false;
  };

  using CellStorage = std::map<CellId3D, CellRecord>;

  static std::array<CellId3D, 8> derivedChildren(const CellId3D& cell);
  static std::vector<CellId3D> sortedUnique(const std::vector<CellId3D>& cells);

  const CellRecord& requireCell(const CellId3D& cell,
                                const char* operation) const;

  std::vector<CellId3D> roots_;
  CellStorage cells_;
  std::size_t numLeaves_ = 0;
};

} // namespace dgsem
