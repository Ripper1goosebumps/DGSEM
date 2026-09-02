#include "dgsem/core/2d/amr/quad_forest_2d.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace dgsem {
namespace {

[[noreturn]] void throwInvalidCell(const char* operation) {
  throw std::invalid_argument(std::string(operation) +
                              " requires a cell contained in the forest.");
}

}  // namespace

QuadForest2D::QuadForest2D(std::size_t numRoots) {
  if (numRoots == 0) {
    throw std::invalid_argument("QuadForest2D requires at least one root cell.");
  }
  if (numRoots > static_cast<std::size_t>(CellId2D::kInvalidRootId)) {
    throw std::invalid_argument(
        "QuadForest2D root count exceeds the CellId2D root-ID range.");
  }

  roots_.reserve(numRoots);
  for (std::size_t rootIndex = 0; rootIndex < numRoots; ++rootIndex) {
    const CellId2D root =
        CellId2D::root(static_cast<CellId2D::RootId>(rootIndex));
    roots_.push_back(root);
    cells_.emplace(root, CellRecord{});
  }
  numLeaves_ = numRoots;
  validate();
}

std::vector<CellId2D> QuadForest2D::cells() const {
  std::vector<CellId2D> result;
  result.reserve(cells_.size());
  for (const auto& entry : cells_) {
    result.push_back(entry.first);
  }
  return result;
}

std::vector<CellId2D> QuadForest2D::leafCells() const {
  std::vector<CellId2D> result;
  result.reserve(numLeaves_);
  for (const auto& entry : cells_) {
    if (!entry.second.hasChildren) {
      result.push_back(entry.first);
    }
  }
  return result;
}

bool QuadForest2D::contains(const CellId2D& cell) const noexcept {
  return cell.valid() && cells_.find(cell) != cells_.end();
}

bool QuadForest2D::isLeaf(const CellId2D& cell) const {
  return !requireCell(cell, "QuadForest2D::isLeaf").hasChildren;
}

bool QuadForest2D::hasChildren(const CellId2D& cell) const {
  return requireCell(cell, "QuadForest2D::hasChildren").hasChildren;
}

std::optional<CellId2D> QuadForest2D::parent(const CellId2D& cell) const {
  requireCell(cell, "QuadForest2D::parent");
  const std::optional<CellId2D> parentCell = cell.parent();
  if (parentCell.has_value() && !contains(parentCell.value())) {
    throw std::logic_error("QuadForest2D contains a cell without its parent.");
  }
  return parentCell;
}

std::array<CellId2D, 4> QuadForest2D::children(
    const CellId2D& cell) const {
  const CellRecord& record = requireCell(cell, "QuadForest2D::children");
  if (!record.hasChildren) {
    throw std::logic_error("QuadForest2D leaf cell has no children.");
  }

  const std::array<CellId2D, 4> result = derivedChildren(cell);
  for (const CellId2D& child : result) {
    if (!contains(child)) {
      throw std::logic_error(
          "QuadForest2D parent is missing one or more child cells.");
    }
  }
  return result;
}

int QuadForest2D::minimumLeafLevel() const noexcept {
  int minimumLevel = CellId2D::kMaxLevel;
  for (const auto& entry : cells_) {
    if (!entry.second.hasChildren) {
      minimumLevel = std::min(minimumLevel, entry.first.level());
    }
  }
  return minimumLevel;
}

int QuadForest2D::maximumLeafLevel() const noexcept {
  int maximumLevel = 0;
  for (const auto& entry : cells_) {
    if (!entry.second.hasChildren) {
      maximumLevel = std::max(maximumLevel, entry.first.level());
    }
  }
  return maximumLevel;
}

bool QuadForest2D::canRefine(const CellId2D& cell,
                             int maxLevel) const noexcept {
  if (maxLevel < 0 || maxLevel > CellId2D::kMaxLevel) {
    return false;
  }
  const auto found = cells_.find(cell);
  return found != cells_.end() && !found->second.hasChildren &&
         cell.level() < maxLevel;
}

bool QuadForest2D::canCoarsen(const CellId2D& parentCell,
                              int minLevel) const noexcept {
  if (minLevel < 0 || minLevel > CellId2D::kMaxLevel ||
      parentCell.level() < minLevel) {
    return false;
  }

  const auto parentEntry = cells_.find(parentCell);
  if (parentEntry == cells_.end() || !parentEntry->second.hasChildren) {
    return false;
  }

  const std::array<CellId2D, 4> childCells = derivedChildren(parentCell);
  for (const CellId2D& child : childCells) {
    const auto childEntry = cells_.find(child);
    if (childEntry == cells_.end() || childEntry->second.hasChildren) {
      return false;
    }
  }
  return true;
}

std::vector<CellId2D> QuadForest2D::refineUnbalanced(
    const std::vector<CellId2D>& requestedLeafCells, int maxLevel) {
  if (maxLevel < 0 || maxLevel > CellId2D::kMaxLevel) {
    throw std::invalid_argument(
        "QuadForest2D refinement maxLevel is outside the encoding range.");
  }

  const std::vector<CellId2D> refinedParents =
      sortedUnique(requestedLeafCells);
  for (const CellId2D& parentCell : refinedParents) {
    const CellRecord& record =
        requireCell(parentCell, "QuadForest2D::refineUnbalanced");
    if (record.hasChildren) {
      throw std::logic_error(
          "QuadForest2D cannot refine a non-leaf cell.");
    }
    if (parentCell.level() >= maxLevel) {
      throw std::out_of_range(
          "QuadForest2D refinement would exceed maxLevel.");
    }
  }

  CellStorage stagedCells = cells_;
  std::size_t stagedLeafCount = numLeaves_;
  for (const CellId2D& parentCell : refinedParents) {
    auto parentEntry = stagedCells.find(parentCell);
    parentEntry->second.hasChildren = true;
    for (const CellId2D& child : derivedChildren(parentCell)) {
      const bool inserted = stagedCells.emplace(child, CellRecord{}).second;
      if (!inserted) {
        throw std::logic_error(
            "QuadForest2D refinement encountered an existing child cell.");
      }
    }
    stagedLeafCount += 3;
  }

  cells_.swap(stagedCells);
  numLeaves_ = stagedLeafCount;
  validate();
  return refinedParents;
}

std::vector<CellId2D> QuadForest2D::refineUnbalanced(
    const CellId2D& leafCell, int maxLevel) {
  return refineUnbalanced(std::vector<CellId2D>{leafCell}, maxLevel);
}

std::vector<CellId2D> QuadForest2D::coarsenUnbalanced(
    const std::vector<CellId2D>& requestedParentCells, int minLevel) {
  if (minLevel < 0 || minLevel > CellId2D::kMaxLevel) {
    throw std::invalid_argument(
        "QuadForest2D coarsening minLevel is outside the encoding range.");
  }

  std::vector<CellId2D> coarsenedParents =
      sortedUnique(requestedParentCells);
  for (const CellId2D& parentCell : coarsenedParents) {
    requireCell(parentCell, "QuadForest2D::coarsenUnbalanced");
    if (parentCell.level() < minLevel) {
      throw std::out_of_range(
          "QuadForest2D coarsening would go below minLevel.");
    }
  }

  std::vector<CellId2D> processingOrder = coarsenedParents;
  std::sort(processingOrder.begin(), processingOrder.end(),
            [](const CellId2D& lhs, const CellId2D& rhs) {
              if (lhs.level() != rhs.level()) {
                return lhs.level() > rhs.level();
              }
              return lhs < rhs;
            });

  CellStorage stagedCells = cells_;
  std::size_t stagedLeafCount = numLeaves_;
  for (const CellId2D& parentCell : processingOrder) {
    auto parentEntry = stagedCells.find(parentCell);
    if (parentEntry == stagedCells.end()) {
      throwInvalidCell("QuadForest2D::coarsenUnbalanced");
    }
    if (!parentEntry->second.hasChildren) {
      throw std::logic_error(
          "QuadForest2D cannot coarsen a leaf cell.");
    }

    const std::array<CellId2D, 4> childCells =
        derivedChildren(parentCell);
    for (const CellId2D& child : childCells) {
      const auto childEntry = stagedCells.find(child);
      if (childEntry == stagedCells.end()) {
        throw std::logic_error(
            "QuadForest2D coarsening found an incomplete child family.");
      }
      if (childEntry->second.hasChildren) {
        throw std::logic_error(
            "QuadForest2D can only coarsen a parent whose children are leaves.");
      }
    }

    for (const CellId2D& child : childCells) {
      stagedCells.erase(child);
    }
    parentEntry = stagedCells.find(parentCell);
    parentEntry->second.hasChildren = false;
    stagedLeafCount -= 3;
  }

  cells_.swap(stagedCells);
  numLeaves_ = stagedLeafCount;
  validate();
  return coarsenedParents;
}

std::vector<CellId2D> QuadForest2D::coarsenUnbalanced(
    const CellId2D& parentCell, int minLevel) {
  return coarsenUnbalanced(std::vector<CellId2D>{parentCell}, minLevel);
}

std::vector<CellId2D> QuadForest2D::refineUniformly(int targetLevel) {
  if (targetLevel < 0 || targetLevel > CellId2D::kMaxLevel) {
    throw std::invalid_argument(
        "QuadForest2D uniform target level is outside the encoding range.");
  }
  if (maximumLeafLevel() > targetLevel) {
    throw std::invalid_argument(
        "QuadForest2D cannot uniformly refine to a level below an existing leaf.");
  }

  std::vector<CellId2D> allRefinedParents;
  while (minimumLeafLevel() < targetLevel) {
    std::vector<CellId2D> leavesToRefine;
    for (const CellId2D& leaf : leafCells()) {
      if (leaf.level() < targetLevel) {
        leavesToRefine.push_back(leaf);
      }
    }
    std::vector<CellId2D> refined =
        refineUnbalanced(leavesToRefine, targetLevel);
    allRefinedParents.insert(allRefinedParents.end(), refined.begin(),
                             refined.end());
  }
  return allRefinedParents;
}

void QuadForest2D::validate() const {
  if (roots_.empty()) {
    throw std::logic_error("QuadForest2D has no root cells.");
  }
  if (cells_.size() < roots_.size()) {
    throw std::logic_error("QuadForest2D has fewer cells than roots.");
  }

  for (std::size_t rootIndex = 0; rootIndex < roots_.size(); ++rootIndex) {
    const CellId2D expectedRoot =
        CellId2D::root(static_cast<CellId2D::RootId>(rootIndex));
    if (roots_[rootIndex] != expectedRoot ||
        cells_.find(expectedRoot) == cells_.end()) {
      throw std::logic_error(
          "QuadForest2D root IDs must be contiguous and present in storage.");
    }
  }

  std::size_t countedLeaves = 0;
  std::size_t countedInternalCells = 0;
  for (const auto& entry : cells_) {
    const CellId2D& cell = entry.first;
    const CellRecord& record = entry.second;

    if (!cell.valid() || cell.rootId() >= roots_.size()) {
      throw std::logic_error("QuadForest2D contains an invalid root ID.");
    }

    const std::optional<CellId2D> parentCell = cell.parent();
    if (parentCell.has_value()) {
      const auto parentEntry = cells_.find(parentCell.value());
      if (parentEntry == cells_.end() || !parentEntry->second.hasChildren) {
        throw std::logic_error(
            "QuadForest2D contains an orphan cell or a leaf with descendants.");
      }
    } else if (cell != roots_[cell.rootId()]) {
      throw std::logic_error(
          "QuadForest2D contains an unexpected level-zero cell.");
    }

    if (record.hasChildren) {
      ++countedInternalCells;
      if (cell.level() >= CellId2D::kMaxLevel) {
        throw std::logic_error(
            "QuadForest2D contains children beyond the CellId2D level limit.");
      }
      for (const CellId2D& child : derivedChildren(cell)) {
        if (cells_.find(child) == cells_.end()) {
          throw std::logic_error(
              "QuadForest2D internal cell does not have all four children.");
        }
      }
    } else {
      ++countedLeaves;
      if (cell.level() < CellId2D::kMaxLevel) {
        for (const CellId2D& child : derivedChildren(cell)) {
          if (cells_.find(child) != cells_.end()) {
            throw std::logic_error(
                "QuadForest2D leaf cell unexpectedly has a child in storage.");
          }
        }
      }
    }
  }

  if (countedLeaves != numLeaves_) {
    throw std::logic_error("QuadForest2D cached leaf count is inconsistent.");
  }
  if (cells_.size() != roots_.size() + 4 * countedInternalCells) {
    throw std::logic_error(
        "QuadForest2D full-tree cell count invariant is violated.");
  }
  if (countedLeaves != roots_.size() + 3 * countedInternalCells) {
    throw std::logic_error(
        "QuadForest2D full-tree leaf count invariant is violated.");
  }
}

std::array<CellId2D, 4> QuadForest2D::derivedChildren(
    const CellId2D& cell) {
  return {cell.child(QuadChild2D::kLowerLeft),
          cell.child(QuadChild2D::kLowerRight),
          cell.child(QuadChild2D::kUpperLeft),
          cell.child(QuadChild2D::kUpperRight)};
}

std::vector<CellId2D> QuadForest2D::sortedUnique(
    const std::vector<CellId2D>& requestedCells) {
  std::vector<CellId2D> result = requestedCells;
  std::sort(result.begin(), result.end());
  result.erase(std::unique(result.begin(), result.end()), result.end());
  return result;
}

const QuadForest2D::CellRecord& QuadForest2D::requireCell(
    const CellId2D& cell, const char* operation) const {
  const auto found = cells_.find(cell);
  if (found == cells_.end()) {
    throwInvalidCell(operation);
  }
  return found->second;
}

}  // namespace dgsem
