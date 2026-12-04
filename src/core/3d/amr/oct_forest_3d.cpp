#include "dgsem/core/3d/amr/oct_forest_3d.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace dgsem {
namespace {

[[noreturn]] void throwInvalidCell(const char* operation) {
  throw std::invalid_argument(std::string(operation) +
                              " requires a cell contained in the forest.");
}

} // namespace

OctForest3D::OctForest3D(std::size_t numRoots) {
  if (numRoots == 0) {
    throw std::invalid_argument("OctForest3D requires at least one root cell.");
  }
  if (numRoots > static_cast<std::size_t>(CellId3D::kInvalidRootId)) {
    throw std::invalid_argument(
        "OctForest3D root count exceeds the CellId3D root-ID range.");
  }

  roots_.reserve(numRoots);
  for (std::size_t rootIndex = 0; rootIndex < numRoots; ++rootIndex) {
    const CellId3D root =
        CellId3D::root(static_cast<CellId3D::RootId>(rootIndex));
    roots_.push_back(root);
    cells_.emplace(root, CellRecord{});
  }
  numLeaves_ = numRoots;
  validate();
}

std::vector<CellId3D> OctForest3D::cells() const {
  std::vector<CellId3D> result;
  result.reserve(cells_.size());
  for (const auto& entry : cells_) {
    result.push_back(entry.first);
  }
  return result;
}

std::vector<CellId3D> OctForest3D::leafCells() const {
  std::vector<CellId3D> result;
  result.reserve(numLeaves_);
  for (const auto& entry : cells_) {
    if (!entry.second.hasChildren) {
      result.push_back(entry.first);
    }
  }
  return result;
}

bool OctForest3D::contains(const CellId3D& cell) const noexcept {
  return cell.valid() && cells_.find(cell) != cells_.end();
}

bool OctForest3D::isLeaf(const CellId3D& cell) const {
  return !requireCell(cell, "OctForest3D::isLeaf").hasChildren;
}

bool OctForest3D::hasChildren(const CellId3D& cell) const {
  return requireCell(cell, "OctForest3D::hasChildren").hasChildren;
}

std::optional<CellId3D> OctForest3D::parent(const CellId3D& cell) const {
  requireCell(cell, "OctForest3D::parent");
  const std::optional<CellId3D> parentCell = cell.parent();
  if (parentCell.has_value() && !contains(parentCell.value())) {
    throw std::logic_error("OctForest3D contains a cell without its parent.");
  }
  return parentCell;
}

std::array<CellId3D, 8> OctForest3D::children(const CellId3D& cell) const {
  const CellRecord& record = requireCell(cell, "OctForest3D::children");
  if (!record.hasChildren) {
    throw std::logic_error("OctForest3D leaf cell has no children.");
  }

  const std::array<CellId3D, 8> result = derivedChildren(cell);
  for (const CellId3D& child : result) {
    if (!contains(child)) {
      throw std::logic_error(
          "OctForest3D parent is missing one or more child cells.");
    }
  }
  return result;
}

int OctForest3D::minimumLeafLevel() const noexcept {
  int minimumLevel = CellId3D::kMaxLevel;
  for (const auto& entry : cells_) {
    if (!entry.second.hasChildren) {
      minimumLevel = std::min(minimumLevel, entry.first.level());
    }
  }
  return minimumLevel;
}

int OctForest3D::maximumLeafLevel() const noexcept {
  int maximumLevel = 0;
  for (const auto& entry : cells_) {
    if (!entry.second.hasChildren) {
      maximumLevel = std::max(maximumLevel, entry.first.level());
    }
  }
  return maximumLevel;
}

bool OctForest3D::canRefine(const CellId3D& cell, int maxLevel) const noexcept {
  if (maxLevel < 0 || maxLevel > CellId3D::kMaxLevel) {
    return false;
  }
  const auto found = cells_.find(cell);
  return found != cells_.end() && !found->second.hasChildren &&
         cell.level() < maxLevel;
}

bool OctForest3D::canCoarsen(const CellId3D& parentCell,
                             int minLevel) const noexcept {
  if (minLevel < 0 || minLevel > CellId3D::kMaxLevel ||
      parentCell.level() < minLevel) {
    return false;
  }

  const auto parentEntry = cells_.find(parentCell);
  if (parentEntry == cells_.end() || !parentEntry->second.hasChildren) {
    return false;
  }

  const std::array<CellId3D, 8> childCells = derivedChildren(parentCell);
  for (const CellId3D& child : childCells) {
    const auto childEntry = cells_.find(child);
    if (childEntry == cells_.end() || childEntry->second.hasChildren) {
      return false;
    }
  }
  return true;
}

std::vector<CellId3D>
OctForest3D::refineUnbalanced(const std::vector<CellId3D>& requestedLeafCells,
                              int maxLevel) {
  if (maxLevel < 0 || maxLevel > CellId3D::kMaxLevel) {
    throw std::invalid_argument(
        "OctForest3D refinement maxLevel is outside the encoding range.");
  }

  const std::vector<CellId3D> refinedParents = sortedUnique(requestedLeafCells);
  for (const CellId3D& parentCell : refinedParents) {
    const CellRecord& record =
        requireCell(parentCell, "OctForest3D::refineUnbalanced");
    if (record.hasChildren) {
      throw std::logic_error("OctForest3D cannot refine a non-leaf cell.");
    }
    if (parentCell.level() >= maxLevel) {
      throw std::out_of_range("OctForest3D refinement would exceed maxLevel.");
    }
  }

  CellStorage stagedCells = cells_;
  std::size_t stagedLeafCount = numLeaves_;
  for (const CellId3D& parentCell : refinedParents) {
    auto parentEntry = stagedCells.find(parentCell);
    parentEntry->second.hasChildren = true;
    for (const CellId3D& child : derivedChildren(parentCell)) {
      const bool inserted = stagedCells.emplace(child, CellRecord{}).second;
      if (!inserted) {
        throw std::logic_error(
            "OctForest3D refinement encountered an existing child cell.");
      }
    }
    stagedLeafCount += 7;
  }

  cells_.swap(stagedCells);
  numLeaves_ = stagedLeafCount;
  validate();
  return refinedParents;
}

std::vector<CellId3D> OctForest3D::refineUnbalanced(const CellId3D& leafCell,
                                                    int maxLevel) {
  return refineUnbalanced(std::vector<CellId3D>{leafCell}, maxLevel);
}

std::vector<CellId3D> OctForest3D::coarsenUnbalanced(
    const std::vector<CellId3D>& requestedParentCells, int minLevel) {
  if (minLevel < 0 || minLevel > CellId3D::kMaxLevel) {
    throw std::invalid_argument(
        "OctForest3D coarsening minLevel is outside the encoding range.");
  }

  std::vector<CellId3D> coarsenedParents = sortedUnique(requestedParentCells);
  for (const CellId3D& parentCell : coarsenedParents) {
    requireCell(parentCell, "OctForest3D::coarsenUnbalanced");
    if (parentCell.level() < minLevel) {
      throw std::out_of_range(
          "OctForest3D coarsening would go below minLevel.");
    }
  }

  std::vector<CellId3D> processingOrder = coarsenedParents;
  std::sort(processingOrder.begin(), processingOrder.end(),
            [](const CellId3D& lhs, const CellId3D& rhs) {
              if (lhs.level() != rhs.level()) {
                return lhs.level() > rhs.level();
              }
              return lhs < rhs;
            });

  CellStorage stagedCells = cells_;
  std::size_t stagedLeafCount = numLeaves_;
  for (const CellId3D& parentCell : processingOrder) {
    auto parentEntry = stagedCells.find(parentCell);
    if (parentEntry == stagedCells.end()) {
      throwInvalidCell("OctForest3D::coarsenUnbalanced");
    }
    if (!parentEntry->second.hasChildren) {
      throw std::logic_error("OctForest3D cannot coarsen a leaf cell.");
    }

    const std::array<CellId3D, 8> childCells = derivedChildren(parentCell);
    for (const CellId3D& child : childCells) {
      const auto childEntry = stagedCells.find(child);
      if (childEntry == stagedCells.end()) {
        throw std::logic_error(
            "OctForest3D coarsening found an incomplete child family.");
      }
      if (childEntry->second.hasChildren) {
        throw std::logic_error(
            "OctForest3D can only coarsen a parent whose children are leaves.");
      }
    }

    for (const CellId3D& child : childCells) {
      stagedCells.erase(child);
    }
    parentEntry = stagedCells.find(parentCell);
    parentEntry->second.hasChildren = false;
    stagedLeafCount -= 7;
  }

  cells_.swap(stagedCells);
  numLeaves_ = stagedLeafCount;
  validate();
  return coarsenedParents;
}

std::vector<CellId3D> OctForest3D::coarsenUnbalanced(const CellId3D& parentCell,
                                                     int minLevel) {
  return coarsenUnbalanced(std::vector<CellId3D>{parentCell}, minLevel);
}

std::vector<CellId3D> OctForest3D::refineUniformly(int targetLevel) {
  if (targetLevel < 0 || targetLevel > CellId3D::kMaxLevel) {
    throw std::invalid_argument(
        "OctForest3D uniform target level is outside the encoding range.");
  }
  if (maximumLeafLevel() > targetLevel) {
    throw std::invalid_argument("OctForest3D cannot uniformly refine to a "
                                "level below an existing leaf.");
  }

  std::vector<CellId3D> allRefinedParents;
  while (minimumLeafLevel() < targetLevel) {
    std::vector<CellId3D> leavesToRefine;
    for (const CellId3D& leaf : leafCells()) {
      if (leaf.level() < targetLevel) {
        leavesToRefine.push_back(leaf);
      }
    }
    std::vector<CellId3D> refined =
        refineUnbalanced(leavesToRefine, targetLevel);
    allRefinedParents.insert(allRefinedParents.end(), refined.begin(),
                             refined.end());
  }
  return allRefinedParents;
}

void OctForest3D::validate() const {
  if (roots_.empty()) {
    throw std::logic_error("OctForest3D has no root cells.");
  }
  if (cells_.size() < roots_.size()) {
    throw std::logic_error("OctForest3D has fewer cells than roots.");
  }

  for (std::size_t rootIndex = 0; rootIndex < roots_.size(); ++rootIndex) {
    const CellId3D expectedRoot =
        CellId3D::root(static_cast<CellId3D::RootId>(rootIndex));
    if (roots_[rootIndex] != expectedRoot ||
        cells_.find(expectedRoot) == cells_.end()) {
      throw std::logic_error(
          "OctForest3D root IDs must be contiguous and present in storage.");
    }
  }

  std::size_t countedLeaves = 0;
  std::size_t countedInternalCells = 0;
  for (const auto& entry : cells_) {
    const CellId3D& cell = entry.first;
    const CellRecord& record = entry.second;

    if (!cell.valid() || cell.rootId() >= roots_.size()) {
      throw std::logic_error("OctForest3D contains an invalid root ID.");
    }

    const std::optional<CellId3D> parentCell = cell.parent();
    if (parentCell.has_value()) {
      const auto parentEntry = cells_.find(parentCell.value());
      if (parentEntry == cells_.end() || !parentEntry->second.hasChildren) {
        throw std::logic_error(
            "OctForest3D contains an orphan cell or a leaf with descendants.");
      }
    } else if (cell != roots_[cell.rootId()]) {
      throw std::logic_error(
          "OctForest3D contains an unexpected level-zero cell.");
    }

    if (record.hasChildren) {
      ++countedInternalCells;
      if (cell.level() >= CellId3D::kMaxLevel) {
        throw std::logic_error(
            "OctForest3D contains children beyond the CellId3D level limit.");
      }
      for (const CellId3D& child : derivedChildren(cell)) {
        if (cells_.find(child) == cells_.end()) {
          throw std::logic_error(
              "OctForest3D internal cell does not have all eight children.");
        }
      }
    } else {
      ++countedLeaves;
      if (cell.level() < CellId3D::kMaxLevel) {
        for (const CellId3D& child : derivedChildren(cell)) {
          if (cells_.find(child) != cells_.end()) {
            throw std::logic_error(
                "OctForest3D leaf cell unexpectedly has a child in storage.");
          }
        }
      }
    }
  }

  if (countedLeaves != numLeaves_) {
    throw std::logic_error("OctForest3D cached leaf count is inconsistent.");
  }
  if (cells_.size() != roots_.size() + 8 * countedInternalCells) {
    throw std::logic_error(
        "OctForest3D full-tree cell count invariant is violated.");
  }
  if (countedLeaves != roots_.size() + 7 * countedInternalCells) {
    throw std::logic_error(
        "OctForest3D full-tree leaf count invariant is violated.");
  }
}

std::array<CellId3D, 8> OctForest3D::derivedChildren(const CellId3D& cell) {
  std::array<CellId3D, 8> result;
  for (int c = 0; c < 8; ++c)
    result[c] = cell.child(static_cast<OctChild3D>(c));
  return result;
}

std::vector<CellId3D>
OctForest3D::sortedUnique(const std::vector<CellId3D>& requestedCells) {
  std::vector<CellId3D> result = requestedCells;
  std::sort(result.begin(), result.end());
  result.erase(std::unique(result.begin(), result.end()), result.end());
  return result;
}

const OctForest3D::CellRecord&
OctForest3D::requireCell(const CellId3D& cell, const char* operation) const {
  const auto found = cells_.find(cell);
  if (found == cells_.end()) {
    throwInvalidCell(operation);
  }
  return found->second;
}

} // namespace dgsem
