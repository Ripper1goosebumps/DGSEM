#pragma once

#include "dgsem/core/2d/amr/quad_forest_2d.hpp"
#include "dgsem/core/2d/field_2d.hpp"
#include "dgsem/core/2d/mesh_geometry_2d.hpp"

#include <cstddef>
#include <unordered_map>
#include <vector>

namespace dgsem {

class DGSEMAMRTransfer2D;
class Mesh2D;
class OrthonormalLegendre2D;

// Stable cell IDs paired with the compact element-column ordering used by
// Field2D and ElementGeometryCache2D. The ordering is root-major depth-first
// Morton ordering.
class AdaptiveLeafLayout2D final {
 public:
  explicit AdaptiveLeafLayout2D(const QuadForest2D& forest);
  AdaptiveLeafLayout2D(std::size_t numRoots,
                       std::vector<CellId2D> leafCells);

  std::size_t numRoots() const noexcept { return numRoots_; }
  int numElements() const noexcept {
    return static_cast<int>(leafCells_.size());
  }
  const std::vector<CellId2D>& leafCells() const noexcept {
    return leafCells_;
  }
  int maximumLeafLevel() const noexcept;

  bool contains(const CellId2D& cell) const noexcept;
  int elementIndex(const CellId2D& cell) const;
  const CellId2D& cell(int elementIndex) const;
  void validateForest(const QuadForest2D& forest) const;

  friend bool operator==(const AdaptiveLeafLayout2D& lhs,
                         const AdaptiveLeafLayout2D& rhs) noexcept {
    return lhs.numRoots_ == rhs.numRoots_ &&
           lhs.leafCells_ == rhs.leafCells_;
  }

  friend bool operator!=(const AdaptiveLeafLayout2D& lhs,
                         const AdaptiveLeafLayout2D& rhs) noexcept {
    return !(lhs == rhs);
  }

 private:
  std::size_t numRoots_ = 0;
  std::vector<CellId2D> leafCells_;
  std::unordered_map<CellId2D, int, CellId2DHash> elementByCell_;
};

class AdaptiveField2D final {
 public:
  AdaptiveField2D(int numVars, int numNodesPerElement,
                  const QuadForest2D& forest);
  AdaptiveField2D(int numVars, int numNodesPerElement,
                  AdaptiveLeafLayout2D layout);

  int numVars() const noexcept { return values_.numVars(); }
  int numNodesPerElement() const noexcept {
    return values_.numNodesPerElement();
  }
  int numElements() const noexcept { return values_.numElements(); }

  const AdaptiveLeafLayout2D& layout() const noexcept { return layout_; }
  Field2D& values() noexcept { return values_; }
  const Field2D& values() const noexcept { return values_; }
  Eigen::MatrixXd& var(int variable) { return values_.var(variable); }
  const Eigen::MatrixXd& var(int variable) const {
    return values_.var(variable);
  }

  int elementIndex(const CellId2D& cell) const {
    return layout_.elementIndex(cell);
  }
  void validateForest(const QuadForest2D& forest) const;

 private:
  AdaptiveLeafLayout2D layout_;
  Field2D values_;
};

class AdaptiveLeafGeometry2D final {
 public:
  AdaptiveLeafGeometry2D(AdaptiveLeafLayout2D layout,
                         ElementGeometryCache2D elements);

  const AdaptiveLeafLayout2D& layout() const noexcept { return layout_; }
  const ElementGeometryCache2D& elements() const noexcept { return elements_; }
  int elementIndex(const CellId2D& cell) const {
    return layout_.elementIndex(cell);
  }

  FaceGeometry2D faceGeometry(const CellId2D& cell, int localFace,
                              int numFaceNodes) const;
  void validateForest(const QuadForest2D& forest) const;

 private:
  AdaptiveLeafLayout2D layout_;
  ElementGeometryCache2D elements_;
};

// Interpolate each root element's nodal coordinate mapping down its Morton
// paths and rebuild leaf-local metric terms. The root mesh remains immutable.
AdaptiveLeafGeometry2D buildAdaptiveLeafGeometry2D(
    const Mesh2D& rootMesh, const QuadForest2D& forest,
    const OrthonormalLegendre2D& reference,
    const DGSEMAMRTransfer2D& transfer);

// Build geometry only for the supplied stable leaf IDs, preserving their
// input order. This is the distributed counterpart of
// buildAdaptiveLeafGeometry2D and supports an empty cell list.
ElementGeometryCache2D buildAdaptiveCellGeometry2D(
    const Mesh2D& rootMesh, const std::vector<CellId2D>& cells,
    const OrthonormalLegendre2D& reference,
    const DGSEMAMRTransfer2D& transfer);

}  // namespace dgsem
