#pragma once

#include "dgsem/core/3d/amr/oct_forest_3d.hpp"
#include "dgsem/core/3d/field_3d.hpp"
#include "dgsem/core/3d/mesh_geometry_3d.hpp"

#include <unordered_map>
#include <vector>

namespace dgsem {
class Mesh3D;
class OrthonormalLegendre3D;

// A compact, Morton-ordered leaf set. Unlike a serial complete forest, this
// type also represents empty ranks and partial owned/ghost/halo sets. Complete
// coverage is checked explicitly at serial topology/transfer entry points.
class AdaptiveLeafLayout3D final {
 public:
  explicit AdaptiveLeafLayout3D(const OctForest3D& forest);
  AdaptiveLeafLayout3D(std::size_t numRoots, std::vector<CellId3D> leaves);
  std::size_t numRoots() const noexcept { return numRoots_; }
  int numElements() const noexcept { return static_cast<int>(leaves_.size()); }
  const std::vector<CellId3D>& leafCells() const noexcept { return leaves_; }
  int maximumLeafLevel() const noexcept;
  bool contains(const CellId3D& cell) const noexcept;
  int elementIndex(const CellId3D& cell) const;
  const CellId3D& cell(int element) const;
  void validateCompletePartition() const;
  void validateForest(const OctForest3D& forest) const;
  friend bool operator==(const AdaptiveLeafLayout3D& a,
                         const AdaptiveLeafLayout3D& b) {
    return a.numRoots_ == b.numRoots_ && a.leaves_ == b.leaves_;
  }
  friend bool operator!=(const AdaptiveLeafLayout3D& a,
                         const AdaptiveLeafLayout3D& b) {
    return !(a == b);
  }

 private:
  std::size_t numRoots_;
  std::vector<CellId3D> leaves_;
  std::unordered_map<CellId3D, int, CellId3DHash> index_;
};

class AdaptiveField3D final {
 public:
  AdaptiveField3D(int variables, int nodes, const OctForest3D& forest);
  AdaptiveField3D(int variables, int nodes, AdaptiveLeafLayout3D layout);
  int numVars() const noexcept { return values_.numVars(); }
  int numNodesPerElement() const noexcept {
    return values_.numNodesPerElement();
  }
  int numElements() const noexcept { return values_.numElements(); }
  const AdaptiveLeafLayout3D& layout() const noexcept { return layout_; }
  Field3D& values() noexcept { return values_; }
  const Field3D& values() const noexcept { return values_; }
  Eigen::MatrixXd& var(int v) { return values_.var(v); }
  const Eigen::MatrixXd& var(int v) const { return values_.var(v); }
  int elementIndex(const CellId3D& id) const {
    return layout_.elementIndex(id);
  }

 private:
  AdaptiveLeafLayout3D layout_;
  Field3D values_;
};

class AdaptiveLeafGeometry3D final {
 public:
  AdaptiveLeafGeometry3D(AdaptiveLeafLayout3D layout,
                         ElementGeometryCache3D elements);
  const AdaptiveLeafLayout3D& layout() const noexcept { return layout_; }
  const ElementGeometryCache3D& elements() const noexcept { return elements_; }
  int elementIndex(const CellId3D& id) const {
    return layout_.elementIndex(id);
  }
  FaceGeometry3D faceGeometry(const CellId3D& id, int face,
                              int faceNodes) const;
  void validateForest(const OctForest3D& forest) const {
    layout_.validateForest(forest);
  }

 private:
  AdaptiveLeafLayout3D layout_;
  ElementGeometryCache3D elements_;
};

// First-batch geometry supports positive affine hexahedral roots (including
// Cartesian boxes). Nonaffine roots are rejected rather than approximated.
// Only the supplied leaves receive geometry; no global high-order leaf arrays.
ElementGeometryCache3D
buildAdaptiveCellGeometry3D(const Mesh3D& roots,
                            const std::vector<CellId3D>& cells,
                            const OrthonormalLegendre3D& reference);
// Same validated affine mapping as full geometry, without allocating face,
// coordinate or inverse-metric arrays during a mesh-transfer transaction.
Eigen::MatrixXd buildAdaptiveCellJacobians3D(
    const Mesh3D& roots, const std::vector<CellId3D>& cells,
    const OrthonormalLegendre3D& reference);
AdaptiveLeafGeometry3D
buildAdaptiveLeafGeometry3D(const Mesh3D& roots, const OctForest3D& forest,
                            const OrthonormalLegendre3D& reference);
} // namespace dgsem
