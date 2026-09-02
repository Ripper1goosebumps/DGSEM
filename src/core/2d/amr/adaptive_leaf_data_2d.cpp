#include "dgsem/core/2d/amr/adaptive_leaf_data_2d.hpp"

#include "dgsem/core/2d/amr/dgsem_amr_transfer_2d.hpp"
#include "dgsem/core/2d/mesh_2d.hpp"
#include "dgsem/core/2d/quad/curvilinear_quad_geometry_2d.hpp"
#include "dgsem/core/2d/quad/quad_geometry_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace dgsem {
namespace {

void validateVolumeGeometryShape(const Eigen::MatrixXd& matrix, int rows,
                                 int columns, const char* name) {
  if (matrix.rows() != rows || matrix.cols() != columns) {
    throw std::invalid_argument(std::string("Adaptive leaf geometry ") + name +
                                " shape is inconsistent with its layout.");
  }
}

void validateFaceGeometryShape(const Eigen::MatrixXd& matrix, int rows,
                               int columns, const char* name) {
  if (matrix.rows() != rows || matrix.cols() != columns) {
    throw std::invalid_argument(std::string("Adaptive leaf face geometry ") +
                                name +
                                " shape is inconsistent with its layout.");
  }
}

ElementGeometryCache2D makeEmptyAdaptiveGeometry(
    const OrthonormalLegendre2D& reference) {
  ElementGeometryCache2D geometry;
  const int numNodes = reference.numNodes();
  const int numFaceRows =
      OrthonormalLegendre2D::kNumFaces * reference.numFaceNodes();
  geometry.x.setZero(numNodes, 0);
  geometry.y.setZero(numNodes, 0);
  geometry.xr.setZero(numNodes, 0);
  geometry.xs.setZero(numNodes, 0);
  geometry.yr.setZero(numNodes, 0);
  geometry.ys.setZero(numNodes, 0);
  geometry.jacobian.setZero(numNodes, 0);
  geometry.rx.setZero(numNodes, 0);
  geometry.sx.setZero(numNodes, 0);
  geometry.ry.setZero(numNodes, 0);
  geometry.sy.setZero(numNodes, 0);
  geometry.faceNodeX.setZero(numFaceRows, 0);
  geometry.faceNodeY.setZero(numFaceRows, 0);
  geometry.faceNormalsX.setZero(numFaceRows, 0);
  geometry.faceNormalsY.setZero(numFaceRows, 0);
  geometry.faceJacobians.setZero(numFaceRows, 0);
  return geometry;
}

bool consumeCompleteLeafSubtree(const CellId2D& cell,
                                const std::vector<CellId2D>& leaves,
                                std::size_t& nextLeaf) {
  if (nextLeaf >= leaves.size() ||
      !cell.isAncestorOf(leaves[nextLeaf])) {
    return false;
  }
  if (leaves[nextLeaf] == cell) {
    ++nextLeaf;
    return true;
  }
  if (cell.level() >= CellId2D::kMaxLevel) {
    return false;
  }
  for (const QuadChild2D child : {
           QuadChild2D::kLowerLeft, QuadChild2D::kLowerRight,
           QuadChild2D::kUpperLeft, QuadChild2D::kUpperRight}) {
    if (!consumeCompleteLeafSubtree(cell.child(child), leaves, nextLeaf)) {
      return false;
    }
  }
  return true;
}

}  // namespace

AdaptiveLeafLayout2D::AdaptiveLeafLayout2D(const QuadForest2D& forest)
    : AdaptiveLeafLayout2D(forest.numRoots(), forest.leafCells()) {
  forest.validate();
}

AdaptiveLeafLayout2D::AdaptiveLeafLayout2D(
    std::size_t numRoots, std::vector<CellId2D> leafCells)
    : numRoots_(numRoots), leafCells_(std::move(leafCells)) {
  if (numRoots_ == 0 ||
      numRoots_ > static_cast<std::size_t>(CellId2D::kInvalidRootId)) {
    throw std::invalid_argument(
        "Adaptive leaf layout requires a valid nonzero root count.");
  }
  if (leafCells_.empty()) {
    throw std::invalid_argument(
        "Adaptive leaf layout requires at least one leaf.");
  }
  if (leafCells_.size() >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error(
        "Adaptive leaf count exceeds the compact Field2D index range.");
  }

  if (!std::is_sorted(leafCells_.begin(), leafCells_.end())) {
    throw std::invalid_argument(
        "Adaptive leaf layout requires root-major Morton leaf ordering.");
  }

  for (const CellId2D& leaf : leafCells_) {
    if (!leaf.valid() ||
        static_cast<std::size_t>(leaf.rootId()) >= numRoots_) {
      throw std::invalid_argument(
          "Adaptive leaf layout contains an invalid stable cell ID.");
    }
  }

  std::size_t nextLeaf = 0;
  for (std::size_t root = 0; root < numRoots_; ++root) {
    if (!consumeCompleteLeafSubtree(
            CellId2D::root(static_cast<CellId2D::RootId>(root)),
            leafCells_, nextLeaf)) {
      throw std::invalid_argument(
          "Adaptive leaf layout does not completely cover every root cell.");
    }
  }
  if (nextLeaf != leafCells_.size()) {
    throw std::invalid_argument(
        "Adaptive leaf layout contains overlapping ancestor leaves.");
  }

  elementByCell_.reserve(leafCells_.size());
  for (std::size_t element = 0; element < leafCells_.size(); ++element) {
    const bool inserted =
        elementByCell_
            .emplace(leafCells_[element], static_cast<int>(element))
            .second;
    if (!inserted) {
      throw std::logic_error(
          "Adaptive leaf layout contains a duplicate stable cell ID.");
    }
  }
}

int AdaptiveLeafLayout2D::maximumLeafLevel() const noexcept {
  int maximumLevel = 0;
  for (const CellId2D& leaf : leafCells_) {
    maximumLevel = std::max(maximumLevel, leaf.level());
  }
  return maximumLevel;
}

bool AdaptiveLeafLayout2D::contains(const CellId2D& cell) const noexcept {
  return elementByCell_.find(cell) != elementByCell_.end();
}

int AdaptiveLeafLayout2D::elementIndex(const CellId2D& cell) const {
  const auto found = elementByCell_.find(cell);
  if (found == elementByCell_.end()) {
    throw std::out_of_range(
        "Adaptive leaf layout does not contain the requested cell.");
  }
  return found->second;
}

const CellId2D& AdaptiveLeafLayout2D::cell(int elementIndex) const {
  if (elementIndex < 0 ||
      elementIndex >= static_cast<int>(leafCells_.size())) {
    throw std::out_of_range(
        "Adaptive leaf layout element index is out of range.");
  }
  return leafCells_[static_cast<std::size_t>(elementIndex)];
}

void AdaptiveLeafLayout2D::validateForest(
    const QuadForest2D& forest) const {
  forest.validate();
  if (forest.numRoots() != numRoots_ || forest.leafCells() != leafCells_) {
    throw std::invalid_argument(
        "Adaptive leaf layout does not match the forest leaf partition.");
  }
}

AdaptiveField2D::AdaptiveField2D(int numVars, int numNodesPerElement,
                                 const QuadForest2D& forest)
    : AdaptiveField2D(numVars, numNodesPerElement,
                      AdaptiveLeafLayout2D(forest)) {}

AdaptiveField2D::AdaptiveField2D(int numVars, int numNodesPerElement,
                                 AdaptiveLeafLayout2D layout)
    : layout_(std::move(layout)),
      values_(numVars, numNodesPerElement, layout_.numElements()) {}

void AdaptiveField2D::validateForest(const QuadForest2D& forest) const {
  layout_.validateForest(forest);
  if (values_.numElements() != layout_.numElements()) {
    throw std::logic_error(
        "Adaptive field column count does not match its leaf layout.");
  }
  for (int variable = 0; variable < values_.numVars(); ++variable) {
    if (values_.var(variable).rows() != values_.numNodesPerElement() ||
        values_.var(variable).cols() != values_.numElements()) {
      throw std::logic_error(
          "Adaptive field matrix shape does not match its metadata.");
    }
  }
}

AdaptiveLeafGeometry2D::AdaptiveLeafGeometry2D(
    AdaptiveLeafLayout2D layout, ElementGeometryCache2D elements)
    : layout_(std::move(layout)), elements_(std::move(elements)) {
  const int numElements = layout_.numElements();
  if (elements_.x.rows() < 1 || elements_.x.cols() != numElements) {
    throw std::invalid_argument(
        "Adaptive leaf geometry requires nonempty nodal coordinates for every "
        "leaf.");
  }
  const int numNodes = static_cast<int>(elements_.x.rows());
  validateVolumeGeometryShape(elements_.y, numNodes, numElements, "y");
  validateVolumeGeometryShape(elements_.xr, numNodes, numElements, "xr");
  validateVolumeGeometryShape(elements_.xs, numNodes, numElements, "xs");
  validateVolumeGeometryShape(elements_.yr, numNodes, numElements, "yr");
  validateVolumeGeometryShape(elements_.ys, numNodes, numElements, "ys");
  validateVolumeGeometryShape(elements_.jacobian, numNodes, numElements,
                              "jacobian");
  validateVolumeGeometryShape(elements_.rx, numNodes, numElements, "rx");
  validateVolumeGeometryShape(elements_.sx, numNodes, numElements, "sx");
  validateVolumeGeometryShape(elements_.ry, numNodes, numElements, "ry");
  validateVolumeGeometryShape(elements_.sy, numNodes, numElements, "sy");

  const int numFaceRows = static_cast<int>(elements_.faceNodeX.rows());
  if (numFaceRows < 1) {
    throw std::invalid_argument(
        "Adaptive leaf geometry requires nonempty face geometry.");
  }
  validateFaceGeometryShape(elements_.faceNodeY, numFaceRows, numElements,
                            "y");
  validateFaceGeometryShape(elements_.faceNormalsX, numFaceRows, numElements,
                            "normal x");
  validateFaceGeometryShape(elements_.faceNormalsY, numFaceRows, numElements,
                            "normal y");
  validateFaceGeometryShape(elements_.faceJacobians, numFaceRows, numElements,
                            "jacobian");
}

FaceGeometry2D AdaptiveLeafGeometry2D::faceGeometry(
    const CellId2D& cell, int localFace, int numFaceNodes) const {
  return extractQuadFaceGeometry2D(elements_, layout_.elementIndex(cell),
                                   localFace, numFaceNodes);
}

void AdaptiveLeafGeometry2D::validateForest(
    const QuadForest2D& forest) const {
  layout_.validateForest(forest);
}

AdaptiveLeafGeometry2D buildAdaptiveLeafGeometry2D(
    const Mesh2D& rootMesh, const QuadForest2D& forest,
    const OrthonormalLegendre2D& reference,
    const DGSEMAMRTransfer2D& transfer) {
  forest.validate();
  if (reference.degree() < 1) {
    throw std::invalid_argument(
        "Adaptive leaf geometry requires polynomial degree at least one.");
  }
  if (static_cast<std::size_t>(rootMesh.numElements()) !=
      forest.numRoots()) {
    throw std::invalid_argument(
        "Adaptive leaf geometry root mesh/forest count mismatch.");
  }
  if (rootMesh.numNodesPerElement() != reference.numNodes() ||
      transfer.numNodes2D() != reference.numNodes()) {
    throw std::invalid_argument(
        "Adaptive leaf geometry requires matching root, reference, and "
        "transfer node counts.");
  }

  AdaptiveLeafLayout2D layout(forest);
  ElementGeometryCache2D elements;
  elements.x.setZero(reference.numNodes(), layout.numElements());
  elements.y.setZero(reference.numNodes(), layout.numElements());
  for (int element = 0; element < layout.numElements(); ++element) {
    const CellId2D& leaf = layout.cell(element);
    const CellId2D root = CellId2D::root(leaf.rootId());
    elements.x.col(element) = transfer.prolongFromAncestor(
        rootMesh.x().col(static_cast<int>(leaf.rootId())), root, leaf);
    elements.y.col(element) = transfer.prolongFromAncestor(
        rootMesh.y().col(static_cast<int>(leaf.rootId())), root, leaf);
  }

  rebuildDiscreteCurvilinearMetricTerms2D(elements, reference);
  return AdaptiveLeafGeometry2D(std::move(layout), std::move(elements));
}

ElementGeometryCache2D buildAdaptiveCellGeometry2D(
    const Mesh2D& rootMesh, const std::vector<CellId2D>& cells,
    const OrthonormalLegendre2D& reference,
    const DGSEMAMRTransfer2D& transfer) {
  if (reference.degree() < 1 ||
      rootMesh.numNodesPerElement() != reference.numNodes() ||
      transfer.numNodes2D() != reference.numNodes()) {
    throw std::invalid_argument(
        "Adaptive cell geometry requires matching root, reference, and "
        "transfer node counts with degree at least one.");
  }
  if (cells.empty()) {
    return makeEmptyAdaptiveGeometry(reference);
  }

  ElementGeometryCache2D elements;
  elements.x.setZero(reference.numNodes(),
                     static_cast<int>(cells.size()));
  elements.y.setZero(reference.numNodes(),
                     static_cast<int>(cells.size()));
  for (int element = 0; element < static_cast<int>(cells.size());
       ++element) {
    const CellId2D& leaf = cells[static_cast<std::size_t>(element)];
    if (!leaf.valid() ||
        leaf.rootId() >= static_cast<CellId2D::RootId>(
                             rootMesh.numElements())) {
      throw std::invalid_argument(
          "Adaptive cell geometry received an invalid root CellId2D.");
    }
    const CellId2D root = CellId2D::root(leaf.rootId());
    elements.x.col(element) = transfer.prolongFromAncestor(
        rootMesh.x().col(static_cast<int>(leaf.rootId())), root, leaf);
    elements.y.col(element) = transfer.prolongFromAncestor(
        rootMesh.y().col(static_cast<int>(leaf.rootId())), root, leaf);
  }
  rebuildDiscreteCurvilinearMetricTerms2D(elements, reference);
  return elements;
}

}  // namespace dgsem
