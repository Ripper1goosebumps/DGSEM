#include "dgsem/core/3d/amr/adaptive_leaf_data_3d.hpp"
#include "dgsem/core/3d/hexa/hex_geometry_3d.hpp"
#include "dgsem/core/3d/mesh_3d.hpp"
#include "dgsem/core/3d/reference_element_3d.hpp"

#include <Eigen/LU>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>

namespace dgsem {
namespace {
bool consume(const CellId3D& id, const std::vector<CellId3D>& leaves,
             std::size_t& i) {
  if (i == leaves.size() || !id.isAncestorOf(leaves[i]))
    return false;
  if (id == leaves[i]) {
    ++i;
    return true;
  }
  if (id.level() == CellId3D::kMaxLevel)
    return false;
  for (int c = 0; c < 8; ++c)
    if (!consume(id.child(static_cast<OctChild3D>(c)), leaves, i))
      return false;
  return true;
}
struct AffineRoot {
  Eigen::Vector3d center;
  Eigen::Matrix3d mapping;
};
AffineRoot affineRoot(const Mesh3D& mesh, int element) {
  const auto& topology = mesh.topology();
  std::array<Eigen::Vector3d, 8> corners;
  if (topology.elementToNode.rows() != 8 ||
      element >= topology.elementToNode.cols())
    throw std::invalid_argument(
        "AMR geometry requires eight-node root topology.");
  for (int c = 0; c < 8; ++c) {
    const int p = topology.elementToNode(c, element);
    if (p < 0 || p >= topology.nodeX.size() || p >= topology.nodeY.size() ||
        p >= topology.nodeZ.size())
      throw std::invalid_argument("Invalid AMR root corner.");
    corners[c] = {topology.nodeX(p), topology.nodeY(p), topology.nodeZ(p)};
  }
  AffineRoot root;
  root.mapping.col(0) = (corners[1] - corners[0]) * 0.5;
  root.mapping.col(1) = (corners[3] - corners[0]) * 0.5;
  root.mapping.col(2) = (corners[4] - corners[0]) * 0.5;
  root.center = corners[0] + root.mapping * Eigen::Vector3d::Ones();
  const double determinant = root.mapping.determinant();
  if (!root.mapping.allFinite() || !root.center.allFinite() ||
      !std::isfinite(determinant) || determinant <= 0)
    throw std::invalid_argument(
        "AMR roots require positive finite affine geometry.");
  constexpr int xyz[8][3] = {{-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1},
                             {-1, -1, 1},  {1, -1, 1},  {1, 1, 1},  {-1, 1, 1}};
  const double tolerance = 256 * std::numeric_limits<double>::epsilon() *
                           std::max(root.mapping.norm(), root.center.norm());
  for (int c = 0; c < 8; ++c) {
    const Eigen::Vector3d expected =
        root.center +
        root.mapping * Eigen::Vector3d(xyz[c][0], xyz[c][1], xyz[c][2]);
    if ((expected - corners[c]).norm() > tolerance)
      throw std::invalid_argument(
          "Nonaffine root geometry is outside AMR batch-one scope.");
  }
  // Curved mappings can have the same eight corners as an affine box.
  // Check the supplied root nodal map too, so curvature is never discarded.
  const int nodes =
      static_cast<int>(std::llround(std::cbrt(mesh.numNodesPerElement())));
  if (nodes < 2 || 1LL * nodes * nodes * nodes != mesh.numNodesPerElement())
    throw std::invalid_argument("AMR roots require tensor-product LGL nodes.");
  const OrthonormalLegendre3D rootReference(nodes - 1);
  const Eigen::MatrixXd* derivatives[3][3] = {
      {&mesh.xr(), &mesh.xs(), &mesh.xt()},
      {&mesh.yr(), &mesh.ys(), &mesh.yt()},
      {&mesh.zr(), &mesh.zs(), &mesh.zt()}};
  for (int q = 0; q < mesh.numNodesPerElement(); ++q) {
    const Eigen::Vector3d expected =
        root.center + root.mapping * Eigen::Vector3d(rootReference.rNodes()(q),
                                                     rootReference.sNodes()(q),
                                                     rootReference.tNodes()(q));
    const Eigen::Vector3d actual(mesh.x()(q, element), mesh.y()(q, element),
                                 mesh.z()(q, element));
    if (!actual.allFinite() || (actual - expected).norm() > tolerance)
      throw std::invalid_argument(
          "Nonaffine root nodal map is outside AMR batch-one scope.");
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        if (!std::isfinite((*derivatives[i][j])(q, element)) ||
            std::abs((*derivatives[i][j])(q, element) - root.mapping(i, j)) >
                tolerance)
          throw std::invalid_argument(
              "Nonaffine root metrics are outside AMR batch-one scope.");
  }
  return root;
}
} // namespace

AdaptiveLeafLayout3D::AdaptiveLeafLayout3D(const OctForest3D& forest)
    : AdaptiveLeafLayout3D(forest.numRoots(), forest.leafCells()) {
  forest.validate();
}
AdaptiveLeafLayout3D::AdaptiveLeafLayout3D(std::size_t roots,
                                           std::vector<CellId3D> leaves)
    : numRoots_(roots), leaves_(std::move(leaves)) {
  if (roots == 0 || roots > CellId3D::kInvalidRootId ||
      leaves_.size() >
          static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::invalid_argument(
        "Invalid AMR root count or local Field3D size.");
  if (!std::is_sorted(leaves_.begin(), leaves_.end()))
    throw std::invalid_argument("AMR layout requires Morton-ordered leaves.");
  for (std::size_t i = 0; i < leaves_.size(); ++i) {
    const auto& id = leaves_[i];
    if (!id.valid() || id.rootId() >= roots ||
        (i && leaves_[i - 1].isAncestorOf(id)))
      throw std::invalid_argument(
          "Invalid, duplicate or overlapping AMR leaves.");
    index_.emplace(id, static_cast<int>(i));
  }
}
int AdaptiveLeafLayout3D::maximumLeafLevel() const noexcept {
  int level = 0;
  for (const auto& id : leaves_)
    level = std::max(level, id.level());
  return level;
}
bool AdaptiveLeafLayout3D::contains(const CellId3D& id) const noexcept {
  return index_.find(id) != index_.end();
}
int AdaptiveLeafLayout3D::elementIndex(const CellId3D& id) const {
  const auto i = index_.find(id);
  if (i == index_.end())
    throw std::out_of_range("Unknown AMR leaf.");
  return i->second;
}
const CellId3D& AdaptiveLeafLayout3D::cell(int e) const {
  if (e < 0 || e >= numElements())
    throw std::out_of_range("AMR element index.");
  return leaves_[e];
}
void AdaptiveLeafLayout3D::validateCompletePartition() const {
  std::size_t next = 0;
  for (std::size_t r = 0; r < numRoots_; ++r)
    if (!consume(CellId3D::root(static_cast<CellId3D::RootId>(r)), leaves_,
                 next))
      throw std::invalid_argument(
          "AMR leaves do not completely cover the root domain.");
  if (next != leaves_.size())
    throw std::invalid_argument("Overlapping AMR leaf partition.");
}
void AdaptiveLeafLayout3D::validateForest(const OctForest3D& forest) const {
  forest.validate();
  if (numRoots_ != forest.numRoots() || leaves_ != forest.leafCells())
    throw std::invalid_argument("AMR layout/forest mismatch.");
}
AdaptiveField3D::AdaptiveField3D(int variables, int nodes,
                                 const OctForest3D& forest)
    : AdaptiveField3D(variables, nodes, AdaptiveLeafLayout3D(forest)) {}
AdaptiveField3D::AdaptiveField3D(int variables, int nodes,
                                 AdaptiveLeafLayout3D layout)
    : layout_(std::move(layout)),
      values_(layout_.numElements()
                  ? Field3D(variables, nodes, layout_.numElements())
                  : Field3D::emptyWithShape(variables, nodes)) {}

AdaptiveLeafGeometry3D::AdaptiveLeafGeometry3D(AdaptiveLeafLayout3D layout,
                                               ElementGeometryCache3D elements)
    : layout_(std::move(layout)), elements_(std::move(elements)) {
  const int n = static_cast<int>(elements_.x.rows()),
            ne = layout_.numElements();
  if (n < 1 || elements_.jacobian.rows() != n ||
      elements_.jacobian.cols() != ne ||
      !(elements_.jacobian.array() > 0).all() ||
      !elements_.jacobian.allFinite())
    throw std::invalid_argument("Invalid adaptive volume geometry.");
  for (const auto* matrix :
       {&elements_.x,    &elements_.y,    &elements_.z,    &elements_.xr,
        &elements_.xs,   &elements_.xt,   &elements_.yr,   &elements_.ys,
        &elements_.yt,   &elements_.zr,   &elements_.zs,   &elements_.zt,
        &elements_.rx,   &elements_.sx,   &elements_.tx,   &elements_.ry,
        &elements_.sy,   &elements_.ty,   &elements_.rz,   &elements_.sz,
        &elements_.tz,   &elements_.ja1x, &elements_.ja1y, &elements_.ja1z,
        &elements_.ja2x, &elements_.ja2y, &elements_.ja2z, &elements_.ja3x,
        &elements_.ja3y, &elements_.ja3z})
    if (matrix->rows() != n || matrix->cols() != ne || !matrix->allFinite())
      throw std::invalid_argument("Invalid adaptive metric array.");
  const auto nf = elements_.faceNodeX.rows();
  const int nodes = static_cast<int>(std::llround(std::cbrt(n)));
  if (nodes < 2 || 1LL * nodes * nodes * nodes != n ||
      nf != 6LL * nodes * nodes || !(elements_.faceJacobians.array() > 0).all())
    throw std::invalid_argument(
        "Invalid adaptive face shape or surface Jacobian.");
  for (const auto* matrix :
       {&elements_.faceNodeX, &elements_.faceNodeY, &elements_.faceNodeZ,
        &elements_.faceNormalsX, &elements_.faceNormalsY,
        &elements_.faceNormalsZ, &elements_.faceJacobians,
        &elements_.faceScaledNormalsX, &elements_.faceScaledNormalsY,
        &elements_.faceScaledNormalsZ})
    if (matrix->rows() != nf || matrix->cols() != ne || !matrix->allFinite())
      throw std::invalid_argument("Invalid adaptive face metric array.");
}
FaceGeometry3D AdaptiveLeafGeometry3D::faceGeometry(const CellId3D& id,
                                                    int face, int nodes) const {
  if (face < 0 || face >= 6 || nodes <= 0 ||
      6LL * nodes != elements_.faceNodeX.rows())
    throw std::invalid_argument("Adaptive face geometry shape mismatch.");
  return extractHexFaceGeometry3D(elements_, elementIndex(id), face, nodes);
}

ElementGeometryCache3D
buildAdaptiveCellGeometry3D(const Mesh3D& roots,
                            const std::vector<CellId3D>& cells,
                            const OrthonormalLegendre3D& reference) {
  if (roots.numElements() < 1 || reference.degree() < 1 ||
      cells.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::invalid_argument("Invalid adaptive geometry input.");
  ElementGeometryCache3D g;
  const int n = reference.numNodes(), nf = reference.numFaceNodes(),
            ne = static_cast<int>(cells.size());
  for (auto* matrix :
       {&g.x,    &g.y,    &g.z,    &g.xr,   &g.xs,   &g.xt,       &g.yr,
        &g.ys,   &g.yt,   &g.zr,   &g.zs,   &g.zt,   &g.jacobian, &g.rx,
        &g.sx,   &g.tx,   &g.ry,   &g.sy,   &g.ty,   &g.rz,       &g.sz,
        &g.tz,   &g.ja1x, &g.ja1y, &g.ja1z, &g.ja2x, &g.ja2y,     &g.ja2z,
        &g.ja3x, &g.ja3y, &g.ja3z})
    matrix->setZero(n, ne);
  for (auto* matrix :
       {&g.faceNodeX, &g.faceNodeY, &g.faceNodeZ, &g.faceNormalsX,
        &g.faceNormalsY, &g.faceNormalsZ, &g.faceJacobians,
        &g.faceScaledNormalsX, &g.faceScaledNormalsY, &g.faceScaledNormalsZ})
    matrix->setZero(6 * nf, ne);
  std::map<CellId3D::RootId, AffineRoot> rootCache;
  for (int e = 0; e < ne; ++e) {
    const auto& id = cells[e];
    if (!id.valid() ||
        id.rootId() >= static_cast<std::size_t>(roots.numElements()))
      throw std::invalid_argument("Invalid adaptive geometry cell ID.");
    auto root = rootCache.find(id.rootId());
    if (root == rootCache.end())
      root = rootCache
                 .emplace(id.rootId(),
                          affineRoot(roots, static_cast<int>(id.rootId())))
                 .first;
    const auto loc = logicalLocation3D(id);
    const double scale = std::ldexp(1.0, -id.level());
    const Eigen::Vector3d logicalCenter(-1 + (2 * loc.x + 1) * scale,
                                        -1 + (2 * loc.y + 1) * scale,
                                        -1 + (2 * loc.z + 1) * scale);
    const Eigen::Matrix3d a = scale * root->second.mapping;
    const Eigen::Matrix3d inv = a.inverse();
    const double jac = a.determinant();
    const Eigen::Matrix3d ja = jac * inv.transpose();
    for (int q = 0; q < n; ++q) {
      const Eigen::Vector3d p =
          root->second.center +
          root->second.mapping *
              (logicalCenter + scale * Eigen::Vector3d(reference.rNodes()(q),
                                                       reference.sNodes()(q),
                                                       reference.tNodes()(q)));
      g.x(q, e) = p.x();
      g.y(q, e) = p.y();
      g.z(q, e) = p.z();
      g.jacobian(q, e) = jac;
    }
    Eigen::MatrixXd* mapping[3][3] = {
        {&g.xr, &g.xs, &g.xt}, {&g.yr, &g.ys, &g.yt}, {&g.zr, &g.zs, &g.zt}};
    Eigen::MatrixXd* inverse[3][3] = {
        {&g.rx, &g.ry, &g.rz}, {&g.sx, &g.sy, &g.sz}, {&g.tx, &g.ty, &g.tz}};
    Eigen::MatrixXd* contravariant[3][3] = {{&g.ja1x, &g.ja2x, &g.ja3x},
                                            {&g.ja1y, &g.ja2y, &g.ja3y},
                                            {&g.ja1z, &g.ja2z, &g.ja3z}};
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        mapping[i][j]->col(e).setConstant(a(i, j));
        inverse[i][j]->col(e).setConstant(inv(i, j));
        contravariant[i][j]->col(e).setConstant(ja(i, j));
      }
    for (int f = 0; f < 6; ++f) {
      const Eigen::Vector3d normal = (f % 2 ? 1.0 : -1.0) * ja.col(f / 2);
      const double sj = normal.norm();
      for (int v = 0; v < reference.numNodes1D(); ++v)
        for (int u = 0; u < reference.numNodes1D(); ++u) {
          const int q = reference.faceNodeIndex(f, u, v),
                    row = f * nf + reference.faceLocalNodeIndex(u, v);
          g.faceNodeX(row, e) = g.x(q, e);
          g.faceNodeY(row, e) = g.y(q, e);
          g.faceNodeZ(row, e) = g.z(q, e);
          g.faceJacobians(row, e) = sj;
          g.faceNormalsX(row, e) = normal.x() / sj;
          g.faceNormalsY(row, e) = normal.y() / sj;
          g.faceNormalsZ(row, e) = normal.z() / sj;
          g.faceScaledNormalsX(row, e) = normal.x();
          g.faceScaledNormalsY(row, e) = normal.y();
          g.faceScaledNormalsZ(row, e) = normal.z();
        }
    }
  }
  return g;
}
Eigen::MatrixXd
buildAdaptiveCellJacobians3D(const Mesh3D& roots,
                             const std::vector<CellId3D>& cells,
                             const OrthonormalLegendre3D& reference) {
  if (roots.numElements() < 1 || reference.degree() < 1 ||
      cells.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::invalid_argument("Invalid adaptive Jacobian input.");
  Eigen::MatrixXd result(reference.numNodes(), static_cast<int>(cells.size()));
  std::map<CellId3D::RootId, AffineRoot> cache;
  for (std::size_t e = 0; e < cells.size(); ++e) {
    const auto& c = cells[e];
    if (!c.valid() ||
        c.rootId() >= static_cast<std::size_t>(roots.numElements()))
      throw std::invalid_argument("Invalid adaptive Jacobian cell ID.");
    auto root = cache.find(c.rootId());
    if (root == cache.end())
      root = cache
                 .emplace(c.rootId(),
                          affineRoot(roots, static_cast<int>(c.rootId())))
                 .first;
    const Eigen::Matrix3d mapping =
        std::ldexp(1., -c.level()) * root->second.mapping;
    result.col(static_cast<int>(e)).setConstant(mapping.determinant());
  }
  return result;
}
AdaptiveLeafGeometry3D
buildAdaptiveLeafGeometry3D(const Mesh3D& roots, const OctForest3D& forest,
                            const OrthonormalLegendre3D& reference) {
  if (forest.numRoots() != static_cast<std::size_t>(roots.numElements()))
    throw std::invalid_argument("Adaptive geometry root count mismatch.");
  AdaptiveLeafLayout3D layout(forest);
  return AdaptiveLeafGeometry3D(
      layout,
      buildAdaptiveCellGeometry3D(roots, layout.leafCells(), reference));
}
} // namespace dgsem
