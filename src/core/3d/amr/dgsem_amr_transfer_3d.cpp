#include "dgsem/core/3d/amr/dgsem_amr_transfer_3d.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dgsem {
namespace {

Eigen::VectorXd barycentricWeights(const Eigen::VectorXd& nodes) {
  if (nodes.size() < 1) {
    throw std::invalid_argument(
        "Polynomial interpolation requires at least one source node.");
  }
  Eigen::VectorXd weights = Eigen::VectorXd::Ones(nodes.size());
  for (Eigen::Index i = 0; i < nodes.size(); ++i) {
    for (Eigen::Index j = 0; j < nodes.size(); ++j) {
      if (i == j) {
        continue;
      }
      const double difference = nodes(i) - nodes(j);
      if (difference == 0.0) {
        throw std::invalid_argument(
            "Polynomial interpolation source nodes must be distinct.");
      }
      weights(i) /= difference;
    }
  }
  return weights;
}

Eigen::MatrixXd
polynomialInterpolationMatrix(const Eigen::VectorXd& sourceNodes,
                              const Eigen::VectorXd& targetNodes) {
  const Eigen::VectorXd barycentric = barycentricWeights(sourceNodes);
  Eigen::MatrixXd result =
      Eigen::MatrixXd::Zero(targetNodes.size(), sourceNodes.size());
  const double tolerance = 32.0 * std::numeric_limits<double>::epsilon();

  for (Eigen::Index target = 0; target < targetNodes.size(); ++target) {
    int matchingSource = -1;
    for (Eigen::Index source = 0; source < sourceNodes.size(); ++source) {
      const double scale = std::max(
          {1.0, std::abs(targetNodes(target)), std::abs(sourceNodes(source))});
      if (std::abs(targetNodes(target) - sourceNodes(source)) <=
          tolerance * scale) {
        matchingSource = static_cast<int>(source);
        break;
      }
    }

    if (matchingSource >= 0) {
      result(target, matchingSource) = 1.0;
      continue;
    }

    double denominator = 0.0;
    for (Eigen::Index source = 0; source < sourceNodes.size(); ++source) {
      const double value =
          barycentric(source) / (targetNodes(target) - sourceNodes(source));
      result(target, source) = value;
      denominator += value;
    }
    result.row(target) /= denominator;
  }
  return result;
}

void legendreAndDerivative(int degree, double x, double& value,
                           double& derivative) {
  if (degree == 0) {
    value = 1.0;
    derivative = 0.0;
    return;
  }

  double previous = 1.0;
  double current = x;
  for (int mode = 1; mode < degree; ++mode) {
    const double next =
        ((2.0 * mode + 1.0) * x * current - mode * previous) / (mode + 1.0);
    previous = current;
    current = next;
  }
  value = current;
  derivative = degree * (previous - x * current) / (1.0 - x * x);
}

std::pair<Eigen::VectorXd, Eigen::VectorXd>
gaussLegendreNodesWeights(int numNodes) {
  if (numNodes < 1) {
    throw std::invalid_argument(
        "Gauss-Legendre quadrature requires at least one node.");
  }
  if (numNodes == 1) {
    return {Eigen::VectorXd::Zero(1), Eigen::VectorXd::Constant(1, 2.0)};
  }

  std::vector<std::pair<double, double>> nodeWeights;
  nodeWeights.reserve(static_cast<std::size_t>(numNodes));
  const double pi = std::acos(-1.0);
  for (int index = 0; index < numNodes; ++index) {
    double node = std::cos(pi * (index + 0.75) / (numNodes + 0.5));
    bool converged = false;
    for (int iteration = 0; iteration < 100; ++iteration) {
      double value = 0.0;
      double derivative = 0.0;
      legendreAndDerivative(numNodes, node, value, derivative);
      const double update = value / derivative;
      node -= update;
      if (std::abs(update) <= 8.0 * std::numeric_limits<double>::epsilon()) {
        converged = true;
        break;
      }
    }
    if (!converged) {
      throw std::runtime_error(
          "Gauss-Legendre node iteration failed to converge.");
    }

    double value = 0.0;
    double derivative = 0.0;
    legendreAndDerivative(numNodes, node, value, derivative);
    const double weight = 2.0 / ((1.0 - node * node) * derivative * derivative);
    nodeWeights.emplace_back(node, weight);
  }
  std::sort(nodeWeights.begin(), nodeWeights.end());

  Eigen::VectorXd nodes(numNodes);
  Eigen::VectorXd weights(numNodes);
  for (int index = 0; index < numNodes; ++index) {
    nodes(index) = nodeWeights[static_cast<std::size_t>(index)].first;
    weights(index) = nodeWeights[static_cast<std::size_t>(index)].second;
  }
  return {nodes, weights};
}

Eigen::VectorXd mappedHalfNodes(const Eigen::VectorXd& nodes, bool upper) {
  if (upper) {
    return 0.5 * (nodes.array() + 1.0).matrix();
  }
  return 0.5 * (nodes.array() - 1.0).matrix();
}

Eigen::MatrixXd reverseProjectionMatrix(const Eigen::VectorXd& lobattoNodes,
                                        bool upper) {
  const auto gaussRule =
      gaussLegendreNodesWeights(static_cast<int>(lobattoNodes.size()));
  const Eigen::VectorXd& gaussNodes = gaussRule.first;
  const Eigen::VectorXd& gaussWeights = gaussRule.second;
  const Eigen::MatrixXd childInterpolation = polynomialInterpolationMatrix(
      gaussNodes, mappedHalfNodes(gaussNodes, upper));
  const Eigen::MatrixXd reverseOnGauss =
      0.5 * gaussWeights.cwiseInverse().asDiagonal() *
      childInterpolation.transpose() * gaussWeights.asDiagonal();
  const Eigen::MatrixXd gaussToLobatto =
      polynomialInterpolationMatrix(gaussNodes, lobattoNodes);
  const Eigen::MatrixXd lobattoToGauss =
      polynomialInterpolationMatrix(lobattoNodes, gaussNodes);
  return gaussToLobatto * reverseOnGauss * lobattoToGauss;
}

void validateNodalVector(const Eigen::Ref<const Eigen::VectorXd>& values,
                         int expectedSize, const char* context) {
  if (values.size() != expectedSize) {
    throw std::invalid_argument(std::string(context) +
                                " nodal vector size mismatch.");
  }
}

double rootReferenceJacobianScale(const CellId3D& cell) {
  return std::ldexp(1.0, 3 * cell.level());
}

} // namespace

DGSEMAMRTransfer3D::DGSEMAMRTransfer3D(const OrthonormalLegendre3D& reference)
    : numNodes1D_(reference.numNodes1D()) {
  const Eigen::VectorXd& lobattoNodes = reference.nodes1D();
  forwardLower_ = polynomialInterpolationMatrix(
      lobattoNodes, mappedHalfNodes(lobattoNodes, false));
  forwardUpper_ = polynomialInterpolationMatrix(
      lobattoNodes, mappedHalfNodes(lobattoNodes, true));
  reverseLower_ = reverseProjectionMatrix(lobattoNodes, false);
  reverseUpper_ = reverseProjectionMatrix(lobattoNodes, true);
}

Eigen::VectorXd DGSEMAMRTransfer3D::applyTensorProduct(
    const Eigen::Ref<const Eigen::VectorXd>& values,
    const Eigen::MatrixXd& operatorR, const Eigen::MatrixXd& operatorS,
    const Eigen::MatrixXd& operatorT) const {
  validateNodalVector(values, numNodes3D(), "AMR3D tensor product");
  const int n = numNodes1D_;
  for (const auto* op : {&operatorR, &operatorS, &operatorT})
    if (op->rows() != n || op->cols() != n)
      throw std::invalid_argument("AMR3D tensor operator shape mismatch.");
  const Eigen::Map<const Eigen::MatrixXd> input(values.data(), n, n * n);
  const Eigen::MatrixXd tmpR = operatorR * input;
  Eigen::MatrixXd tmpS(n, n * n);
  for (int k = 0; k < n; ++k)
    tmpS.middleCols(k * n, n).noalias() =
        tmpR.middleCols(k * n, n) * operatorS.transpose();
  const Eigen::Map<const Eigen::MatrixXd> planes(tmpS.data(), n * n, n);
  const Eigen::MatrixXd result = planes * operatorT.transpose();
  return Eigen::Map<const Eigen::VectorXd>(result.data(), result.size());
}

Eigen::VectorXd DGSEMAMRTransfer3D::prolongToChild(
    const Eigen::Ref<const Eigen::VectorXd>& parentValues,
    OctChild3D child) const {
  if (!isValidOctChild3D(child)) {
    throw std::invalid_argument(
        "DGSEM AMR prolongation child position is invalid.");
  }
  const std::uint8_t childValue = static_cast<std::uint8_t>(child);
  const Eigen::MatrixXd& operatorR =
      (childValue & 1U) != 0U ? forwardUpper_ : forwardLower_;
  const Eigen::MatrixXd& operatorS =
      (childValue & 2U) != 0U ? forwardUpper_ : forwardLower_;
  const Eigen::MatrixXd& operatorT =
      (childValue & 4U) != 0U ? forwardUpper_ : forwardLower_;
  return applyTensorProduct(parentValues, operatorR, operatorS, operatorT);
}

Eigen::VectorXd DGSEMAMRTransfer3D::prolongFromAncestor(
    const Eigen::Ref<const Eigen::VectorXd>& ancestorValues,
    const CellId3D& ancestor, const CellId3D& descendant) const {
  validateNodalVector(ancestorValues, numNodes3D(),
                      "DGSEMAMRTransfer3D::prolongFromAncestor");
  if (!ancestor.isAncestorOf(descendant)) {
    throw std::invalid_argument(
        "DGSEM AMR prolongation requires an ancestor/descendant cell pair.");
  }

  std::vector<OctChild3D> reversePath;
  CellId3D cursor = descendant;
  while (cursor != ancestor) {
    reversePath.push_back(cursor.childPosition());
    cursor = cursor.parent().value();
  }

  Eigen::VectorXd result = ancestorValues;
  for (auto child = reversePath.rbegin(); child != reversePath.rend();
       ++child) {
    result = prolongToChild(result, *child);
  }
  return result;
}

Eigen::VectorXd DGSEMAMRTransfer3D::restrictFromChildren(
    const std::array<Eigen::VectorXd, 8>& childValues) const {
  for (const Eigen::VectorXd& values : childValues) {
    validateNodalVector(values, numNodes3D(),
                        "DGSEMAMRTransfer3D::restrictFromChildren");
  }

  Eigen::VectorXd result = Eigen::VectorXd::Zero(numNodes3D());
  for (int c = 0; c < 8; ++c)
    result += applyTensorProduct(childValues[c],
                                 (c & 1) ? reverseUpper_ : reverseLower_,
                                 (c & 2) ? reverseUpper_ : reverseLower_,
                                 (c & 4) ? reverseUpper_ : reverseLower_);
  return result;
}

AdaptiveField3D
DGSEMAMRTransfer3D::transfer(const AdaptiveField3D& oldField,
                             const OctForest3D& newForest) const {
  newForest.validate();
  oldField.layout().validateCompletePartition();
  if (oldField.numNodesPerElement() != numNodes3D()) {
    throw std::invalid_argument(
        "DGSEM AMR field/transfer node count mismatch.");
  }
  if (oldField.layout().numRoots() != newForest.numRoots()) {
    throw std::invalid_argument(
        "DGSEM AMR transfer requires equal old/new root counts.");
  }

  AdaptiveField3D result(oldField.numVars(), numNodes3D(), newForest);
  for (int variable = 0; variable < oldField.numVars(); ++variable) {
    std::map<CellId3D, Eigen::VectorXd> cachedValues;
    for (int element = 0; element < oldField.numElements(); ++element) {
      cachedValues.emplace(oldField.layout().cell(element),
                           oldField.var(variable).col(element));
    }

    std::function<const Eigen::VectorXd&(const CellId3D&)> resolve;
    resolve = [&](const CellId3D& cell) -> const Eigen::VectorXd& {
      const auto exact = cachedValues.find(cell);
      if (exact != cachedValues.end()) {
        return exact->second;
      }

      std::vector<OctChild3D> reversePath;
      CellId3D cursor = cell;
      auto ancestor = cachedValues.end();
      while (true) {
        ancestor = cachedValues.find(cursor);
        if (ancestor != cachedValues.end() || cursor.isRoot()) {
          break;
        }
        reversePath.push_back(cursor.childPosition());
        cursor = cursor.parent().value();
      }

      if (ancestor != cachedValues.end()) {
        Eigen::VectorXd values = ancestor->second;
        CellId3D current = cursor;
        for (auto child = reversePath.rbegin(); child != reversePath.rend();
             ++child) {
          current = current.child(*child);
          const auto existing = cachedValues.find(current);
          if (existing != cachedValues.end()) {
            values = existing->second;
          } else {
            values = prolongToChild(values, *child);
            cachedValues.emplace(current, values);
          }
        }
        return cachedValues.find(cell)->second;
      }

      if (cell.level() >= CellId3D::kMaxLevel) {
        throw std::logic_error(
            "DGSEM AMR transfer leaf partitions do not cover the same roots.");
      }
      std::array<Eigen::VectorXd, 8> children;
      for (int child = 0; child < 8; ++child) {
        children[static_cast<std::size_t>(child)] =
            resolve(cell.child(static_cast<OctChild3D>(child)));
      }
      const auto inserted =
          cachedValues.emplace(cell, restrictFromChildren(children));
      return inserted.first->second;
    };

    for (int element = 0; element < result.numElements(); ++element) {
      result.var(variable).col(element) =
          resolve(result.layout().cell(element));
    }
  }
  return result;
}

AdaptiveField3D DGSEMAMRTransfer3D::transferConservative(
    const AdaptiveField3D& oldField, const AdaptiveLeafGeometry3D& oldGeometry,
    const OctForest3D& newForest,
    const AdaptiveLeafGeometry3D& newGeometry) const {
  if (oldField.layout() != oldGeometry.layout()) {
    throw std::invalid_argument(
        "Conservative DGSEM AMR transfer old field/geometry layout mismatch.");
  }
  newGeometry.validateForest(newForest);
  if (oldField.numNodesPerElement() != numNodes3D() ||
      oldGeometry.elements().jacobian.rows() != numNodes3D() ||
      newGeometry.elements().jacobian.rows() != numNodes3D()) {
    throw std::invalid_argument(
        "Conservative DGSEM AMR transfer nodal shape mismatch.");
  }

  AdaptiveField3D weightedOld(oldField.numVars(), numNodes3D(),
                              oldField.layout());
  for (int element = 0; element < oldField.numElements(); ++element) {
    const double scale =
        rootReferenceJacobianScale(oldField.layout().cell(element));
    const Eigen::ArrayXd jacobian =
        oldGeometry.elements().jacobian.col(element).array();
    if (!(jacobian > 0.0).all() || !jacobian.isFinite().all()) {
      throw std::invalid_argument(
          "Conservative DGSEM AMR transfer requires positive finite old "
          "Jacobians.");
    }
    for (int variable = 0; variable < oldField.numVars(); ++variable) {
      weightedOld.var(variable).col(element) =
          (scale * jacobian * oldField.var(variable).col(element).array())
              .matrix();
    }
  }

  AdaptiveField3D weightedNew = transfer(weightedOld, newForest);
  if (weightedNew.layout() != newGeometry.layout()) {
    throw std::invalid_argument(
        "Conservative DGSEM AMR transfer new field/geometry layout mismatch.");
  }

  AdaptiveField3D result(oldField.numVars(), numNodes3D(), newForest);
  for (int element = 0; element < result.numElements(); ++element) {
    const double scale =
        rootReferenceJacobianScale(result.layout().cell(element));
    const Eigen::ArrayXd denominator =
        scale * newGeometry.elements().jacobian.col(element).array();
    if (!(denominator > 0.0).all() || !denominator.isFinite().all()) {
      throw std::invalid_argument(
          "Conservative DGSEM AMR transfer requires positive finite new "
          "Jacobians.");
    }
    for (int variable = 0; variable < result.numVars(); ++variable) {
      result.var(variable).col(element) =
          (weightedNew.var(variable).col(element).array() / denominator)
              .matrix();
    }
  }
  return result;
}

} // namespace dgsem
