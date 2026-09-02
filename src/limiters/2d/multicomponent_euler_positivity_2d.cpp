#include "dgsem/limiters/2d/multicomponent_euler_positivity_2d.hpp"

#include "dgsem/core/2d/amr/distributed_leaf_directory_2d.hpp"
#include "dgsem/core/2d/field_2d.hpp"
#include "dgsem/core/2d/mesh_geometry_2d.hpp"
#include "dgsem/equations/2d/multicomponent_euler_2d.hpp"
#include "dgsem/operators/2d/adaptive_spatial_operator_2d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace dgsem {
namespace {

const MulticomponentEulerEquation2D& requireMulticomponentEuler(
    const AdaptiveDGSpatialOperator2D& spatial, const char* context) {
  const auto* equation =
      dynamic_cast<const MulticomponentEulerEquation2D*>(&spatial.equation());
  if (equation == nullptr) {
    throw std::logic_error(
        std::string(context) +
        " requires MulticomponentEulerEquation2D.");
  }
  return *equation;
}

Eigen::VectorXd nodalState(const Field2D& state, int node, int element) {
  Eigen::VectorXd result(state.numVars());
  for (int variable = 0; variable < state.numVars(); ++variable) {
    result(variable) = state.var(variable)(node, element);
  }
  return result;
}

Eigen::VectorXd elementAverage(
    const Field2D& state, int element,
    const Eigen::VectorXd& quadratureWeights,
    const Eigen::VectorXd& jacobians) {
  if (quadratureWeights.size() != state.numNodesPerElement() ||
      jacobians.size() != state.numNodesPerElement() || element < 0 ||
      element >= state.numElements()) {
    throw std::invalid_argument(
        "Multicomponent positivity cell-average shape mismatch.");
  }
  const Eigen::ArrayXd measure =
      quadratureWeights.array() * jacobians.array();
  const double cellMeasure = measure.sum();
  if (!(cellMeasure > 0.0) || !std::isfinite(cellMeasure)) {
    throw std::invalid_argument(
        "Multicomponent positivity requires a positive finite cell measure.");
  }
  Eigen::VectorXd average(state.numVars());
  for (int variable = 0; variable < state.numVars(); ++variable) {
    average(variable) =
        (measure * state.var(variable).col(element).array()).sum() /
        cellMeasure;
  }
  return average;
}

void validateAverage(const MulticomponentEulerEquation2D& equation,
                     const Eigen::VectorXd& average,
                     double partialDensityFloor, double pressureFloor,
                     const std::string& context) {
  if (!equation.isAdmissible(average, partialDensityFloor, pressureFloor)) {
    throw std::runtime_error(
        context + ": reference mean is not multicomponent-Euler admissible.");
  }
}

double admissibleTheta(const MulticomponentEulerEquation2D& equation,
                       const Eigen::VectorXd& average,
                       const Eigen::VectorXd& candidate,
                       double partialDensityFloor, double pressureFloor) {
  if (equation.isAdmissible(candidate, partialDensityFloor, pressureFloor)) {
    return 1.0;
  }
  double low = 0.0;
  double high = 1.0;
  for (int iteration = 0; iteration < 64; ++iteration) {
    const double middle = 0.5 * (low + high);
    const Eigen::VectorXd blended =
        average + middle * (candidate - average);
    if (equation.isAdmissible(blended, partialDensityFloor, pressureFloor)) {
      low = middle;
    } else {
      high = middle;
    }
  }
  return low;
}

void blendElementGroup(Field2D& state,
                       const std::array<int, 4>& elements, int groupSize,
                       const Eigen::VectorXd& average, double theta) {
  for (int groupIndex = 0; groupIndex < groupSize; ++groupIndex) {
    const int element = elements[static_cast<std::size_t>(groupIndex)];
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const Eigen::VectorXd blended =
          average + theta * (nodalState(state, node, element) - average);
      for (int variable = 0; variable < state.numVars(); ++variable) {
        state.var(variable)(node, element) = blended(variable);
      }
    }
  }
}

void limitElementGroup(
    const MulticomponentEulerEquation2D& equation, Field2D& state,
    const std::array<int, 4>& elements, int groupSize,
    const Eigen::VectorXd& average, double partialDensityFloor,
    double pressureFloor, const std::string& context) {
  if (state.numVars() != equation.numVars() || groupSize < 1 ||
      groupSize > static_cast<int>(elements.size())) {
    throw std::invalid_argument(context + ": field/group shape mismatch.");
  }
  validateAverage(equation, average, partialDensityFloor, pressureFloor,
                  context);
  double theta = 1.0;
  for (int groupIndex = 0; groupIndex < groupSize; ++groupIndex) {
    const int element = elements[static_cast<std::size_t>(groupIndex)];
    if (element < 0 || element >= state.numElements()) {
      throw std::logic_error(context + ": element index is out of range.");
    }
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      theta = std::min(
          theta,
          admissibleTheta(equation, average,
                          nodalState(state, node, element),
                          partialDensityFloor, pressureFloor));
    }
  }
  theta = std::clamp(theta, 0.0, 1.0);
  if (theta < 1.0) {
    blendElementGroup(state, elements, groupSize, average, theta);
  }
}

void validateShapes(const MulticomponentEulerEquation2D& equation,
                    const Eigen::VectorXd& quadratureWeights,
                    const Eigen::MatrixXd& jacobians,
                    const Field2D& state, const std::string& context) {
  if (state.numVars() != equation.numVars() ||
      quadratureWeights.size() != state.numNodesPerElement() ||
      jacobians.rows() != state.numNodesPerElement() ||
      jacobians.cols() != state.numElements()) {
    throw std::invalid_argument(context + ": field/geometry shape mismatch.");
  }
  if (!jacobians.array().isFinite().all() ||
      !(jacobians.array() > 0.0).all()) {
    throw std::invalid_argument(
        context + ": Jacobians must be positive and finite.");
  }
}

void applyPositivity(const MulticomponentEulerEquation2D& equation,
                     const Eigen::VectorXd& quadratureWeights,
                     const Eigen::MatrixXd& jacobians, Field2D& state,
                     double partialDensityFloor, double pressureFloor,
                     const std::string& context) {
  validateShapes(equation, quadratureWeights, jacobians, state, context);
  for (int element = 0; element < state.numElements(); ++element) {
    const Eigen::VectorXd average = elementAverage(
        state, element, quadratureWeights, jacobians.col(element));
    const std::array<int, 4> group = {element, -1, -1, -1};
    limitElementGroup(equation, state, group, 1, average,
                      partialDensityFloor, pressureFloor, context);
  }
}

}  // namespace

EulerMortarProjectionResult2D
projectAdmissibleMulticomponentEulerMortarState2D(
    const MulticomponentEulerEquation2D& equation,
    const Eigen::MatrixXd& forward,
    const Eigen::MatrixXd& coarseFaceState,
    const Eigen::VectorXd& coarseCellAverage,
    const EulerMortarDiagnosticContext2D& context,
    double partialDensityFloor, double pressureFloor) {
  const std::string diagnostic =
      formatEulerMortarDiagnosticContext2D(context);
  if (!std::isfinite(partialDensityFloor) ||
      !std::isfinite(pressureFloor) || partialDensityFloor <= 0.0 ||
      pressureFloor <= 0.0) {
    throw std::invalid_argument(
        "Multicomponent Euler mortar positivity requires positive finite "
        "floors [" + diagnostic + "].");
  }
  if (coarseFaceState.cols() != equation.numVars() ||
      coarseCellAverage.size() != equation.numVars() ||
      forward.cols() != coarseFaceState.rows() || forward.rows() < 1) {
    throw std::invalid_argument(
        "Multicomponent Euler mortar matrix shape mismatch [" + diagnostic +
        "].");
  }
  validateAverage(equation, coarseCellAverage, partialDensityFloor,
                  pressureFloor, diagnostic);

  EulerMortarProjectionResult2D result;
  result.stateOnMortar = forward * coarseFaceState;
  const auto allAdmissible = [&](const Eigen::MatrixXd& values) {
    for (int row = 0; row < values.rows(); ++row) {
      if (!equation.isAdmissible(values.row(row).transpose(),
                                 partialDensityFloor, pressureFloor)) {
        return false;
      }
    }
    return true;
  };
  if (allAdmissible(result.stateOnMortar)) {
    return result;
  }

  double theta = 1.0;
  for (int row = 0; row < result.stateOnMortar.rows(); ++row) {
    theta = std::min(
        theta,
        admissibleTheta(equation, coarseCellAverage,
                        result.stateOnMortar.row(row).transpose(),
                        partialDensityFloor, pressureFloor));
  }
  theta = std::clamp(theta, 0.0, 1.0);
  const Eigen::MatrixXd averageFace = coarseCellAverage.transpose().replicate(
      coarseFaceState.rows(), 1);
  for (int attempt = 0; attempt < 4; ++attempt) {
    const Eigen::MatrixXd limitedFace =
        averageFace + theta * (coarseFaceState - averageFace);
    result.stateOnMortar = forward * limitedFace;
    if (allAdmissible(result.stateOnMortar)) {
      result.theta = theta;
      result.limited = true;
      return result;
    }
    theta *= 1.0 - 16.0 * std::numeric_limits<double>::epsilon();
  }

  result.stateOnMortar = forward * averageFace;
  if (!allAdmissible(result.stateOnMortar)) {
    throw std::runtime_error(
        "Multicomponent Euler mortar positivity failed [" + diagnostic +
        "].");
  }
  result.theta = 0.0;
  result.limited = true;
  return result;
}

DistributedAdaptiveMulticomponentEulerPositivityPreservingHook2D::
    DistributedAdaptiveMulticomponentEulerPositivityPreservingHook2D(
        double partialDensityFloor, double pressureFloor)
    : partialDensityFloor_(partialDensityFloor),
      pressureFloor_(pressureFloor) {
  if (!std::isfinite(partialDensityFloor_) ||
      !std::isfinite(pressureFloor_) || partialDensityFloor_ <= 0.0 ||
      pressureFloor_ <= 0.0) {
    throw std::invalid_argument(
        "Multicomponent Euler positivity requires positive finite floors.");
  }
}

void DistributedAdaptiveMulticomponentEulerPositivityPreservingHook2D::apply(
    const AdaptiveDGSpatialOperator2D& spatial, Field2D& localState,
    const ElementGeometryCache2D& localGeometry,
    const DistributedLeafDirectory2D& directory) const {
  constexpr const char* context =
      "DistributedAdaptiveMulticomponentEulerPositivity";
  const auto& equation = requireMulticomponentEuler(spatial, context);
  if (localState.numElements() != directory.numLocalLeaves() ||
      localGeometry.jacobian.cols() != directory.numLocalLeaves()) {
    throw std::invalid_argument(
        std::string(context) + ": local field/directory mismatch.");
  }
  if (directory.numLocalLeaves() == 0) {
    if (!localState.empty()) {
      throw std::invalid_argument(
          std::string(context) + ": empty rank has a nonempty field.");
    }
    return;
  }
  applyPositivity(equation, spatial.reference().weights(),
                  localGeometry.jacobian, localState,
                  partialDensityFloor_, pressureFloor_, context);
}

void DistributedAdaptiveMulticomponentEulerPositivityPreservingHook2D::
    applyAfterAMRTransfer(
        const AdaptiveDGSpatialOperator2D& spatial,
        const Field2D& oldLocalState,
        const ElementGeometryCache2D& oldLocalGeometry,
        const DistributedLeafDirectory2D& oldDirectory,
        Field2D& newLocalState,
        const ElementGeometryCache2D& newLocalGeometry,
        const DistributedLeafDirectory2D& newDirectory,
        const std::vector<CellId2D>& refinedParents,
        const std::vector<CellId2D>& coarsenedParents) const {
  const std::string context =
      "DistributedAdaptiveMulticomponentEulerPositivity AMR transfer";
  const auto& equation = requireMulticomponentEuler(spatial, context.c_str());
  const Eigen::VectorXd& weights = spatial.reference().weights();
  if (oldDirectory.numLocalLeaves() > 0) {
    validateShapes(equation, weights, oldLocalGeometry.jacobian,
                   oldLocalState, context);
  } else if (!oldLocalState.empty()) {
    throw std::invalid_argument(context + ": empty old rank has a field.");
  }
  if (newDirectory.numLocalLeaves() > 0) {
    validateShapes(equation, weights, newLocalGeometry.jacobian,
                   newLocalState, context);
  } else if (!newLocalState.empty()) {
    throw std::invalid_argument(context + ": empty new rank has a field.");
  }

  for (const CellId2D& parent : refinedParents) {
    if (!oldDirectory.owns(parent)) {
      continue;
    }
    const int oldElement = oldDirectory.localIndex(parent);
    const Eigen::VectorXd parentAverage = elementAverage(
        oldLocalState, oldElement, weights,
        oldLocalGeometry.jacobian.col(oldElement));
    std::array<int, 4> children{};
    for (int child = 0; child < 4; ++child) {
      const CellId2D childCell =
          parent.child(static_cast<QuadChild2D>(child));
      if (!newDirectory.owns(childCell)) {
        throw std::logic_error(
            context + ": refined siblings changed owner before limiting.");
      }
      children[static_cast<std::size_t>(child)] =
          newDirectory.localIndex(childCell);
    }
    limitElementGroup(equation, newLocalState, children, 4,
                      parentAverage, partialDensityFloor_, pressureFloor_,
                      context);
  }

  for (const CellId2D& parent : coarsenedParents) {
    if (!newDirectory.owns(parent)) {
      continue;
    }
    const int element = newDirectory.localIndex(parent);
    const Eigen::VectorXd parentAverage = elementAverage(
        newLocalState, element, weights,
        newLocalGeometry.jacobian.col(element));
    const std::array<int, 4> group = {element, -1, -1, -1};
    limitElementGroup(equation, newLocalState, group, 1, parentAverage,
                      partialDensityFloor_, pressureFloor_, context);
  }
}

}  // namespace dgsem
