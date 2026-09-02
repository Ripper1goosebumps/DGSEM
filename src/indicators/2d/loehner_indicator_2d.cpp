#include "dgsem/indicators/2d/loehner_indicator_2d.hpp"

#include "dgsem/equations/2d/euler_2d.hpp"
#include "dgsem/operators/2d/distributed_adaptive_solver_2d.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace dgsem {
namespace {

int flattenIndex(int i, int j, int numNodes1D) {
  return j * numNodes1D + i;
}

double localLoehnerEstimate(double minus, double center, double plus,
                            double waveFilter) {
  const double numerator =
      std::abs(plus - 2.0 * center + minus);
  const double denominator =
      std::abs(plus - center) + std::abs(center - minus) +
      waveFilter *
          (std::abs(plus) + 2.0 * std::abs(center) +
           std::abs(minus));
  return denominator > 0.0 ? numerator / denominator : 0.0;
}

void validateState(const OrthonormalLegendre2D& reference,
                   const Field2D& state) {
  if (state.numVars() != 4 ||
      state.numNodesPerElement() != reference.numNodes()) {
    throw std::invalid_argument(
        "LoehnerDensityIndicator2D requires a compatible Euler2D field.");
  }
  for (int variable = 0; variable < state.numVars(); ++variable) {
    if (state.var(variable).rows() != state.numNodesPerElement() ||
        state.var(variable).cols() != state.numElements()) {
      throw std::invalid_argument(
          "LoehnerDensityIndicator2D field matrix shape mismatch.");
    }
  }
}

}  // namespace

Eigen::VectorXd computeLoehnerIndicator2D(
    const OrthonormalLegendre2D& reference,
    const Eigen::MatrixXd& scalarValues, double waveFilter) {
  if (reference.numNodes1D() < 3) {
    throw std::invalid_argument(
        "Loehner indicator requires polynomial degree >= 2.");
  }
  if (!std::isfinite(waveFilter) || waveFilter < 0.0) {
    throw std::invalid_argument(
        "Loehner indicator requires finite waveFilter >= 0.");
  }
  if (scalarValues.rows() != reference.numNodes()) {
    throw std::invalid_argument(
        "Loehner indicator scalar field/reference node count mismatch.");
  }

  const int numNodes1D = reference.numNodes1D();
  Eigen::VectorXd indicator =
      Eigen::VectorXd::Zero(scalarValues.cols());
  for (int element = 0; element < scalarValues.cols(); ++element) {
    double estimate = 0.0;
    for (int j = 0; j < numNodes1D; ++j) {
      for (int i = 1; i < numNodes1D - 1; ++i) {
        const double minus =
            scalarValues(flattenIndex(i - 1, j, numNodes1D), element);
        const double center =
            scalarValues(flattenIndex(i, j, numNodes1D), element);
        const double plus =
            scalarValues(flattenIndex(i + 1, j, numNodes1D), element);
        if (!std::isfinite(minus) || !std::isfinite(center) ||
            !std::isfinite(plus)) {
          throw std::invalid_argument(
              "Loehner indicator requires finite scalar values.");
        }
        estimate = std::max(
            estimate,
            localLoehnerEstimate(minus, center, plus, waveFilter));
      }
    }
    for (int j = 1; j < numNodes1D - 1; ++j) {
      for (int i = 0; i < numNodes1D; ++i) {
        const double minus =
            scalarValues(flattenIndex(i, j - 1, numNodes1D), element);
        const double center =
            scalarValues(flattenIndex(i, j, numNodes1D), element);
        const double plus =
            scalarValues(flattenIndex(i, j + 1, numNodes1D), element);
        if (!std::isfinite(minus) || !std::isfinite(center) ||
            !std::isfinite(plus)) {
          throw std::invalid_argument(
              "Loehner indicator requires finite scalar values.");
        }
        estimate = std::max(
            estimate,
            localLoehnerEstimate(minus, center, plus, waveFilter));
      }
    }
    indicator(element) = estimate;
  }
  return indicator;
}

LoehnerDensityIndicator2D::LoehnerDensityIndicator2D(
    double waveFilter)
    : waveFilter_(waveFilter) {
  if (!std::isfinite(waveFilter_) || waveFilter_ < 0.0) {
    throw std::invalid_argument(
        "LoehnerDensityIndicator2D requires finite waveFilter >= 0.");
  }
}

std::string LoehnerDensityIndicator2D::name() const {
  return "LoehnerDensityIndicator2D";
}

Eigen::VectorXd LoehnerDensityIndicator2D::compute(
    const OrthonormalLegendre2D& reference,
    const Field2D& state) const {
  validateState(reference, state);
  const Eigen::MatrixXd& density =
      state.var(EulerEquation2D::kDensityIndex);
  return computeLoehnerIndicator2D(reference, density, waveFilter_);
}

Eigen::VectorXd LoehnerDensityIndicator2D::computeAdaptive(
    const OrthonormalLegendre2D& reference,
    const AdaptiveField2D& state) const {
  return compute(reference, state.values());
}

LoehnerDensityAMRController2D::LoehnerDensityAMRController2D(
    OrthonormalLegendre2D reference,
    ThreeLevelAMRControllerConfig2D levelConfig,
    double waveFilter)
    : reference_(std::move(reference)),
      indicator_(waveFilter),
      levelController_(levelConfig) {}

Eigen::VectorXd LoehnerDensityAMRController2D::indicatorValues(
    const AdaptiveAMRState2D& state) const {
  return indicator_.computeAdaptive(reference_, state.solution());
}

std::vector<AMRDecision> LoehnerDensityAMRController2D::decisions(
    const AdaptiveAMRState2D& state) const {
  return levelController_.decisions(state.solution().layout(),
                                    indicatorValues(state));
}

std::vector<AMRDecision> LoehnerDensityAMRController2D::operator()(
    const AdaptiveAMRState2D& state, double time,
    std::size_t acceptedSteps) const {
  (void)time;
  (void)acceptedSteps;
  return decisions(state);
}

DistributedLoehnerDensityAMRController2D::
    DistributedLoehnerDensityAMRController2D(
        OrthonormalLegendre2D reference,
        ThreeLevelAMRControllerConfig2D levelConfig,
        double waveFilter)
    : reference_(std::move(reference)),
      indicator_(waveFilter),
      levelController_(levelConfig) {}

Eigen::VectorXd DistributedLoehnerDensityAMRController2D::indicatorValues(
    const DistributedAdaptiveAMRState2D& state) const {
  if (state.directory().numLocalLeaves() == 0) {
    if (!state.localSolution().empty()) {
      throw std::invalid_argument(
          "Distributed Lohner controller expected an empty local field.");
    }
    return {};
  }
  return indicator_.compute(reference_, state.localSolution());
}

std::vector<AMRDecision>
DistributedLoehnerDensityAMRController2D::decisions(
    const DistributedAdaptiveAMRState2D& state) const {
  const Eigen::VectorXd values = indicatorValues(state);
  std::vector<AMRDecision> result(
      static_cast<std::size_t>(state.directory().numLocalLeaves()),
      AMRDecision::kKeep);
  for (const DistributedLeafRecord2D& leaf :
       state.directory().localRecords()) {
    result[static_cast<std::size_t>(leaf.ownerLocalIndex)] =
        levelController_.decision(
            leaf.cell, values(leaf.ownerLocalIndex));
  }
  return result;
}

std::vector<AMRDecision>
DistributedLoehnerDensityAMRController2D::operator()(
    const DistributedAdaptiveAMRState2D& state, double time,
    std::size_t acceptedSteps) const {
  (void)time;
  (void)acceptedSteps;
  return decisions(state);
}

}  // namespace dgsem
