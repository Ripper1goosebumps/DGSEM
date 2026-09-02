#include "dgsem/indicators/2d/amr_indicator_2d.hpp"
#include "dgsem/operators/2d/distributed_adaptive_solver_2d.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace dgsem {
namespace {

void validateEulerAdaptiveState(
    const AdaptiveAMRState2D& state,
    const OrthonormalLegendre2D& reference) {
  if (state.solution().numVars() != 4 ||
      state.solution().numNodesPerElement() != reference.numNodes()) {
    throw std::invalid_argument(
        "Euler AMR indicator requires a compatible four-variable state.");
  }
}

Eigen::Vector4d nodalState(const AdaptiveField2D& field, int node,
                           int element) {
  Eigen::Vector4d value;
  for (int variable = 0; variable < 4; ++variable) {
    value(variable) = field.var(variable)(node, element);
  }
  return value;
}

Eigen::Vector4d nodalState(const Field2D& field, int node, int element) {
  Eigen::Vector4d value;
  for (int variable = 0; variable < 4; ++variable) {
    value(variable) = field.var(variable)(node, element);
  }
  return value;
}

void validateIndicatorValues(const Eigen::VectorXd& values,
                             int expectedSize,
                             const std::string& name) {
  if (values.size() != expectedSize) {
    throw std::invalid_argument(
        "AMR indicator '" + name + "' returned the wrong element count.");
  }
  for (int element = 0; element < values.size(); ++element) {
    if (!std::isfinite(values(element)) || values(element) < 0.0) {
      throw std::invalid_argument(
          "AMR indicator '" + name +
          "' must return finite nonnegative values.");
    }
  }
}

}  // namespace

std::string eulerAMRIndicatorVariableName(
    EulerAMRIndicatorVariable2D variable) {
  switch (variable) {
    case EulerAMRIndicatorVariable2D::kDensity:
      return "density";
    case EulerAMRIndicatorVariable2D::kPressure:
      return "pressure";
    case EulerAMRIndicatorVariable2D::kDensityPressure:
      return "density_pressure";
    case EulerAMRIndicatorVariable2D::kEntropy:
      return "entropy";
    case EulerAMRIndicatorVariable2D::kVelocityX:
      return "velocity_x";
    case EulerAMRIndicatorVariable2D::kVelocityMagnitude:
      return "velocity_magnitude";
    case EulerAMRIndicatorVariable2D::kVorticity:
      return "vorticity";
  }
  throw std::invalid_argument("Unknown Euler AMR indicator variable.");
}

LoehnerEulerAMRIndicator2D::LoehnerEulerAMRIndicator2D(
    OrthonormalLegendre2D reference, EulerEquation2D equation,
    EulerAMRIndicatorVariable2D variable, double waveFilter)
    : reference_(std::move(reference)),
      equation_(std::move(equation)),
      variable_(variable),
      waveFilter_(waveFilter) {
  (void)eulerAMRIndicatorVariableName(variable_);
  if (!std::isfinite(waveFilter_) || waveFilter_ < 0.0) {
    throw std::invalid_argument(
        "LoehnerEulerAMRIndicator2D requires finite waveFilter >= 0.");
  }
  if (reference_.numNodes1D() < 3) {
    throw std::invalid_argument(
        "LoehnerEulerAMRIndicator2D requires polynomial degree >= 2.");
  }
}

std::string LoehnerEulerAMRIndicator2D::name() const {
  return "LoehnerEulerAMRIndicator2D(" +
         eulerAMRIndicatorVariableName(variable_) + ")";
}

Eigen::MatrixXd LoehnerEulerAMRIndicator2D::scalarNodalValues(
    const AdaptiveAMRState2D& state) const {
  validateEulerAdaptiveState(state, reference_);
  const int numNodes = reference_.numNodes();
  const int numElements = state.solution().numElements();
  Eigen::MatrixXd values(numNodes, numElements);

  if (variable_ == EulerAMRIndicatorVariable2D::kVorticity) {
    Eigen::MatrixXd velocityX(numNodes, numElements);
    Eigen::MatrixXd velocityY(numNodes, numElements);
    for (int element = 0; element < numElements; ++element) {
      for (int node = 0; node < numNodes; ++node) {
        const Eigen::Vector4d conservative =
            nodalState(state.solution(), node, element);
        velocityX(node, element) = equation_.velocityX(conservative);
        velocityY(node, element) = equation_.velocityY(conservative);
      }
    }

    const Eigen::MatrixXd velocityXr =
        reference_.differentiationMatrixR() * velocityX;
    const Eigen::MatrixXd velocityXs =
        reference_.differentiationMatrixS() * velocityX;
    const Eigen::MatrixXd velocityYr =
        reference_.differentiationMatrixR() * velocityY;
    const Eigen::MatrixXd velocityYs =
        reference_.differentiationMatrixS() * velocityY;
    const ElementGeometryCache2D& geometry = state.geometry().elements();
    const Eigen::ArrayXXd velocityYx =
        geometry.rx.array() * velocityYr.array() +
        geometry.sx.array() * velocityYs.array();
    const Eigen::ArrayXXd velocityXy =
        geometry.ry.array() * velocityXr.array() +
        geometry.sy.array() * velocityXs.array();
    values = (velocityYx - velocityXy).abs().matrix();
    return values;
  }

  for (int element = 0; element < numElements; ++element) {
    for (int node = 0; node < numNodes; ++node) {
      const Eigen::Vector4d conservative =
          nodalState(state.solution(), node, element);
      const double density = equation_.density(conservative);
      double scalar = 0.0;
      switch (variable_) {
        case EulerAMRIndicatorVariable2D::kDensity:
          scalar = density;
          break;
        case EulerAMRIndicatorVariable2D::kPressure:
          scalar = equation_.pressure(conservative);
          break;
        case EulerAMRIndicatorVariable2D::kDensityPressure:
          scalar = density * equation_.pressure(conservative);
          break;
        case EulerAMRIndicatorVariable2D::kEntropy: {
          const double pressure = equation_.pressure(conservative);
          const double thermodynamicEntropy =
              std::log(pressure) - equation_.gamma() * std::log(density);
          scalar = -density * thermodynamicEntropy /
                   (equation_.gamma() - 1.0);
          break;
        }
        case EulerAMRIndicatorVariable2D::kVelocityX:
          scalar = equation_.velocityX(conservative);
          break;
        case EulerAMRIndicatorVariable2D::kVelocityMagnitude:
          scalar = std::hypot(
              equation_.velocityX(conservative),
              equation_.velocityY(conservative));
          break;
        case EulerAMRIndicatorVariable2D::kVorticity:
          throw std::logic_error("Vorticity extraction branch mismatch.");
      }
      if (!std::isfinite(scalar)) {
        throw std::invalid_argument(
            "Euler AMR indicator variable is not finite.");
      }
      values(node, element) = scalar;
    }
  }
  return values;
}

Eigen::VectorXd LoehnerEulerAMRIndicator2D::indicatorValues(
    const AdaptiveAMRState2D& state) const {
  return computeLoehnerIndicator2D(
      reference_, scalarNodalValues(state), waveFilter_);
}

Eigen::VectorXd LoehnerEulerAMRIndicator2D::operator()(
    const AdaptiveAMRState2D& state, double time,
    std::size_t acceptedSteps) const {
  (void)time;
  (void)acceptedSteps;
  return indicatorValues(state);
}

DistributedLoehnerEulerAMRController2D::
    DistributedLoehnerEulerAMRController2D(
        OrthonormalLegendre2D reference, EulerEquation2D equation,
        EulerAMRIndicatorVariable2D variable,
        ThreeLevelAMRControllerConfig2D levelConfig, double waveFilter)
    : reference_(std::move(reference)),
      equation_(std::move(equation)),
      variable_(variable),
      waveFilter_(waveFilter),
      levelController_(levelConfig) {
  (void)eulerAMRIndicatorVariableName(variable_);
  if (!std::isfinite(waveFilter_) || waveFilter_ < 0.0 ||
      reference_.numNodes1D() < 3) {
    throw std::invalid_argument(
        "Distributed Lohner Euler controller requires degree >= 2 and a "
        "finite nonnegative wave filter.");
  }
}

Eigen::MatrixXd
DistributedLoehnerEulerAMRController2D::scalarNodalValues(
    const DistributedAdaptiveAMRState2D& state) const {
  const Field2D& localState = state.localSolution();
  const int numElements = state.directory().numLocalLeaves();
  const int numNodes = reference_.numNodes();
  if (numElements == 0) {
    if (!localState.empty()) {
      throw std::invalid_argument(
          "Distributed Lohner Euler controller expected an empty field.");
    }
    return Eigen::MatrixXd(numNodes, 0);
  }
  if (localState.numVars() != 4 ||
      localState.numNodesPerElement() != numNodes ||
      localState.numElements() != numElements) {
    throw std::invalid_argument(
        "Distributed Lohner Euler controller local field mismatch.");
  }
  Eigen::MatrixXd values(numNodes, numElements);
  if (variable_ == EulerAMRIndicatorVariable2D::kVorticity) {
    Eigen::MatrixXd velocityX(numNodes, numElements);
    Eigen::MatrixXd velocityY(numNodes, numElements);
    Eigen::MatrixXd rx(numNodes, numElements);
    Eigen::MatrixXd sx(numNodes, numElements);
    Eigen::MatrixXd ry(numNodes, numElements);
    Eigen::MatrixXd sy(numNodes, numElements);
    const ElementGeometryCache2D& localGeometry =
        state.localMesh().ownedGeometry();
    for (const DistributedLeafRecord2D& leaf :
         state.directory().localRecords()) {
      const int local = leaf.ownerLocalIndex;
      rx.col(local) = localGeometry.rx.col(local);
      sx.col(local) = localGeometry.sx.col(local);
      ry.col(local) = localGeometry.ry.col(local);
      sy.col(local) = localGeometry.sy.col(local);
      for (int node = 0; node < numNodes; ++node) {
        const Eigen::Vector4d conservative =
            nodalState(localState, node, local);
        velocityX(node, local) = equation_.velocityX(conservative);
        velocityY(node, local) = equation_.velocityY(conservative);
      }
    }
    const Eigen::MatrixXd velocityXr =
        reference_.differentiationMatrixR() * velocityX;
    const Eigen::MatrixXd velocityXs =
        reference_.differentiationMatrixS() * velocityX;
    const Eigen::MatrixXd velocityYr =
        reference_.differentiationMatrixR() * velocityY;
    const Eigen::MatrixXd velocityYs =
        reference_.differentiationMatrixS() * velocityY;
    values = (rx.array() * velocityYr.array() +
              sx.array() * velocityYs.array() -
              ry.array() * velocityXr.array() -
              sy.array() * velocityXs.array())
                 .abs()
                 .matrix();
    return values;
  }

  for (int element = 0; element < numElements; ++element) {
    for (int node = 0; node < numNodes; ++node) {
      const Eigen::Vector4d conservative =
          nodalState(localState, node, element);
      const double density = equation_.density(conservative);
      switch (variable_) {
        case EulerAMRIndicatorVariable2D::kDensity:
          values(node, element) = density;
          break;
        case EulerAMRIndicatorVariable2D::kPressure:
          values(node, element) = equation_.pressure(conservative);
          break;
        case EulerAMRIndicatorVariable2D::kDensityPressure:
          values(node, element) =
              density * equation_.pressure(conservative);
          break;
        case EulerAMRIndicatorVariable2D::kEntropy: {
          const double pressure = equation_.pressure(conservative);
          values(node, element) =
              -density *
              (std::log(pressure) - equation_.gamma() * std::log(density)) /
              (equation_.gamma() - 1.0);
          break;
        }
        case EulerAMRIndicatorVariable2D::kVelocityX:
          values(node, element) =
              equation_.velocityX(conservative);
          break;
        case EulerAMRIndicatorVariable2D::kVelocityMagnitude:
          values(node, element) = std::hypot(
              equation_.velocityX(conservative),
              equation_.velocityY(conservative));
          break;
        case EulerAMRIndicatorVariable2D::kVorticity:
          throw std::logic_error("Distributed vorticity branch mismatch.");
      }
      if (!std::isfinite(values(node, element))) {
        throw std::invalid_argument(
            "Distributed Lohner Euler scalar is not finite.");
      }
    }
  }
  return values;
}

Eigen::VectorXd
DistributedLoehnerEulerAMRController2D::indicatorValues(
    const DistributedAdaptiveAMRState2D& state) const {
  return computeLoehnerIndicator2D(reference_, scalarNodalValues(state),
                                   waveFilter_);
}

std::vector<AMRDecision>
DistributedLoehnerEulerAMRController2D::decisions(
    const DistributedAdaptiveAMRState2D& state) const {
  const Eigen::VectorXd values = indicatorValues(state);
  std::vector<AMRDecision> result(
      static_cast<std::size_t>(state.directory().numLocalLeaves()),
      AMRDecision::kKeep);
  for (const DistributedLeafRecord2D& leaf :
       state.directory().localRecords()) {
    result[static_cast<std::size_t>(leaf.ownerLocalIndex)] =
        levelController_.decision(leaf.cell, values(leaf.ownerLocalIndex));
  }
  return result;
}

std::vector<AMRDecision>
DistributedLoehnerEulerAMRController2D::operator()(
    const DistributedAdaptiveAMRState2D& state, double time,
    std::size_t acceptedSteps) const {
  (void)time;
  (void)acceptedSteps;
  return decisions(state);
}

HennemannGassnerAMRIndicator2D::HennemannGassnerAMRIndicator2D(
    OrthonormalLegendre2D reference, EulerEquation2D equation,
    HennemannGassnerShockIndicator2D indicator)
    : reference_(std::move(reference)),
      equation_(std::move(equation)),
      indicator_(std::move(indicator)) {}

Eigen::VectorXd HennemannGassnerAMRIndicator2D::indicatorValues(
    const AdaptiveAMRState2D& state) const {
  validateEulerAdaptiveState(state, reference_);
  return indicator_.computeAlphaAdaptive(
      reference_, state.solution().layout(), state.connectivity(),
      equation_, state.solution().values());
}

Eigen::VectorXd HennemannGassnerAMRIndicator2D::operator()(
    const AdaptiveAMRState2D& state, double time,
    std::size_t acceptedSteps) const {
  (void)time;
  (void)acceptedSteps;
  return indicatorValues(state);
}

CompositeAMRIndicator2D::CompositeAMRIndicator2D(
    std::vector<AdaptiveAMRIndicatorTerm2D> terms,
    AdaptiveAMRIndicatorCombination2D combination)
    : terms_(std::move(terms)), combination_(combination) {
  if (terms_.empty()) {
    throw std::invalid_argument(
        "CompositeAMRIndicator2D requires at least one term.");
  }
  double weightSum = 0.0;
  for (const AdaptiveAMRIndicatorTerm2D& term : terms_) {
    if (!term.indicator) {
      throw std::invalid_argument(
          "CompositeAMRIndicator2D requires callable terms.");
    }
    if (!std::isfinite(term.weight) || term.weight < 0.0) {
      throw std::invalid_argument(
          "Composite AMR indicator weights must be finite and nonnegative.");
    }
    weightSum += term.weight;
  }
  if (combination_ ==
          AdaptiveAMRIndicatorCombination2D::kWeightedAverage &&
      !(weightSum > 0.0)) {
    throw std::invalid_argument(
        "Weighted AMR indicator requires a positive weight sum.");
  }
  if (combination_ != AdaptiveAMRIndicatorCombination2D::kMaximum &&
      combination_ !=
          AdaptiveAMRIndicatorCombination2D::kWeightedAverage) {
    throw std::invalid_argument("Unknown AMR indicator combination mode.");
  }
}

std::vector<Eigen::VectorXd> CompositeAMRIndicator2D::componentValues(
    const AdaptiveAMRState2D& state, double time,
    std::size_t acceptedSteps) const {
  std::vector<Eigen::VectorXd> result;
  result.reserve(terms_.size());
  for (std::size_t index = 0; index < terms_.size(); ++index) {
    Eigen::VectorXd values =
        terms_[index].indicator(state, time, acceptedSteps);
    const std::string termName = terms_[index].name.empty()
                                     ? std::to_string(index)
                                     : terms_[index].name;
    validateIndicatorValues(values, state.solution().numElements(),
                            termName);
    result.push_back(std::move(values));
  }
  return result;
}

Eigen::VectorXd CompositeAMRIndicator2D::operator()(
    const AdaptiveAMRState2D& state, double time,
    std::size_t acceptedSteps) const {
  const std::vector<Eigen::VectorXd> components =
      componentValues(state, time, acceptedSteps);
  Eigen::VectorXd result = Eigen::VectorXd::Zero(
      state.solution().numElements());
  if (combination_ == AdaptiveAMRIndicatorCombination2D::kMaximum) {
    for (const Eigen::VectorXd& component : components) {
      result = result.cwiseMax(component);
    }
    return result;
  }

  double weightSum = 0.0;
  for (std::size_t index = 0; index < components.size(); ++index) {
    result += terms_[index].weight * components[index];
    weightSum += terms_[index].weight;
  }
  result /= weightSum;
  return result;
}

IndicatorAMRController2D::IndicatorAMRController2D(
    AdaptiveAMRIndicatorFunction2D indicator,
    ThreeLevelAMRControllerConfig2D levelConfig)
    : indicator_(std::move(indicator)),
      levelController_(levelConfig) {
  if (!indicator_) {
    throw std::invalid_argument(
        "IndicatorAMRController2D requires a callable indicator.");
  }
}

Eigen::VectorXd IndicatorAMRController2D::indicatorValues(
    const AdaptiveAMRState2D& state, double time,
    std::size_t acceptedSteps) const {
  Eigen::VectorXd values = indicator_(state, time, acceptedSteps);
  validateIndicatorValues(values, state.solution().numElements(),
                          "controller");
  return values;
}

std::vector<AMRDecision> IndicatorAMRController2D::decisions(
    const AdaptiveAMRState2D& state, double time,
    std::size_t acceptedSteps) const {
  return levelController_.decisions(
      state.solution().layout(),
      indicatorValues(state, time, acceptedSteps));
}

std::vector<AMRDecision> IndicatorAMRController2D::operator()(
    const AdaptiveAMRState2D& state, double time,
    std::size_t acceptedSteps) const {
  return decisions(state, time, acceptedSteps);
}

}  // namespace dgsem
