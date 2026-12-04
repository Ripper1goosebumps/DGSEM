#include "dgsem/limiters/3d/hyperbolic_limiters_3d.hpp"

#include "dgsem/equations/3d/euler_3d.hpp"
#include "dgsem/operators/3d/spatial_operator_3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace dgsem {
namespace {

double cellAverage(const Eigen::VectorXd& quadratureWeights,
                   const Eigen::VectorXd& jacobians,
                   const Eigen::VectorXd& nodalValues) {
  const double measure =
      (quadratureWeights.array() * jacobians.array()).sum();
  if (!std::isfinite(measure) || !(measure > 0.0)) {
    throw std::runtime_error(
        "EulerPositivityPreservingHook3D requires a positive finite cell "
        "measure.");
  }
  return (quadratureWeights.array() * jacobians.array() *
          nodalValues.array())
             .sum() /
         measure;
}

const EulerEquation3D& requireEulerEquation(
    const DGSpatialOperator3D& spatial, const char* context) {
  const auto* equation =
      dynamic_cast<const EulerEquation3D*>(&spatial.equation());
  if (equation == nullptr) {
    throw std::logic_error(std::string(context) +
                           " requires EulerEquation3D.");
  }
  return *equation;
}

EulerState3D nodalEulerState(const Field3D& state, int node, int element) {
  EulerState3D result = EulerState3D::Zero();
  for (int variable = 0; variable < result.size(); ++variable) {
    result(variable) = state.var(variable)(node, element);
  }
  return result;
}

EulerState3D elementAverageState(
    const Field3D& state, int element,
    const Eigen::VectorXd& quadratureWeights,
    const Eigen::VectorXd& jacobians) {
  EulerState3D average = EulerState3D::Zero();
  for (int variable = 0; variable < average.size(); ++variable) {
    average(variable) = cellAverage(
        quadratureWeights, jacobians, state.var(variable).col(element));
  }
  return average;
}

bool isAdmissible(const EulerEquation3D& equation,
                  const EulerState3D& state, double densityFloor,
                  double pressureFloor) {
  try {
    return equation.density(state) >= densityFloor &&
           equation.pressure(state) >= pressureFloor;
  } catch (const std::invalid_argument&) {
    return false;
  }
}

double rawDensity(const EulerState3D& state) {
  return state(EulerEquation3D::kDensityIndex);
}

double rawPressure(const EulerEquation3D& equation,
                   const EulerState3D& state) {
  const double density = rawDensity(state);
  if (!state.allFinite() || !(density > 0.0)) {
    return -std::numeric_limits<double>::infinity();
  }
  const double momentumSquared =
      state.segment<3>(EulerEquation3D::kMomentumXIndex).squaredNorm();
  const double pressure =
      (equation.gamma() - 1.0) *
      (state(EulerEquation3D::kEnergyIndex) -
       0.5 * momentumSquared / density);
  return std::isfinite(pressure)
             ? pressure
             : -std::numeric_limits<double>::infinity();
}

bool admissibleAverage(const EulerEquation3D& equation,
                       const EulerState3D& average, double densityFloor,
                       double pressureFloor) {
  return average.allFinite() && rawDensity(average) > densityFloor &&
         rawPressure(equation, average) > pressureFloor;
}

void blendElement(Field3D& state, int element,
                  const EulerState3D& average, double theta) {
  for (int node = 0; node < state.numNodesPerElement(); ++node) {
    const EulerState3D blended =
        average + theta * (nodalEulerState(state, node, element) - average);
    for (int variable = 0; variable < blended.size(); ++variable) {
      state.var(variable)(node, element) = blended(variable);
    }
  }
}

double pressureTheta(const EulerEquation3D& equation,
                     const EulerState3D& average,
                     const EulerState3D& nodalState,
                     double densityFloor, double pressureFloor) {
  if (isAdmissible(equation, nodalState, densityFloor, pressureFloor)) {
    return 1.0;
  }

  // Pressure is concave in the conservative Euler variables on rho > 0.
  // Searching the segment from the admissible mean to the nodal state finds
  // the least dissipative admissible scaling and is also robust close to the
  // density floor.
  double low = 0.0;
  double high = 1.0;
  for (int iteration = 0; iteration < 64; ++iteration) {
    const double middle = 0.5 * (low + high);
    const EulerState3D blended =
        average + middle * (nodalState - average);
    if (isAdmissible(equation, blended, densityFloor, pressureFloor)) {
      low = middle;
    } else {
      high = middle;
    }
  }
  return low;
}

void validateShapes(const EulerEquation3D& equation,
                    const Eigen::VectorXd& quadratureWeights,
                    const Eigen::MatrixXd& jacobians,
                    const Field3D& state, const char* context) {
  if (state.numVars() != equation.numVars() ||
      quadratureWeights.size() != state.numNodesPerElement() ||
      jacobians.rows() != state.numNodesPerElement() ||
      jacobians.cols() != state.numElements()) {
    throw std::invalid_argument(std::string(context) +
                                ": field/geometry shape mismatch.");
  }
  if (!quadratureWeights.array().isFinite().all() ||
      !(quadratureWeights.array() > 0.0).all()) {
    throw std::invalid_argument(std::string(context) +
                                ": quadrature weights must be positive and "
                                "finite.");
  }
  if (!jacobians.array().isFinite().all() ||
      !(jacobians.array() > 0.0).all()) {
    throw std::invalid_argument(std::string(context) +
                                ": Jacobians must be positive and finite.");
  }
}

struct ElementLimitResult {
  bool densityLimited = false;
  bool pressureLimited = false;
};

ElementLimitResult limitElement(const EulerEquation3D& equation,
                                Field3D& state, int element,
                                const EulerState3D& average,
                                double densityFloor,
                                double pressureFloor) {
  ElementLimitResult result;

  const double averageDensity =
      average(EulerEquation3D::kDensityIndex);
  const double minimumDensity =
      state.var(EulerEquation3D::kDensityIndex)
          .col(element)
          .minCoeff();
  if (minimumDensity < densityFloor) {
    result.densityLimited = true;
    const double theta = std::clamp(
        (averageDensity - densityFloor) /
            (averageDensity - minimumDensity),
        0.0, 1.0);
    blendElement(state, element, average, theta);
  }

  double theta = 1.0;
  for (int node = 0; node < state.numNodesPerElement(); ++node) {
    theta = std::min(
        theta,
        pressureTheta(equation, average,
                      nodalEulerState(state, node, element), densityFloor,
                      pressureFloor));
  }
  if (theta < 1.0) {
    result.pressureLimited = true;
    blendElement(state, element, average, theta);
  }
  return result;
}

void updateMinimumState(const EulerEquation3D& equation,
                        const EulerState3D& value, double& density,
                        double& pressure) {
  density = std::min(density, rawDensity(value));
  pressure = std::min(pressure, rawPressure(equation, value));
}

void accumulate(EulerPositivityStatistics3D& total,
                const EulerPositivityStatistics3D& increment) {
  total.stageApplications += increment.stageApplications;
  total.limitedElements += increment.limitedElements;
  total.densityLimitedElements += increment.densityLimitedElements;
  total.pressureLimitedElements += increment.pressureLimitedElements;
  total.failedElements += increment.failedElements;
  total.minimumDensityBefore =
      std::min(total.minimumDensityBefore, increment.minimumDensityBefore);
  total.minimumPressureBefore =
      std::min(total.minimumPressureBefore, increment.minimumPressureBefore);
  total.minimumDensityAfter =
      std::min(total.minimumDensityAfter, increment.minimumDensityAfter);
  total.minimumPressureAfter =
      std::min(total.minimumPressureAfter, increment.minimumPressureAfter);
}

EulerPositivityStatistics3D globalize(
    const EulerPositivityStatistics3D& local, MPI_Comm communicator) {
  EulerPositivityStatistics3D global;
  global.stageApplications = static_cast<std::int64_t>(std::llround(
      mpiAllReduceMax(static_cast<double>(local.stageApplications),
                      communicator)));
  global.limitedElements = static_cast<std::int64_t>(std::llround(
      mpiAllReduceSum(static_cast<double>(local.limitedElements),
                      communicator)));
  global.densityLimitedElements = static_cast<std::int64_t>(std::llround(
      mpiAllReduceSum(static_cast<double>(local.densityLimitedElements),
                      communicator)));
  global.pressureLimitedElements = static_cast<std::int64_t>(std::llround(
      mpiAllReduceSum(static_cast<double>(local.pressureLimitedElements),
                      communicator)));
  global.failedElements = static_cast<std::int64_t>(std::llround(
      mpiAllReduceSum(static_cast<double>(local.failedElements),
                      communicator)));
  global.minimumDensityBefore =
      mpiAllReduceMin(local.minimumDensityBefore, communicator);
  global.minimumPressureBefore =
      mpiAllReduceMin(local.minimumPressureBefore, communicator);
  global.minimumDensityAfter =
      mpiAllReduceMin(local.minimumDensityAfter, communicator);
  global.minimumPressureAfter =
      mpiAllReduceMin(local.minimumPressureAfter, communicator);
  return global;
}

}  // namespace

SequentialHyperbolicStageHook3D::SequentialHyperbolicStageHook3D(
    std::vector<std::shared_ptr<HyperbolicStageHook3D>> hooks)
    : hooks_(std::move(hooks)) {
  for (const auto& hook : hooks_) {
    if (!hook) {
      throw std::invalid_argument(
          "SequentialHyperbolicStageHook3D requires non-null hooks.");
    }
  }
}

void SequentialHyperbolicStageHook3D::apply(
    const DGSpatialOperator3D& spatial, Field3D& state) const {
  for (const auto& hook : hooks_) {
    hook->apply(spatial, state);
  }
}

void SequentialHyperbolicStageHook3D::applyWithMPI(
    const DGSpatialOperator3D& spatial, Field3D& state,
    MPI_Comm communicator) const {
  for (const auto& hook : hooks_) {
    hook->applyWithMPI(spatial, state, communicator);
  }
}

void SequentialHyperbolicStageHook3D::append(
    std::shared_ptr<HyperbolicStageHook3D> hook) {
  if (!hook) {
    throw std::invalid_argument(
        "SequentialHyperbolicStageHook3D::append requires a non-null hook.");
  }
  hooks_.push_back(std::move(hook));
}

EulerPositivityPreservingHook3D::EulerPositivityPreservingHook3D(
    double densityFloor, double pressureFloor)
    : densityFloor_(densityFloor), pressureFloor_(pressureFloor) {
  if (!std::isfinite(densityFloor_) ||
      !std::isfinite(pressureFloor_) || !(densityFloor_ > 0.0) ||
      !(pressureFloor_ > 0.0)) {
    throw std::invalid_argument(
        "EulerPositivityPreservingHook3D requires positive finite density "
        "and pressure floors.");
  }
}

void EulerPositivityPreservingHook3D::apply(
    const DGSpatialOperator3D& spatial, Field3D& state) const {
  applyImpl(spatial, state, MPI_COMM_WORLD, false);
}

void EulerPositivityPreservingHook3D::applyWithMPI(
    const DGSpatialOperator3D& spatial, Field3D& state,
    MPI_Comm communicator) const {
  applyImpl(spatial, state, communicator, true);
}

void EulerPositivityPreservingHook3D::applyImpl(
    const DGSpatialOperator3D& spatial, Field3D& state,
    MPI_Comm communicator, bool collective) const {
  constexpr const char* context = "EulerPositivityPreservingHook3D";
  const EulerEquation3D& equation = requireEulerEquation(spatial, context);
  const Eigen::VectorXd& weights = spatial.reference().weights();
  const Eigen::MatrixXd& jacobians = spatial.mesh().jacobians();
  validateShapes(equation, weights, jacobians, state, context);

  EulerPositivityStatistics3D statistics;
  statistics.stageApplications = 1;
  std::vector<EulerState3D> averages(
      static_cast<std::size_t>(state.numElements()));
  for (int element = 0; element < state.numElements(); ++element) {
    averages[static_cast<std::size_t>(element)] = elementAverageState(
        state, element, weights, jacobians.col(element));
    if (!admissibleAverage(
            equation, averages[static_cast<std::size_t>(element)],
            densityFloor_, pressureFloor_)) {
      ++statistics.failedElements;
    }
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      updateMinimumState(equation, nodalEulerState(state, node, element),
                         statistics.minimumDensityBefore,
                         statistics.minimumPressureBefore);
    }
  }

  const double globalMeanFailure =
      collective
          ? mpiAllReduceSum(static_cast<double>(statistics.failedElements),
                            communicator)
          : static_cast<double>(statistics.failedElements);
  if (globalMeanFailure > 0.0) {
    statistics.minimumDensityAfter = statistics.minimumDensityBefore;
    statistics.minimumPressureAfter = statistics.minimumPressureBefore;
    lastStatistics_ = statistics;
    accumulate(cumulativeStatistics_, statistics);
    throw EulerPositivityFailure3D(
        std::string(context) + ": " +
        std::to_string(static_cast<long long>(std::llround(globalMeanFailure))) +
        " element mean(s) are not above the density/pressure floors; "
        "the time step must be rejected.");
  }

  for (int element = 0; element < state.numElements(); ++element) {
    const ElementLimitResult result = limitElement(
        equation, state, element, averages[static_cast<std::size_t>(element)],
        densityFloor_, pressureFloor_);
    statistics.densityLimitedElements += result.densityLimited ? 1 : 0;
    statistics.pressureLimitedElements += result.pressureLimited ? 1 : 0;
    statistics.limitedElements +=
        (result.densityLimited || result.pressureLimited) ? 1 : 0;
    bool elementFailed = false;
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const EulerState3D value = nodalEulerState(state, node, element);
      updateMinimumState(equation, value, statistics.minimumDensityAfter,
                         statistics.minimumPressureAfter);
      if (!isAdmissible(equation, value, densityFloor_, pressureFloor_)) {
        elementFailed = true;
      }
    }
    statistics.failedElements += elementFailed ? 1 : 0;
  }

  const double globalPostFailure =
      collective
          ? mpiAllReduceSum(static_cast<double>(statistics.failedElements),
                            communicator)
          : static_cast<double>(statistics.failedElements);
  lastStatistics_ = statistics;
  accumulate(cumulativeStatistics_, statistics);
  if (globalPostFailure > 0.0) {
    throw EulerPositivityFailure3D(
        std::string(context) + ": positivity scaling failed for " +
        std::to_string(static_cast<long long>(std::llround(globalPostFailure))) +
        " element(s); the time step must be rejected.");
  }
}

EulerPositivityStatistics3D
EulerPositivityPreservingHook3D::globalLastStatistics(
    MPI_Comm communicator) const {
  return globalize(lastStatistics_, communicator);
}

EulerPositivityStatistics3D
EulerPositivityPreservingHook3D::globalCumulativeStatistics(
    MPI_Comm communicator) const {
  return globalize(cumulativeStatistics_, communicator);
}

void EulerPositivityPreservingHook3D::resetStatistics() const noexcept {
  lastStatistics_ = EulerPositivityStatistics3D{};
  cumulativeStatistics_ = EulerPositivityStatistics3D{};
}

}  // namespace dgsem
