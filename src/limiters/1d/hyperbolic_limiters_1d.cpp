#include "dgsem/limiters/1d/hyperbolic_limiters_1d.hpp"

#include "dgsem/equations/1d/euler_1d.hpp"
#include "dgsem/operators/1d/spatial_operator_1d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace dgsem {

namespace {

constexpr double kLimiterTolerance = 1.0e-12;

double cellAverage(const Eigen::VectorXd& quadratureWeights,
                   const Eigen::VectorXd& nodalValues) {
  return 0.5 * quadratureWeights.dot(nodalValues);
}

double minmod(double a, double b, double c) {
  if ((a > 0.0 && b > 0.0 && c > 0.0) || (a < 0.0 && b < 0.0 && c < 0.0)) {
    const double sign = a > 0.0 ? 1.0 : -1.0;
    return sign * std::min({std::abs(a), std::abs(b), std::abs(c)});
  }
  return 0.0;
}

double modifiedMinmod(double value, double leftJump, double rightJump,
                      double tvbThreshold) {
  if (std::abs(value) <= tvbThreshold) {
    return value;
  }
  return minmod(value, leftJump, rightJump);
}

const EulerEquation1D& requireEulerEquation(const DGSpatialOperator1D& spatial,
                                            const char* context) {
  const auto* eulerEquation =
      dynamic_cast<const EulerEquation1D*>(&spatial.hyperbolicEquation());
  if (!eulerEquation) {
    throw std::logic_error(std::string(context) + " requires EulerEquation1D.");
  }
  return *eulerEquation;
}

Eigen::Vector3d elementAverageState(const Field1D& state, int element,
                                    const Eigen::VectorXd& quadratureWeights) {
  Eigen::Vector3d averageState = Eigen::Vector3d::Zero();
  for (int variable = 0; variable < 3; ++variable) {
    averageState(variable) =
        cellAverage(quadratureWeights, state.var(variable).col(element));
  }
  return averageState;
}

bool isPressureAdmissible(const EulerEquation1D& equation, const Eigen::Vector3d& state,
                          double densityFloor, double pressureFloor) {
  try {
    return equation.density(state) >= densityFloor &&
           equation.pressure(state) >= pressureFloor;
  } catch (const std::invalid_argument&) {
    return false;
  }
}

double findPressureTheta(const EulerEquation1D& equation,
                         const Eigen::Vector3d& averageState,
                         const Eigen::Vector3d& nodalState, double densityFloor,
                         double pressureFloor) {
  if (isPressureAdmissible(equation, nodalState, densityFloor, pressureFloor)) {
    return 1.0;
  }

  double low = 0.0;
  double high = 1.0;

  for (int iter = 0; iter < 64; ++iter) {
    const double mid = 0.5 * (low + high);
    const Eigen::Vector3d blendedState =
        averageState + mid * (nodalState - averageState);

    if (isPressureAdmissible(equation, blendedState, densityFloor, pressureFloor)) {
      low = mid;
    } else {
      high = mid;
    }
  }

  return low;
}

}  // namespace

SequentialHyperbolicStageHook1D::SequentialHyperbolicStageHook1D(
    std::vector<std::shared_ptr<HyperbolicStageHook1D>> hooks)
    : hooks_(std::move(hooks)) {
  for (const auto& hook : hooks_) {
    if (!hook) {
      throw std::invalid_argument(
          "SequentialHyperbolicStageHook1D requires non-null hooks.");
    }
  }
}

void SequentialHyperbolicStageHook1D::apply(const DGSpatialOperator1D& spatial,
                                            Field1D& state) const {
  for (const auto& hook : hooks_) {
    hook->apply(spatial, state);
  }
}

void SequentialHyperbolicStageHook1D::append(
    std::shared_ptr<HyperbolicStageHook1D> hook) {
  if (!hook) {
    throw std::invalid_argument(
        "SequentialHyperbolicStageHook1D::append requires a non-null hook.");
  }
  hooks_.push_back(std::move(hook));
}

TVBMinmodLimiter1D::TVBMinmodLimiter1D(double tvbConstant)
    : tvbConstant_(tvbConstant) {
  if (tvbConstant_ < 0.0) {
    throw std::invalid_argument("TVBMinmodLimiter1D requires tvbConstant >= 0.");
  }
}

void TVBMinmodLimiter1D::apply(const DGSpatialOperator1D& spatial,
                               Field1D& state) const {
  if (state.numNodesPerElement() <= 1) {
    return;
  }

  const int numElements = state.numElements();
  const int numVariables = state.numVars();
  const Eigen::VectorXd& referenceNodes = spatial.reference().nodes();
  const Eigen::VectorXd& quadratureWeights = spatial.reference().weights();
  const Eigen::VectorXd& cellSizes = spatial.mesh().elementSizes();
  const bool isPeriodic = spatial.hasHyperbolicBoundary() &&
                          spatial.hyperbolicBoundary().isPeriodic();

  std::vector<Eigen::VectorXd> cellAverages;
  cellAverages.reserve(numVariables);
  for (int variable = 0; variable < numVariables; ++variable) {
    Eigen::VectorXd averages(numElements);
    for (int element = 0; element < numElements; ++element) {
      averages(element) = cellAverage(quadratureWeights, state.var(variable).col(element));
    }
    cellAverages.push_back(std::move(averages));
  }

  for (int variable = 0; variable < numVariables; ++variable) {
    for (int element = 0; element < numElements; ++element) {
      const int leftElement =
          element > 0 ? element - 1 : (isPeriodic ? numElements - 1 : element);
      const int rightElement =
          element + 1 < numElements ? element + 1 : (isPeriodic ? 0 : element);

      const double average = cellAverages[variable](element);
      const double leftJump = average - cellAverages[variable](leftElement);
      const double rightJump = cellAverages[variable](rightElement) - average;

      const Eigen::VectorXd nodalValues = state.var(variable).col(element);
      const double leftDeviation = average - nodalValues(0);
      const double rightDeviation = nodalValues(nodalValues.size() - 1) - average;
      const double threshold = tvbConstant_ * cellSizes(element) * cellSizes(element);

      const double limitedLeftDeviation =
          modifiedMinmod(leftDeviation, leftJump, rightJump, threshold);
      const double limitedRightDeviation =
          modifiedMinmod(rightDeviation, leftJump, rightJump, threshold);

      if (std::abs(limitedLeftDeviation - leftDeviation) < kLimiterTolerance &&
          std::abs(limitedRightDeviation - rightDeviation) < kLimiterTolerance) {
        continue;
      }

      const double slopeCoefficient =
          0.5 * (limitedLeftDeviation + limitedRightDeviation);
      state.var(variable).col(element) =
          average * Eigen::VectorXd::Ones(state.numNodesPerElement()) +
          slopeCoefficient * referenceNodes;
    }
  }
}

EulerPositivityPreservingHook1D::EulerPositivityPreservingHook1D(
    double densityFloor, double pressureFloor)
    : densityFloor_(densityFloor), pressureFloor_(pressureFloor) {
  if (densityFloor_ <= 0.0 || pressureFloor_ <= 0.0) {
    throw std::invalid_argument(
        "EulerPositivityPreservingHook1D requires positive density and pressure floors.");
  }
}

void EulerPositivityPreservingHook1D::apply(const DGSpatialOperator1D& spatial,
                                            Field1D& state) const {
  const auto& equation =
      requireEulerEquation(spatial, "EulerPositivityPreservingHook1D");
  const Eigen::VectorXd& quadratureWeights = spatial.reference().weights();

  for (int element = 0; element < state.numElements(); ++element) {
    const Eigen::Vector3d averageState =
        elementAverageState(state, element, quadratureWeights);

    if (equation.density(averageState) <= densityFloor_) {
      throw std::runtime_error(
          "EulerPositivityPreservingHook1D: cell average density is non-positive.");
    }
    if (equation.pressure(averageState) <= pressureFloor_) {
      throw std::runtime_error(
          "EulerPositivityPreservingHook1D: cell average pressure is non-positive.");
    }

    double minimumDensity = std::numeric_limits<double>::infinity();
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      minimumDensity =
          std::min(minimumDensity, state.var(EulerEquation1D::kDensityIndex)(node, element));
    }

    double densityTheta = 1.0;
    if (minimumDensity < densityFloor_) {
      densityTheta = (averageState(EulerEquation1D::kDensityIndex) - densityFloor_) /
                     (averageState(EulerEquation1D::kDensityIndex) - minimumDensity);
      densityTheta = std::clamp(densityTheta, 0.0, 1.0);
    }

    if (densityTheta < 1.0 - kLimiterTolerance) {
      for (int node = 0; node < state.numNodesPerElement(); ++node) {
        Eigen::Vector3d nodalState = Eigen::Vector3d::Zero();
        nodalState(0) = state.var(0)(node, element);
        nodalState(1) = state.var(1)(node, element);
        nodalState(2) = state.var(2)(node, element);
        nodalState = averageState + densityTheta * (nodalState - averageState);
        for (int variable = 0; variable < 3; ++variable) {
          state.var(variable)(node, element) = nodalState(variable);
        }
      }
    }

    double pressureTheta = 1.0;
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      Eigen::Vector3d nodalState = Eigen::Vector3d::Zero();
      nodalState(0) = state.var(0)(node, element);
      nodalState(1) = state.var(1)(node, element);
      nodalState(2) = state.var(2)(node, element);

      pressureTheta = std::min(
          pressureTheta,
          findPressureTheta(equation, averageState, nodalState, densityFloor_, pressureFloor_));
    }

    if (pressureTheta < 1.0 - kLimiterTolerance) {
      for (int node = 0; node < state.numNodesPerElement(); ++node) {
        Eigen::Vector3d nodalState = Eigen::Vector3d::Zero();
        nodalState(0) = state.var(0)(node, element);
        nodalState(1) = state.var(1)(node, element);
        nodalState(2) = state.var(2)(node, element);
        nodalState = averageState + pressureTheta * (nodalState - averageState);
        for (int variable = 0; variable < 3; ++variable) {
          state.var(variable)(node, element) = nodalState(variable);
        }
      }
    }
  }
}

}  // namespace dgsem
