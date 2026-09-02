#include "dgsem/limiters/2d/pressure_equilibrium_positivity_2d.hpp"

#include "dgsem/core/2d/amr/distributed_leaf_directory_2d.hpp"
#include "dgsem/core/2d/field_2d.hpp"
#include "dgsem/core/2d/mesh_geometry_2d.hpp"
#include "dgsem/equations/2d/pressure_equilibrium_multicomponent_euler_2d.hpp"
#include "dgsem/operators/2d/adaptive_spatial_operator_2d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace dgsem {
namespace {

using Equation = PressureEquilibriumMulticomponentEulerEquation2D;

const Equation& requireEquation(const AdaptiveDGSpatialOperator2D& spatial,
                                const char* context) {
  const auto* equation = dynamic_cast<const Equation*>(&spatial.equation());
  if (equation == nullptr) {
    throw std::logic_error(
        std::string(context) +
        ": requires PressureEquilibriumMulticomponentEulerEquation2D.");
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
        "Pressure-equilibrium positivity average shape mismatch.");
  }
  const Eigen::ArrayXd measure =
      quadratureWeights.array() * jacobians.array();
  const double cellMeasure = measure.sum();
  if (!(cellMeasure > 0.0) || !std::isfinite(cellMeasure)) {
    throw std::invalid_argument(
        "Pressure-equilibrium positivity requires positive cell measure.");
  }
  Eigen::VectorXd average(state.numVars());
  for (int variable = 0; variable < state.numVars(); ++variable) {
    average(variable) =
        (measure * state.var(variable).col(element).array()).sum() /
        cellMeasure;
  }
  return average;
}

void validateFloors(double partialDensityFloor, double pressureFloor,
                    double thetaFloor, double densityFloor,
                    const std::string& context) {
  if (!std::isfinite(partialDensityFloor) ||
      !std::isfinite(pressureFloor) || !std::isfinite(thetaFloor) ||
      !std::isfinite(densityFloor) ||
      partialDensityFloor < 0.0 || pressureFloor <= 0.0 ||
      thetaFloor <= 0.0 || densityFloor <= 0.0) {
    throw std::invalid_argument(
        context + ": positivity floors are invalid.");
  }
}

void validateAverage(const Equation& equation,
                     const Eigen::VectorXd& average,
                     double partialDensityFloor, double pressureFloor,
                     double thetaFloor, double densityFloor,
                     const std::string& context) {
  if (!equation.isAdmissible(average, partialDensityFloor,
                             pressureFloor, thetaFloor, densityFloor)) {
    std::ostringstream message;
    message << context
            << ": reference mean is not pressure-equilibrium admissible; Ubar=["
            << average.transpose() << "].";
    throw std::runtime_error(message.str());
  }
}

double admissibleBlend(const Equation& equation,
                       const Eigen::VectorXd& average,
                       const Eigen::VectorXd& candidate,
                       double partialDensityFloor, double pressureFloor,
                       double thetaFloor, double densityFloor) {
  if (equation.isAdmissible(candidate, partialDensityFloor,
                            pressureFloor, thetaFloor, densityFloor)) {
    return 1.0;
  }
  double low = 0.0;
  double high = 1.0;
  for (int iteration = 0; iteration < 64; ++iteration) {
    const double middle = 0.5 * (low + high);
    const Eigen::VectorXd blended =
        average + middle * (candidate - average);
    if (equation.isAdmissible(blended, partialDensityFloor,
                              pressureFloor, thetaFloor,
                              densityFloor)) {
      low = middle;
    } else {
      high = middle;
    }
  }
  return low;
}

void limitElementGroup(
    const Equation& equation, Field2D& state,
    const std::array<int, 4>& elements, int groupSize,
    const Eigen::VectorXd& average, double partialDensityFloor,
    double pressureFloor, double thetaFloor, double densityFloor,
    const std::string& context) {
  validateAverage(equation, average, partialDensityFloor,
                  pressureFloor, thetaFloor, densityFloor, context);
  double blend = 1.0;
  for (int groupIndex = 0; groupIndex < groupSize; ++groupIndex) {
    const int element = elements[static_cast<std::size_t>(groupIndex)];
    if (element < 0 || element >= state.numElements()) {
      throw std::logic_error(context + ": element index is out of range.");
    }
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      blend = std::min(
          blend,
          admissibleBlend(equation, average,
                          nodalState(state, node, element),
                          partialDensityFloor, pressureFloor, thetaFloor,
                          densityFloor));
    }
  }
  blend = std::clamp(blend, 0.0, 1.0);
  if (blend >= 1.0) {
    return;
  }
  constexpr double kInteriorRetreat =
      64.0 * std::numeric_limits<double>::epsilon();
  blend *= 1.0 - kInteriorRetreat;
  const auto allLimitedStatesAdmissible = [&](double candidateBlend) {
    for (int groupIndex = 0; groupIndex < groupSize; ++groupIndex) {
      const int element = elements[static_cast<std::size_t>(groupIndex)];
      for (int node = 0; node < state.numNodesPerElement(); ++node) {
        const Eigen::VectorXd limited =
            average + candidateBlend *
                          (nodalState(state, node, element) - average);
        if (!equation.isAdmissible(
                limited, partialDensityFloor, pressureFloor,
                thetaFloor, densityFloor)) {
          return false;
        }
      }
    }
    return true;
  };
  bool admissible = false;
  for (int attempt = 0; attempt < 8; ++attempt) {
    if (allLimitedStatesAdmissible(blend)) {
      admissible = true;
      break;
    }
    blend *= 1.0 - kInteriorRetreat;
  }
  if (!admissible) {
    blend = 0.0;
  }
  for (int groupIndex = 0; groupIndex < groupSize; ++groupIndex) {
    const int element = elements[static_cast<std::size_t>(groupIndex)];
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const Eigen::VectorXd limited =
          average + blend * (nodalState(state, node, element) - average);
      for (int variable = 0; variable < state.numVars(); ++variable) {
        state.var(variable)(node, element) = limited(variable);
      }
    }
  }
}

void validateShapes(const Equation& equation,
                    const Eigen::VectorXd& weights,
                    const Eigen::MatrixXd& jacobians,
                    const Field2D& state,
                    const std::string& context) {
  if (state.numVars() != equation.numVars() ||
      weights.size() != state.numNodesPerElement() ||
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

void repairRoundoffPartialDensities(
    const Equation& equation, Field2D& state,
    double partialDensityFloor) {
  constexpr double kRoundoffFactor = 256.0;
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      double densityScale = 0.0;
      for (int component = 0; component < equation.numComponents();
           ++component) {
        densityScale += std::abs(state.var(
            equation.partialDensityIndex(component))(node, element));
      }
      const double tolerance =
          kRoundoffFactor * std::numeric_limits<double>::epsilon() *
          std::max(1.0, densityScale);
      for (int component = 0; component < equation.numComponents();
           ++component) {
        double& partialDensity = state.var(
            equation.partialDensityIndex(component))(node, element);
        if (partialDensity < partialDensityFloor &&
            partialDensity >= partialDensityFloor - tolerance) {
          partialDensity = partialDensityFloor;
        }
      }
    }
  }
}

void repairConservativeBinaryElementAveragePartialDensities(
    const Equation& equation, const Eigen::VectorXd& weights,
    const Eigen::MatrixXd& jacobians, Field2D& state,
    double partialDensityFloor, double relativeTolerance,
    MPI_Comm communicator) {
  if (!(relativeTolerance > 0.0)) {
    return;
  }
  if (equation.numComponents() != 2) {
    throw std::logic_error(
        "Conservative partial-density mean repair is binary-only.");
  }
  const int airIndex = equation.partialDensityIndex(0);
  const int heliumIndex = equation.partialDensityIndex(1);
  std::vector<Eigen::Vector2d> averages(
      static_cast<std::size_t>(state.numElements()));
  std::vector<double> cellMeasures(
      static_cast<std::size_t>(state.numElements()), 0.0);
  double localHeliumMassChange = 0.0;

  for (int element = 0; element < state.numElements(); ++element) {
    const Eigen::ArrayXd measure =
        weights.array() * jacobians.col(element).array();
    const double cellMeasure = measure.sum();
    Eigen::VectorXd averageState = elementAverage(
        state, element, weights, jacobians.col(element));
    Eigen::Vector2d average(averageState(airIndex),
                            averageState(heliumIndex));
    const double densityScale =
        std::max(1.0, std::abs(average(0)) + std::abs(average(1)));
    const double maximumRepair = relativeTolerance * densityScale;
    const double interiorMargin =
        64.0 * std::numeric_limits<double>::epsilon() *
        densityScale;

    if (average(0) < partialDensityFloor) {
      const double correction =
          partialDensityFloor + interiorMargin - average(0);
      if (correction <= maximumRepair &&
          average(1) - partialDensityFloor >= correction) {
        state.var(airIndex).col(element).array() += correction;
        state.var(heliumIndex).col(element).array() -= correction;
        average(0) += correction;
        average(1) -= correction;
        localHeliumMassChange -= correction * cellMeasure;
      }
    }
    if (average(1) < partialDensityFloor) {
      const double correction =
          partialDensityFloor + interiorMargin - average(1);
      if (correction <= maximumRepair &&
          average(0) - partialDensityFloor >= correction) {
        state.var(heliumIndex).col(element).array() += correction;
        state.var(airIndex).col(element).array() -= correction;
        average(1) += correction;
        average(0) -= correction;
        localHeliumMassChange += correction * cellMeasure;
      }
    }
    averages[static_cast<std::size_t>(element)] = average;
    cellMeasures[static_cast<std::size_t>(element)] = cellMeasure;
  }

  const double globalHeliumMassChange =
      mpiAllReduceSum(localHeliumMassChange, communicator);
  if (globalHeliumMassChange == 0.0) {
    return;
  }
  const int sourceComponent = globalHeliumMassChange > 0.0 ? 1 : 0;
  const int sourceIndex = sourceComponent == 0 ? airIndex : heliumIndex;
  const int targetIndex = sourceComponent == 0 ? heliumIndex : airIndex;
  double localCapacity = 0.0;
  for (int element = 0; element < state.numElements(); ++element) {
    const Eigen::Vector2d& average =
        averages[static_cast<std::size_t>(element)];
    const double densityScale =
        std::max(1.0, std::abs(average(0)) + std::abs(average(1)));
    const double interiorMargin =
        64.0 * std::numeric_limits<double>::epsilon() * densityScale;
    const double excess = std::max(
        0.0, average(sourceComponent) - partialDensityFloor -
                 interiorMargin);
    localCapacity +=
        excess * cellMeasures[static_cast<std::size_t>(element)];
  }
  const double globalCapacity =
      mpiAllReduceSum(localCapacity, communicator);
  const double requiredMass = std::abs(globalHeliumMassChange);
  if (!(globalCapacity > 0.0) ||
      globalCapacity < requiredMass *
                           (1.0 - 128.0 *
                                      std::numeric_limits<double>::epsilon())) {
    throw std::runtime_error(
        "Conservative binary mean repair has insufficient global donor "
        "capacity.");
  }
  const double fraction = std::min(1.0, requiredMass / globalCapacity);
  for (int element = 0; element < state.numElements(); ++element) {
    const Eigen::Vector2d& average =
        averages[static_cast<std::size_t>(element)];
    const double densityScale =
        std::max(1.0, std::abs(average(0)) + std::abs(average(1)));
    const double interiorMargin =
        64.0 * std::numeric_limits<double>::epsilon() * densityScale;
    const double correction = fraction * std::max(
        0.0, average(sourceComponent) - partialDensityFloor -
                 interiorMargin);
    state.var(sourceIndex).col(element).array() -= correction;
    state.var(targetIndex).col(element).array() += correction;
  }
}

void applyPositivity(const Equation& equation,
                     const Eigen::VectorXd& weights,
                     const Eigen::MatrixXd& jacobians,
                     Field2D& state, double partialDensityFloor,
                     double pressureFloor, double thetaFloor,
                     double densityFloor,
                     double conservativeBinaryMeanRepairRelativeTolerance,
                     MPI_Comm communicator,
                     const std::string& context) {
  validateShapes(equation, weights, jacobians, state, context);
  repairRoundoffPartialDensities(
      equation, state, partialDensityFloor);
  repairConservativeBinaryElementAveragePartialDensities(
      equation, weights, jacobians, state, partialDensityFloor,
      conservativeBinaryMeanRepairRelativeTolerance, communicator);
  for (int element = 0; element < state.numElements(); ++element) {
    const Eigen::VectorXd average = elementAverage(
        state, element, weights, jacobians.col(element));
    const std::array<int, 4> group = {element, -1, -1, -1};
    limitElementGroup(equation, state, group, 1, average,
                      partialDensityFloor, pressureFloor, thetaFloor,
                      densityFloor,
                      context + " local_element=" +
                          std::to_string(element));
  }
}

void rejectExactlyZeroStates(
    const Field2D& state,
    const DistributedLeafDirectory2D& directory,
    const std::string& context) {
  for (const DistributedLeafRecord2D& record : directory.localRecords()) {
    const int localElement = record.ownerLocalIndex;
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const Eigen::VectorXd candidate =
          nodalState(state, node, localElement);
      if ((candidate.array() == 0.0).all()) {
        std::ostringstream message;
        message.precision(17);
        message << context << " rank=" << directory.rank()
                << " found an exactly zero state before positivity limiting; "
                << "CellId(root=" << record.cell.rootId()
                << ",path=" << record.cell.mortonPath()
                << ",level=" << record.cell.level()
                << "), local_element=" << localElement
                << ", node=" << node << ", U=["
                << candidate.transpose() << "].";
        throw std::runtime_error(message.str());
      }
    }
  }
}

}  // namespace

EulerMortarProjectionResult2D
projectAdmissiblePressureEquilibriumMortarState2D(
    const Equation& equation, const Eigen::MatrixXd& forward,
    const Eigen::MatrixXd& coarseFaceState,
    const Eigen::VectorXd& coarseCellAverage,
    const EulerMortarDiagnosticContext2D& context,
    double partialDensityFloor, double pressureFloor,
    double thetaFloor, double densityFloor) {
  const std::string diagnostic =
      formatEulerMortarDiagnosticContext2D(context);
  validateFloors(partialDensityFloor, pressureFloor, thetaFloor,
                 densityFloor,
                 "Pressure-equilibrium mortar [" + diagnostic + "]");
  if (coarseFaceState.cols() != equation.numVars() ||
      coarseCellAverage.size() != equation.numVars() ||
      forward.cols() != coarseFaceState.rows() || forward.rows() < 1) {
    throw std::invalid_argument(
        "Pressure-equilibrium mortar matrix shape mismatch [" +
        diagnostic + "].");
  }
  validateAverage(equation, coarseCellAverage, partialDensityFloor,
                  pressureFloor, thetaFloor, densityFloor, diagnostic);

  EulerMortarProjectionResult2D result;
  result.stateOnMortar = forward * coarseFaceState;
  const auto allAdmissible = [&](const Eigen::MatrixXd& values) {
    for (int row = 0; row < values.rows(); ++row) {
      if (!equation.isAdmissible(values.row(row).transpose(),
                                 partialDensityFloor, pressureFloor,
                                 thetaFloor, densityFloor)) {
        return false;
      }
    }
    return true;
  };
  if (allAdmissible(result.stateOnMortar)) {
    return result;
  }

  double blend = 1.0;
  for (int row = 0; row < result.stateOnMortar.rows(); ++row) {
    blend = std::min(
        blend,
        admissibleBlend(equation, coarseCellAverage,
                        result.stateOnMortar.row(row).transpose(),
                        partialDensityFloor, pressureFloor, thetaFloor,
                        densityFloor));
  }
  blend = std::clamp(blend, 0.0, 1.0);
  if (blend < 1.0) {
    blend *= 1.0 -
             64.0 * std::numeric_limits<double>::epsilon();
  }
  const Eigen::MatrixXd averageFace =
      coarseCellAverage.transpose().replicate(coarseFaceState.rows(), 1);
  for (int attempt = 0; attempt < 4; ++attempt) {
    const Eigen::MatrixXd limitedFace =
        averageFace + blend * (coarseFaceState - averageFace);
    result.stateOnMortar = forward * limitedFace;
    if (allAdmissible(result.stateOnMortar)) {
      result.theta = blend;
      result.limited = true;
      return result;
    }
    blend *= 1.0 - 16.0 * std::numeric_limits<double>::epsilon();
  }
  result.stateOnMortar = forward * averageFace;
  if (!allAdmissible(result.stateOnMortar)) {
    throw std::runtime_error(
        "Pressure-equilibrium mortar positivity failed [" + diagnostic +
        "].");
  }
  result.theta = 0.0;
  result.limited = true;
  return result;
}

DistributedAdaptivePressureEquilibriumPositivityHook2D::
    DistributedAdaptivePressureEquilibriumPositivityHook2D(
        double partialDensityFloor, double pressureFloor,
        double thetaFloor, double densityFloor,
        double conservativeBinaryMeanRepairRelativeTolerance,
        MPI_Comm communicator)
    : partialDensityFloor_(partialDensityFloor),
      pressureFloor_(pressureFloor),
      thetaFloor_(thetaFloor),
      densityFloor_(densityFloor),
      conservativeBinaryMeanRepairRelativeTolerance_(
          conservativeBinaryMeanRepairRelativeTolerance),
      communicator_(communicator) {
  validateFloors(partialDensityFloor_, pressureFloor_, thetaFloor_,
                 densityFloor_,
                 name());
  if (!std::isfinite(
          conservativeBinaryMeanRepairRelativeTolerance_) ||
      conservativeBinaryMeanRepairRelativeTolerance_ < 0.0) {
    throw std::invalid_argument(
        name() + ": conservative mean-repair tolerance is invalid.");
  }
}

void DistributedAdaptivePressureEquilibriumPositivityHook2D::apply(
    const AdaptiveDGSpatialOperator2D& spatial, Field2D& localState,
    const ElementGeometryCache2D& localGeometry,
    const DistributedLeafDirectory2D& directory) const {
  const std::string context = name();
  const auto& equation = requireEquation(spatial, context.c_str());
  if (localState.numElements() != directory.numLocalLeaves() ||
      localGeometry.jacobian.cols() != directory.numLocalLeaves()) {
    throw std::invalid_argument(
        context + ": local field/directory mismatch.");
  }
  if (directory.numLocalLeaves() == 0) {
    if (!localState.empty()) {
      throw std::invalid_argument(
          context + ": empty rank has a nonempty field.");
    }
    return;
  }
  rejectExactlyZeroStates(localState, directory, context);
  applyPositivity(equation, spatial.reference().weights(),
                  localGeometry.jacobian, localState,
                  partialDensityFloor_, pressureFloor_, thetaFloor_,
                  densityFloor_,
                  conservativeBinaryMeanRepairRelativeTolerance_,
                  communicator_,
                  context + " rank=" +
                      std::to_string(directory.rank()));
}

void DistributedAdaptivePressureEquilibriumPositivityHook2D::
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
  const std::string context = name() + " AMR transfer";
  const auto& equation = requireEquation(spatial, context.c_str());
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
    repairRoundoffPartialDensities(
        equation, newLocalState, partialDensityFloor_);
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
                      thetaFloor_, densityFloor_, context);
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
    limitElementGroup(equation, newLocalState, group, 1,
                      parentAverage, partialDensityFloor_, pressureFloor_,
                      thetaFloor_, densityFloor_, context);
  }
}

}  // namespace dgsem
