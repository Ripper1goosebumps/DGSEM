#include "dgsem/limiters/2d/hyperbolic_limiters_2d.hpp"

#include "dgsem/core/2d/mpi_interface_exchange_2d.hpp"
#include "dgsem/core/2d/mesh_2d.hpp"
#include "dgsem/core/2d/static_local_mesh_2d.hpp"
#include "dgsem/equations/2d/euler_2d.hpp"
#include "dgsem/operators/2d/adaptive_spatial_operator_2d.hpp"
#include "dgsem/operators/2d/spatial_operator_2d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dgsem {

namespace {

constexpr double kLimiterTolerance = 1.0e-12;

using NeighborAveragesByVariable2D =
    std::vector<std::vector<std::vector<double>>>;

double cellMeasure(const Eigen::VectorXd& quadratureWeights,
                   const Eigen::VectorXd& jacobians) {
  return (quadratureWeights.array() * jacobians.array()).sum();
}

double cellAverage(const Eigen::VectorXd& quadratureWeights,
                   const Eigen::VectorXd& jacobians,
                   const Eigen::VectorXd& nodalValues) {
  const double measure = cellMeasure(quadratureWeights, jacobians);
  if (measure <= 0.0) {
    throw std::runtime_error("cellAverage requires a positive cell measure.");
  }
  return (quadratureWeights.array() * jacobians.array() * nodalValues.array()).sum() /
         measure;
}

const EulerEquation2D& requireEulerEquation(const DGSpatialOperator2D& spatial,
                                            const char* context) {
  const auto* eulerEquation =
      dynamic_cast<const EulerEquation2D*>(&spatial.equation());
  if (!eulerEquation) {
    throw std::logic_error(std::string(context) + " requires EulerEquation2D.");
  }
  return *eulerEquation;
}

const EulerEquation2D& requireEulerEquation(
    const AdaptiveDGSpatialOperator2D& spatial, const char* context) {
  const auto* eulerEquation =
      dynamic_cast<const EulerEquation2D*>(&spatial.equation());
  if (!eulerEquation) {
    throw std::logic_error(std::string(context) +
                           " requires EulerEquation2D.");
  }
  return *eulerEquation;
}

Eigen::Vector4d elementAverageState(const Field2D& state, int element,
                                    const Eigen::VectorXd& quadratureWeights,
                                    const Eigen::VectorXd& jacobians) {
  Eigen::Vector4d averageState = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    averageState(variable) =
        cellAverage(quadratureWeights, jacobians, state.var(variable).col(element));
  }
  return averageState;
}

bool isPressureAdmissible(const EulerEquation2D& equation,
                          const Eigen::Vector4d& state, double densityFloor,
                          double pressureFloor) {
  try {
    return equation.density(state) >= densityFloor &&
           equation.pressure(state) >= pressureFloor;
  } catch (const std::invalid_argument&) {
    return false;
  }
}

double findPressureTheta(const EulerEquation2D& equation,
                         const Eigen::Vector4d& averageState,
                         const Eigen::Vector4d& nodalState, double densityFloor,
                         double pressureFloor) {
  if (isPressureAdmissible(equation, nodalState, densityFloor, pressureFloor)) {
    return 1.0;
  }

  double low = 0.0;
  double high = 1.0;

  for (int iter = 0; iter < 64; ++iter) {
    const double mid = 0.5 * (low + high);
    const Eigen::Vector4d blendedState =
        averageState + mid * (nodalState - averageState);

    if (isPressureAdmissible(equation, blendedState, densityFloor, pressureFloor)) {
      low = mid;
    } else {
      high = mid;
    }
  }

  return low;
}

void validateEulerAverage(const EulerEquation2D& equation,
                          const Eigen::Vector4d& averageState,
                          double densityFloor, double pressureFloor,
                          const char* context) {
  double averageDensity = 0.0;
  double averagePressure = 0.0;
  try {
    averageDensity = equation.density(averageState);
    averagePressure = equation.pressure(averageState);
  } catch (const std::invalid_argument&) {
    throw std::runtime_error(std::string(context) +
                             ": reference mean is not Euler-admissible.");
  }
  if (averageDensity <= densityFloor) {
    throw std::runtime_error(std::string(context) +
                             ": reference mean density is below its floor.");
  }
  if (averagePressure <= pressureFloor) {
    throw std::runtime_error(std::string(context) +
                             ": reference mean pressure is below its floor.");
  }
}

Eigen::Vector4d nodalEulerState(const Field2D& state, int node,
                                int element) {
  Eigen::Vector4d result = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    result(variable) = state.var(variable)(node, element);
  }
  return result;
}

void blendEulerElementGroup(
    Field2D& state, const std::array<int, 4>& elements, int groupSize,
    const Eigen::Vector4d& averageState, double theta) {
  for (int groupIndex = 0; groupIndex < groupSize; ++groupIndex) {
    const int element = elements[static_cast<std::size_t>(groupIndex)];
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const Eigen::Vector4d blended =
          averageState +
          theta * (nodalEulerState(state, node, element) - averageState);
      for (int variable = 0; variable < 4; ++variable) {
        state.var(variable)(node, element) = blended(variable);
      }
    }
  }
}

// Trixi's AMR refinement limiter computes one theta for the complete child
// family and shifts every child toward the old parent mean. groupSize is one
// for ordinary stage/coarsening limiting and four for quadtree refinement.
void limitEulerElementGroup(
    const EulerEquation2D& equation, Field2D& state,
    const std::array<int, 4>& elements, int groupSize,
    const Eigen::Vector4d& averageState, double densityFloor,
    double pressureFloor, const char* context) {
  if (groupSize < 1 || groupSize > static_cast<int>(elements.size())) {
    throw std::logic_error(std::string(context) +
                           ": invalid positivity element-group size.");
  }
  for (int groupIndex = 0; groupIndex < groupSize; ++groupIndex) {
    const int element = elements[static_cast<std::size_t>(groupIndex)];
    if (element < 0 || element >= state.numElements()) {
      throw std::logic_error(std::string(context) +
                             ": positivity element index is out of range.");
    }
  }
  validateEulerAverage(equation, averageState, densityFloor, pressureFloor,
                       context);

  const double averageDensity =
      averageState(EulerEquation2D::kDensityIndex);
  double minimumDensity = std::numeric_limits<double>::infinity();
  for (int groupIndex = 0; groupIndex < groupSize; ++groupIndex) {
    const int element = elements[static_cast<std::size_t>(groupIndex)];
    minimumDensity = std::min(
        minimumDensity,
        state.var(EulerEquation2D::kDensityIndex)
            .col(element)
            .minCoeff());
  }

  double densityTheta = 1.0;
  if (minimumDensity < densityFloor) {
    densityTheta = (averageDensity - densityFloor) /
                   (averageDensity - minimumDensity);
    densityTheta = std::clamp(densityTheta, 0.0, 1.0);
  }
  if (densityTheta < 1.0) {
    blendEulerElementGroup(state, elements, groupSize, averageState,
                           densityTheta);
  }

  double pressureTheta = 1.0;
  for (int groupIndex = 0; groupIndex < groupSize; ++groupIndex) {
    const int element = elements[static_cast<std::size_t>(groupIndex)];
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      pressureTheta = std::min(
          pressureTheta,
          findPressureTheta(equation, averageState,
                            nodalEulerState(state, node, element),
                            densityFloor, pressureFloor));
    }
  }
  if (pressureTheta < 1.0) {
    blendEulerElementGroup(state, elements, groupSize, averageState,
                           pressureTheta);
  }
}

void validateEulerPositivityShapes(
    const EulerEquation2D& equation,
    const Eigen::VectorXd& quadratureWeights,
    const Eigen::MatrixXd& jacobians, const Field2D& state,
    const char* context) {
  if (state.numVars() != equation.numVars() ||
      jacobians.rows() != state.numNodesPerElement() ||
      jacobians.cols() != state.numElements() ||
      quadratureWeights.size() != state.numNodesPerElement()) {
    throw std::invalid_argument(std::string(context) +
                                ": field/geometry shape mismatch.");
  }
  if (!jacobians.array().isFinite().all() ||
      !(jacobians.array() > 0.0).all()) {
    throw std::invalid_argument(std::string(context) +
                                ": Jacobians must be positive and finite.");
  }
}

void applyEulerPositivity(
    const EulerEquation2D& equation,
    const Eigen::VectorXd& quadratureWeights,
    const Eigen::MatrixXd& jacobians, Field2D& state,
    double densityFloor, double pressureFloor, const char* context) {
  validateEulerPositivityShapes(equation, quadratureWeights, jacobians, state,
                                context);
  for (int element = 0; element < state.numElements(); ++element) {
    const Eigen::Vector4d averageState = elementAverageState(
        state, element, quadratureWeights, jacobians.col(element));
    const std::array<int, 4> elementGroup = {element, -1, -1, -1};
    limitEulerElementGroup(equation, state, elementGroup, 1, averageState,
                           densityFloor, pressureFloor, context);
  }
}

std::vector<Eigen::VectorXd> computeCellAverages(
    const DGSpatialOperator2D& spatial, const Field2D& state) {
  const int numElements = state.numElements();
  const int numVariables = state.numVars();
  const Eigen::VectorXd& quadratureWeights = spatial.reference().weights();

  std::vector<Eigen::VectorXd> cellAverages;
  cellAverages.reserve(numVariables);
  for (int variable = 0; variable < numVariables; ++variable) {
    Eigen::VectorXd averages(numElements);
    for (int element = 0; element < numElements; ++element) {
      averages(element) = cellAverage(
          quadratureWeights, spatial.mesh().jacobians().col(element),
          state.var(variable).col(element));
    }
    cellAverages.push_back(std::move(averages));
  }
  return cellAverages;
}

Field2D makeCellAverageField(
    const std::vector<Eigen::VectorXd>& cellAverages, int numNodesPerElement,
    int numElements) {
  const int numVariables = static_cast<int>(cellAverages.size());
  Field2D averageField(numVariables, numNodesPerElement, numElements);
  for (int variable = 0; variable < numVariables; ++variable) {
    if (cellAverages[variable].size() != numElements) {
      throw std::invalid_argument(
          "TVBMinmodLimiter2D cell average shape mismatch.");
    }
    for (int element = 0; element < numElements; ++element) {
      averageField.var(variable).col(element).setConstant(
          cellAverages[variable](element));
    }
  }
  return averageField;
}

NeighborAveragesByVariable2D buildNeighborAverages(
    const DGSpatialOperator2D& spatial,
    const std::vector<Eigen::VectorXd>& cellAverages,
    const StaticLocalMesh2D* localMesh,
    const std::vector<Eigen::MatrixXd>* ghostAverageStates) {
  const int numVariables = static_cast<int>(cellAverages.size());
  const int numElements = numVariables == 0 ? 0 : cellAverages.front().size();

  NeighborAveragesByVariable2D neighborAverages(
      numVariables, std::vector<std::vector<double>>(numElements));
  for (const InterfaceCache2D& interface : spatial.meshCache().interfaces) {
    if (interface.primaryElement < 0 ||
        interface.primaryElement >= numElements ||
        interface.secondaryElement < 0 ||
        interface.secondaryElement >= numElements) {
      throw std::runtime_error("TVBMinmodLimiter2D: interface element out of range.");
    }
    for (int variable = 0; variable < numVariables; ++variable) {
      neighborAverages[variable][interface.primaryElement].push_back(
          cellAverages[variable](interface.secondaryElement));
      neighborAverages[variable][interface.secondaryElement].push_back(
          cellAverages[variable](interface.primaryElement));
    }
  }

  if (localMesh == nullptr || ghostAverageStates == nullptr) {
    return neighborAverages;
  }
  if (ghostAverageStates->size() != localMesh->mpiInterfaceFaces().size()) {
    throw std::invalid_argument(
        "TVBMinmodLimiter2D MPI ghost average count mismatch.");
  }

  for (int interfaceIndex = 0;
       interfaceIndex < static_cast<int>(localMesh->mpiInterfaceFaces().size());
       ++interfaceIndex) {
    const StaticMeshMPIInterfaceFace2D& interfaceFace =
        localMesh->mpiInterfaceFaces()[interfaceIndex];
    const Eigen::MatrixXd& ghostAverages = (*ghostAverageStates)[interfaceIndex];
    if (interfaceFace.localElement < 0 ||
        interfaceFace.localElement >= numElements ||
        ghostAverages.rows() == 0 || ghostAverages.cols() != numVariables) {
      throw std::invalid_argument(
          "TVBMinmodLimiter2D MPI ghost average shape mismatch.");
    }
    for (int variable = 0; variable < numVariables; ++variable) {
      neighborAverages[variable][interfaceFace.localElement].push_back(
          ghostAverages(0, variable));
    }
  }

  return neighborAverages;
}

Eigen::Vector2d cellCenter(const DGSpatialOperator2D& spatial, int element,
                           const Eigen::VectorXd& weightedMeasure) {
  const double measure = weightedMeasure.sum();
  if (measure <= 0.0) {
    throw std::runtime_error("cellCenter requires a positive cell measure.");
  }

  const double xCenter =
      (weightedMeasure.array() * spatial.physicalNodesX().col(element).array()).sum() /
      measure;
  const double yCenter =
      (weightedMeasure.array() * spatial.physicalNodesY().col(element).array()).sum() /
      measure;
  return Eigen::Vector2d(xCenter, yCenter);
}

Eigen::Vector2d fitLinearSlopes(const DGSpatialOperator2D& spatial, const Field2D& state,
                                int variable, int element, double average,
                                const Eigen::Vector2d& center,
                                const Eigen::VectorXd& weightedMeasure) {
  const Eigen::ArrayXd dx =
      spatial.physicalNodesX().col(element).array() - center(0);
  const Eigen::ArrayXd dy =
      spatial.physicalNodesY().col(element).array() - center(1);
  const Eigen::ArrayXd diff = state.var(variable).col(element).array() - average;
  const Eigen::ArrayXd weights = weightedMeasure.array();

  const double a11 = (weights * dx.square()).sum();
  const double a12 = (weights * dx * dy).sum();
  const double a22 = (weights * dy.square()).sum();
  const double rhs1 = (weights * dx * diff).sum();
  const double rhs2 = (weights * dy * diff).sum();

  const Eigen::Matrix2d system =
      (Eigen::Matrix2d() << a11, a12, a12, a22).finished();
  const Eigen::Vector2d rhs(rhs1, rhs2);

  if (std::abs(system.determinant()) <= kLimiterTolerance) {
    return Eigen::Vector2d::Zero();
  }

  return system.colPivHouseholderQr().solve(rhs);
}

double limiterLengthScale(const Eigen::VectorXd& weightedMeasure) {
  const double measure = weightedMeasure.sum();
  if (measure <= 0.0) {
    throw std::runtime_error("TVBMinmodLimiter2D: cell measure must be positive.");
  }
  return std::sqrt(measure);
}

double limiterTheta(const Eigen::VectorXd& deviations, double lowerDeviation,
                    double upperDeviation, double tvbThreshold) {
  double theta = 1.0;
  for (int node = 0; node < deviations.size(); ++node) {
    const double deviation = deviations(node);
    if (std::abs(deviation) <= tvbThreshold) {
      continue;
    }

    if (deviation > upperDeviation + kLimiterTolerance) {
      theta = std::min(theta, upperDeviation / deviation);
    } else if (deviation < lowerDeviation - kLimiterTolerance) {
      theta = std::min(theta, lowerDeviation / deviation);
    }
  }

  return std::clamp(theta, 0.0, 1.0);
}

void applyTVBMinmod(
    const DGSpatialOperator2D& spatial, Field2D& state, double tvbConstant,
    const std::vector<Eigen::VectorXd>& cellAverages,
    const NeighborAveragesByVariable2D& neighborAverages) {
  const int numElements = state.numElements();
  const int numVariables = state.numVars();
  const Eigen::VectorXd& quadratureWeights = spatial.reference().weights();

  if (static_cast<int>(cellAverages.size()) != numVariables ||
      static_cast<int>(neighborAverages.size()) != numVariables) {
    throw std::invalid_argument(
        "TVBMinmodLimiter2D limiter data variable count mismatch.");
  }

  for (int element = 0; element < numElements; ++element) {
    const Eigen::VectorXd weightedMeasure =
        quadratureWeights.array() * spatial.mesh().jacobians().col(element).array();
    const Eigen::Vector2d center = cellCenter(spatial, element, weightedMeasure);
    const double lengthScale = limiterLengthScale(weightedMeasure);
    const double threshold = tvbConstant * lengthScale * lengthScale;

    const Eigen::VectorXd centeredX =
        spatial.physicalNodesX().col(element).array() - center(0);
    const Eigen::VectorXd centeredY =
        spatial.physicalNodesY().col(element).array() - center(1);

    for (int variable = 0; variable < numVariables; ++variable) {
      if (cellAverages[variable].size() != numElements ||
          static_cast<int>(neighborAverages[variable].size()) != numElements) {
        throw std::invalid_argument(
            "TVBMinmodLimiter2D limiter data element count mismatch.");
      }

      const double average = cellAverages[variable](element);
      double minNeighborAverage = average;
      double maxNeighborAverage = average;
      for (const double neighborAverage : neighborAverages[variable][element]) {
        minNeighborAverage = std::min(minNeighborAverage, neighborAverage);
        maxNeighborAverage = std::max(maxNeighborAverage, neighborAverage);
      }

      const Eigen::Vector2d rawSlopes = fitLinearSlopes(
          spatial, state, variable, element, average, center, weightedMeasure);
      const Eigen::VectorXd rawDeviations =
          rawSlopes(0) * centeredX + rawSlopes(1) * centeredY;
      const double theta =
          limiterTheta(rawDeviations, minNeighborAverage - average,
                       maxNeighborAverage - average, threshold);

      if (theta > 1.0 - kLimiterTolerance) {
        continue;
      }

      state.var(variable).col(element) =
          average * Eigen::VectorXd::Ones(state.numNodesPerElement()) +
          theta * rawDeviations;
    }
  }
}

}  // namespace

std::string formatEulerMortarDiagnosticContext2D(
    const EulerMortarDiagnosticContext2D& context) {
  std::ostringstream output;
  output << "rank=" << context.rank << ", cell=";
  if (context.coarseCell.valid()) {
    output << "{root=" << context.coarseCell.rootId()
           << ",level=" << context.coarseCell.level()
           << ",morton=" << context.coarseCell.mortonPath() << '}';
  } else {
    output << "{invalid}";
  }
  output << ", face=" << context.coarseFace
         << ", mortar-half=" << context.mortarHalf
         << ", stage=" << context.stage << ", time="
         << std::setprecision(17) << context.time
         << ", step=" << context.step;
  return output.str();
}

EulerMortarProjectionResult2D projectAdmissibleEulerMortarState2D(
    const EulerEquation2D& equation, const Eigen::MatrixXd& forward,
    const Eigen::MatrixXd& coarseFaceState,
    const Eigen::Vector4d& coarseCellAverage,
    const EulerMortarDiagnosticContext2D& context, double densityFloor,
    double pressureFloor) {
  const std::string diagnostic =
      formatEulerMortarDiagnosticContext2D(context);
  if (!std::isfinite(densityFloor) || !std::isfinite(pressureFloor) ||
      densityFloor <= 0.0 || pressureFloor <= 0.0) {
    throw std::invalid_argument(
        "Euler mortar positivity requires positive finite floors [" +
        diagnostic + "].");
  }
  if (coarseFaceState.cols() != equation.numVars() ||
      coarseFaceState.cols() != 4 ||
      forward.cols() != coarseFaceState.rows() ||
      forward.rows() < 1) {
    throw std::invalid_argument(
        "Euler mortar positivity matrix shape mismatch [" + diagnostic +
        "].");
  }

  validateEulerAverage(equation, coarseCellAverage, densityFloor,
                       pressureFloor, diagnostic.c_str());

  EulerMortarProjectionResult2D result;
  result.stateOnMortar = forward * coarseFaceState;

  const auto allAdmissible = [&](const Eigen::MatrixXd& values) {
    for (int row = 0; row < values.rows(); ++row) {
      const Eigen::Vector4d state = values.row(row).transpose();
      if (!isPressureAdmissible(equation, state, densityFloor,
                                pressureFloor)) {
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
        findPressureTheta(equation, coarseCellAverage,
                          result.stateOnMortar.row(row).transpose(),
                          densityFloor, pressureFloor));
  }
  theta = std::clamp(theta, 0.0, 1.0);

  const Eigen::MatrixXd averageFace =
      coarseCellAverage.transpose().replicate(coarseFaceState.rows(), 1);
  for (int attempt = 0; attempt < 4; ++attempt) {
    const Eigen::MatrixXd limitedCoarseFace =
        averageFace + theta * (coarseFaceState - averageFace);
    result.stateOnMortar = forward * limitedCoarseFace;
    if (allAdmissible(result.stateOnMortar)) {
      result.theta = theta;
      result.limited = true;
      return result;
    }
    theta *= 1.0 - 16.0 * std::numeric_limits<double>::epsilon();
  }

  // theta=0 is the admissible cell-average fallback and also protects the
  // final check from roundoff when the limiting root lies on a floor.
  result.stateOnMortar =
      forward * averageFace;
  if (!allAdmissible(result.stateOnMortar)) {
    throw std::runtime_error(
        "Euler mortar positivity could not construct an admissible trace [" +
        diagnostic + "].");
  }
  result.theta = 0.0;
  result.limited = true;
  return result;
}

SequentialHyperbolicStageHook2D::SequentialHyperbolicStageHook2D(
    std::vector<std::shared_ptr<HyperbolicStageHook2D>> hooks)
    : hooks_(std::move(hooks)) {
  for (const auto& hook : hooks_) {
    if (!hook) {
      throw std::invalid_argument(
          "SequentialHyperbolicStageHook2D requires non-null hooks.");
    }
  }
}

void SequentialHyperbolicStageHook2D::apply(const DGSpatialOperator2D& spatial,
                                            Field2D& state) const {
  for (const auto& hook : hooks_) {
    hook->apply(spatial, state);
  }
}

void SequentialHyperbolicStageHook2D::applyWithMPIInterfaceFaces(
    const DGSpatialOperator2D& spatial, Field2D& state,
    const StaticLocalMesh2D& localMesh, MPI_Comm communicator) const {
  const MPIInterfaceExchangeCache2D exchangeCache(
      localMesh, spatial.reference(), communicator);
  applyWithMPIInterfaceFaces(spatial, state, localMesh, exchangeCache);
}

void SequentialHyperbolicStageHook2D::applyWithMPIInterfaceFaces(
    const DGSpatialOperator2D& spatial, Field2D& state,
    const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  for (const auto& hook : hooks_) {
    hook->applyWithMPIInterfaceFaces(spatial, state, localMesh, exchangeCache);
  }
}

void SequentialHyperbolicStageHook2D::append(
    std::shared_ptr<HyperbolicStageHook2D> hook) {
  if (!hook) {
    throw std::invalid_argument(
        "SequentialHyperbolicStageHook2D::append requires a non-null hook.");
  }
  hooks_.push_back(std::move(hook));
}

TVBMinmodLimiter2D::TVBMinmodLimiter2D(double tvbConstant)
    : tvbConstant_(tvbConstant) {
  if (tvbConstant_ < 0.0) {
    throw std::invalid_argument("TVBMinmodLimiter2D requires tvbConstant >= 0.");
  }
}

void TVBMinmodLimiter2D::apply(const DGSpatialOperator2D& spatial,
                               Field2D& state) const {
  if (state.numNodesPerElement() <= 1) {
    return;
  }

  const std::vector<Eigen::VectorXd> cellAverages =
      computeCellAverages(spatial, state);
  const NeighborAveragesByVariable2D neighborAverages =
      buildNeighborAverages(spatial, cellAverages, nullptr, nullptr);
  applyTVBMinmod(spatial, state, tvbConstant_, cellAverages, neighborAverages);
}

void TVBMinmodLimiter2D::applyWithMPIInterfaceFaces(
    const DGSpatialOperator2D& spatial, Field2D& state,
    const StaticLocalMesh2D& localMesh, MPI_Comm communicator) const {
  const MPIInterfaceExchangeCache2D exchangeCache(
      localMesh, spatial.reference(), communicator);
  applyWithMPIInterfaceFaces(spatial, state, localMesh, exchangeCache);
}

void TVBMinmodLimiter2D::applyWithMPIInterfaceFaces(
    const DGSpatialOperator2D& spatial, Field2D& state,
    const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  if (state.numNodesPerElement() <= 1) {
    return;
  }
  if (localMesh.numLocalElements() != state.numElements()) {
    throw std::invalid_argument(
        "TVBMinmodLimiter2D MPI local mesh element count mismatch.");
  }

  const std::vector<Eigen::VectorXd> cellAverages =
      computeCellAverages(spatial, state);
  const Field2D averageField = makeCellAverageField(
      cellAverages, state.numNodesPerElement(), state.numElements());
  const std::vector<Eigen::MatrixXd> ghostAverageStates =
      exchangeMPIInterfaceFaceField2D(averageField, exchangeCache);
  const NeighborAveragesByVariable2D neighborAverages =
      buildNeighborAverages(spatial, cellAverages, &localMesh,
                            &ghostAverageStates);
  applyTVBMinmod(spatial, state, tvbConstant_, cellAverages, neighborAverages);
}

EulerPositivityPreservingHook2D::EulerPositivityPreservingHook2D(
    double densityFloor, double pressureFloor)
    : densityFloor_(densityFloor), pressureFloor_(pressureFloor) {
  if (!std::isfinite(densityFloor_) ||
      !std::isfinite(pressureFloor_) || densityFloor_ <= 0.0 ||
      pressureFloor_ <= 0.0) {
    throw std::invalid_argument(
        "EulerPositivityPreservingHook2D requires positive density and pressure floors.");
  }
}

void EulerPositivityPreservingHook2D::apply(const DGSpatialOperator2D& spatial,
                                            Field2D& state) const {
  const auto& equation =
      requireEulerEquation(spatial, "EulerPositivityPreservingHook2D");
  applyEulerPositivity(equation, spatial.reference().weights(),
                       spatial.mesh().jacobians(), state, densityFloor_,
                       pressureFloor_, "EulerPositivityPreservingHook2D");
}

AdaptiveEulerPositivityPreservingHook2D::
    AdaptiveEulerPositivityPreservingHook2D(double densityFloor,
                                            double pressureFloor)
    : densityFloor_(densityFloor), pressureFloor_(pressureFloor) {
  if (!std::isfinite(densityFloor_) ||
      !std::isfinite(pressureFloor_) || densityFloor_ <= 0.0 ||
      pressureFloor_ <= 0.0) {
    throw std::invalid_argument(
        "AdaptiveEulerPositivityPreservingHook2D requires positive finite "
        "density and pressure floors.");
  }
}

void AdaptiveEulerPositivityPreservingHook2D::apply(
    const AdaptiveDGSpatialOperator2D& spatial, AdaptiveField2D& state,
    const AdaptiveLeafGeometry2D& geometry,
    const QuadForestConnectivity2D& connectivity) const {
  const auto& equation = requireEulerEquation(
      spatial, "AdaptiveEulerPositivityPreservingHook2D");
  if (state.layout() != geometry.layout() ||
      connectivity.numCoveredLeafFaces() !=
          4 * static_cast<std::size_t>(state.numElements())) {
    throw std::invalid_argument(
        "AdaptiveEulerPositivityPreservingHook2D layout/connectivity "
        "mismatch.");
  }
  applyEulerPositivity(
      equation, spatial.reference().weights(),
      geometry.elements().jacobian, state.values(), densityFloor_,
      pressureFloor_, "AdaptiveEulerPositivityPreservingHook2D");
}

void AdaptiveEulerPositivityPreservingHook2D::applyAfterAMRTransfer(
    const AdaptiveDGSpatialOperator2D& spatial,
    const AdaptiveField2D& oldState,
    const AdaptiveLeafGeometry2D& oldGeometry,
    AdaptiveField2D& newState,
    const AdaptiveLeafGeometry2D& newGeometry,
    const QuadForestConnectivity2D& newConnectivity,
    const std::vector<CellId2D>& refinedParents,
    const std::vector<CellId2D>& coarsenedParents) const {
  constexpr const char* context =
      "AdaptiveEulerPositivityPreservingHook2D AMR transfer";
  const auto& equation = requireEulerEquation(spatial, context);
  if (oldState.layout() != oldGeometry.layout() ||
      newState.layout() != newGeometry.layout() ||
      newConnectivity.numCoveredLeafFaces() !=
          4 * static_cast<std::size_t>(newState.numElements())) {
    throw std::invalid_argument(std::string(context) +
                                ": layout/connectivity mismatch.");
  }

  const Eigen::VectorXd& weights = spatial.reference().weights();
  validateEulerPositivityShapes(
      equation, weights, oldGeometry.elements().jacobian,
      oldState.values(), context);
  validateEulerPositivityShapes(
      equation, weights, newGeometry.elements().jacobian,
      newState.values(), context);

  // Trixi's specialized refinement path: one coefficient for all four
  // children, using the admissible physical mean saved from the old parent.
  for (const CellId2D& parent : refinedParents) {
    if (!oldState.layout().contains(parent)) {
      throw std::logic_error(std::string(context) +
                             ": refined parent is absent from old layout.");
    }
    const int oldElement = oldState.elementIndex(parent);
    const Eigen::Vector4d parentMean = elementAverageState(
        oldState.values(), oldElement, weights,
        oldGeometry.elements().jacobian.col(oldElement));

    std::array<int, 4> childElements{};
    for (int child = 0; child < 4; ++child) {
      const CellId2D childCell =
          parent.child(static_cast<QuadChild2D>(child));
      if (!newState.layout().contains(childCell)) {
        throw std::logic_error(
            std::string(context) +
            ": refined child is absent from new layout.");
      }
      childElements[static_cast<std::size_t>(child)] =
          newState.elementIndex(childCell);
    }
    limitEulerElementGroup(equation, newState.values(), childElements, 4,
                           parentMean, densityFloor_, pressureFloor_,
                           context);
  }

  // Trixi limits each newly coarsened parent against its own transferred
  // physical mean. Unchanged leaves were already limited at the last stage.
  for (const CellId2D& parent : coarsenedParents) {
    if (!newState.layout().contains(parent)) {
      throw std::logic_error(std::string(context) +
                             ": coarsened parent is absent from new layout.");
    }
    const int newElement = newState.elementIndex(parent);
    const Eigen::Vector4d parentMean = elementAverageState(
        newState.values(), newElement, weights,
        newGeometry.elements().jacobian.col(newElement));
    const std::array<int, 4> parentElement = {
        newElement, -1, -1, -1};
    limitEulerElementGroup(equation, newState.values(), parentElement, 1,
                           parentMean, densityFloor_, pressureFloor_,
                           context);
  }
}

DistributedAdaptiveEulerPositivityPreservingHook2D::
    DistributedAdaptiveEulerPositivityPreservingHook2D(
        double densityFloor, double pressureFloor)
    : densityFloor_(densityFloor), pressureFloor_(pressureFloor) {
  if (!std::isfinite(densityFloor_) ||
      !std::isfinite(pressureFloor_) || densityFloor_ <= 0.0 ||
      pressureFloor_ <= 0.0) {
    throw std::invalid_argument(
        "DistributedAdaptiveEulerPositivityPreservingHook2D requires "
        "positive finite density and pressure floors.");
  }
}

void DistributedAdaptiveEulerPositivityPreservingHook2D::apply(
    const AdaptiveDGSpatialOperator2D& spatial, Field2D& localState,
    const ElementGeometryCache2D& localGeometry,
    const DistributedLeafDirectory2D& directory) const {
  constexpr const char* context =
      "DistributedAdaptiveEulerPositivityPreservingHook2D";
  const auto& equation = requireEulerEquation(spatial, context);
  if (localGeometry.jacobian.cols() != directory.numLocalLeaves()) {
    throw std::invalid_argument(std::string(context) +
                                ": local geometry/directory mismatch.");
  }
  if (directory.numLocalLeaves() == 0) {
    if (!localState.empty()) {
      throw std::invalid_argument(std::string(context) +
                                  ": empty rank has a nonempty field.");
    }
    return;
  }
  if (localState.numElements() != directory.numLocalLeaves()) {
    throw std::invalid_argument(std::string(context) +
                                ": local field/directory mismatch.");
  }

  applyEulerPositivity(equation, spatial.reference().weights(),
                       localGeometry.jacobian, localState, densityFloor_,
                       pressureFloor_, context);
}

void DistributedAdaptiveEulerPositivityPreservingHook2D::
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
  constexpr const char* context =
      "DistributedAdaptiveEulerPositivityPreservingHook2D AMR transfer";
  const auto& equation = requireEulerEquation(spatial, context);
  const Eigen::VectorXd& weights = spatial.reference().weights();

  for (const CellId2D& parent : refinedParents) {
    if (!oldDirectory.owns(parent)) {
      continue;
    }
    const int oldParent = oldDirectory.localIndex(parent);
    const Eigen::Vector4d parentMean = elementAverageState(
        oldLocalState, oldParent, weights,
        oldLocalGeometry.jacobian.col(oldParent));
    std::array<int, 4> childElements{};
    for (int child = 0; child < 4; ++child) {
      const CellId2D childCell =
          parent.child(static_cast<QuadChild2D>(child));
      if (!newDirectory.owns(childCell)) {
        throw std::logic_error(
            std::string(context) +
            ": refined sibling family changed owner before limiting.");
      }
      childElements[static_cast<std::size_t>(child)] =
          newDirectory.localIndex(childCell);
    }
    limitEulerElementGroup(equation, newLocalState, childElements, 4,
                           parentMean, densityFloor_, pressureFloor_,
                           context);
  }

  for (const CellId2D& parent : coarsenedParents) {
    if (!newDirectory.owns(parent)) {
      continue;
    }
    const int newParent = newDirectory.localIndex(parent);
    const Eigen::Vector4d parentMean = elementAverageState(
        newLocalState, newParent, weights,
        newLocalGeometry.jacobian.col(newParent));
    const std::array<int, 4> parentElement = {
        newParent, -1, -1, -1};
    limitEulerElementGroup(equation, newLocalState, parentElement, 1,
                           parentMean, densityFloor_, pressureFloor_,
                           context);
  }
}

}  // namespace dgsem
