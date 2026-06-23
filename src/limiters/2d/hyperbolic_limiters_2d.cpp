#include "dgsem/limiters/2d/hyperbolic_limiters_2d.hpp"

#include "dgsem/core/2d/mpi_interface_exchange_2d.hpp"
#include "dgsem/core/2d/mesh_2d.hpp"
#include "dgsem/core/2d/static_local_mesh_2d.hpp"
#include "dgsem/equations/2d/euler_2d.hpp"
#include "dgsem/operators/2d/spatial_operator_2d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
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

  const int numElements = state.numElements();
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
  if (densityFloor_ <= 0.0 || pressureFloor_ <= 0.0) {
    throw std::invalid_argument(
        "EulerPositivityPreservingHook2D requires positive density and pressure floors.");
  }
}

void EulerPositivityPreservingHook2D::apply(const DGSpatialOperator2D& spatial,
                                            Field2D& state) const {
  const auto& equation =
      requireEulerEquation(spatial, "EulerPositivityPreservingHook2D");
  const Eigen::VectorXd& quadratureWeights = spatial.reference().weights();

  for (int element = 0; element < state.numElements(); ++element) {
    const Eigen::Vector4d averageState =
        elementAverageState(state, element, quadratureWeights,
                            spatial.mesh().jacobians().col(element));

    if (equation.density(averageState) <= densityFloor_) {
      throw std::runtime_error(
          "EulerPositivityPreservingHook2D: cell average density is non-positive.");
    }
    if (equation.pressure(averageState) <= pressureFloor_) {
      throw std::runtime_error(
          "EulerPositivityPreservingHook2D: cell average pressure is non-positive.");
    }

    double minimumDensity = std::numeric_limits<double>::infinity();
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      minimumDensity =
          std::min(minimumDensity, state.var(EulerEquation2D::kDensityIndex)(node, element));
    }

    double densityTheta = 1.0;
    if (minimumDensity < densityFloor_) {
      densityTheta = (averageState(EulerEquation2D::kDensityIndex) - densityFloor_) /
                     (averageState(EulerEquation2D::kDensityIndex) - minimumDensity);
      densityTheta = std::clamp(densityTheta, 0.0, 1.0);
    }

    if (densityTheta < 1.0 - kLimiterTolerance) {
      for (int node = 0; node < state.numNodesPerElement(); ++node) {
        Eigen::Vector4d nodalState = Eigen::Vector4d::Zero();
        for (int variable = 0; variable < 4; ++variable) {
          nodalState(variable) = state.var(variable)(node, element);
        }
        nodalState = averageState + densityTheta * (nodalState - averageState);
        for (int variable = 0; variable < 4; ++variable) {
          state.var(variable)(node, element) = nodalState(variable);
        }
      }
    }

    double pressureTheta = 1.0;
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      Eigen::Vector4d nodalState = Eigen::Vector4d::Zero();
      for (int variable = 0; variable < 4; ++variable) {
        nodalState(variable) = state.var(variable)(node, element);
      }
      pressureTheta = std::min(
          pressureTheta, findPressureTheta(equation, averageState, nodalState,
                                           densityFloor_, pressureFloor_));
    }

    if (pressureTheta < 1.0 - kLimiterTolerance) {
      for (int node = 0; node < state.numNodesPerElement(); ++node) {
        Eigen::Vector4d nodalState = Eigen::Vector4d::Zero();
        for (int variable = 0; variable < 4; ++variable) {
          nodalState(variable) = state.var(variable)(node, element);
        }
        nodalState = averageState + pressureTheta * (nodalState - averageState);
        for (int variable = 0; variable < 4; ++variable) {
          state.var(variable)(node, element) = nodalState(variable);
        }
      }
    }
  }
}

}  // namespace dgsem
