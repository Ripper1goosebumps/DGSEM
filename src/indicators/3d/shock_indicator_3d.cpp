#include "dgsem/indicators/3d/shock_indicator_3d.hpp"

#include "dgsem/core/3d/mesh_cache_3d.hpp"
#include "dgsem/core/3d/mpi_interface_exchange_3d.hpp"
#include "dgsem/equations/3d/euler_3d.hpp"
#include "dgsem/equations/3d/pressure_equilibrium_multicomponent_euler_3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dgsem {
namespace {

int tensorIndex(int i, int j, int k, int numNodes1D) {
  return i + numNodes1D * (j + numNodes1D * k);
}

double square(double value) { return value * value; }

Eigen::VectorXd stateAtNode(const Field3D& field, int node, int element) {
  Eigen::VectorXd state = Eigen::VectorXd::Zero(field.numVars());
  for (int variable = 0; variable < field.numVars(); ++variable) {
    state(variable) = field.var(variable)(node, element);
  }
  return state;
}

void validateShape(const OrthonormalLegendre3D& reference, int numElements,
                   const HyperbolicEquation3D& equation,
                   const Field3D& state) {
  if (state.numVars() != equation.numVars() ||
      state.numNodesPerElement() != reference.numNodes() ||
      state.numElements() != numElements) {
    throw std::invalid_argument(
        "HennemannGassnerShockIndicator3D state shape mismatch.");
  }
}

void requireEulerEquation(
    const HyperbolicEquation3D& equation, const char* context) {
  const auto* euler = dynamic_cast<const EulerEquation3D*>(&equation);
  if (euler == nullptr && dynamic_cast<const PressureEquilibriumMulticomponentEulerEquation3D*>(&equation)==nullptr) {
    throw std::logic_error(std::string(context) +
                           " requires Euler3D or pressure-equilibrium Euler3D.");
  }
}

void transformToModal3D(const Eigen::MatrixXd& inverseVandermonde,
                        const Eigen::VectorXd& nodal,
                        Eigen::VectorXd& temporary1,
                        Eigen::VectorXd& temporary2,
                        Eigen::VectorXd& modal) {
  const int numNodes1D = inverseVandermonde.rows();
  if (inverseVandermonde.cols() != numNodes1D ||
      nodal.size() != numNodes1D * numNodes1D * numNodes1D ||
      temporary1.size() != nodal.size() ||
      temporary2.size() != nodal.size() || modal.size() != nodal.size()) {
    throw std::invalid_argument(
        "HennemannGassnerShockIndicator3D modal transform shape mismatch.");
  }

  // Tensor-product application of V^{-1}: first r, then s, then t. This is
  // the same dimensionwise data flow as Trixi and avoids a dense n^3-by-n^3
  // inverse Vandermonde matrix.
  for (int k = 0; k < numNodes1D; ++k) {
    for (int j = 0; j < numNodes1D; ++j) {
      for (int a = 0; a < numNodes1D; ++a) {
        double value = 0.0;
        for (int i = 0; i < numNodes1D; ++i) {
          value += inverseVandermonde(a, i) *
                   nodal(tensorIndex(i, j, k, numNodes1D));
        }
        temporary1(tensorIndex(a, j, k, numNodes1D)) = value;
      }
    }
  }
  for (int k = 0; k < numNodes1D; ++k) {
    for (int b = 0; b < numNodes1D; ++b) {
      for (int a = 0; a < numNodes1D; ++a) {
        double value = 0.0;
        for (int j = 0; j < numNodes1D; ++j) {
          value += inverseVandermonde(b, j) *
                   temporary1(tensorIndex(a, j, k, numNodes1D));
        }
        temporary2(tensorIndex(a, b, k, numNodes1D)) = value;
      }
    }
  }
  for (int c = 0; c < numNodes1D; ++c) {
    for (int b = 0; b < numNodes1D; ++b) {
      for (int a = 0; a < numNodes1D; ++a) {
        double value = 0.0;
        for (int k = 0; k < numNodes1D; ++k) {
          value += inverseVandermonde(c, k) *
                   temporary2(tensorIndex(a, b, k, numNodes1D));
        }
        modal(tensorIndex(a, b, c, numNodes1D)) = value;
      }
    }
  }
}

void validateAlpha(const Eigen::VectorXd& alpha, double alphaMax,
                   const char* context) {
  for (int element = 0; element < alpha.size(); ++element) {
    if (!std::isfinite(alpha(element)) || alpha(element) < 0.0 ||
        alpha(element) > alphaMax) {
      throw std::invalid_argument(std::string(context) +
                                  " received invalid alpha values.");
    }
  }
}

}  // namespace

HennemannGassnerShockIndicator3D::HennemannGassnerShockIndicator3D(
    double alphaMax, double alphaMin, bool alphaSmooth,
    HennemannGassnerVariable3D variable)
    : alphaMax_(alphaMax),
      alphaMin_(alphaMin),
      alphaSmooth_(alphaSmooth),
      variable_(variable) {
  if (!std::isfinite(alphaMax_) || !(alphaMax_ > 0.0) ||
      alphaMax_ > 1.0) {
    throw std::invalid_argument(
        "HennemannGassnerShockIndicator3D requires 0 < alphaMax <= 1.");
  }
  if (!std::isfinite(alphaMin_) || alphaMin_ < 0.0 ||
      !(alphaMin_ < 1.0)) {
    throw std::invalid_argument(
        "HennemannGassnerShockIndicator3D requires 0 <= alphaMin < 1.");
  }
}

std::string HennemannGassnerShockIndicator3D::name() const {
  std::string variableName;
  switch (variable_) {
    case HennemannGassnerVariable3D::kDensity:
      variableName = "density";
      break;
    case HennemannGassnerVariable3D::kDensityPressure:
      variableName = "density_pressure";
      break;
    case HennemannGassnerVariable3D::kFirstComponent:
      variableName = "first_component";
      break;
  }
  return "HennemannGassnerShockIndicator3D(" + variableName + ")";
}

double HennemannGassnerShockIndicator3D::indicatorVariable(
    const HyperbolicEquation3D& equation,
    const Eigen::VectorXd& state) const {
  if (variable_ == HennemannGassnerVariable3D::kFirstComponent) {
    if (state.size() != equation.numVars() || state.size() < 1 ||
        !std::isfinite(state(0))) {
      throw std::invalid_argument(
          "HennemannGassnerShockIndicator3D first component is invalid.");
    }
    return state(0);
  }

  requireEulerEquation(equation,"HennemannGassnerShockIndicator3D");
  if(const auto* euler=dynamic_cast<const EulerEquation3D*>(&equation)) {
    return variable_==HennemannGassnerVariable3D::kDensity ? euler->density(state):euler->density(state)*euler->pressure(state);
  }
  const auto& mixture=dynamic_cast<const PressureEquilibriumMulticomponentEulerEquation3D&>(equation);
  return variable_==HennemannGassnerVariable3D::kDensity ? mixture.density(state):mixture.density(state)*mixture.pressure(state);
}

Eigen::VectorXd HennemannGassnerShockIndicator3D::computeAlpha(
    const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
    const HyperbolicEquation3D& equation, const Field3D& state) const {
  const Eigen::VectorXd rawAlpha =
      computeRawAlpha(reference, mesh.numElements(), equation, state);
  if (!alphaSmooth_) {
    return rawAlpha;
  }
  return applySmoothing(mesh, rawAlpha);
}

Eigen::VectorXd
HennemannGassnerShockIndicator3D::computeAlphaWithMPIInterfaceFaces(
    const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
    const HyperbolicEquation3D& equation, const Field3D& state,
    const StaticLocalMesh3D& localMesh, MPI_Comm communicator) const {
  const MPIInterfaceExchangeCache3D exchangeCache(localMesh, reference,
                                                   communicator);
  return computeAlphaWithMPIInterfaceFaces(
      reference, mesh, equation, state, localMesh, exchangeCache);
}

Eigen::VectorXd
HennemannGassnerShockIndicator3D::computeAlphaWithMPIInterfaceFaces(
    const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
    const HyperbolicEquation3D& equation, const Field3D& state,
    const StaticLocalMesh3D& localMesh,
    const MPIInterfaceExchangeCache3D& exchangeCache) const {
  Eigen::VectorXd rawAlpha, smoothedAlpha;
  mpiCollectiveTry(exchangeCache.communicator(), "HG3D MPI raw indicator", [&] {
    exchangeCache.validateFor(localMesh, reference);
    if (localMesh.meshPtr().get() != &mesh) {
      throw std::invalid_argument("HennemannGassnerShockIndicator3D MPI mesh mismatch.");
    }
    rawAlpha = computeRawAlpha(reference, mesh.numElements(), equation, state);
    if (alphaSmooth_) smoothedAlpha = applySmoothing(mesh, rawAlpha);
  });
  if (!alphaSmooth_) {
    return rawAlpha;
  }

  return applySmoothingWithMPIInterfaceFaces(
      reference, rawAlpha, std::move(smoothedAlpha), localMesh,
      exchangeCache);
}

Eigen::VectorXd HennemannGassnerShockIndicator3D::computeRawAlpha(
    const OrthonormalLegendre3D& reference, int numElements,
    const HyperbolicEquation3D& equation, const Field3D& state) const {
  validateShape(reference, numElements, equation, state);
  if (variable_ != HennemannGassnerVariable3D::kFirstComponent) {
    requireEulerEquation(equation, "HennemannGassnerShockIndicator3D");
  }

  Eigen::VectorXd alpha = Eigen::VectorXd::Zero(numElements);
  if (reference.degree() < 2) {
    return alpha;
  }

  const int numNodes1D = reference.numNodes1D();
  const int numNodes = reference.numNodes();
  const double threshold =
      0.5 * std::pow(10.0, -1.8 *
                              std::pow(static_cast<double>(numNodes1D),
                                       0.25));
  const double parameterS = std::log((1.0 - 1.0e-4) / 1.0e-4);
  const Eigen::MatrixXd& vandermonde =
      reference.lineReference().vandermonde();
  const Eigen::MatrixXd inverseVandermonde =
      vandermonde.colPivHouseholderQr().solve(
          Eigen::MatrixXd::Identity(numNodes1D, numNodes1D));

  Eigen::VectorXd nodalIndicator(numNodes);
  Eigen::VectorXd temporary1(numNodes);
  Eigen::VectorXd temporary2(numNodes);
  Eigen::VectorXd modal(numNodes);
  for (int element = 0; element < numElements; ++element) {
    for (int node = 0; node < numNodes; ++node) {
      nodalIndicator(node) =
          indicatorVariable(equation, stateAtNode(state, node, element));
    }
    transformToModal3D(inverseVandermonde, nodalIndicator, temporary1,
                       temporary2, modal);

    double totalEnergyClip2 = 0.0;
    for (int k = 0; k < numNodes1D - 2; ++k) {
      for (int j = 0; j < numNodes1D - 2; ++j) {
        for (int i = 0; i < numNodes1D - 2; ++i) {
          totalEnergyClip2 +=
              square(modal(tensorIndex(i, j, k, numNodes1D)));
        }
      }
    }

    double totalEnergyClip1 = 0.0;
    for (int k = 0; k < numNodes1D - 1; ++k) {
      for (int j = 0; j < numNodes1D - 1; ++j) {
        for (int i = 0; i < numNodes1D - 1; ++i) {
          totalEnergyClip1 +=
              square(modal(tensorIndex(i, j, k, numNodes1D)));
        }
      }
    }

    double totalEnergy = 0.0;
    for (int node = 0; node < numNodes; ++node) {
      totalEnergy += square(modal(node));
    }

    const double energyFraction1 =
        totalEnergy > 0.0
            ? (totalEnergy - totalEnergyClip1) / totalEnergy
            : 0.0;
    const double energyFraction2 =
        totalEnergyClip1 > 0.0
            ? (totalEnergyClip1 - totalEnergyClip2) / totalEnergyClip1
            : 0.0;
    const double highModeEnergy =
        std::max(energyFraction1, energyFraction2);
    double alphaElement =
        1.0 /
        (1.0 + std::exp(-parameterS / threshold *
                        (highModeEnergy - threshold)));

    if (alphaElement < alphaMin_) {
      alphaElement = 0.0;
    }
    if (alphaElement > 1.0 - alphaMin_) {
      alphaElement = 1.0;
    }
    alpha(element) = std::min(alphaMax_, alphaElement);
  }
  return alpha;
}

Eigen::VectorXd HennemannGassnerShockIndicator3D::applySmoothing(
    const Mesh3D& mesh, const Eigen::VectorXd& rawAlpha) const {
  if (rawAlpha.size() != mesh.numElements()) {
    throw std::invalid_argument(
        "HennemannGassnerShockIndicator3D smoothing size mismatch.");
  }
  Eigen::VectorXd smoothedAlpha = rawAlpha;
  const MeshComputationCache3D cache =
      buildMeshComputationCache3D(mesh.topology());
  for (const InterfaceCache3D& interface : cache.interfaces) {
    smoothedAlpha(interface.primaryElement) = std::max(
        smoothedAlpha(interface.primaryElement),
        0.5 * rawAlpha(interface.secondaryElement));
    smoothedAlpha(interface.secondaryElement) = std::max(
        smoothedAlpha(interface.secondaryElement),
        0.5 * rawAlpha(interface.primaryElement));
  }
  return smoothedAlpha;
}

Eigen::VectorXd HennemannGassnerShockIndicator3D::
    applySmoothingWithMPIInterfaceFaces(
        const OrthonormalLegendre3D& reference,
        const Eigen::VectorXd& rawAlpha, Eigen::VectorXd smoothedAlpha,
        const StaticLocalMesh3D& localMesh,
        const MPIInterfaceExchangeCache3D& exchangeCache) const {
  const int numElements = localMesh.numLocalElements();
  Field3D alphaField;
  mpiCollectiveTry(exchangeCache.communicator(), "HG3D MPI indicator packing", [&] {
    if (rawAlpha.size() != numElements || smoothedAlpha.size() != numElements) {
      throw std::invalid_argument("HennemannGassnerShockIndicator3D MPI alpha size mismatch.");
    }
    alphaField = Field3D(1, reference.numNodes(), numElements);
    for (int element = 0; element < numElements; ++element)
      alphaField.var(0).col(element).setConstant(rawAlpha(element));
  });
  const std::vector<Eigen::MatrixXd>& ghostAlpha =
      exchangeMPIInterfaceFaceStates3D(alphaField, exchangeCache);
  mpiCollectiveTry(exchangeCache.communicator(), "HG3D MPI indicator neighbors", [&] {
    if (ghostAlpha.size() != localMesh.mpiInterfaceFaces().size()) {
      throw std::invalid_argument(
          "HennemannGassnerShockIndicator3D MPI ghost alpha count mismatch.");
    }

    for (int interfaceIndex = 0;
         interfaceIndex < static_cast<int>(localMesh.mpiInterfaceFaces().size());
         ++interfaceIndex) {
      const StaticMeshMPIInterfaceFace3D& interface =
          localMesh.mpiInterfaceFaces()[interfaceIndex];
      const Eigen::MatrixXd& neighborAlpha = ghostAlpha[interfaceIndex];
      if (interface.localElement < 0 || interface.localElement >= numElements ||
          neighborAlpha.rows() == 0 || neighborAlpha.cols() != 1) {
        throw std::invalid_argument(
            "HennemannGassnerShockIndicator3D MPI ghost alpha shape mismatch.");
      }
      smoothedAlpha(interface.localElement) =
          std::max(smoothedAlpha(interface.localElement), 0.5 * neighborAlpha(0, 0));
    }
  });
  return smoothedAlpha;
}

HennemannGassnerIndicatorStats3D
HennemannGassnerShockIndicator3D::summarize(
    const Eigen::VectorXd& alpha) const {
  validateAlpha(alpha, alphaMax_,
                "HennemannGassnerShockIndicator3D::summarize");
  HennemannGassnerIndicatorStats3D statistics;
  statistics.totalElements = alpha.size();
  if (alpha.size() == 0) {
    return statistics;
  }
  statistics.minAlpha = alpha.minCoeff();
  statistics.maxAlpha = alpha.maxCoeff();
  statistics.meanAlpha = alpha.mean();
  for (int element = 0; element < alpha.size(); ++element) {
    if (alpha(element) > 0.0) {
      ++statistics.activeElements;
    }
  }
  statistics.activeFraction =
      static_cast<double>(statistics.activeElements) /
      static_cast<double>(statistics.totalElements);
  return statistics;
}

HennemannGassnerIndicatorStats3D
HennemannGassnerShockIndicator3D::summarizeGlobal(
    const Eigen::VectorXd& localAlpha, MPI_Comm communicator) const {
  validateAlpha(localAlpha, alphaMax_,
                "HennemannGassnerShockIndicator3D::summarizeGlobal");
  double localActive = 0.0;
  for (int element = 0; element < localAlpha.size(); ++element) {
    if (localAlpha(element) > 0.0) {
      localActive += 1.0;
    }
  }

  HennemannGassnerIndicatorStats3D statistics;
  const double globalElements = mpiAllReduceSum(
      static_cast<double>(localAlpha.size()), communicator);
  const double globalActive =
      mpiAllReduceSum(localActive, communicator);
  const double globalSum =
      mpiAllReduceSum(localAlpha.sum(), communicator);
  const double localMinimum =
      localAlpha.size() == 0 ? std::numeric_limits<double>::infinity()
                             : localAlpha.minCoeff();
  const double localMaximum =
      localAlpha.size() == 0 ? 0.0 : localAlpha.maxCoeff();
  const double globalMinimum =
      mpiAllReduceMin(localMinimum, communicator);
  const double globalMaximum =
      mpiAllReduceMax(localMaximum, communicator);

  statistics.totalElements =
      static_cast<std::int64_t>(std::llround(globalElements));
  statistics.activeElements =
      static_cast<std::int64_t>(std::llround(globalActive));
  if (statistics.totalElements > 0) {
    statistics.minAlpha = globalMinimum;
    statistics.maxAlpha = globalMaximum;
    statistics.meanAlpha = globalSum / globalElements;
    statistics.activeFraction = globalActive / globalElements;
  }
  return statistics;
}

}  // namespace dgsem
