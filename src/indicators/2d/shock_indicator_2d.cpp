#include "dgsem/indicators/2d/shock_indicator_2d.hpp"

#include "dgsem/core/2d/mesh_cache_2d.hpp"
#include "dgsem/core/2d/mpi_interface_exchange_2d.hpp"
#include "dgsem/equations/2d/euler_2d.hpp"
#include "dgsem/equations/2d/multicomponent_euler_2d.hpp"
#include "dgsem/equations/2d/pressure_equilibrium_multicomponent_euler_2d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace dgsem {
namespace {

Eigen::VectorXd stateAtNode(const Field2D& field, int node, int element) {
  Eigen::VectorXd state = Eigen::VectorXd::Zero(field.numVars());
  for (int variable = 0; variable < field.numVars(); ++variable) {
    state(variable) = field.var(variable)(node, element);
  }
  return state;
}

void validateShape(const OrthonormalLegendre2D& reference, int numElements,
                   const HyperbolicEquation2D& equation,
                   const Field2D& state) {
  if (state.numVars() != equation.numVars() ||
      state.numNodesPerElement() != reference.numNodes() ||
      state.numElements() != numElements) {
    throw std::invalid_argument(
        "HennemannGassnerShockIndicator2D state shape mismatch.");
  }
}

void requireCompressibleEulerEquation(const HyperbolicEquation2D& equation,
                                      const char* context) {
  if (dynamic_cast<const EulerEquation2D*>(&equation) == nullptr &&
      dynamic_cast<const MulticomponentEulerEquation2D*>(&equation) ==
          nullptr &&
      dynamic_cast<
          const PressureEquilibriumMulticomponentEulerEquation2D*>(
          &equation) == nullptr) {
    throw std::logic_error(
        std::string(context) +
        " requires a supported compressible Euler equation.");
  }
}

double compressibleDensity(const HyperbolicEquation2D& equation,
                           const Eigen::VectorXd& state) {
  if (const auto* euler = dynamic_cast<const EulerEquation2D*>(&equation)) {
    return euler->density(state);
  }
  if (const auto* multicomponent =
          dynamic_cast<const MulticomponentEulerEquation2D*>(&equation)) {
    return multicomponent->density(state);
  }
  if (const auto* pressureEquilibrium = dynamic_cast<
          const PressureEquilibriumMulticomponentEulerEquation2D*>(
          &equation)) {
    return pressureEquilibrium->density(state);
  }
  throw std::logic_error("Unsupported compressible Euler equation.");
}

double compressiblePressure(const HyperbolicEquation2D& equation,
                            const Eigen::VectorXd& state) {
  if (const auto* euler = dynamic_cast<const EulerEquation2D*>(&equation)) {
    return euler->pressure(state);
  }
  if (const auto* multicomponent =
          dynamic_cast<const MulticomponentEulerEquation2D*>(&equation)) {
    return multicomponent->pressure(state);
  }
  if (const auto* pressureEquilibrium = dynamic_cast<
          const PressureEquilibriumMulticomponentEulerEquation2D*>(
          &equation)) {
    return pressureEquilibrium->pressure(state);
  }
  throw std::logic_error("Unsupported compressible Euler equation.");
}

int flattenIndex(int i, int j, int numNodes1D) {
  return j * numNodes1D + i;
}

double square(double value) { return value * value; }

}  // namespace

HennemannGassnerShockIndicator2D::HennemannGassnerShockIndicator2D(
    double alphaMax, double alphaMin, bool alphaSmooth,
    HennemannGassnerVariable2D variable)
    : alphaMax_(alphaMax),
      alphaMin_(alphaMin),
      alphaSmooth_(alphaSmooth),
      variable_(variable) {
  if (!std::isfinite(alphaMax_) || alphaMax_ <= 0.0 || alphaMax_ > 1.0) {
    throw std::invalid_argument(
        "HennemannGassnerShockIndicator2D requires 0 < alphaMax <= 1.");
  }
  if (!std::isfinite(alphaMin_) || alphaMin_ < 0.0 || alphaMin_ >= 1.0) {
    throw std::invalid_argument(
        "HennemannGassnerShockIndicator2D requires 0 <= alphaMin < 1.");
  }
}

std::string HennemannGassnerShockIndicator2D::name() const {
  std::string variableName;
  switch (variable_) {
    case HennemannGassnerVariable2D::kDensity:
      variableName = "density";
      break;
    case HennemannGassnerVariable2D::kDensityPressure:
      variableName = "density_pressure";
      break;
    case HennemannGassnerVariable2D::kFirstComponent:
      variableName = "first_component";
      break;
  }
  return "HennemannGassnerShockIndicator2D(" + variableName + ")";
}

double HennemannGassnerShockIndicator2D::indicatorVariable(
    const HyperbolicEquation2D& equation, const Eigen::VectorXd& state) const {
  if (variable_ == HennemannGassnerVariable2D::kFirstComponent) {
    if (state.size() < 1 || state.size() != equation.numVars() ||
        !std::isfinite(state(0))) {
      throw std::invalid_argument(
          "HennemannGassnerShockIndicator2D first component is invalid.");
    }
    return state(0);
  }

  requireCompressibleEulerEquation(equation,
                                   "HennemannGassnerShockIndicator2D");

  if (variable_ == HennemannGassnerVariable2D::kDensity) {
    return compressibleDensity(equation, state);
  }

  return compressibleDensity(equation, state) *
         compressiblePressure(equation, state);
}

Eigen::VectorXd HennemannGassnerShockIndicator2D::computeAlpha(
    const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
    const HyperbolicEquation2D& equation, const Field2D& state) const {
  const Eigen::VectorXd rawAlpha =
      computeRawAlpha(reference, mesh.numElements(), equation, state);
  if (alphaSmooth_) {
    return applySmoothing(mesh, rawAlpha);
  }
  return rawAlpha;
}

Eigen::VectorXd HennemannGassnerShockIndicator2D::computeAlphaAdaptive(
    const OrthonormalLegendre2D& reference,
    const AdaptiveLeafLayout2D& layout,
    const QuadForestConnectivity2D& connectivity,
    const HyperbolicEquation2D& equation,
    const Field2D& state) const {
  if (connectivity.numCoveredLeafFaces() !=
      4 * static_cast<std::size_t>(layout.numElements())) {
    throw std::invalid_argument(
        "Adaptive HG indicator connectivity/layout mismatch.");
  }
  const Eigen::VectorXd rawAlpha =
      computeRawAlpha(reference, layout.numElements(), equation, state);
  if (alphaSmooth_) {
    return applyAdaptiveSmoothing(layout, connectivity, rawAlpha);
  }
  return rawAlpha;
}

Eigen::VectorXd
HennemannGassnerShockIndicator2D::computeAlphaDistributedAdaptive(
    const OrthonormalLegendre2D& reference,
    const QuadForestConnectivity2D& localConnectivity,
    const HyperbolicEquation2D& equation, const Field2D& localState,
    const DistributedLeafDirectory2D& directory,
    const AdaptiveMPITraceExchangeCache2D& traceExchange) const {
  if (&traceExchange.directory() != &directory) {
    throw std::invalid_argument(
        "Distributed adaptive HG indicator metadata mismatch.");
  }
  if (directory.numLocalLeaves() == 0) {
    if (!localState.empty()) {
      throw std::invalid_argument(
          "Distributed adaptive HG indicator expected an empty field.");
    }
    return {};
  }

  const Eigen::VectorXd rawAlpha = computeRawAlpha(
      reference, directory.numLocalLeaves(), equation, localState);
  if (!alphaSmooth_) {
    return rawAlpha;
  }
  Eigen::VectorXd smoothed = rawAlpha;
  const auto smoothLocalPair = [&](const CellId2D& firstCell,
                                   const CellId2D& secondCell) {
    if (!directory.owns(firstCell) || !directory.owns(secondCell)) {
      return;
    }
    const int first = directory.localIndex(firstCell);
    const int second = directory.localIndex(secondCell);
    smoothed(first) = std::max(smoothed(first), 0.5 * rawAlpha(second));
    smoothed(second) = std::max(smoothed(second), 0.5 * rawAlpha(first));
  };
  for (const AdaptiveInterface2D& interface :
       localConnectivity.interfaces) {
    smoothLocalPair(interface.primary.cell, interface.secondary.cell);
  }
  for (const AdaptiveMortar2D& mortar : localConnectivity.mortars) {
    for (const AdaptiveFace2D& fineFace : mortar.fineFaces) {
      smoothLocalPair(mortar.coarse.cell, fineFace.cell);
    }
  }

  Field2D alphaField(1, reference.numNodes(),
                     directory.numLocalLeaves());
  for (int local = 0; local < directory.numLocalLeaves(); ++local) {
    alphaField.var(0).col(local).setConstant(rawAlpha(local));
  }
  const std::vector<Eigen::MatrixXd> ghostAlpha =
      traceExchange.exchangeFaceStates(alphaField);
  if (ghostAlpha.size() != directory.remoteNeighbors().size()) {
    throw std::logic_error(
        "Distributed adaptive HG ghost alpha count mismatch.");
  }
  for (std::size_t relation = 0; relation < ghostAlpha.size(); ++relation) {
    const DistributedLeafNeighbor2D& neighbor =
        directory.remoteNeighbors()[relation];
    const Eigen::MatrixXd& remote = ghostAlpha[relation];
    if (remote.rows() == 0 || remote.cols() != 1) {
      throw std::logic_error(
          "Distributed adaptive HG ghost alpha shape mismatch.");
    }
    const int local = directory.localIndex(neighbor.localFace.cell);
    smoothed(local) =
        std::max(smoothed(local), 0.5 * remote(0, 0));
  }
  return smoothed;
}

Eigen::VectorXd HennemannGassnerShockIndicator2D::computeAlphaWithMPIInterfaceFaces(
    const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
    const HyperbolicEquation2D& equation, const Field2D& state,
    const StaticLocalMesh2D& localMesh, MPI_Comm communicator) const {
  const MPIInterfaceExchangeCache2D exchangeCache(localMesh, reference,
                                                  communicator);
  return computeAlphaWithMPIInterfaceFaces(
      reference, mesh, equation, state, localMesh, exchangeCache);
}

Eigen::VectorXd HennemannGassnerShockIndicator2D::computeAlphaWithMPIInterfaceFaces(
    const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
    const HyperbolicEquation2D& equation, const Field2D& state,
    const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  if (localMesh.numLocalElements() != mesh.numElements()) {
    throw std::invalid_argument(
        "HennemannGassnerShockIndicator2D MPI local mesh element count mismatch.");
  }

  const Eigen::VectorXd rawAlpha =
      computeRawAlpha(reference, mesh.numElements(), equation, state);
  if (!alphaSmooth_) {
    return rawAlpha;
  }

  Eigen::VectorXd smoothedAlpha = applySmoothing(mesh, rawAlpha);
  return applySmoothingWithMPIInterfaceFaces(
      reference, rawAlpha, std::move(smoothedAlpha), localMesh, exchangeCache);
}

Eigen::VectorXd HennemannGassnerShockIndicator2D::computeRawAlpha(
    const OrthonormalLegendre2D& reference, int numElements,
    const HyperbolicEquation2D& equation, const Field2D& state) const {
  validateShape(reference, numElements, equation, state);
  if (variable_ != HennemannGassnerVariable2D::kFirstComponent) {
    requireCompressibleEulerEquation(equation,
                                     "HennemannGassnerShockIndicator2D");
  }

  const int np = reference.numNodes();
  const int np1d = reference.numNodes1D();
  Eigen::VectorXd alpha = Eigen::VectorXd::Zero(numElements);

  if (reference.degree() < 2) {
    return alpha;
  }

  const double threshold =
      0.5 * std::pow(10.0, -1.8 * std::pow(static_cast<double>(np1d), 0.25));
  const double parameterS = std::log((1.0 - 1.0e-4) / 1.0e-4);

  const Eigen::MatrixXd modalTransform =
      reference.vandermonde().colPivHouseholderQr().solve(
          Eigen::MatrixXd::Identity(np, np));

  for (int element = 0; element < numElements; ++element) {
    Eigen::VectorXd nodalIndicator(np);
    for (int node = 0; node < np; ++node) {
      nodalIndicator(node) =
          indicatorVariable(equation, stateAtNode(state, node, element));
    }

    const Eigen::VectorXd modalVector = modalTransform * nodalIndicator;

    Eigen::MatrixXd modal(np1d, np1d);
    for (int j = 0; j < np1d; ++j) {
      for (int i = 0; i < np1d; ++i) {
        modal(i, j) = modalVector(flattenIndex(i, j, np1d));
      }
    }

    double totalEnergyClip2 = 0.0;
    for (int j = 0; j <= np1d - 3; ++j) {
      for (int i = 0; i <= np1d - 3; ++i) {
        totalEnergyClip2 += square(modal(i, j));
      }
    }

    double totalEnergyClip1 = totalEnergyClip2;
    for (int i = 0; i <= np1d - 2; ++i) {
      totalEnergyClip1 += square(modal(i, np1d - 2));
    }
    for (int j = 0; j <= np1d - 3; ++j) {
      totalEnergyClip1 += square(modal(np1d - 2, j));
    }

    double totalEnergy = totalEnergyClip1;
    for (int i = 0; i < np1d; ++i) {
      totalEnergy += square(modal(i, np1d - 1));
    }
    for (int j = 0; j <= np1d - 2; ++j) {
      totalEnergy += square(modal(np1d - 1, j));
    }

    const double energyFrac1 =
        totalEnergy > 0.0 ? (totalEnergy - totalEnergyClip1) / totalEnergy
                          : 0.0;
    const double energyFrac2 =
        totalEnergyClip1 > 0.0
            ? (totalEnergyClip1 - totalEnergyClip2) / totalEnergyClip1
            : 0.0;
    const double highModeEnergy = std::max(energyFrac1, energyFrac2);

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

Eigen::VectorXd HennemannGassnerShockIndicator2D::applySmoothing(
    const Mesh2D& mesh, const Eigen::VectorXd& alpha) const {
  Eigen::VectorXd smoothed = alpha;
  const MeshComputationCache2D cache = buildMeshComputationCache2D(mesh.topology());

  for (const InterfaceCache2D& interface : cache.interfaces) {
    smoothed(interface.primaryElement) =
        std::max(smoothed(interface.primaryElement), 0.5 * alpha(interface.secondaryElement));
    smoothed(interface.secondaryElement) =
        std::max(smoothed(interface.secondaryElement), 0.5 * alpha(interface.primaryElement));
  }

  return smoothed;
}

Eigen::VectorXd HennemannGassnerShockIndicator2D::applyAdaptiveSmoothing(
    const AdaptiveLeafLayout2D& layout,
    const QuadForestConnectivity2D& connectivity,
    const Eigen::VectorXd& alpha) const {
  if (alpha.size() != layout.numElements()) {
    throw std::invalid_argument(
        "Adaptive HG indicator alpha/layout size mismatch.");
  }

  Eigen::VectorXd smoothed = alpha;
  for (const AdaptiveInterface2D& interface : connectivity.interfaces) {
    const int primary = layout.elementIndex(interface.primary.cell);
    const int secondary = layout.elementIndex(interface.secondary.cell);
    smoothed(primary) =
        std::max(smoothed(primary), 0.5 * alpha(secondary));
    smoothed(secondary) =
        std::max(smoothed(secondary), 0.5 * alpha(primary));
  }
  for (const AdaptiveMortar2D& mortar : connectivity.mortars) {
    const int coarse = layout.elementIndex(mortar.coarse.cell);
    for (const AdaptiveFace2D& fineFace : mortar.fineFaces) {
      const int fine = layout.elementIndex(fineFace.cell);
      smoothed(coarse) =
          std::max(smoothed(coarse), 0.5 * alpha(fine));
      smoothed(fine) =
          std::max(smoothed(fine), 0.5 * alpha(coarse));
    }
  }
  return smoothed;
}

Eigen::VectorXd HennemannGassnerShockIndicator2D::applySmoothingWithMPIInterfaceFaces(
    const OrthonormalLegendre2D& reference,
    const Eigen::VectorXd& rawAlpha, Eigen::VectorXd smoothedAlpha,
    const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  const int numElements = localMesh.numLocalElements();
  if (rawAlpha.size() != numElements || smoothedAlpha.size() != numElements) {
    throw std::invalid_argument(
        "HennemannGassnerShockIndicator2D MPI alpha size mismatch.");
  }
  if (numElements == 0) {
    return smoothedAlpha;
  }

  Field2D alphaField(1, reference.numNodes(), numElements);
  for (int element = 0; element < numElements; ++element) {
    alphaField.var(0).col(element).setConstant(rawAlpha(element));
  }

  const std::vector<Eigen::MatrixXd> ghostAlpha =
      exchangeMPIInterfaceFaceField2D(alphaField, exchangeCache);
  if (ghostAlpha.size() != localMesh.mpiInterfaceFaces().size()) {
    throw std::invalid_argument(
        "HennemannGassnerShockIndicator2D MPI ghost alpha count mismatch.");
  }

  for (int interfaceIndex = 0;
       interfaceIndex < static_cast<int>(localMesh.mpiInterfaceFaces().size());
       ++interfaceIndex) {
    const StaticMeshMPIInterfaceFace2D& interfaceFace =
        localMesh.mpiInterfaceFaces()[interfaceIndex];
    const Eigen::MatrixXd& neighborAlpha = ghostAlpha[interfaceIndex];
    if (interfaceFace.localElement < 0 ||
        interfaceFace.localElement >= numElements ||
        neighborAlpha.rows() == 0 || neighborAlpha.cols() != 1) {
      throw std::invalid_argument(
          "HennemannGassnerShockIndicator2D MPI ghost alpha shape mismatch.");
    }
    smoothedAlpha(interfaceFace.localElement) = std::max(
        smoothedAlpha(interfaceFace.localElement), 0.5 * neighborAlpha(0, 0));
  }

  return smoothedAlpha;
}

HennemannGassnerIndicatorStats2D
HennemannGassnerShockIndicator2D::summarize(
    const Eigen::VectorXd& alpha) const {
  HennemannGassnerIndicatorStats2D stats;
  if (alpha.size() == 0) {
    return stats;
  }

  stats.minAlpha = alpha.minCoeff();
  stats.maxAlpha = alpha.maxCoeff();
  stats.meanAlpha = alpha.mean();
  for (int i = 0; i < alpha.size(); ++i) {
    if (alpha(i) > 0.0) {
      ++stats.activeElements;
    }
  }
  return stats;
}

}  // namespace dgsem
