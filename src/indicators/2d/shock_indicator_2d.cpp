#include "dgsem/indicators/2d/shock_indicator_2d.hpp"

#include "dgsem/core/2d/mesh_cache_2d.hpp"
#include "dgsem/core/2d/mpi_interface_exchange_2d.hpp"
#include "dgsem/equations/2d/euler_2d.hpp"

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

void validateShape(const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
                   const HyperbolicEquation2D& equation, const Field2D& state) {
  if (state.numVars() != equation.numVars() ||
      state.numNodesPerElement() != reference.numNodes() ||
      state.numElements() != mesh.numElements()) {
    throw std::invalid_argument(
        "HennemannGassnerShockIndicator2D state shape mismatch.");
  }
}

const EulerEquation2D& requireEulerEquation(const HyperbolicEquation2D& equation,
                                            const char* context) {
  const auto* eulerEquation = dynamic_cast<const EulerEquation2D*>(&equation);
  if (eulerEquation == nullptr) {
    throw std::logic_error(std::string(context) + " requires EulerEquation2D.");
  }
  return *eulerEquation;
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
  const std::string variableName =
      variable_ == HennemannGassnerVariable2D::kDensity ? "density"
                                                        : "density_pressure";
  return "HennemannGassnerShockIndicator2D(" + variableName + ")";
}

double HennemannGassnerShockIndicator2D::indicatorVariable(
    const HyperbolicEquation2D& equation, const Eigen::VectorXd& state) const {
  const auto& eulerEquation =
      requireEulerEquation(equation, "HennemannGassnerShockIndicator2D");

  if (variable_ == HennemannGassnerVariable2D::kDensity) {
    return eulerEquation.density(state);
  }

  return eulerEquation.density(state) * eulerEquation.pressure(state);
}

Eigen::VectorXd HennemannGassnerShockIndicator2D::computeAlpha(
    const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
    const HyperbolicEquation2D& equation, const Field2D& state) const {
  const Eigen::VectorXd rawAlpha =
      computeRawAlpha(reference, mesh, equation, state);
  if (alphaSmooth_) {
    return applySmoothing(mesh, rawAlpha);
  }
  return rawAlpha;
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
      computeRawAlpha(reference, mesh, equation, state);
  if (!alphaSmooth_) {
    return rawAlpha;
  }

  Eigen::VectorXd smoothedAlpha = applySmoothing(mesh, rawAlpha);
  return applySmoothingWithMPIInterfaceFaces(
      reference, rawAlpha, std::move(smoothedAlpha), localMesh, exchangeCache);
}

Eigen::VectorXd HennemannGassnerShockIndicator2D::computeRawAlpha(
    const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
    const HyperbolicEquation2D& equation, const Field2D& state) const {
  validateShape(reference, mesh, equation, state);
  requireEulerEquation(equation, "HennemannGassnerShockIndicator2D");

  const int numElements = mesh.numElements();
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
