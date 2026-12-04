#include "dgsem/operators/3d/spatial_operator_3d.hpp"

#include "dgsem/core/3d/mpi_interface_exchange_3d.hpp"
#include "dgsem/core/3d/static_local_mesh_3d.hpp"
#include "dgsem/equations/3d/nonconservative_equation_3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace dgsem {
namespace {

Eigen::VectorXd stateAtNode(const Field3D& field, int node, int element) {
  Eigen::VectorXd state(field.numVars());
  for (int variable = 0; variable < field.numVars(); ++variable) {
    state(variable) = field.var(variable)(node, element);
  }
  return state;
}

Eigen::Vector3d inverseMappingDirection(const Mesh3D& mesh, int direction,
                                        int node, int element) {
  Eigen::Vector3d result;
  if (direction == 0) {
    result = {mesh.rx()(node, element), mesh.ry()(node, element),
              mesh.rz()(node, element)};
  } else if (direction == 1) {
    result = {mesh.sx()(node, element), mesh.sy()(node, element),
              mesh.sz()(node, element)};
  } else {
    result = {mesh.tx()(node, element), mesh.ty()(node, element),
              mesh.tz()(node, element)};
  }
  if (!result.allFinite()) {
    throw std::invalid_argument(
        "DGSpatialOperator3D requires finite inverse mapping metrics.");
  }
  return result;
}

void validateWaveSpeed(double speed) {
  if (!std::isfinite(speed) || speed < 0.0) {
    throw std::runtime_error(
        "HyperbolicEquation3D returned an invalid maximum wave speed.");
  }
}

}  // namespace

DGSpatialOperator3D::DGSpatialOperator3D(
    OrthonormalLegendre3D reference, std::shared_ptr<Mesh3D> mesh,
    std::shared_ptr<HyperbolicEquation3D> hyperbolicEquation,
    std::shared_ptr<HyperbolicNumericalFlux3D> numericalFlux,
    std::shared_ptr<HyperbolicBoundaryRegistry3D> hyperbolicBoundary,
    std::shared_ptr<VolumeIntegral3D> volumeIntegral,
    SourceTermFunction3D sourceTerm)
    : reference_(std::move(reference)),
      mesh_(std::move(mesh)),
      hyperbolicEquation_(std::move(hyperbolicEquation)),
      numericalFlux_(std::move(numericalFlux)),
      hyperbolicBoundary_(std::move(hyperbolicBoundary)),
      volumeIntegral_(std::move(volumeIntegral)),
      sourceTerm_(std::move(sourceTerm)) {
  if (!mesh_) {
    throw std::invalid_argument(
        "DGSpatialOperator3D requires a non-null mesh.");
  }
  if (!hyperbolicEquation_) {
    throw std::invalid_argument(
        "DGSpatialOperator3D requires a non-null hyperbolic equation.");
  }
  if (!numericalFlux_) {
    throw std::invalid_argument(
        "DGSpatialOperator3D requires a non-null numerical flux.");
  }
  if (!hyperbolicBoundary_) {
    throw std::invalid_argument(
        "DGSpatialOperator3D requires a non-null hyperbolic boundary.");
  }
  if (!volumeIntegral_) {
    throw std::invalid_argument(
        "DGSpatialOperator3D requires a non-null volume integral.");
  }
  if(dynamic_cast<const NonconservativeEquation3D*>(hyperbolicEquation_.get()) &&
      (!volumeIntegral_->supportsNonconservativeEquation(*hyperbolicEquation_) ||
       !numericalFlux_->supportsNonconservativeEquation(*hyperbolicEquation_)))
    throw std::invalid_argument("DGSpatialOperator3D: nonconservative equations require paired volume and numerical flux strategies.");
  if (mesh_->numNodesPerElement() != reference_.numNodes()) {
    throw std::invalid_argument(
        "DGSpatialOperator3D mesh/reference mismatch in nodes per element.");
  }
  if (mesh_->numFaceNodes() != reference_.numFaceNodes() ||
      mesh_->numFacesPerElement() != OrthonormalLegendre3D::kNumFaces) {
    throw std::invalid_argument(
        "DGSpatialOperator3D mesh/reference mismatch in face dimensions.");
  }

  meshCache_ = buildMeshComputationCache3D(mesh_->topology());
  hyperbolicBoundary_->validateForEquation(equation());
}

Field3D DGSpatialOperator3D::sample(
    const std::function<Eigen::VectorXd(double, double, double)>&
        initializer) const {
  if (!initializer) {
    throw std::invalid_argument(
        "DGSpatialOperator3D::sample requires an initializer.");
  }
  Field3D state(numVariables(), numNodesPerElement(), numElements());
  for (int element = 0; element < numElements(); ++element) {
    for (int node = 0; node < numNodesPerElement(); ++node) {
      const Eigen::VectorXd nodalState = initializer(
          physicalNodesX()(node, element), physicalNodesY()(node, element),
          physicalNodesZ()(node, element));
      if (nodalState.size() != numVariables() || !nodalState.allFinite()) {
        throw std::invalid_argument(
            "Initializer returned an invalid state for "
            "DGSpatialOperator3D.");
      }
      for (int variable = 0; variable < numVariables(); ++variable) {
        state.var(variable)(node, element) = nodalState(variable);
      }
    }
  }
  return state;
}

Field3D DGSpatialOperator3D::sampleScalar(
    const std::function<double(double, double, double)>& initializer) const {
  if (numVariables() != 1) {
    throw std::logic_error(
        "DGSpatialOperator3D::sampleScalar requires a scalar equation.");
  }
  if (!initializer) {
    throw std::invalid_argument(
        "DGSpatialOperator3D::sampleScalar requires an initializer.");
  }
  return sample([&](double x, double y, double z) {
    Eigen::VectorXd state(1);
    state(0) = initializer(x, y, z);
    return state;
  });
}

Field3D DGSpatialOperator3D::evaluateSourceTerm(
    const Field3D& state, double time) const {
  validateField(state);
  if (!std::isfinite(time)) {
    throw std::invalid_argument(
        "DGSpatialOperator3D::evaluateSourceTerm requires finite time.");
  }
  Field3D source = Field3D::zerosLike(state);
  if (!sourceTerm_) {
    return source;
  }
  for (int element = 0; element < numElements(); ++element) {
    for (int node = 0; node < numNodesPerElement(); ++node) {
      const Eigen::VectorXd nodalState = stateAtNode(state, node, element);
      const Eigen::Vector3d coordinate(
          physicalNodesX()(node, element), physicalNodesY()(node, element),
          physicalNodesZ()(node, element));
      const Eigen::VectorXd nodalSource =
          sourceTerm_(equation(), nodalState, coordinate, time);
      if (nodalSource.size() != numVariables() || !nodalSource.allFinite()) {
        throw std::runtime_error(
            "DGSpatialOperator3D source term returned an invalid vector.");
      }
      for (int variable = 0; variable < numVariables(); ++variable) {
        source.var(variable)(node, element) = nodalSource(variable);
      }
    }
  }
  return source;
}

Eigen::VectorXd DGSpatialOperator3D::localSourceIntegral(
    const Field3D& state, double time) const {
  const Field3D source = evaluateSourceTerm(state, time);
  Eigen::VectorXd integral = Eigen::VectorXd::Zero(numVariables());
  for (int element = 0; element < numElements(); ++element) {
    for (int node = 0; node < numNodesPerElement(); ++node) {
      const double measure =
          reference_.weights()(node) * mesh_->jacobians()(node, element);
      if (!std::isfinite(measure) || !(measure > 0.0)) {
        throw std::runtime_error(
            "DGSpatialOperator3D source integral requires positive finite "
            "quadrature measures.");
      }
      for (int variable = 0; variable < numVariables(); ++variable) {
        integral(variable) +=
            measure * source.var(variable)(node, element);
      }
    }
  }
  return integral;
}

Eigen::VectorXd DGSpatialOperator3D::globalSourceIntegral(
    const Field3D& state, double time, MPI_Comm communicator) const {
  Eigen::VectorXd integral = localSourceIntegral(state, time);
  for (int variable = 0; variable < integral.size(); ++variable) {
    integral(variable) = mpiAllReduceSum(integral(variable), communicator);
  }
  return integral;
}

void DGSpatialOperator3D::validateField(const Field3D& field) const {
  if (field.numVars() != numVariables() ||
      field.numNodesPerElement() != numNodesPerElement() ||
      field.numElements() != numElements()) {
    throw std::invalid_argument(
        "Field3D shape mismatch: expected [numVars, Np, K] from operator "
        "configuration.");
  }
}

void DGSpatialOperator3D::validateVariableIndex(int variable,
                                                const char* context) const {
  if (variable < 0 || variable >= numVariables()) {
    throw std::out_of_range(std::string(context) +
                            " variable index out of range.");
  }
}

double DGSpatialOperator3D::weightedVariableSquareIntegral(
    const Field3D& field, int variable) const {
  validateField(field);
  validateVariableIndex(
      variable, "DGSpatialOperator3D::weightedVariableSquareIntegral");
  double integral = 0.0;
  for (int element = 0; element < numElements(); ++element) {
    for (int node = 0; node < numNodesPerElement(); ++node) {
      const double jacobian = mesh_->jacobians()(node, element);
      if (!std::isfinite(jacobian) || !(jacobian > 0.0)) {
        throw std::invalid_argument(
            "DGSpatialOperator3D norm requires positive finite Jacobians.");
      }
      const double value = field.var(variable)(node, element);
      if (!std::isfinite(value)) {
        throw std::invalid_argument(
            "DGSpatialOperator3D norm requires finite field values.");
      }
      integral += reference_.weights()(node) * jacobian * value * value;
    }
  }
  return integral;
}

double DGSpatialOperator3D::domainVolumeIntegral() const {
  double volume = 0.0;
  for (int element = 0; element < numElements(); ++element) {
    for (int node = 0; node < numNodesPerElement(); ++node) {
      const double jacobian = mesh_->jacobians()(node, element);
      if (!std::isfinite(jacobian) || !(jacobian > 0.0)) {
        throw std::invalid_argument(
            "DGSpatialOperator3D volume requires positive finite "
            "Jacobians.");
      }
      volume += reference_.weights()(node) * jacobian;
    }
  }
  return volume;
}

double DGSpatialOperator3D::estimateHyperbolicDt(const Field3D& state,
                                                 double cfl) const {
  validateField(state);
  if (!std::isfinite(cfl) || !(cfl > 0.0)) {
    throw std::invalid_argument(
        "DGSpatialOperator3D::estimateHyperbolicDt requires finite cfl > "
        "0.");
  }

  double maximumScaledSpeed = 0.0;
  for (int element = 0; element < numElements(); ++element) {
    std::array<double, 3> directionalMaxima{};
    for (int node = 0; node < numNodesPerElement(); ++node) {
      const Eigen::VectorXd nodalState = stateAtNode(state, node, element);
      for (int direction = 0; direction < 3; ++direction) {
        const Eigen::Vector3d transformedDirection =
            inverseMappingDirection(*mesh_, direction, node, element);
        const double waveSpeed = equation().maxWaveSpeed(
            nodalState, nodalState, transformedDirection);
        validateWaveSpeed(waveSpeed);
        directionalMaxima[static_cast<std::size_t>(direction)] = std::max(
            directionalMaxima[static_cast<std::size_t>(direction)],
            waveSpeed);
      }
    }
    maximumScaledSpeed = std::max(
        maximumScaledSpeed,
        directionalMaxima[0] + directionalMaxima[1] +
            directionalMaxima[2]);
  }

  if (maximumScaledSpeed == 0.0) {
    return std::numeric_limits<double>::infinity();
  }
  return 2.0 * cfl /
         (static_cast<double>(reference_.numNodes1D()) *
          maximumScaledSpeed);
}

double DGSpatialOperator3D::variableL2Norm(const Field3D& field,
                                           int variable) const {
  const double volume = domainVolumeIntegral();
  if (!std::isfinite(volume) || !(volume > 0.0)) {
    throw std::runtime_error(
        "DGSpatialOperator3D::variableL2Norm requires positive finite "
        "volume.");
  }
  return std::sqrt(
      weightedVariableSquareIntegral(field, variable) / volume);
}

double DGSpatialOperator3D::estimateGlobalHyperbolicDt(
    const Field3D& state, double cfl, MPI_Comm communicator) const {
  if(dynamic_cast<const NonconservativeEquation3D*>(&equation())) {
    double estimate=0;
    mpiCollectiveTry(communicator,"Nonconservative3D CFL estimate",[&] { estimate=estimateHyperbolicDt(state,cfl); });
    return mpiAllReduceMin(estimate,communicator);
  }
  return mpiAllReduceMin(estimateHyperbolicDt(state, cfl), communicator);
}

double DGSpatialOperator3D::globalVariableL2Norm(
    const Field3D& field, int variable, MPI_Comm communicator) const {
  const double globalIntegral = mpiAllReduceSum(
      weightedVariableSquareIntegral(field, variable), communicator);
  const double globalVolume =
      mpiAllReduceSum(domainVolumeIntegral(), communicator);
  if (!std::isfinite(globalVolume) || !(globalVolume > 0.0)) {
    throw std::runtime_error(
        "DGSpatialOperator3D::globalVariableL2Norm requires positive "
        "finite global volume.");
  }
  return std::sqrt(globalIntegral / globalVolume);
}

Field3D DGSpatialOperator3D::computeHyperbolicRHS(
    const Field3D& state) const {
  return computeHyperbolicRHS(state, 0.0);
}

Field3D DGSpatialOperator3D::computeHyperbolicRHS(
    const Field3D& state, double time) const {
  validateField(state);
  if (!std::isfinite(time)) {
    throw std::invalid_argument(
        "DGSpatialOperator3D::computeHyperbolicRHS requires finite time.");
  }
  Field3D rhs = volumeIntegral().computeVolumeRHS(
      reference_, *mesh_, equation(), state);
  surfaceIntegral_.addSurfaceRHS(
      reference_, *mesh_, meshCache_, equation(), numericalFlux(),
      hyperbolicBoundary(), state, rhs, time);
  if (sourceTerm_) {
    rhs += evaluateSourceTerm(state, time);
  }
  return rhs;
}

Field3D DGSpatialOperator3D::computeHyperbolicRHSWithMPIInterfaceFaces(
    const Field3D& state, const StaticLocalMesh3D& localMesh,
    MPI_Comm communicator) const {
  return computeHyperbolicRHSWithMPIInterfaceFaces(
      state, 0.0, localMesh, communicator);
}

Field3D DGSpatialOperator3D::computeHyperbolicRHSWithMPIInterfaceFaces(
    const Field3D& state, double time,
    const StaticLocalMesh3D& localMesh, MPI_Comm communicator) const {
  const MPIInterfaceExchangeCache3D exchangeCache(localMesh, reference_,
                                                   communicator);
  return computeHyperbolicRHSWithMPIInterfaceFaces(
      state, time, localMesh, exchangeCache);
}

Field3D DGSpatialOperator3D::computeHyperbolicRHSWithMPIInterfaceFaces(
    const Field3D& state, const StaticLocalMesh3D& localMesh,
    const MPIInterfaceExchangeCache3D& exchangeCache) const {
  return computeHyperbolicRHSWithMPIInterfaceFaces(
      state, 0.0, localMesh, exchangeCache);
}

Field3D DGSpatialOperator3D::computeHyperbolicRHSWithMPIInterfaceFaces(
    const Field3D& state, double time,
    const StaticLocalMesh3D& localMesh,
    const MPIInterfaceExchangeCache3D& exchangeCache) const {
  if(dynamic_cast<const NonconservativeEquation3D*>(&equation())) {
    const auto comm=exchangeCache.communicator();Field3D rhs,source;
    mpiCollectiveTry(comm,"Nonconservative3D MPI RHS validation",[&] {
      validateField(state);exchangeCache.validateFor(localMesh,reference_);
      if(!std::isfinite(time) || localMesh.meshPtr().get()!=mesh_.get())
        throw std::invalid_argument("Nonconservative3D MPI RHS mesh/time mismatch.");
    });
    rhs=volumeIntegral().computeVolumeRHSWithMPIInterfaceFaces(reference_,*mesh_,equation(),state,localMesh,exchangeCache);
    mpiCollectiveTry(comm,"Nonconservative3D local surfaces/source",[&] {
      surfaceIntegral_.addSurfaceRHS(reference_,*mesh_,meshCache_,equation(),numericalFlux(),hyperbolicBoundary(),state,rhs,time,
          HyperbolicBoundaryAssembly3D::kPhysicalOnly);
      if(sourceTerm_) source=evaluateSourceTerm(state,time);
    });
    const auto& ghosts=exchangeCache.exchangeFaceStates(state);
    mpiCollectiveTry(comm,"Nonconservative3D MPI surfaces",[&] {
      surfaceIntegral_.addMPIInterfaceRHS(reference_,*mesh_,equation(),numericalFlux(),localMesh,exchangeCache,ghosts,state,rhs);
      if(sourceTerm_) rhs+=source;
    });
    return rhs;
  }
  validateField(state);
  if (!std::isfinite(time)) {
    throw std::invalid_argument(
        "DGSpatialOperator3D MPI RHS requires finite time.");
  }
  if (localMesh.numLocalElements() != numElements() ||
      localMesh.meshPtr().get() != mesh_.get()) {
    throw std::invalid_argument(
        "DGSpatialOperator3D MPI RHS local mesh/operator mismatch.");
  }
  Field3D rhs =
      volumeIntegral().computeVolumeRHSWithMPIInterfaceFaces(
          reference_, *mesh_, equation(), state, localMesh,
          exchangeCache);
  exchangeCache.beginExchangeFaceStates(state);
  try {
    // Internal and physical-boundary fluxes do not depend on remote traces,
    // so evaluate them while the nonblocking face exchange is in flight.
    surfaceIntegral_.addSurfaceRHS(
        reference_, *mesh_, meshCache_, equation(), numericalFlux(),
        hyperbolicBoundary(), state, rhs, time,
        HyperbolicBoundaryAssembly3D::kPhysicalOnly);
  } catch (...) {
    const std::exception_ptr localFailure = std::current_exception();
    try {
      (void)exchangeCache.finishExchangeFaceStates();
    } catch (...) {
      // Preserve the exception raised by the local surface assembly after
      // completing the outstanding MPI requests as far as possible.
    }
    std::rethrow_exception(localFailure);
  }
  const std::vector<Eigen::MatrixXd>& ghostFaceStates =
      exchangeCache.finishExchangeFaceStates();
  surfaceIntegral_.addMPIInterfaceRHS(
      reference_, *mesh_, equation(), numericalFlux(), localMesh,
      exchangeCache, ghostFaceStates, state, rhs);
  if (sourceTerm_) {
    rhs += evaluateSourceTerm(state, time);
  }
  return rhs;
}

}  // namespace dgsem
