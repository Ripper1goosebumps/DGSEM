#include "dgsem/operators/2d/pressure_equilibrium_volume_integral_2d.hpp"

#include "dgsem/equations/2d/pressure_equilibrium_multicomponent_euler_2d.hpp"
#include "dgsem/core/2d/mpi_interface_exchange_2d.hpp"
#include "dgsem/core/2d/quad/quad_geometry_2d.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace dgsem {
namespace {

class PressureEquilibriumAdaptiveLeafMeshView2D final : public Mesh2D {
 public:
  PressureEquilibriumAdaptiveLeafMeshView2D(
      const OrthonormalLegendre2D& reference,
      const AdaptiveLeafGeometry2D& geometry)
      : reference_(&reference), elements_(&geometry.elements()) {
    topology_.numElements = geometry.layout().numElements();
    if (topology_.numElements >
        std::numeric_limits<int>::max() / reference.numNodes()) {
      throw std::overflow_error(
          "Pressure-equilibrium adaptive mesh view is too large.");
    }
    topology_.numGlobalNodes =
        topology_.numElements * reference.numNodes();
    topology_.numFaces = 0;
    topology_.numFacesPerElement = OrthonormalLegendre2D::kNumFaces;
    topology_.numFaceNodes = reference.numFaceNodes();
  }

  int numElements() const noexcept override {
    return topology_.numElements;
  }
  int numGlobalNodes() const noexcept override {
    return topology_.numGlobalNodes;
  }
  int numFaces() const noexcept override { return 0; }
  int numNodesPerElement() const noexcept override {
    return reference_->numNodes();
  }
  int numFaceNodes() const noexcept override {
    return reference_->numFaceNodes();
  }
  int numFacesPerElement() const noexcept override {
    return OrthonormalLegendre2D::kNumFaces;
  }
  const MeshTopology2D& topology() const noexcept override {
    return topology_;
  }
  const Eigen::MatrixXd& x() const noexcept override { return elements_->x; }
  const Eigen::MatrixXd& y() const noexcept override { return elements_->y; }
  const Eigen::MatrixXd& xr() const noexcept override { return elements_->xr; }
  const Eigen::MatrixXd& xs() const noexcept override { return elements_->xs; }
  const Eigen::MatrixXd& yr() const noexcept override { return elements_->yr; }
  const Eigen::MatrixXd& ys() const noexcept override { return elements_->ys; }
  const Eigen::MatrixXd& jacobians() const noexcept override {
    return elements_->jacobian;
  }
  const Eigen::MatrixXd& rx() const noexcept override { return elements_->rx; }
  const Eigen::MatrixXd& sx() const noexcept override { return elements_->sx; }
  const Eigen::MatrixXd& ry() const noexcept override { return elements_->ry; }
  const Eigen::MatrixXd& sy() const noexcept override { return elements_->sy; }
  const Eigen::MatrixXd& faceNodeX() const noexcept override {
    return elements_->faceNodeX;
  }
  const Eigen::MatrixXd& faceNodeY() const noexcept override {
    return elements_->faceNodeY;
  }
  const Eigen::MatrixXd& faceNormalsX() const noexcept override {
    return elements_->faceNormalsX;
  }
  const Eigen::MatrixXd& faceNormalsY() const noexcept override {
    return elements_->faceNormalsY;
  }
  const Eigen::MatrixXd& faceJacobians() const noexcept override {
    return elements_->faceJacobians;
  }
  FaceGeometry2D faceGeometry(int element, int localFace) const override {
    return extractQuadFaceGeometry2D(
        *elements_, element, localFace, reference_->numFaceNodes());
  }

 private:
  const OrthonormalLegendre2D* reference_ = nullptr;
  const ElementGeometryCache2D* elements_ = nullptr;
  MeshTopology2D topology_;
};

const PressureEquilibriumMulticomponentEulerEquation2D& requireEquation(
    const HyperbolicEquation2D& equation, const char* context) {
  const auto* pressureEquilibrium =
      dynamic_cast<const PressureEquilibriumMulticomponentEulerEquation2D*>(
          &equation);
  if (pressureEquilibrium == nullptr) {
    throw std::invalid_argument(
        std::string(context) +
        ": requires PressureEquilibriumMulticomponentEulerEquation2D.");
  }
  return *pressureEquilibrium;
}

Eigen::VectorXd stateAtNode(const Field2D& state, int node, int element) {
  Eigen::VectorXd result(state.numVars());
  for (int variable = 0; variable < state.numVars(); ++variable) {
    result(variable) = state.var(variable)(node, element);
  }
  return result;
}

const char* thetaVolumeFormName(
    PressureEquilibriumThetaVolumeForm2D form) {
  switch (form) {
    case PressureEquilibriumThetaVolumeForm2D::kStandardAdvective:
      return "standard-advective";
    case PressureEquilibriumThetaVolumeForm2D::kFluxDifferencingSplit:
      return "flux-differencing-split";
  }
  throw std::invalid_argument(
      "Unsupported pressure-equilibrium theta volume form.");
}

Eigen::VectorXd pressureEquilibriumSplitFlux(
    const HyperbolicEquation2D& genericEquation,
    const Eigen::VectorXd& leftState,
    const Eigen::VectorXd& rightState, bool xDirection) {
  const auto& equation = requireEquation(
      genericEquation, "PressureEquilibriumSplitVolumeFlux2D");
  if (leftState.size() != equation.numVars() ||
      rightState.size() != equation.numVars()) {
    throw std::invalid_argument(
        "Pressure-equilibrium split volume flux state size mismatch.");
  }

  const double velocityXLeft = equation.velocityX(leftState);
  const double velocityXRight = equation.velocityX(rightState);
  const double velocityYLeft = equation.velocityY(leftState);
  const double velocityYRight = equation.velocityY(rightState);
  const double velocityXMean =
      0.5 * (velocityXLeft + velocityXRight);
  const double velocityYMean =
      0.5 * (velocityYLeft + velocityYRight);
  const double advectingVelocity =
      xDirection ? velocityXMean : velocityYMean;
  const double pressureLeft = equation.pressure(leftState);
  const double pressureRight = equation.pressure(rightState);
  const double pressureMean = 0.5 * (pressureLeft + pressureRight);

  Eigen::VectorXd flux = Eigen::VectorXd::Zero(equation.numVars());
  double totalMassFlux = 0.0;
  for (int component = 0; component < equation.numComponents();
       ++component) {
    const double partialDensityMean =
        0.5 * (equation.partialDensity(leftState, component) +
               equation.partialDensity(rightState, component));
    const double componentFlux =
        partialDensityMean * advectingVelocity;
    flux(equation.partialDensityIndex(component)) = componentFlux;
    totalMassFlux += componentFlux;
  }

  flux(PressureEquilibriumMulticomponentEulerEquation2D::kMomentumXIndex) =
      totalMassFlux * velocityXMean +
      (xDirection ? pressureMean : 0.0);
  flux(PressureEquilibriumMulticomponentEulerEquation2D::kMomentumYIndex) =
      totalMassFlux * velocityYMean +
      (xDirection ? 0.0 : pressureMean);

  const double kineticEnergyProduct =
      0.5 * (velocityXLeft * velocityXRight +
             velocityYLeft * velocityYRight);
  const double internalEnergyDensityMean =
      0.5 * (pressureLeft * equation.theta(leftState) +
             pressureRight * equation.theta(rightState));
  const double normalVelocityLeft =
      xDirection ? velocityXLeft : velocityYLeft;
  const double normalVelocityRight =
      xDirection ? velocityXRight : velocityYRight;
  const double pressureWork =
      0.5 * (pressureLeft * normalVelocityRight +
             pressureRight * normalVelocityLeft);
  flux(PressureEquilibriumMulticomponentEulerEquation2D::kEnergyIndex) =
      totalMassFlux * kineticEnergyProduct +
      internalEnergyDensityMean * advectingVelocity + pressureWork;

  // theta is a nonconservative variable. Its paired volume discretization is
  // added by PressureEquilibriumVolumeIntegral2D.
  flux(equation.thetaIndex()) = 0.0;
  return flux;
}

}  // namespace

Eigen::VectorXd PressureEquilibriumSplitVolumeFlux2D::fluxX(
    const HyperbolicEquation2D& equation,
    const Eigen::VectorXd& leftState,
    const Eigen::VectorXd& rightState) const {
  return pressureEquilibriumSplitFlux(
      equation, leftState, rightState, true);
}

Eigen::VectorXd PressureEquilibriumSplitVolumeFlux2D::fluxY(
    const HyperbolicEquation2D& equation,
    const Eigen::VectorXd& leftState,
    const Eigen::VectorXd& rightState) const {
  return pressureEquilibriumSplitFlux(
      equation, leftState, rightState, false);
}

PressureEquilibriumVolumeIntegral2D::PressureEquilibriumVolumeIntegral2D(
    std::shared_ptr<VolumeIntegral2D> conservativeVolumeIntegral,
    PressureEquilibriumThetaVolumeForm2D thetaVolumeForm)
    : conservativeVolumeIntegral_(
          std::move(conservativeVolumeIntegral)),
      thetaVolumeForm_(thetaVolumeForm) {
  if (!conservativeVolumeIntegral_) {
    throw std::invalid_argument(
        "PressureEquilibriumVolumeIntegral2D requires a non-null wrapped "
        "volume integral.");
  }
}

std::string PressureEquilibriumVolumeIntegral2D::name() const {
  return "PressureEquilibriumVolumeIntegral2D(" +
         conservativeVolumeIntegral().name() + ", theta=" +
         thetaVolumeFormName(thetaVolumeForm_) + ")";
}

void PressureEquilibriumVolumeIntegral2D::blendThetaVolumeRHS(
    const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
    const HyperbolicEquation2D& genericEquation,
    const Field2D& state, const Eigen::VectorXd& lowOrderWeights,
    Field2D& rhs) const {
  const auto& equation = requireEquation(
      genericEquation,
      "PressureEquilibriumVolumeIntegral2D::blendThetaVolumeRHS");
  const int np = reference.numNodes();
  const int numElements = mesh.numElements();
  if (state.numVars() != equation.numVars() ||
      rhs.numVars() != equation.numVars() ||
      state.numNodesPerElement() != np ||
      rhs.numNodesPerElement() != np ||
      state.numElements() != numElements ||
      rhs.numElements() != numElements ||
      (lowOrderWeights.size() != 0 &&
       lowOrderWeights.size() != numElements)) {
    throw std::invalid_argument(
        "Pressure-equilibrium theta volume RHS shape mismatch.");
  }

  Eigen::MatrixXd velocityX(np, numElements);
  Eigen::MatrixXd velocityY(np, numElements);
  for (int element = 0; element < numElements; ++element) {
    for (int node = 0; node < np; ++node) {
      const Eigen::VectorXd conservative =
          stateAtNode(state, node, element);
      velocityX(node, element) = equation.velocityX(conservative);
      velocityY(node, element) = equation.velocityY(conservative);
    }
  }

  const Eigen::MatrixXd& thetaValues = state.var(equation.thetaIndex());
  Eigen::MatrixXd highOrderThetaRhs(np, numElements);
  if (thetaVolumeForm_ ==
      PressureEquilibriumThetaVolumeForm2D::kStandardAdvective) {
    const Eigen::MatrixXd dThetaDr =
        reference.differentiationMatrixR() * thetaValues;
    const Eigen::MatrixXd dThetaDs =
        reference.differentiationMatrixS() * thetaValues;
    const Eigen::ArrayXXd dThetaDx =
        mesh.rx().array() * dThetaDr.array() +
        mesh.sx().array() * dThetaDs.array();
    const Eigen::ArrayXXd dThetaDy =
        mesh.ry().array() * dThetaDr.array() +
        mesh.sy().array() * dThetaDs.array();
    highOrderThetaRhs =
        -(velocityX.array() * dThetaDx +
          velocityY.array() * dThetaDy)
             .matrix();
  } else if (thetaVolumeForm_ ==
             PressureEquilibriumThetaVolumeForm2D::
                 kFluxDifferencingSplit) {
    const Eigen::MatrixXd& dr = reference.differentiationMatrixR();
    const Eigen::MatrixXd& ds = reference.differentiationMatrixS();
    highOrderThetaRhs.setZero();
    for (int element = 0; element < numElements; ++element) {
      for (int leftNode = 0; leftNode < np; ++leftNode) {
        double contravariantProduct = 0.0;
        const Eigen::Vector2d rMetricLeft(
            mesh.ys()(leftNode, element),
            -mesh.xs()(leftNode, element));
        const Eigen::Vector2d sMetricLeft(
            -mesh.yr()(leftNode, element),
            mesh.xr()(leftNode, element));
        for (int rightNode = 0; rightNode < np; ++rightNode) {
          const double drValue = dr(leftNode, rightNode);
          const double dsValue = ds(leftNode, rightNode);
          if (drValue == 0.0 && dsValue == 0.0) {
            continue;
          }
          const Eigen::Vector2d rMetricRight(
              mesh.ys()(rightNode, element),
              -mesh.xs()(rightNode, element));
          const Eigen::Vector2d sMetricRight(
              -mesh.yr()(rightNode, element),
              mesh.xr()(rightNode, element));
          const Eigen::Vector2d velocityMean(
              0.5 * (velocityX(leftNode, element) +
                     velocityX(rightNode, element)),
              0.5 * (velocityY(leftNode, element) +
                     velocityY(rightNode, element)));
          const double thetaJump =
              thetaValues(rightNode, element) -
              thetaValues(leftNode, element);
          const double rAdvectingSpeed =
              velocityMean.dot(0.5 * (rMetricLeft + rMetricRight));
          const double sAdvectingSpeed =
              velocityMean.dot(0.5 * (sMetricLeft + sMetricRight));
          contravariantProduct +=
              (drValue * rAdvectingSpeed +
               dsValue * sAdvectingSpeed) *
              thetaJump;
        }
        const double jacobian = mesh.jacobians()(leftNode, element);
        if (!(jacobian > 0.0) || !std::isfinite(jacobian)) {
          throw std::invalid_argument(
              "Pressure-equilibrium theta split form requires positive "
              "finite Jacobians.");
        }
        highOrderThetaRhs(leftNode, element) =
            -contravariantProduct / jacobian;
      }
    }
  } else {
    throw std::invalid_argument(
        "Unsupported pressure-equilibrium theta volume form.");
  }
  if (lowOrderWeights.size() == 0) {
    rhs.var(equation.thetaIndex()) = highOrderThetaRhs;
    return;
  }
  for (int element = 0; element < numElements; ++element) {
    const double lowOrderWeight = lowOrderWeights(element);
    if (!std::isfinite(lowOrderWeight) || lowOrderWeight < 0.0 ||
        lowOrderWeight > 1.0) {
      throw std::runtime_error(
          "Pressure-equilibrium volume integral received invalid HG alpha.");
    }
    rhs.var(equation.thetaIndex()).col(element) +=
        (1.0 - lowOrderWeight) * highOrderThetaRhs.col(element);
  }
}

Field2D PressureEquilibriumVolumeIntegral2D::computeVolumeRHS(
    const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
    const HyperbolicEquation2D& equation, const Field2D& state) const {
  Field2D rhs = conservativeVolumeIntegral().computeVolumeRHS(
      reference, mesh, equation, state);
  Eigen::VectorXd alpha;
  if (const auto* hg =
          dynamic_cast<const VolumeIntegralShockCapturingHG2D*>(
              &conservativeVolumeIntegral())) {
    alpha = hg->indicator().computeAlpha(reference, mesh, equation, state);
  }
  blendThetaVolumeRHS(reference, mesh, equation, state, alpha, rhs);
  return rhs;
}

Field2D PressureEquilibriumVolumeIntegral2D::computeAdaptiveVolumeRHS(
    const OrthonormalLegendre2D& reference,
    const AdaptiveLeafGeometry2D& geometry,
    const QuadForestConnectivity2D& connectivity,
    const HyperbolicEquation2D& equation,
    const Field2D& state) const {
  Field2D rhs = conservativeVolumeIntegral().computeAdaptiveVolumeRHS(
      reference, geometry, connectivity, equation, state);
  const PressureEquilibriumAdaptiveLeafMeshView2D mesh(
      reference, geometry);
  Eigen::VectorXd alpha;
  if (const auto* hg =
          dynamic_cast<const VolumeIntegralShockCapturingHG2D*>(
              &conservativeVolumeIntegral())) {
    alpha = hg->indicator().computeAlphaAdaptive(
        reference, geometry.layout(), connectivity, equation, state);
  }
  blendThetaVolumeRHS(reference, mesh, equation, state, alpha, rhs);
  return rhs;
}

Field2D
PressureEquilibriumVolumeIntegral2D::computeDistributedAdaptiveVolumeRHS(
    const OrthonormalLegendre2D& reference, const Mesh2D& localMesh,
    const QuadForestConnectivity2D& localConnectivity,
    const HyperbolicEquation2D& equation, const Field2D& localState,
    const DistributedLeafDirectory2D& directory,
    const AdaptiveMPITraceExchangeCache2D& traceExchange) const {
  Field2D rhs =
      conservativeVolumeIntegral().computeDistributedAdaptiveVolumeRHS(
          reference, localMesh, localConnectivity, equation, localState,
          directory, traceExchange);
  Eigen::VectorXd alpha;
  if (const auto* hg =
          dynamic_cast<const VolumeIntegralShockCapturingHG2D*>(
              &conservativeVolumeIntegral())) {
    alpha = hg->indicator().computeAlphaDistributedAdaptive(
        reference, localConnectivity, equation, localState, directory,
        traceExchange);
  }
  blendThetaVolumeRHS(
      reference, localMesh, equation, localState, alpha, rhs);
  return rhs;
}

Field2D
PressureEquilibriumVolumeIntegral2D::computeVolumeRHSWithMPIInterfaceFaces(
    const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
    const HyperbolicEquation2D& equation, const Field2D& state,
    const StaticLocalMesh2D& localMesh, MPI_Comm communicator) const {
  const MPIInterfaceExchangeCache2D exchangeCache(
      localMesh, reference, communicator);
  return computeVolumeRHSWithMPIInterfaceFaces(
      reference, mesh, equation, state, localMesh, exchangeCache);
}

Field2D
PressureEquilibriumVolumeIntegral2D::computeVolumeRHSWithMPIInterfaceFaces(
    const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
    const HyperbolicEquation2D& equation, const Field2D& state,
    const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  Field2D rhs =
      conservativeVolumeIntegral().computeVolumeRHSWithMPIInterfaceFaces(
          reference, mesh, equation, state, localMesh, exchangeCache);
  Eigen::VectorXd alpha;
  if (const auto* hg =
          dynamic_cast<const VolumeIntegralShockCapturingHG2D*>(
              &conservativeVolumeIntegral())) {
    alpha = hg->indicator().computeAlphaWithMPIInterfaceFaces(
        reference, mesh, equation, state, localMesh, exchangeCache);
  }
  blendThetaVolumeRHS(reference, mesh, equation, state, alpha, rhs);
  return rhs;
}

}  // namespace dgsem
