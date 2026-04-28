#include "dgsem/operators/1d/spatial_operator_1d.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace dgsem {

namespace {

std::shared_ptr<HyperbolicBoundaryCondition1D> makeLegacyHyperbolicBoundary(
    const BoundaryCondition1D& boundary) {
  if (boundary.isPeriodic()) {
    return std::make_shared<PeriodicHyperbolicBoundary1D>();
  }
  if (boundary.isDirichlet()) {
    return std::make_shared<DirichletHyperbolicBoundary1D>(boundary.leftValue(),
                                                           boundary.rightValue());
  }

  throw std::invalid_argument(
      "Legacy hyperbolic BoundaryCondition1D adapter supports only Periodic "
      "and Dirichlet boundaries.");
}

}  // namespace

BoundaryCondition1D::BoundaryCondition1D(BoundaryType1D type,
                                         Eigen::VectorXd leftValue,
                                         Eigen::VectorXd rightValue,
                                         Eigen::VectorXd leftAlpha,
                                         Eigen::VectorXd rightAlpha,
                                         Eigen::VectorXd leftBeta,
                                         Eigen::VectorXd rightBeta)
    : type_(type),
      leftValue_(std::move(leftValue)),
      rightValue_(std::move(rightValue)),
      leftAlpha_(std::move(leftAlpha)),
      rightAlpha_(std::move(rightAlpha)),
      leftBeta_(std::move(leftBeta)),
      rightBeta_(std::move(rightBeta)) {}

BoundaryCondition1D BoundaryCondition1D::Periodic() {
  return BoundaryCondition1D(BoundaryType1D::Periodic, Eigen::VectorXd(),
                             Eigen::VectorXd(), Eigen::VectorXd(),
                             Eigen::VectorXd(), Eigen::VectorXd(),
                             Eigen::VectorXd());
}

BoundaryCondition1D BoundaryCondition1D::Dirichlet(Eigen::VectorXd leftValue,
                                                    Eigen::VectorXd rightValue) {
  return BoundaryCondition1D(BoundaryType1D::Dirichlet, std::move(leftValue),
                             std::move(rightValue), Eigen::VectorXd(),
                             Eigen::VectorXd(), Eigen::VectorXd(),
                             Eigen::VectorXd());
}

BoundaryCondition1D BoundaryCondition1D::Neumann(Eigen::VectorXd leftValue,
                                                  Eigen::VectorXd rightValue) {
  return BoundaryCondition1D(BoundaryType1D::Neumann, std::move(leftValue),
                             std::move(rightValue), Eigen::VectorXd(),
                             Eigen::VectorXd(), Eigen::VectorXd(),
                             Eigen::VectorXd());
}

BoundaryCondition1D BoundaryCondition1D::Robin(Eigen::VectorXd leftAlpha,
                                                Eigen::VectorXd leftBeta,
                                                Eigen::VectorXd leftValue,
                                                Eigen::VectorXd rightAlpha,
                                                Eigen::VectorXd rightBeta,
                                                Eigen::VectorXd rightValue) {
  return BoundaryCondition1D(
      BoundaryType1D::Robin, std::move(leftValue), std::move(rightValue),
      std::move(leftAlpha), std::move(rightAlpha), std::move(leftBeta),
      std::move(rightBeta));
}

void BoundaryCondition1D::validateForNumVars(int numVars) const {
  if (isPeriodic()) {
    return;
  }
  if (leftValue_.size() != numVars || rightValue_.size() != numVars) {
    throw std::invalid_argument(
        "Boundary value size must match equation numVars.");
  }

  if (!isRobin()) {
    return;
  }

  if (leftAlpha_.size() != numVars || rightAlpha_.size() != numVars ||
      leftBeta_.size() != numVars || rightBeta_.size() != numVars) {
    throw std::invalid_argument(
        "Robin boundary coefficient size must match equation numVars.");
  }

  if ((leftBeta_.array() == 0.0).any() || (rightBeta_.array() == 0.0).any()) {
    throw std::invalid_argument(
        "Robin boundary requires nonzero beta coefficients.");
  }
}

DGSpatialOperator1D::DGSpatialOperator1D(
    OrthonormalLegendre1D reference, std::shared_ptr<Mesh1D> mesh,
    std::shared_ptr<HyperbolicEquation1D> hyperbolicEquation,
    std::shared_ptr<HyperbolicNumericalFlux1D> hyperbolicNumericalFlux,
    std::shared_ptr<HyperbolicBoundaryCondition1D> hyperbolicBoundary)
    : reference_(std::move(reference)),
      mesh_(std::move(mesh)),
      hyperbolicEquation_(std::move(hyperbolicEquation)),
      hyperbolicNumericalFlux_(std::move(hyperbolicNumericalFlux)),
      hyperbolicBoundary_(std::move(hyperbolicBoundary)),
      parabolicEquation_(nullptr),
      parabolicBoundary_(BoundaryCondition1D::Periodic()) {
  if (!mesh_) {
    throw std::invalid_argument("DGSpatialOperator1D requires a non-null mesh.");
  }
  if (!hyperbolicEquation_) {
    throw std::invalid_argument(
        "DGSpatialOperator1D requires a non-null hyperbolic equation.");
  }
  if (!hyperbolicNumericalFlux_) {
    throw std::invalid_argument(
        "DGSpatialOperator1D requires a non-null hyperbolic numerical flux.");
  }
  if (!hyperbolicBoundary_) {
    throw std::invalid_argument(
        "DGSpatialOperator1D requires a non-null hyperbolic boundary.");
  }

  hyperbolicBoundary_->validateForEquation(*hyperbolicEquation_);
}

DGSpatialOperator1D::DGSpatialOperator1D(
    OrthonormalLegendre1D reference, std::shared_ptr<Mesh1D> mesh,
    std::shared_ptr<HyperbolicEquation1D> hyperbolicEquation,
    BoundaryCondition1D boundary)
    : DGSpatialOperator1D(std::move(reference), std::move(mesh),
                          std::move(hyperbolicEquation),
                          std::make_shared<RusanovFlux1D>(),
                          makeLegacyHyperbolicBoundary(boundary)) {
}

DGSpatialOperator1D::DGSpatialOperator1D(
    OrthonormalLegendre1D reference, std::shared_ptr<Mesh1D> mesh,
    std::shared_ptr<ParabolicEquation1D> parabolicEquation,
    BoundaryCondition1D boundary)
    : reference_(std::move(reference)),
      mesh_(std::move(mesh)),
      hyperbolicEquation_(nullptr),
      hyperbolicNumericalFlux_(nullptr),
      hyperbolicBoundary_(nullptr),
      parabolicEquation_(std::move(parabolicEquation)),
      parabolicBoundary_(std::move(boundary)) {
  if (!mesh_) {
    throw std::invalid_argument("DGSpatialOperator1D requires a non-null mesh.");
  }
  if (!parabolicEquation_) {
    throw std::invalid_argument(
        "DGSpatialOperator1D requires a non-null parabolic equation.");
  }

  parabolicBoundary_.validateForNumVars(activeNumVariables());
}

int DGSpatialOperator1D::activeNumVariables() const noexcept {
  return hyperbolicEquation_ ? hyperbolicEquation_->numVars()
                             : parabolicEquation_->numVars();
}

const HyperbolicEquation1D& DGSpatialOperator1D::hyperbolicEquation() const {
  if (!hyperbolicEquation_) {
    throw std::logic_error(
        "DGSpatialOperator1D does not currently hold a hyperbolic equation.");
  }
  return *hyperbolicEquation_;
}

const HyperbolicNumericalFlux1D& DGSpatialOperator1D::hyperbolicNumericalFlux() const {
  if (!hyperbolicNumericalFlux_) {
    throw std::logic_error(
        "DGSpatialOperator1D does not currently hold a hyperbolic numerical flux.");
  }
  return *hyperbolicNumericalFlux_;
}

const HyperbolicBoundaryCondition1D& DGSpatialOperator1D::hyperbolicBoundary() const {
  if (!hyperbolicBoundary_) {
    throw std::logic_error(
        "DGSpatialOperator1D does not currently hold a hyperbolic boundary.");
  }
  return *hyperbolicBoundary_;
}

const ParabolicEquation1D& DGSpatialOperator1D::parabolicEquation() const {
  if (!parabolicEquation_) {
    throw std::logic_error(
        "DGSpatialOperator1D does not currently hold a parabolic equation.");
  }
  return *parabolicEquation_;
}

Eigen::MatrixXd DGSpatialOperator1D::physicalNodes() const {
  return mesh_->physicalNodes(reference_.nodes());
}

Field1D DGSpatialOperator1D::sample(
    const std::function<Eigen::VectorXd(double)>& initializer) const {
  const int nv = numVariables();
  const int np = numNodesPerElement();
  const int K = numElements();

  Field1D U(nv, np, K);
  const Eigen::MatrixXd X = physicalNodes();

  for (int e = 0; e < K; ++e) {
    for (int i = 0; i < np; ++i) {
      const Eigen::VectorXd state = initializer(X(i, e));
      if (state.size() != nv) {
        throw std::invalid_argument("Initializer state size mismatch with numVariables().");
      }
      for (int v = 0; v < nv; ++v) {
        U.var(v)(i, e) = state(v);
      }
    }
  }

  return U;
}

Field1D DGSpatialOperator1D::sampleScalar(
    const std::function<double(double)>& initializer) const {
  if (numVariables() != 1) {
    throw std::logic_error("sampleScalar can only be used for scalar equations.");
  }
  return sample([&](double x) {
    Eigen::VectorXd state(1);
    state(0) = initializer(x);
    return state;
  });
}

double DGSpatialOperator1D::estimateHyperbolicDt(const Field1D& state,
                                                 double cfl) const {
  if (!hyperbolicEquation_) {
    throw std::logic_error(
        "estimateHyperbolicDt requires a hyperbolic equation.");
  }
  if (cfl <= 0.0) {
    throw std::invalid_argument("estimateHyperbolicDt requires cfl > 0.");
  }

  validateField(state);

  const double hMin = mesh_->elementSizes().minCoeff();
  double lambdaMax = 0.0;
  for (int e = 0; e < numElements(); ++e) {
    for (int i = 0; i < numNodesPerElement(); ++i) {
      const Eigen::VectorXd localState = stateAtVolumeNode(state, i, e);
      lambdaMax = std::max(
          lambdaMax, hyperbolicEquation_->maxWaveSpeed(localState, localState));
    }
  }

  if (lambdaMax == 0.0) {
    return std::numeric_limits<double>::infinity();
  }

  const double modeScale = static_cast<double>(2 * reference_.degree() + 1);
  return cfl * hMin / (lambdaMax * modeScale);
}

double DGSpatialOperator1D::estimateParabolicDt(const Field1D& state,
                                                double cfl) const {
  if (!parabolicEquation_) {
    throw std::logic_error(
        "estimateParabolicDt requires a parabolic equation.");
  }
  if (cfl <= 0.0) {
    throw std::invalid_argument("estimateParabolicDt requires cfl > 0.");
  }

  validateField(state);

  const double hMin = mesh_->elementSizes().minCoeff();
  double nuMax = 0.0;
  for (int e = 0; e < numElements(); ++e) {
    for (int i = 0; i < numNodesPerElement(); ++i) {
      const Eigen::VectorXd stateAtPoint = stateAtVolumeNode(state, i, e);
      nuMax = std::max(nuMax, parabolicEquation_->maxDiffusivity(stateAtPoint));
    }
  }

  if (nuMax == 0.0) {
    return std::numeric_limits<double>::infinity();
  }

  const double modeScale = static_cast<double>(2 * reference_.degree() + 1);
  return cfl * hMin * hMin / (nuMax * modeScale * modeScale);
}

void DGSpatialOperator1D::validateField(const Field1D& U) const {
  if (U.numVars() != numVariables() || U.numNodesPerElement() != numNodesPerElement() ||
      U.numElements() != numElements()) {
    throw std::invalid_argument(
        "Field shape mismatch: expected [numVars, Np, K] from operator config.");
  }
}

HyperbolicFaceGeometry1D DGSpatialOperator1D::boundaryFaceGeometry(
    HyperbolicBoundarySide1D side) const {
  HyperbolicFaceGeometry1D faceGeometry;
  faceGeometry.side = side;
  if (side == HyperbolicBoundarySide1D::Left) {
    faceGeometry.outwardNormal = -1.0;
    faceGeometry.coordinate = mesh_->edges()(0);
  } else {
    faceGeometry.outwardNormal = 1.0;
    faceGeometry.coordinate = mesh_->edges()(mesh_->edges().size() - 1);
  }
  return faceGeometry;
}

Eigen::VectorXd DGSpatialOperator1D::stateAtVolumeNode(const Field1D& U, int node,
                                                       int element) const {
  Eigen::VectorXd state(numVariables());
  for (int v = 0; v < numVariables(); ++v) {
    state(v) = U.var(v)(node, element);
  }
  return state;
}

Eigen::VectorXd DGSpatialOperator1D::flattenField(const Field1D& U) const {
  validateField(U);

  Eigen::VectorXd values(numVariables() * numNodesPerElement() * numElements());
  int idx = 0;
  for (int v = 0; v < numVariables(); ++v) {
    for (int e = 0; e < numElements(); ++e) {
      for (int i = 0; i < numNodesPerElement(); ++i) {
        values(idx++) = U.var(v)(i, e);
      }
    }
  }

  return values;
}

Field1D DGSpatialOperator1D::unflattenField(const Eigen::VectorXd& values) const {
  const int expectedSize = numVariables() * numNodesPerElement() * numElements();
  if (values.size() != expectedSize) {
    throw std::invalid_argument(
        "unflattenField: vector size does not match operator degrees of freedom.");
  }

  Field1D U(numVariables(), numNodesPerElement(), numElements());
  int idx = 0;
  for (int v = 0; v < numVariables(); ++v) {
    for (int e = 0; e < numElements(); ++e) {
      for (int i = 0; i < numNodesPerElement(); ++i) {
        U.var(v)(i, e) = values(idx++);
      }
    }
  }

  return U;
}

Field1D DGSpatialOperator1D::computeHyperbolicRHS(const Field1D& U) const {
  if (!hyperbolicEquation_) {
    throw std::logic_error(
        "computeHyperbolicRHS is only available for hyperbolic equations.");
  }

  validateField(U);

  const int nv = numVariables();
  const int np = numNodesPerElement();
  const int K = numElements();

  const Eigen::MatrixXd& D = reference_.differentiationMatrix();
  const Eigen::MatrixXd& LIFT = reference_.liftMatrix();
  const Eigen::RowVectorXd rxRow = mesh_->rx().transpose();

  Field1D fluxField(nv, np, K);
  for (int e = 0; e < K; ++e) {
    for (int i = 0; i < np; ++i) {
      const Eigen::VectorXd state = stateAtVolumeNode(U, i, e);
      const Eigen::VectorXd flux = hyperbolicEquation_->flux(state);
      for (int v = 0; v < nv; ++v) {
        fluxField.var(v)(i, e) = flux(v);
      }
    }
  }

  Field1D rhs(nv, np, K);
  for (int v = 0; v < nv; ++v) {
    rhs.var(v) = -(D * fluxField.var(v));
    rhs.var(v).array().rowwise() *= rxRow.array();
  }

  Eigen::MatrixXd fL(nv, K);
  Eigen::MatrixXd fR(nv, K);
  Eigen::MatrixXd fHatL = Eigen::MatrixXd::Zero(nv, K);
  Eigen::MatrixXd fHatR = Eigen::MatrixXd::Zero(nv, K);
  const HyperbolicEquation1D& equation = hyperbolicEquation();
  const HyperbolicNumericalFlux1D& numericalFlux = hyperbolicNumericalFlux();
  const HyperbolicBoundaryCondition1D& boundary = hyperbolicBoundary();

  for (int e = 0; e < K; ++e) {
    const Eigen::VectorXd uL = stateAtVolumeNode(U, 0, e);
    const Eigen::VectorXd uR = stateAtVolumeNode(U, np - 1, e);

    fL.col(e) = equation.normalFlux(uL, -1.0);
    fR.col(e) = equation.normalFlux(uR, 1.0);
  }

  if (boundary.isPeriodic()) {
    for (int e = 0; e < K; ++e) {
      const int ePlus = (e + 1) % K;
      const Eigen::VectorXd uMinus = stateAtVolumeNode(U, np - 1, e);
      const Eigen::VectorXd uPlus = stateAtVolumeNode(U, 0, ePlus);
      const Eigen::VectorXd fHatRight =
          numericalFlux.evaluate(equation, uMinus, uPlus, 1.0);
      const Eigen::VectorXd fHatLeft =
          numericalFlux.evaluate(equation, uPlus, uMinus, -1.0);

      fHatR.col(e) = fHatRight;
      fHatL.col(ePlus) = fHatLeft;
    }
  } else {
    for (int e = 0; e < K - 1; ++e) {
      const int ePlus = e + 1;
      const Eigen::VectorXd uMinus = stateAtVolumeNode(U, np - 1, e);
      const Eigen::VectorXd uPlus = stateAtVolumeNode(U, 0, ePlus);
      const Eigen::VectorXd fHatRight =
          numericalFlux.evaluate(equation, uMinus, uPlus, 1.0);
      const Eigen::VectorXd fHatLeft =
          numericalFlux.evaluate(equation, uPlus, uMinus, -1.0);

      fHatR.col(e) = fHatRight;
      fHatL.col(ePlus) = fHatLeft;
    }

    const Eigen::VectorXd uLeftInterior = stateAtVolumeNode(U, 0, 0);
    const Eigen::VectorXd uRightInterior = stateAtVolumeNode(U, np - 1, K - 1);
    const HyperbolicFaceGeometry1D leftFace = boundaryFaceGeometry(HyperbolicBoundarySide1D::Left);
    const HyperbolicFaceGeometry1D rightFace =
        boundaryFaceGeometry(HyperbolicBoundarySide1D::Right);
    const Eigen::VectorXd uLeftExterior =
        boundary.exteriorState(equation, leftFace, uLeftInterior);
    const Eigen::VectorXd uRightExterior =
        boundary.exteriorState(equation, rightFace, uRightInterior);

    fHatL.col(0) =
        numericalFlux.evaluate(equation, uLeftInterior, uLeftExterior, leftFace.outwardNormal);
    fHatR.col(K - 1) = numericalFlux.evaluate(
        equation, uRightInterior, uRightExterior, rightFace.outwardNormal);
  }

  for (int v = 0; v < nv; ++v) {
    Eigen::MatrixXd G(2, K);
    G.row(0) = fHatL.row(v) - fL.row(v);
    G.row(1) = fHatR.row(v) - fR.row(v);

    Eigen::MatrixXd correction = LIFT * G;
    correction.array().rowwise() *= rxRow.array();

    rhs.var(v) -= correction;
  }

  return rhs;
}

Field1D DGSpatialOperator1D::computeParabolicRHS(const Field1D& U) const {
  if (!parabolicEquation_) {
    throw std::logic_error(
        "computeParabolicRHS requires a parabolic equation.");
  }

  validateField(U);

  const int nv = numVariables();
  const int np = numNodesPerElement();
  const int K = numElements();

  const Eigen::MatrixXd& D = reference_.differentiationMatrix();
  const Eigen::MatrixXd& LIFT = reference_.liftMatrix();
  const Eigen::RowVectorXd rxRow = mesh_->rx().transpose();

  Eigen::MatrixXd uFaceDeltaL = Eigen::MatrixXd::Zero(nv, K);
  Eigen::MatrixXd uFaceDeltaR = Eigen::MatrixXd::Zero(nv, K);

  if (parabolicBoundary_.isPeriodic()) {
    for (int e = 0; e < K; ++e) {
      const int ePlus = (e + 1) % K;
      const Eigen::VectorXd uMinus = stateAtVolumeNode(U, np - 1, e);
      const Eigen::VectorXd uPlus = stateAtVolumeNode(U, 0, ePlus);
      const Eigen::VectorXd uHat = 0.5 * (uMinus + uPlus);

      uFaceDeltaR.col(e) = uHat - uMinus;
      uFaceDeltaL.col(ePlus) = uPlus - uHat;
    }
  } else {
    for (int e = 0; e < K - 1; ++e) {
      const int ePlus = e + 1;
      const Eigen::VectorXd uMinus = stateAtVolumeNode(U, np - 1, e);
      const Eigen::VectorXd uPlus = stateAtVolumeNode(U, 0, ePlus);
      const Eigen::VectorXd uHat = 0.5 * (uMinus + uPlus);

      uFaceDeltaR.col(e) = uHat - uMinus;
      uFaceDeltaL.col(ePlus) = uPlus - uHat;
    }

    if (parabolicBoundary_.isDirichlet()) {
      uFaceDeltaL.col(0) = stateAtVolumeNode(U, 0, 0) - parabolicBoundary_.leftValue();
      uFaceDeltaR.col(K - 1) =
          parabolicBoundary_.rightValue() - stateAtVolumeNode(U, np - 1, K - 1);
    } else if (!parabolicBoundary_.isNeumann() && !parabolicBoundary_.isRobin()) {
      throw std::logic_error(
          "computeParabolicRHS encountered an unsupported boundary condition.");
    }
  }

  Field1D gradient(nv, np, K);
  for (int v = 0; v < nv; ++v) {
    gradient.var(v) = D * U.var(v);
    gradient.var(v).array().rowwise() *= rxRow.array();

    Eigen::MatrixXd G(2, K);
    G.row(0) = uFaceDeltaL.row(v);
    G.row(1) = uFaceDeltaR.row(v);

    Eigen::MatrixXd correction = LIFT * G;
    correction.array().rowwise() *= rxRow.array();
    gradient.var(v) += correction;
  }

  Field1D diffusiveFluxField(nv, np, K);
  for (int e = 0; e < K; ++e) {
    for (int i = 0; i < np; ++i) {
      const Eigen::VectorXd state = stateAtVolumeNode(U, i, e);
      const Eigen::VectorXd gradState = stateAtVolumeNode(gradient, i, e);
      const Eigen::VectorXd flux = parabolicEquation_->diffusiveFlux(state, gradState);
      if (flux.size() != nv) {
        throw std::logic_error(
            "Parabolic equation returned a diffusive flux with mismatched size.");
      }
      for (int v = 0; v < nv; ++v) {
        diffusiveFluxField.var(v)(i, e) = flux(v);
      }
    }
  }

  Eigen::MatrixXd qL(nv, K);
  Eigen::MatrixXd qR(nv, K);
  for (int e = 0; e < K; ++e) {
    qL.col(e) = stateAtVolumeNode(diffusiveFluxField, 0, e);
    qR.col(e) = stateAtVolumeNode(diffusiveFluxField, np - 1, e);
  }

  Eigen::MatrixXd liftFaceL(nv, K);
  Eigen::MatrixXd liftFaceR(nv, K);
  for (int e = 0; e < K; ++e) {
    const double rx = mesh_->rx()(e);
    for (int v = 0; v < nv; ++v) {
      liftFaceL(v, e) = rx * LIFT(0, 0) * uFaceDeltaL(v, e);
      liftFaceR(v, e) = rx * LIFT(np - 1, 1) * uFaceDeltaR(v, e);
    }
  }

  const double eta = std::max(1.0, static_cast<double>(reference_.degree() + 1));
  Eigen::MatrixXd qHatL = Eigen::MatrixXd::Zero(nv, K);
  Eigen::MatrixXd qHatR = Eigen::MatrixXd::Zero(nv, K);

  if (parabolicBoundary_.isPeriodic()) {
    for (int e = 0; e < K; ++e) {
      const int ePlus = (e + 1) % K;
      const Eigen::VectorXd uMinus = stateAtVolumeNode(U, np - 1, e);
      const Eigen::VectorXd uPlus = stateAtVolumeNode(U, 0, ePlus);
      const double kappa =
          std::max(parabolicEquation_->maxDiffusivity(uMinus),
                   parabolicEquation_->maxDiffusivity(uPlus));

      const Eigen::VectorXd qHat =
          0.5 * (qR.col(e) + qL.col(ePlus)) -
          0.5 * eta * kappa * (liftFaceR.col(e) + liftFaceL.col(ePlus));

      qHatR.col(e) = qHat;
      qHatL.col(ePlus) = qHat;
    }
  } else {
    for (int e = 0; e < K - 1; ++e) {
      const int ePlus = e + 1;
      const Eigen::VectorXd uMinus = stateAtVolumeNode(U, np - 1, e);
      const Eigen::VectorXd uPlus = stateAtVolumeNode(U, 0, ePlus);
      const double kappa =
          std::max(parabolicEquation_->maxDiffusivity(uMinus),
                   parabolicEquation_->maxDiffusivity(uPlus));

      const Eigen::VectorXd qHat =
          0.5 * (qR.col(e) + qL.col(ePlus)) -
          0.5 * eta * kappa * (liftFaceR.col(e) + liftFaceL.col(ePlus));

      qHatR.col(e) = qHat;
      qHatL.col(ePlus) = qHat;
    }

    const Eigen::VectorXd uLeft = stateAtVolumeNode(U, 0, 0);
    const Eigen::VectorXd uRight = stateAtVolumeNode(U, np - 1, K - 1);

    if (parabolicBoundary_.isDirichlet()) {
      const double kappaLeft = parabolicEquation_->maxDiffusivity(uLeft);
      const double kappaRight = parabolicEquation_->maxDiffusivity(uRight);

      qHatL.col(0) = qL.col(0) - eta * kappaLeft * liftFaceL.col(0);
      qHatR.col(K - 1) = qR.col(K - 1) - eta * kappaRight * liftFaceR.col(K - 1);
    } else if (parabolicBoundary_.isNeumann()) {
      qHatL.col(0) = parabolicBoundary_.leftValue();
      qHatR.col(K - 1) = parabolicBoundary_.rightValue();
    } else if (parabolicBoundary_.isRobin()) {
      qHatL.col(0) = (parabolicBoundary_.leftValue() -
                      parabolicBoundary_.leftAlpha().cwiseProduct(uLeft))
                         .cwiseQuotient(parabolicBoundary_.leftBeta());
      qHatR.col(K - 1) = (parabolicBoundary_.rightValue() -
                          parabolicBoundary_.rightAlpha().cwiseProduct(uRight))
                             .cwiseQuotient(parabolicBoundary_.rightBeta());
    } else {
      throw std::logic_error(
          "computeParabolicRHS encountered an unsupported boundary condition.");
    }
  }

  Field1D rhs(nv, np, K);
  for (int v = 0; v < nv; ++v) {
    rhs.var(v) = -(D * diffusiveFluxField.var(v));
    rhs.var(v).array().rowwise() *= rxRow.array();

    Eigen::MatrixXd G(2, K);
    G.row(0) = qL.row(v) - qHatL.row(v);
    G.row(1) = qHatR.row(v) - qR.row(v);

    Eigen::MatrixXd correction = LIFT * G;
    correction.array().rowwise() *= rxRow.array();
    rhs.var(v) -= correction;
  }

  return rhs;
}

Field1D DGSpatialOperator1D::solveParabolicImplicitSystem(const Field1D& rhs,
                                                          double dt) const {
  if (!parabolicEquation_) {
    throw std::logic_error(
        "solveParabolicImplicitSystem requires a parabolic equation.");
  }
  if (dt <= 0.0) {
    throw std::invalid_argument(
        "solveParabolicImplicitSystem requires dt > 0.");
  }

  validateField(rhs);

  if (dynamic_cast<const HeatConductionEquation1D*>(&parabolicEquation()) == nullptr) {
    throw std::logic_error(
        "solveParabolicImplicitSystem currently supports HeatConductionEquation1D only.");
  }

  const int systemSize = numVariables() * numNodesPerElement() * numElements();
  Field1D zeroState(numVariables(), numNodesPerElement(), numElements());
  zeroState.setZero();

  const Eigen::VectorXd affineOffset =
      flattenField(computeParabolicRHS(zeroState));

  Eigen::MatrixXd linearOperator(systemSize, systemSize);
  for (int col = 0; col < systemSize; ++col) {
    Eigen::VectorXd basisVector = Eigen::VectorXd::Zero(systemSize);
    basisVector(col) = 1.0;

    const Field1D basisState = unflattenField(basisVector);
    linearOperator.col(col) =
        flattenField(computeParabolicRHS(basisState)) - affineOffset;
  }

  Eigen::MatrixXd systemMatrix =
      Eigen::MatrixXd::Identity(systemSize, systemSize) - dt * linearOperator;
  const Eigen::VectorXd rhsVector = flattenField(rhs) + dt * affineOffset;

  const Eigen::VectorXd solution =
      systemMatrix.colPivHouseholderQr().solve(rhsVector);
  if (!solution.allFinite()) {
    throw std::runtime_error(
        "solveParabolicImplicitSystem failed to compute a finite solution.");
  }

  return unflattenField(solution);
}

}  // namespace dgsem
