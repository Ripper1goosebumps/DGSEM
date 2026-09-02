#include "dgsem/operators/2d/adaptive_spatial_operator_2d.hpp"

#include "dgsem/core/2d/quad/quad_geometry_2d.hpp"
#include "dgsem/equations/2d/euler_2d.hpp"
#include "dgsem/equations/2d/multicomponent_euler_2d.hpp"
#include "dgsem/equations/2d/nonconservative_equation_2d.hpp"
#include "dgsem/equations/2d/pressure_equilibrium_multicomponent_euler_2d.hpp"
#include "dgsem/limiters/2d/hyperbolic_limiters_2d.hpp"
#include "dgsem/limiters/2d/multicomponent_euler_positivity_2d.hpp"
#include "dgsem/limiters/2d/pressure_equilibrium_positivity_2d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dgsem {
namespace {

Eigen::VectorXd stateAtNode(const AdaptiveField2D& field, int node,
                            int element) {
  Eigen::VectorXd state(field.numVars());
  for (int variable = 0; variable < field.numVars(); ++variable) {
    state(variable) = field.var(variable)(node, element);
  }
  return state;
}

void validateFluxSize(const Eigen::VectorXd& flux, int numVariables,
                      const char* context) {
  if (flux.size() != numVariables) {
    throw std::logic_error(std::string(context) +
                           " flux size does not match the equation.");
  }
}

Eigen::VectorXd stateAtNode(const Field2D& field, int node, int element) {
  Eigen::VectorXd state(field.numVars());
  for (int variable = 0; variable < field.numVars(); ++variable) {
    state(variable) = field.var(variable)(node, element);
  }
  return state;
}

Eigen::MatrixXd extractOwnedColumns(
    const Eigen::MatrixXd& globalValues,
    const DistributedLeafDirectory2D& directory) {
  if (globalValues.cols() != directory.numGlobalLeaves()) {
    throw std::invalid_argument(
        "Distributed adaptive geometry global column count mismatch.");
  }
  Eigen::MatrixXd localValues(globalValues.rows(),
                              directory.numLocalLeaves());
  for (const DistributedLeafRecord2D& leaf : directory.localRecords()) {
    localValues.col(leaf.ownerLocalIndex) =
        globalValues.col(leaf.globalLeafIndex);
  }
  return localValues;
}

ElementGeometryCache2D extractOwnedGeometry(
    const AdaptiveLeafGeometry2D& globalGeometry,
    const DistributedLeafDirectory2D& directory) {
  const ElementGeometryCache2D& global = globalGeometry.elements();
  ElementGeometryCache2D local;
  local.x = extractOwnedColumns(global.x, directory);
  local.y = extractOwnedColumns(global.y, directory);
  local.xr = extractOwnedColumns(global.xr, directory);
  local.xs = extractOwnedColumns(global.xs, directory);
  local.yr = extractOwnedColumns(global.yr, directory);
  local.ys = extractOwnedColumns(global.ys, directory);
  local.jacobian = extractOwnedColumns(global.jacobian, directory);
  local.rx = extractOwnedColumns(global.rx, directory);
  local.sx = extractOwnedColumns(global.sx, directory);
  local.ry = extractOwnedColumns(global.ry, directory);
  local.sy = extractOwnedColumns(global.sy, directory);
  local.faceNodeX = extractOwnedColumns(global.faceNodeX, directory);
  local.faceNodeY = extractOwnedColumns(global.faceNodeY, directory);
  local.faceNormalsX =
      extractOwnedColumns(global.faceNormalsX, directory);
  local.faceNormalsY =
      extractOwnedColumns(global.faceNormalsY, directory);
  local.faceJacobians =
      extractOwnedColumns(global.faceJacobians, directory);
  return local;
}

class DistributedAdaptiveLeafMeshView2D final : public Mesh2D {
 public:
  DistributedAdaptiveLeafMeshView2D(
      const OrthonormalLegendre2D& reference,
      const ElementGeometryCache2D& elements, int numElements)
      : reference_(&reference), elements_(&elements) {
    topology_.numElements = numElements;
    if (numElements > std::numeric_limits<int>::max() /
                          reference.numNodes()) {
      throw std::overflow_error(
          "Distributed adaptive mesh view node count exceeds int range.");
    }
    topology_.numGlobalNodes = numElements * reference.numNodes();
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
  const Eigen::MatrixXd& xr() const noexcept override {
    return elements_->xr;
  }
  const Eigen::MatrixXd& xs() const noexcept override {
    return elements_->xs;
  }
  const Eigen::MatrixXd& yr() const noexcept override {
    return elements_->yr;
  }
  const Eigen::MatrixXd& ys() const noexcept override {
    return elements_->ys;
  }
  const Eigen::MatrixXd& jacobians() const noexcept override {
    return elements_->jacobian;
  }
  const Eigen::MatrixXd& rx() const noexcept override {
    return elements_->rx;
  }
  const Eigen::MatrixXd& sx() const noexcept override {
    return elements_->sx;
  }
  const Eigen::MatrixXd& ry() const noexcept override {
    return elements_->ry;
  }
  const Eigen::MatrixXd& sy() const noexcept override {
    return elements_->sy;
  }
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
    return extractQuadFaceGeometry2D(*elements_, element, localFace,
                                     reference_->numFaceNodes());
  }

 private:
  const OrthonormalLegendre2D* reference_ = nullptr;
  const ElementGeometryCache2D* elements_ = nullptr;
  MeshTopology2D topology_;
};

Eigen::MatrixXd reverseRows(const Eigen::MatrixXd& values) {
  Eigen::MatrixXd result(values.rows(), values.cols());
  for (int row = 0; row < values.rows(); ++row) {
    result.row(row) = values.row(values.rows() - 1 - row);
  }
  return result;
}

template <typename FieldType>
Eigen::Vector4d eulerElementAverageState(
    const FieldType& state, int element,
    const Eigen::VectorXd& quadratureWeights,
    const Eigen::VectorXd& jacobians) {
  if (state.numVars() != 4 ||
      quadratureWeights.size() != state.numNodesPerElement() ||
      jacobians.size() != state.numNodesPerElement()) {
    throw std::invalid_argument(
        "Euler mortar cell-average shape mismatch.");
  }
  const Eigen::ArrayXd measure =
      quadratureWeights.array() * jacobians.array();
  const double cellMeasure = measure.sum();
  if (!(cellMeasure > 0.0) || !std::isfinite(cellMeasure)) {
    throw std::invalid_argument(
        "Euler mortar cell average requires a positive finite measure.");
  }
  Eigen::Vector4d average = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    average(variable) =
        (measure * state.var(variable).col(element).array()).sum() /
        cellMeasure;
  }
  return average;
}

template <typename FieldType>
Eigen::VectorXd elementAverageState(
    const FieldType& state, int element,
    const Eigen::VectorXd& quadratureWeights,
    const Eigen::VectorXd& jacobians) {
  if (quadratureWeights.size() != state.numNodesPerElement() ||
      jacobians.size() != state.numNodesPerElement()) {
    throw std::invalid_argument("Mortar cell-average shape mismatch.");
  }
  const Eigen::ArrayXd measure =
      quadratureWeights.array() * jacobians.array();
  const double cellMeasure = measure.sum();
  if (!(cellMeasure > 0.0) || !std::isfinite(cellMeasure)) {
    throw std::invalid_argument(
        "Mortar cell average requires a positive finite measure.");
  }
  Eigen::VectorXd average(state.numVars());
  for (int variable = 0; variable < state.numVars(); ++variable) {
    average(variable) =
        (measure * state.var(variable).col(element).array()).sum() /
        cellMeasure;
  }
  return average;
}

EulerMortarDiagnosticContext2D makeEulerMortarContext(
    int rank, const AdaptiveFace2D& coarseFace, int mortarHalf,
    double time, const AdaptiveRHSContext2D& rhsContext) {
  EulerMortarDiagnosticContext2D context;
  context.rank = rank;
  context.coarseCell = coarseFace.cell;
  context.coarseFace = coarseFace.localFace;
  context.mortarHalf = mortarHalf;
  context.stage = rhsContext.stage;
  context.time = time;
  context.step = rhsContext.step;
  return context;
}

[[noreturn]] void rethrowEulerMortarFailure(
    const char* operation,
    const EulerMortarDiagnosticContext2D& context,
    const std::exception& error) {
  throw std::runtime_error(
      std::string(operation) + " [" +
      formatEulerMortarDiagnosticContext2D(context) + "]: " +
      error.what());
}

}  // namespace

AdaptiveDGSpatialOperator2D::AdaptiveDGSpatialOperator2D(
    OrthonormalLegendre2D reference,
    std::shared_ptr<HyperbolicEquation2D> hyperbolicEquation,
    std::shared_ptr<HyperbolicNumericalFlux2D> numericalFlux,
    std::shared_ptr<HyperbolicBoundaryRegistry2D> hyperbolicBoundary,
    std::shared_ptr<VolumeIntegral2D> volumeIntegral,
    AdaptiveSourceTermFunction2D sourceTerm)
    : reference_(std::move(reference)),
      hyperbolicEquation_(std::move(hyperbolicEquation)),
      numericalFlux_(std::move(numericalFlux)),
      hyperbolicBoundary_(std::move(hyperbolicBoundary)),
      volumeIntegral_(std::move(volumeIntegral)),
      sourceTerm_(std::move(sourceTerm)),
      mortarTransfer_(reference_) {
  if (!hyperbolicEquation_) {
    throw std::invalid_argument(
        "AdaptiveDGSpatialOperator2D requires a non-null equation.");
  }
  if (!numericalFlux_) {
    throw std::invalid_argument(
        "AdaptiveDGSpatialOperator2D requires a non-null numerical flux.");
  }
  if (!hyperbolicBoundary_) {
    throw std::invalid_argument(
        "AdaptiveDGSpatialOperator2D requires a non-null boundary registry.");
  }
  if (!volumeIntegral_) {
    throw std::invalid_argument(
        "AdaptiveDGSpatialOperator2D requires a non-null volume integral.");
  }
  hyperbolicBoundary_->validateForEquation(equation());
}

void AdaptiveDGSpatialOperator2D::addSourceTerm(
    Field2D& rhs, const Field2D& state,
    const ElementGeometryCache2D& geometry, double time) const {
  if (!sourceTerm_) {
    return;
  }
  if (rhs.numVars() != numVariables() ||
      state.numVars() != numVariables() ||
      rhs.numNodesPerElement() != numNodesPerElement() ||
      state.numNodesPerElement() != numNodesPerElement() ||
      rhs.numElements() != state.numElements() ||
      geometry.x.rows() != numNodesPerElement() ||
      geometry.y.rows() != numNodesPerElement() ||
      geometry.x.cols() != state.numElements() ||
      geometry.y.cols() != state.numElements()) {
    throw std::invalid_argument(
        "Adaptive source term state/RHS/geometry shape mismatch.");
  }
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const Eigen::VectorXd source = sourceTerm_(
          equation(), stateAtNode(state, node, element),
          geometry.x(node, element), geometry.y(node, element), time);
      if (source.size() != numVariables() || !source.allFinite()) {
        throw std::runtime_error(
            "Adaptive source term returned an invalid vector.");
      }
      for (int variable = 0; variable < numVariables(); ++variable) {
        rhs.var(variable)(node, element) += source(variable);
      }
    }
  }
}

void AdaptiveDGSpatialOperator2D::validateState(
    const AdaptiveField2D& state,
    const AdaptiveLeafGeometry2D& geometry,
    const QuadForestConnectivity2D& connectivity) const {
  if (state.numVars() != numVariables() ||
      state.numNodesPerElement() != numNodesPerElement()) {
    throw std::invalid_argument(
        "Adaptive spatial operator state shape mismatch.");
  }
  if (state.layout() != geometry.layout()) {
    throw std::invalid_argument(
        "Adaptive spatial operator state/geometry layout mismatch.");
  }
  if (connectivity.numCoveredLeafFaces() !=
      4 * static_cast<std::size_t>(state.numElements())) {
    throw std::invalid_argument(
        "Adaptive spatial operator connectivity/layout mismatch.");
  }
  for (int variable = 0; variable < state.numVars(); ++variable) {
    if (state.var(variable).rows() != numNodesPerElement() ||
        state.var(variable).cols() != state.numElements()) {
      throw std::invalid_argument(
          "Adaptive spatial operator field matrix shape mismatch.");
    }
  }
}

AdaptiveField2D AdaptiveDGSpatialOperator2D::sample(
    const AdaptiveAMRState2D& state,
    const std::function<Eigen::VectorXd(double, double)>& initializer) const {
  validateState(state.solution(), state.geometry(), state.connectivity());
  AdaptiveField2D sampled(numVariables(), numNodesPerElement(),
                          state.solution().layout());
  const ElementGeometryCache2D& geometry = state.geometry().elements();
  for (int element = 0; element < sampled.numElements(); ++element) {
    for (int node = 0; node < numNodesPerElement(); ++node) {
      const Eigen::VectorXd value =
          initializer(geometry.x(node, element), geometry.y(node, element));
      if (value.size() != numVariables()) {
        throw std::invalid_argument(
            "Adaptive spatial operator initializer state size mismatch.");
      }
      for (int variable = 0; variable < numVariables(); ++variable) {
        sampled.var(variable)(node, element) = value(variable);
      }
    }
  }
  return sampled;
}

AdaptiveField2D AdaptiveDGSpatialOperator2D::sampleScalar(
    const AdaptiveAMRState2D& state,
    const std::function<double(double, double)>& initializer) const {
  if (numVariables() != 1) {
    throw std::logic_error(
        "AdaptiveDGSpatialOperator2D::sampleScalar requires one variable.");
  }
  return sample(state, [&](double x, double y) {
    Eigen::VectorXd value(1);
    value(0) = initializer(x, y);
    return value;
  });
}

AdaptiveField2D AdaptiveDGSpatialOperator2D::computeHyperbolicRHS(
    const AdaptiveAMRState2D& state, double time) const {
  return computeHyperbolicRHS(state.solution(), state.geometry(),
                              state.connectivity(), time);
}

AdaptiveField2D AdaptiveDGSpatialOperator2D::computeHyperbolicRHS(
    const AdaptiveField2D& state,
    const AdaptiveLeafGeometry2D& geometry,
    const QuadForestConnectivity2D& connectivity,
    double time) const {
  validateState(state, geometry, connectivity);

  Field2D rhs = volumeIntegral().computeAdaptiveVolumeRHS(
      reference_, geometry, connectivity, equation(), state.values());
  if (rhs.numVars() != numVariables() ||
      rhs.numNodesPerElement() != numNodesPerElement() ||
      rhs.numElements() != state.numElements()) {
    throw std::logic_error(
        "Adaptive spatial operator volume RHS shape mismatch.");
  }

  const int nfp = numFaceNodes();
  const int numElements = state.numElements();
  const int faceRows = OrthonormalLegendre2D::kNumFaces * nfp;
  const Eigen::MatrixXi& faceNodeIndices = reference_.faceNodeIndices();
  const ElementGeometryCache2D& elements = geometry.elements();

  std::vector<Eigen::MatrixXd> faceFluxDeltas;
  faceFluxDeltas.reserve(static_cast<std::size_t>(numVariables()));
  for (int variable = 0; variable < numVariables(); ++variable) {
    faceFluxDeltas.emplace_back(
        Eigen::MatrixXd::Zero(faceRows, numElements));
  }

  const auto* nonconservativeEquation =
      dynamic_cast<const NonconservativeEquation2D*>(&equation());

  const auto addMetricNonconservativeDelta =
      [&](int element, int localFace, int localNode,
          const Eigen::VectorXd& metricFluctuation) {
        validateFluxSize(metricFluctuation, numVariables(),
                         "Adaptive nonconservative surface");
        const int faceRow = localFace * nfp + localNode;
        const int volumeNode = faceNodeIndices(localFace, localNode);
        const double jacobian = elements.jacobian(volumeNode, element);
        if (!(jacobian > 0.0) || !std::isfinite(jacobian)) {
          throw std::invalid_argument(
              "Adaptive nonconservative surface requires positive finite "
              "Jacobians.");
        }
        for (int variable = 0; variable < numVariables(); ++variable) {
          faceFluxDeltas[static_cast<std::size_t>(variable)](
              faceRow, element) += metricFluctuation(variable) / jacobian;
        }
      };

  const auto addNonconservativeDelta =
      [&](int element, int localFace, int localNode,
          const Eigen::VectorXd& interiorState,
          const Eigen::VectorXd& exteriorState) {
        if (nonconservativeEquation == nullptr) {
          return;
        }
        const int faceRow = localFace * nfp + localNode;
        const Eigen::Vector2d normal(
            elements.faceNormalsX(faceRow, element),
            elements.faceNormalsY(faceRow, element));
        const Eigen::VectorXd unitFluctuation =
            nonconservativeEquation->nonconservativeInterfaceFluctuation(
                interiorState, exteriorState, normal);
        addMetricNonconservativeDelta(
            element, localFace, localNode,
            elements.faceJacobians(faceRow, element) * unitFluctuation);
      };

  const auto addMetricFaceDelta =
      [&](int element, int localFace, int localNode,
          const Eigen::VectorXd& interiorState,
          const Eigen::VectorXd& metricNumericalFlux) {
        validateFluxSize(metricNumericalFlux, numVariables(),
                         "Adaptive surface numerical");
        const int faceRow = localFace * nfp + localNode;
        const int volumeNode = faceNodeIndices(localFace, localNode);
        const Eigen::Vector2d normal(
            elements.faceNormalsX(faceRow, element),
            elements.faceNormalsY(faceRow, element));
        const double surfaceJacobian =
            elements.faceJacobians(faceRow, element);
        const double jacobian = elements.jacobian(volumeNode, element);
        if (!(surfaceJacobian > 0.0) || !std::isfinite(surfaceJacobian) ||
            !(jacobian > 0.0) || !std::isfinite(jacobian)) {
          throw std::invalid_argument(
              "Adaptive surface assembly requires positive finite geometry.");
        }
        const Eigen::VectorXd interiorMetricFlux =
            surfaceJacobian * equation().normalFlux(interiorState, normal);
        validateFluxSize(interiorMetricFlux, numVariables(),
                         "Adaptive surface interior");
        for (int variable = 0; variable < numVariables(); ++variable) {
          faceFluxDeltas[static_cast<std::size_t>(variable)](
              faceRow, element) =
              (metricNumericalFlux(variable) -
               interiorMetricFlux(variable)) /
              jacobian;
        }
      };

  for (const AdaptiveInterface2D& interface : connectivity.interfaces) {
    const int primaryElement =
        state.elementIndex(interface.primary.cell);
    const int secondaryElement =
        state.elementIndex(interface.secondary.cell);
    for (int primaryLocalNode = 0; primaryLocalNode < nfp;
         ++primaryLocalNode) {
      const int secondaryLocalNode = interface.secondaryNodesReversed
                                         ? nfp - 1 - primaryLocalNode
                                         : primaryLocalNode;
      const int primaryVolumeNode = faceNodeIndices(
          interface.primary.localFace, primaryLocalNode);
      const int secondaryVolumeNode = faceNodeIndices(
          interface.secondary.localFace, secondaryLocalNode);
      const Eigen::VectorXd primaryState =
          stateAtNode(state, primaryVolumeNode, primaryElement);
      const Eigen::VectorXd secondaryState =
          stateAtNode(state, secondaryVolumeNode, secondaryElement);
      const int primaryFaceRow =
          interface.primary.localFace * nfp + primaryLocalNode;
      const Eigen::Vector2d primaryNormal(
          elements.faceNormalsX(primaryFaceRow, primaryElement),
          elements.faceNormalsY(primaryFaceRow, primaryElement));
      const Eigen::VectorXd unitNumericalFlux = numericalFlux().evaluate(
          equation(), primaryState, secondaryState, primaryNormal);
      validateFluxSize(unitNumericalFlux, numVariables(),
                       "Adaptive conforming numerical");
      const Eigen::VectorXd primaryMetricFlux =
          elements.faceJacobians(primaryFaceRow, primaryElement) *
          unitNumericalFlux;

      addMetricFaceDelta(primaryElement, interface.primary.localFace,
                         primaryLocalNode, primaryState,
                         primaryMetricFlux);
      addMetricFaceDelta(secondaryElement, interface.secondary.localFace,
                         secondaryLocalNode, secondaryState,
                         -primaryMetricFlux);
      addNonconservativeDelta(
          primaryElement, interface.primary.localFace,
          primaryLocalNode, primaryState, secondaryState);
      addNonconservativeDelta(
          secondaryElement, interface.secondary.localFace,
          secondaryLocalNode, secondaryState, primaryState);
    }
  }

  for (const AdaptiveBoundaryFace2D& boundary :
       connectivity.boundaryFaces) {
    const int element = state.elementIndex(boundary.face.cell);
    const int localFace = boundary.face.localFace;
    for (int localNode = 0; localNode < nfp; ++localNode) {
      const int volumeNode = faceNodeIndices(localFace, localNode);
      const Eigen::VectorXd interiorState =
          stateAtNode(state, volumeNode, element);
      const int faceRow = localFace * nfp + localNode;
      HyperbolicFaceGeometry2D faceGeometry;
      faceGeometry.boundaryName = boundary.boundaryName;
      faceGeometry.element = element;
      faceGeometry.localFace = localFace;
      faceGeometry.localNode = localNode;
      faceGeometry.coordinate = Eigen::Vector2d(
          elements.faceNodeX(faceRow, element),
          elements.faceNodeY(faceRow, element));
      faceGeometry.outwardNormal = Eigen::Vector2d(
          elements.faceNormalsX(faceRow, element),
          elements.faceNormalsY(faceRow, element));
      faceGeometry.surfaceJacobian =
          elements.faceJacobians(faceRow, element);
      const Eigen::VectorXd unitNumericalFlux =
          hyperbolicBoundary().numericalFlux(
              equation(), numericalFlux(), faceGeometry, interiorState,
              time);
      validateFluxSize(unitNumericalFlux, numVariables(),
                       "Adaptive boundary numerical");
      addMetricFaceDelta(element, localFace, localNode, interiorState,
                         faceGeometry.surfaceJacobian *
                             unitNumericalFlux);
      if (nonconservativeEquation != nullptr) {
        const Eigen::VectorXd exteriorState =
            hyperbolicBoundary().exteriorState(
                equation(), faceGeometry, interiorState, time);
        addNonconservativeDelta(element, localFace, localNode,
                                interiorState, exteriorState);
      }
    }
  }

  for (const AdaptiveMortar2D& mortar : connectivity.mortars) {
    const int coarseElement = state.elementIndex(mortar.coarse.cell);
    const auto* eulerEquation =
        dynamic_cast<const EulerEquation2D*>(&equation());
    const auto* multicomponentEquation =
        dynamic_cast<const MulticomponentEulerEquation2D*>(&equation());
    const auto* pressureEquilibriumEquation = dynamic_cast<
        const PressureEquilibriumMulticomponentEulerEquation2D*>(
        &equation());
    const Eigen::Vector4d coarseCellAverage =
        eulerEquation != nullptr
            ? eulerElementAverageState(
                  state, coarseElement, reference_.weights(),
                  elements.jacobian.col(coarseElement))
            : Eigen::Vector4d::Zero();
    const Eigen::VectorXd coarseMulticomponentAverage =
        multicomponentEquation != nullptr
            ? elementAverageState(
                  state, coarseElement, reference_.weights(),
                  elements.jacobian.col(coarseElement))
            : Eigen::VectorXd{};
    const Eigen::VectorXd coarsePressureEquilibriumAverage =
        pressureEquilibriumEquation != nullptr
            ? elementAverageState(
                  state, coarseElement, reference_.weights(),
                  elements.jacobian.col(coarseElement))
            : Eigen::VectorXd{};
    Eigen::MatrixXd coarseFaceState(nfp, numVariables());
    for (int localNode = 0; localNode < nfp; ++localNode) {
      const int volumeNode =
          faceNodeIndices(mortar.coarse.localFace, localNode);
      for (int variable = 0; variable < numVariables(); ++variable) {
        coarseFaceState(localNode, variable) =
            state.var(variable)(volumeNode, coarseElement);
      }
    }

    std::array<Eigen::MatrixXd, 2> fineMetricFluxes = {
        Eigen::MatrixXd(nfp, numVariables()),
        Eigen::MatrixXd(nfp, numVariables())};
    std::array<Eigen::MatrixXd, 2> coarseMetricFluctuations = {
        Eigen::MatrixXd::Zero(nfp, numVariables()),
        Eigen::MatrixXd::Zero(nfp, numVariables())};
    for (int half = 0; half < 2; ++half) {
      const Eigen::MatrixXd& forward =
          half == 0 ? mortarTransfer_.forwardLower()
                    : mortarTransfer_.forwardUpper();
      const EulerMortarDiagnosticContext2D mortarContext =
          makeEulerMortarContext(
              0, mortar.coarse, half, time, AdaptiveRHSContext2D{});
      Eigen::MatrixXd coarseStateOnHalf;
      if (eulerEquation != nullptr) {
        coarseStateOnHalf = projectAdmissibleEulerMortarState2D(
                                *eulerEquation, forward, coarseFaceState,
                                coarseCellAverage, mortarContext)
                                .stateOnMortar;
      } else if (multicomponentEquation != nullptr) {
        coarseStateOnHalf =
            projectAdmissibleMulticomponentEulerMortarState2D(
                *multicomponentEquation, forward, coarseFaceState,
                coarseMulticomponentAverage, mortarContext)
                .stateOnMortar;
      } else if (pressureEquilibriumEquation != nullptr) {
        coarseStateOnHalf =
            projectAdmissiblePressureEquilibriumMortarState2D(
                *pressureEquilibriumEquation, forward,
                coarseFaceState, coarsePressureEquilibriumAverage,
                mortarContext)
                .stateOnMortar;
      } else {
        coarseStateOnHalf = forward * coarseFaceState;
      }
      const AdaptiveFace2D& fineFace =
          mortar.fineFaces[static_cast<std::size_t>(half)];
      const int fineElement = state.elementIndex(fineFace.cell);

      for (int alignedNode = 0; alignedNode < nfp; ++alignedNode) {
        const int fineLocalNode = mortar.fineNodesReversed
                                      ? nfp - 1 - alignedNode
                                      : alignedNode;
        const int fineVolumeNode =
            faceNodeIndices(fineFace.localFace, fineLocalNode);
        const Eigen::VectorXd fineState =
            stateAtNode(state, fineVolumeNode, fineElement);
        const Eigen::VectorXd coarseState =
            coarseStateOnHalf.row(alignedNode).transpose();
        const int fineFaceRow =
            fineFace.localFace * nfp + fineLocalNode;
        const Eigen::Vector2d fineNormal(
            elements.faceNormalsX(fineFaceRow, fineElement),
            elements.faceNormalsY(fineFaceRow, fineElement));
        Eigen::VectorXd unitNumericalFlux;
        try {
          unitNumericalFlux = numericalFlux().evaluate(
              equation(), fineState, coarseState, fineNormal);
        } catch (const std::exception& error) {
          rethrowEulerMortarFailure(
              "Adaptive mortar numerical flux failed",
              mortarContext, error);
        }
        validateFluxSize(unitNumericalFlux, numVariables(),
                         "Adaptive mortar numerical");
        const Eigen::VectorXd fineMetricFlux =
            elements.faceJacobians(fineFaceRow, fineElement) *
            unitNumericalFlux;
        fineMetricFluxes[static_cast<std::size_t>(half)]
            .row(alignedNode) = fineMetricFlux.transpose();
        addMetricFaceDelta(fineElement, fineFace.localFace,
                           fineLocalNode, fineState, fineMetricFlux);
        if (nonconservativeEquation != nullptr) {
          const double fineSurfaceJacobian =
              elements.faceJacobians(fineFaceRow, fineElement);
          const Eigen::VectorXd fineFluctuation =
              nonconservativeEquation->nonconservativeInterfaceFluctuation(
                  fineState, coarseState, fineNormal);
          addMetricNonconservativeDelta(
              fineElement, fineFace.localFace, fineLocalNode,
              fineSurfaceJacobian * fineFluctuation);
          const Eigen::VectorXd coarseFluctuation =
              nonconservativeEquation->nonconservativeInterfaceFluctuation(
                  coarseState, fineState, -fineNormal);
          coarseMetricFluctuations[static_cast<std::size_t>(half)]
              .row(alignedNode) =
              (fineSurfaceJacobian * coarseFluctuation).transpose();
        }
      }
    }

    Eigen::MatrixXd coarseMetricFlux(nfp, numVariables());
    for (int variable = 0; variable < numVariables(); ++variable) {
      coarseMetricFlux.col(variable) =
          -2.0 *
          (mortarTransfer_.reverseLower() *
               fineMetricFluxes[0].col(variable) +
           mortarTransfer_.reverseUpper() *
               fineMetricFluxes[1].col(variable));
    }
    for (int localNode = 0; localNode < nfp; ++localNode) {
      const int volumeNode =
          faceNodeIndices(mortar.coarse.localFace, localNode);
      const Eigen::VectorXd coarseState =
          stateAtNode(state, volumeNode, coarseElement);
      addMetricFaceDelta(coarseElement, mortar.coarse.localFace, localNode,
                         coarseState,
                         coarseMetricFlux.row(localNode).transpose());
      if (nonconservativeEquation != nullptr) {
        const Eigen::VectorXd coarseMetricFluctuation =
            2.0 *
            (mortarTransfer_.reverseLower() *
                 coarseMetricFluctuations[0] +
             mortarTransfer_.reverseUpper() *
                 coarseMetricFluctuations[1])
                .row(localNode)
                .transpose();
        addMetricNonconservativeDelta(
            coarseElement, mortar.coarse.localFace, localNode,
            coarseMetricFluctuation);
      }
    }
  }

  const Eigen::MatrixXd& lift = reference_.liftMatrix();
  for (int variable = 0; variable < numVariables(); ++variable) {
    rhs.var(variable) -=
        lift * faceFluxDeltas[static_cast<std::size_t>(variable)];
  }
  addSourceTerm(rhs, state.values(), elements, time);

  AdaptiveField2D result(numVariables(), numNodesPerElement(),
                         state.layout());
  result.values() = std::move(rhs);
  return result;
}

Field2D AdaptiveDGSpatialOperator2D::computeDistributedHyperbolicRHS(
    const Field2D& localState,
    const AdaptiveLeafGeometry2D& globalGeometry,
    const QuadForestConnectivity2D& globalConnectivity,
    const DistributedLeafDirectory2D& directory,
    const AdaptiveMPITraceExchangeCache2D& traceExchange,
    double time, const AdaptiveRHSContext2D& rhsContext) const {
  const DistributedAdaptiveMeshStorage2D localMesh(
      globalGeometry, globalConnectivity, directory);
  return computeDistributedHyperbolicRHS(
      localState, localMesh, directory, traceExchange, time, rhsContext);
}

Field2D AdaptiveDGSpatialOperator2D::computeDistributedHyperbolicRHS(
    const Field2D& localState,
    const DistributedAdaptiveMeshStorage2D& localMesh,
    const DistributedLeafDirectory2D& directory,
    const AdaptiveMPITraceExchangeCache2D& traceExchange,
    double time, const AdaptiveRHSContext2D& rhsContext) const {
  if (&traceExchange.directory() != &directory ||
      traceExchange.rank() != directory.rank() ||
      traceExchange.size() != directory.size()) {
    throw std::invalid_argument(
        "Distributed adaptive operator trace cache/directory mismatch.");
  }
  localMesh.validate(directory);
  if (directory.numLocalLeaves() == 0) {
    if (!localState.empty()) {
      throw std::invalid_argument(
          "Distributed adaptive operator expected an empty local field.");
    }
    return {};
  }
  if (localState.numVars() != numVariables() ||
      localState.numNodesPerElement() != numNodesPerElement() ||
      localState.numElements() != directory.numLocalLeaves()) {
    throw std::invalid_argument(
        "Distributed adaptive operator local state shape mismatch.");
  }

  const ElementGeometryCache2D& localGeometry =
      localMesh.ownedGeometry();
  const DistributedAdaptiveLeafMeshView2D ownedMesh(
      reference_, localGeometry, directory.numLocalLeaves());
  Field2D rhs = volumeIntegral().computeDistributedAdaptiveVolumeRHS(
      reference_, ownedMesh, localMesh.connectivity(), equation(),
      localState, directory, traceExchange);
  if (rhs.numVars() != numVariables() ||
      rhs.numNodesPerElement() != numNodesPerElement() ||
      rhs.numElements() != directory.numLocalLeaves()) {
    throw std::logic_error(
        "Distributed adaptive volume RHS shape mismatch.");
  }

  const int nfp = numFaceNodes();
  const int faceRows = OrthonormalLegendre2D::kNumFaces * nfp;
  const Eigen::MatrixXi& faceNodeIndices = reference_.faceNodeIndices();
  const ElementGeometryCache2D& localElements =
      localMesh.ownedGeometry();
  std::vector<Eigen::MatrixXd> faceFluxDeltas;
  faceFluxDeltas.reserve(static_cast<std::size_t>(numVariables()));
  for (int variable = 0; variable < numVariables(); ++variable) {
    faceFluxDeltas.emplace_back(Eigen::MatrixXd::Zero(
        faceRows, directory.numLocalLeaves()));
  }

  const auto* nonconservativeEquation =
      dynamic_cast<const NonconservativeEquation2D*>(&equation());

  const auto addMetricNonconservativeDelta =
      [&](int localElement, int localFace, int localNode,
          const Eigen::VectorXd& metricFluctuation) {
        validateFluxSize(metricFluctuation, numVariables(),
                         "Distributed adaptive nonconservative surface");
        const int faceRow = localFace * nfp + localNode;
        const int volumeNode = faceNodeIndices(localFace, localNode);
        const double jacobian =
            localElements.jacobian(volumeNode, localElement);
        if (!(jacobian > 0.0) || !std::isfinite(jacobian)) {
          throw std::invalid_argument(
              "Distributed adaptive nonconservative surface requires "
              "positive finite Jacobians.");
        }
        for (int variable = 0; variable < numVariables(); ++variable) {
          faceFluxDeltas[static_cast<std::size_t>(variable)](
              faceRow, localElement) +=
              metricFluctuation(variable) / jacobian;
        }
      };

  const auto addNonconservativeDelta =
      [&](int localElement, int localFace, int localNode,
          const Eigen::VectorXd& interiorState,
          const Eigen::VectorXd& exteriorState) {
        if (nonconservativeEquation == nullptr) {
          return;
        }
        const int faceRow = localFace * nfp + localNode;
        const Eigen::Vector2d normal(
            localElements.faceNormalsX(faceRow, localElement),
            localElements.faceNormalsY(faceRow, localElement));
        const Eigen::VectorXd unitFluctuation =
            nonconservativeEquation->nonconservativeInterfaceFluctuation(
                interiorState, exteriorState, normal);
        addMetricNonconservativeDelta(
            localElement, localFace, localNode,
            localElements.faceJacobians(faceRow, localElement) *
                unitFluctuation);
      };

  const auto addMetricFaceDelta =
      [&](int localElement, int localFace, int localNode,
          const Eigen::VectorXd& interiorState,
          const Eigen::VectorXd& localOutwardMetricFlux) {
        validateFluxSize(localOutwardMetricFlux, numVariables(),
                         "Distributed adaptive surface numerical");
        const int faceRow = localFace * nfp + localNode;
        const int volumeNode = faceNodeIndices(localFace, localNode);
        const Eigen::Vector2d normal(
            localElements.faceNormalsX(faceRow, localElement),
            localElements.faceNormalsY(faceRow, localElement));
        const double surfaceJacobian =
            localElements.faceJacobians(faceRow, localElement);
        const double jacobian =
            localElements.jacobian(volumeNode, localElement);
        if (!(surfaceJacobian > 0.0) ||
            !std::isfinite(surfaceJacobian) || !(jacobian > 0.0) ||
            !std::isfinite(jacobian)) {
          throw std::invalid_argument(
              "Distributed adaptive surface geometry must be positive and "
              "finite.");
        }
        const Eigen::VectorXd interiorMetricFlux =
            surfaceJacobian * equation().normalFlux(interiorState, normal);
        validateFluxSize(interiorMetricFlux, numVariables(),
                         "Distributed adaptive surface interior");
        for (int variable = 0; variable < numVariables(); ++variable) {
          faceFluxDeltas[static_cast<std::size_t>(variable)](
              faceRow, localElement) =
              (localOutwardMetricFlux(variable) -
               interiorMetricFlux(variable)) /
              jacobian;
        }
      };

  const auto localMetricNumericalFlux =
      [&](const AdaptiveFace2D& localFace,
          const Eigen::MatrixXd& remoteState,
          const EulerMortarDiagnosticContext2D* mortarContext) {
        if (remoteState.rows() != nfp ||
            remoteState.cols() != numVariables()) {
          throw std::invalid_argument(
              "Distributed adaptive remote trace shape mismatch.");
        }
        const int localElement = directory.localIndex(localFace.cell);
        Eigen::MatrixXd metricFlux(nfp, numVariables());
        for (int localNode = 0; localNode < nfp; ++localNode) {
          const int volumeNode =
              faceNodeIndices(localFace.localFace, localNode);
          const Eigen::VectorXd interiorState =
              stateAtNode(localState, volumeNode, localElement);
          const Eigen::VectorXd exteriorState =
              remoteState.row(localNode).transpose();
          const int faceRow = localFace.localFace * nfp + localNode;
          const Eigen::Vector2d normal(
              localElements.faceNormalsX(faceRow, localElement),
              localElements.faceNormalsY(faceRow, localElement));
          Eigen::VectorXd unitFlux;
          try {
            unitFlux = numericalFlux().evaluate(
                equation(), interiorState, exteriorState, normal);
          } catch (const std::exception& error) {
            if (mortarContext != nullptr) {
              rethrowEulerMortarFailure(
                  "Distributed adaptive MPI mortar numerical flux failed",
                  *mortarContext, error);
            }
            throw;
          }
          validateFluxSize(unitFlux, numVariables(),
                           "Distributed adaptive MPI numerical");
          metricFlux.row(localNode) =
              (localElements.faceJacobians(faceRow, localElement) *
               unitFlux)
                  .transpose();
        }
        return metricFlux;
      };

  const auto* eulerEquation =
      dynamic_cast<const EulerEquation2D*>(&equation());
  const auto* multicomponentEquation =
      dynamic_cast<const MulticomponentEulerEquation2D*>(&equation());
  const auto* pressureEquilibriumEquation = dynamic_cast<
      const PressureEquilibriumMulticomponentEulerEquation2D*>(
      &equation());
  AdaptiveMPITraceStateTransform2D outgoingTraceTransform;
  if (eulerEquation != nullptr || multicomponentEquation != nullptr ||
      pressureEquilibriumEquation != nullptr) {
    outgoingTraceTransform =
        [&](const DistributedLeafNeighbor2D& neighbor, int localElement,
            const Eigen::MatrixXd& rawLocalFaceState) {
          if (neighbor.relation !=
              DistributedLeafFaceRelation2D::kLocalCoarse) {
            return rawLocalFaceState;
          }
          const Eigen::MatrixXd& forward =
              neighbor.mortarHalf == 0
                  ? mortarTransfer_.forwardLower()
                  : mortarTransfer_.forwardUpper();
          const EulerMortarDiagnosticContext2D mortarContext =
              makeEulerMortarContext(
                  directory.rank(), neighbor.localFace,
                  neighbor.mortarHalf, time, rhsContext);
          if (eulerEquation != nullptr) {
            const Eigen::Vector4d coarseCellAverage =
                eulerElementAverageState(
                    localState, localElement, reference_.weights(),
                    localElements.jacobian.col(localElement));
            return projectAdmissibleEulerMortarState2D(
                       *eulerEquation, forward, rawLocalFaceState,
                       coarseCellAverage, mortarContext)
                .stateOnMortar;
          }
          const Eigen::VectorXd coarseCellAverage = elementAverageState(
              localState, localElement, reference_.weights(),
              localElements.jacobian.col(localElement));
          if (multicomponentEquation != nullptr) {
            return projectAdmissibleMulticomponentEulerMortarState2D(
                       *multicomponentEquation, forward,
                       rawLocalFaceState, coarseCellAverage,
                       mortarContext)
                .stateOnMortar;
          }
          return projectAdmissiblePressureEquilibriumMortarState2D(
                     *pressureEquilibriumEquation, forward,
                     rawLocalFaceState, coarseCellAverage,
                     mortarContext)
              .stateOnMortar;
        };
  }
  const std::vector<Eigen::MatrixXd> remoteStates =
      traceExchange.exchangeFaceStates(
          localState, outgoingTraceTransform);
  std::vector<Eigen::MatrixXd> locallyComputedRemoteFluxes(
      static_cast<std::size_t>(traceExchange.numRemoteRelations()));
  for (int relationIndex = 0;
       relationIndex < traceExchange.numRemoteRelations();
       ++relationIndex) {
    if (!traceExchange.ownsAuthoritativeFlux(relationIndex)) {
      continue;
    }
    const DistributedLeafNeighbor2D& neighbor =
        directory.remoteNeighbors()[
            static_cast<std::size_t>(relationIndex)];
    EulerMortarDiagnosticContext2D mortarContext;
    const EulerMortarDiagnosticContext2D* mortarContextPointer = nullptr;
    if (neighbor.relation !=
        DistributedLeafFaceRelation2D::kConforming) {
      const AdaptiveFace2D& coarseFace =
          neighbor.relation ==
                  DistributedLeafFaceRelation2D::kLocalCoarse
              ? neighbor.localFace
              : neighbor.remoteFace;
      mortarContext = makeEulerMortarContext(
          directory.rank(), coarseFace, neighbor.mortarHalf,
          time, rhsContext);
      mortarContextPointer = &mortarContext;
    }
    locallyComputedRemoteFluxes[static_cast<std::size_t>(relationIndex)] =
        localMetricNumericalFlux(
            neighbor.localFace,
            remoteStates[static_cast<std::size_t>(relationIndex)],
            mortarContextPointer);
  }
  const std::vector<Eigen::MatrixXd> remoteRelationFluxes =
      traceExchange.exchangeAuthoritativeFluxes(
          locallyComputedRemoteFluxes, numVariables());

  std::map<std::pair<AdaptiveFace2D, AdaptiveFace2D>, int>
      remoteRelationByFaces;
  for (int relationIndex = 0;
       relationIndex < traceExchange.numRemoteRelations();
       ++relationIndex) {
    const DistributedLeafNeighbor2D& neighbor =
        directory.remoteNeighbors()[
            static_cast<std::size_t>(relationIndex)];
    remoteRelationByFaces.emplace(
        std::make_pair(neighbor.localFace, neighbor.remoteFace),
        relationIndex);
    if (neighbor.relation !=
        DistributedLeafFaceRelation2D::kConforming) {
      continue;
    }
    const int localElement = directory.localIndex(neighbor.localFace.cell);
    const Eigen::MatrixXd& metricFlux =
        remoteRelationFluxes[static_cast<std::size_t>(relationIndex)];
    for (int localNode = 0; localNode < nfp; ++localNode) {
      const int volumeNode =
          faceNodeIndices(neighbor.localFace.localFace, localNode);
      const Eigen::VectorXd interiorState =
          stateAtNode(localState, volumeNode, localElement);
      addMetricFaceDelta(
          localElement, neighbor.localFace.localFace, localNode,
          interiorState,
          metricFlux.row(localNode).transpose());
      addNonconservativeDelta(
          localElement, neighbor.localFace.localFace, localNode,
          interiorState,
          remoteStates[static_cast<std::size_t>(relationIndex)]
              .row(localNode)
              .transpose());
    }
  }

  for (const AdaptiveInterface2D& interface :
       localMesh.connectivity().interfaces) {
    const int primaryOwner = directory.ownerOf(interface.primary.cell);
    const int secondaryOwner = directory.ownerOf(interface.secondary.cell);
    if (primaryOwner != directory.rank() ||
        secondaryOwner != directory.rank()) {
      continue;
    }
    const int primaryLocal = directory.localIndex(interface.primary.cell);
    const int secondaryLocal =
        directory.localIndex(interface.secondary.cell);
    for (int primaryNode = 0; primaryNode < nfp; ++primaryNode) {
      const int secondaryNode = interface.secondaryNodesReversed
                                    ? nfp - 1 - primaryNode
                                    : primaryNode;
      const int primaryVolumeNode =
          faceNodeIndices(interface.primary.localFace, primaryNode);
      const int secondaryVolumeNode =
          faceNodeIndices(interface.secondary.localFace, secondaryNode);
      const Eigen::VectorXd primaryState =
          stateAtNode(localState, primaryVolumeNode, primaryLocal);
      const Eigen::VectorXd secondaryState =
          stateAtNode(localState, secondaryVolumeNode, secondaryLocal);
      const int primaryFaceRow =
          interface.primary.localFace * nfp + primaryNode;
      const Eigen::Vector2d primaryNormal(
          localElements.faceNormalsX(primaryFaceRow, primaryLocal),
          localElements.faceNormalsY(primaryFaceRow, primaryLocal));
      const Eigen::VectorXd unitFlux = numericalFlux().evaluate(
          equation(), primaryState, secondaryState, primaryNormal);
      validateFluxSize(unitFlux, numVariables(),
                       "Distributed adaptive local interface numerical");
      const Eigen::VectorXd primaryMetricFlux =
          localElements.faceJacobians(primaryFaceRow, primaryLocal) *
          unitFlux;
      addMetricFaceDelta(primaryLocal, interface.primary.localFace,
                         primaryNode,
                         primaryState, primaryMetricFlux);
      addMetricFaceDelta(secondaryLocal, interface.secondary.localFace,
                         secondaryNode,
                         secondaryState, -primaryMetricFlux);
      addNonconservativeDelta(
          primaryLocal, interface.primary.localFace, primaryNode,
          primaryState, secondaryState);
      addNonconservativeDelta(
          secondaryLocal, interface.secondary.localFace, secondaryNode,
          secondaryState, primaryState);
    }
  }

  for (const AdaptiveBoundaryFace2D& boundary :
       localMesh.connectivity().boundaryFaces) {
    if (!directory.owns(boundary.face.cell)) {
      continue;
    }
    const int localElement = directory.localIndex(boundary.face.cell);
    for (int localNode = 0; localNode < nfp; ++localNode) {
      const int volumeNode =
          faceNodeIndices(boundary.face.localFace, localNode);
      const Eigen::VectorXd interiorState =
          stateAtNode(localState, volumeNode, localElement);
      const int faceRow = boundary.face.localFace * nfp + localNode;
      HyperbolicFaceGeometry2D faceGeometry;
      faceGeometry.boundaryName = boundary.boundaryName;
      faceGeometry.element = localElement;
      faceGeometry.localFace = boundary.face.localFace;
      faceGeometry.localNode = localNode;
      faceGeometry.coordinate = Eigen::Vector2d(
          localElements.faceNodeX(faceRow, localElement),
          localElements.faceNodeY(faceRow, localElement));
      faceGeometry.outwardNormal = Eigen::Vector2d(
          localElements.faceNormalsX(faceRow, localElement),
          localElements.faceNormalsY(faceRow, localElement));
      faceGeometry.surfaceJacobian =
          localElements.faceJacobians(faceRow, localElement);
      const Eigen::VectorXd unitFlux = hyperbolicBoundary().numericalFlux(
          equation(), numericalFlux(), faceGeometry, interiorState, time);
      validateFluxSize(unitFlux, numVariables(),
                       "Distributed adaptive boundary numerical");
      addMetricFaceDelta(localElement, boundary.face.localFace, localNode,
                         interiorState,
                         faceGeometry.surfaceJacobian * unitFlux);
      if (nonconservativeEquation != nullptr) {
        const Eigen::VectorXd exteriorState =
            hyperbolicBoundary().exteriorState(
                equation(), faceGeometry, interiorState, time);
        addNonconservativeDelta(
            localElement, boundary.face.localFace, localNode,
            interiorState, exteriorState);
      }
    }
  }

  for (const AdaptiveMortar2D& mortar :
       localMesh.connectivity().mortars) {
    const int coarseOwner = directory.ownerOf(mortar.coarse.cell);
    const bool ownsCoarse = coarseOwner == directory.rank();
    const int coarseLocal =
        ownsCoarse ? directory.localIndex(mortar.coarse.cell) : -1;
    Eigen::MatrixXd coarseMetricFlux =
        Eigen::MatrixXd::Zero(nfp, numVariables());
    Eigen::MatrixXd coarseMetricFluctuation =
        Eigen::MatrixXd::Zero(nfp, numVariables());

    Eigen::MatrixXd coarseFaceState;
    Eigen::Vector4d coarseCellAverage = Eigen::Vector4d::Zero();
    Eigen::VectorXd coarseMulticomponentAverage;
    Eigen::VectorXd coarsePressureEquilibriumAverage;
    if (ownsCoarse) {
      coarseFaceState.resize(nfp, numVariables());
      for (int coarseNode = 0; coarseNode < nfp; ++coarseNode) {
        const int volumeNode =
            faceNodeIndices(mortar.coarse.localFace, coarseNode);
        coarseFaceState.row(coarseNode) =
            stateAtNode(localState, volumeNode, coarseLocal).transpose();
      }
      if (eulerEquation != nullptr) {
        coarseCellAverage = eulerElementAverageState(
            localState, coarseLocal, reference_.weights(),
            localElements.jacobian.col(coarseLocal));
      } else if (multicomponentEquation != nullptr) {
        coarseMulticomponentAverage = elementAverageState(
            localState, coarseLocal, reference_.weights(),
            localElements.jacobian.col(coarseLocal));
      } else if (pressureEquilibriumEquation != nullptr) {
        coarsePressureEquilibriumAverage = elementAverageState(
            localState, coarseLocal, reference_.weights(),
            localElements.jacobian.col(coarseLocal));
      }
    }

    for (int half = 0; half < 2; ++half) {
      const AdaptiveFace2D& fineFace =
          mortar.fineFaces[static_cast<std::size_t>(half)];
      const int fineOwner = directory.ownerOf(fineFace.cell);
      const bool ownsFine = fineOwner == directory.rank();
      const Eigen::MatrixXd& reverse =
          half == 0 ? mortarTransfer_.reverseLower()
                    : mortarTransfer_.reverseUpper();
      const EulerMortarDiagnosticContext2D mortarContext =
          makeEulerMortarContext(
              directory.rank(), mortar.coarse, half, time,
              rhsContext);
      Eigen::MatrixXd coarseOutwardHalf;
      Eigen::MatrixXd coarseFluctuationHalf;

      if (coarseOwner == fineOwner) {
        if (!ownsCoarse) {
          continue;
        }
        const int fineLocal = directory.localIndex(fineFace.cell);
        const Eigen::MatrixXd& forward =
            half == 0 ? mortarTransfer_.forwardLower()
                      : mortarTransfer_.forwardUpper();
        Eigen::MatrixXd coarseStateOnHalf;
        if (eulerEquation != nullptr) {
          coarseStateOnHalf = projectAdmissibleEulerMortarState2D(
                                  *eulerEquation, forward, coarseFaceState,
                                  coarseCellAverage, mortarContext)
                                  .stateOnMortar;
        } else if (multicomponentEquation != nullptr) {
          coarseStateOnHalf =
              projectAdmissibleMulticomponentEulerMortarState2D(
                  *multicomponentEquation, forward, coarseFaceState,
                  coarseMulticomponentAverage, mortarContext)
                  .stateOnMortar;
        } else if (pressureEquilibriumEquation != nullptr) {
          coarseStateOnHalf =
              projectAdmissiblePressureEquilibriumMortarState2D(
                  *pressureEquilibriumEquation, forward,
                  coarseFaceState, coarsePressureEquilibriumAverage,
                  mortarContext)
                  .stateOnMortar;
        } else {
          coarseStateOnHalf = forward * coarseFaceState;
        }
        Eigen::MatrixXd fineMetricFlux(nfp, numVariables());
        if (nonconservativeEquation != nullptr) {
          coarseFluctuationHalf =
              Eigen::MatrixXd::Zero(nfp, numVariables());
        }
        for (int fineNode = 0; fineNode < nfp; ++fineNode) {
          const int alignedNode = mortar.fineNodesReversed
                                      ? nfp - 1 - fineNode
                                      : fineNode;
          const int fineVolumeNode =
              faceNodeIndices(fineFace.localFace, fineNode);
          const Eigen::VectorXd fineState =
              stateAtNode(localState, fineVolumeNode, fineLocal);
          const Eigen::VectorXd coarseState =
              coarseStateOnHalf.row(alignedNode).transpose();
          const int fineFaceRow = fineFace.localFace * nfp + fineNode;
          const Eigen::Vector2d fineNormal(
              localElements.faceNormalsX(fineFaceRow, fineLocal),
              localElements.faceNormalsY(fineFaceRow, fineLocal));
          Eigen::VectorXd unitFlux;
          try {
            unitFlux = numericalFlux().evaluate(
                equation(), fineState, coarseState, fineNormal);
          } catch (const std::exception& error) {
            rethrowEulerMortarFailure(
                "Distributed adaptive local mortar numerical flux failed",
                mortarContext, error);
          }
          validateFluxSize(unitFlux, numVariables(),
                           "Distributed adaptive local mortar numerical");
          fineMetricFlux.row(fineNode) =
              (localElements.faceJacobians(fineFaceRow, fineLocal) *
               unitFlux)
                  .transpose();
          addMetricFaceDelta(fineLocal, fineFace.localFace, fineNode,
                             fineState,
                             fineMetricFlux.row(fineNode).transpose());
          if (nonconservativeEquation != nullptr) {
            const double fineSurfaceJacobian =
                localElements.faceJacobians(fineFaceRow, fineLocal);
            const Eigen::VectorXd fineFluctuation =
                nonconservativeEquation->
                    nonconservativeInterfaceFluctuation(
                        fineState, coarseState, fineNormal);
            addMetricNonconservativeDelta(
                fineLocal, fineFace.localFace, fineNode,
                fineSurfaceJacobian * fineFluctuation);
            const Eigen::VectorXd coarseFluctuation =
                nonconservativeEquation->
                    nonconservativeInterfaceFluctuation(
                        coarseState, fineState, -fineNormal);
            coarseFluctuationHalf.row(alignedNode) =
                (fineSurfaceJacobian * coarseFluctuation).transpose();
          }
        }
        const Eigen::MatrixXd alignedFineFlux =
            mortar.fineNodesReversed ? reverseRows(fineMetricFlux)
                                     : fineMetricFlux;
        coarseOutwardHalf = -alignedFineFlux;
      } else if (ownsFine) {
        const int relationIndex = remoteRelationByFaces.at(
            std::make_pair(fineFace, mortar.coarse));
        const int fineLocal = directory.localIndex(fineFace.cell);
        const Eigen::MatrixXd& fineMetricFlux =
            remoteRelationFluxes[static_cast<std::size_t>(relationIndex)];
        for (int fineNode = 0; fineNode < nfp; ++fineNode) {
          const int fineVolumeNode =
              faceNodeIndices(fineFace.localFace, fineNode);
          const Eigen::VectorXd fineState =
              stateAtNode(localState, fineVolumeNode, fineLocal);
          addMetricFaceDelta(
              fineLocal, fineFace.localFace, fineNode,
              fineState,
              fineMetricFlux.row(fineNode).transpose());
          addNonconservativeDelta(
              fineLocal, fineFace.localFace, fineNode, fineState,
              remoteStates[static_cast<std::size_t>(relationIndex)]
                  .row(fineNode)
                  .transpose());
        }
      } else if (ownsCoarse) {
        const int relationIndex = remoteRelationByFaces.at(
            std::make_pair(mortar.coarse, fineFace));
        coarseOutwardHalf = remoteRelationFluxes[
            static_cast<std::size_t>(relationIndex)];
        if (nonconservativeEquation != nullptr) {
          const Eigen::MatrixXd& forward =
              half == 0 ? mortarTransfer_.forwardLower()
                        : mortarTransfer_.forwardUpper();
          const Eigen::MatrixXd coarseStateOnHalf =
              pressureEquilibriumEquation != nullptr
                  ? projectAdmissiblePressureEquilibriumMortarState2D(
                        *pressureEquilibriumEquation, forward,
                        coarseFaceState,
                        coarsePressureEquilibriumAverage,
                        mortarContext)
                        .stateOnMortar
                  : forward * coarseFaceState;
          const Eigen::MatrixXd& remoteFineState =
              remoteStates[static_cast<std::size_t>(relationIndex)];
          coarseFluctuationHalf =
              Eigen::MatrixXd::Zero(nfp, numVariables());
          for (int alignedNode = 0; alignedNode < nfp; ++alignedNode) {
            const int coarseFaceRow =
                mortar.coarse.localFace * nfp + alignedNode;
            const Eigen::Vector2d coarseNormal(
                localElements.faceNormalsX(coarseFaceRow, coarseLocal),
                localElements.faceNormalsY(coarseFaceRow, coarseLocal));
            const double halfSurfaceJacobian =
                0.5 * localElements.faceJacobians(
                          coarseFaceRow, coarseLocal);
            const Eigen::VectorXd fluctuation =
                nonconservativeEquation->
                    nonconservativeInterfaceFluctuation(
                        coarseStateOnHalf.row(alignedNode).transpose(),
                        remoteFineState.row(alignedNode).transpose(),
                        coarseNormal);
            coarseFluctuationHalf.row(alignedNode) =
                (halfSurfaceJacobian * fluctuation).transpose();
          }
        }
      }

      if (ownsCoarse && coarseOutwardHalf.size() != 0) {
        coarseMetricFlux += 2.0 * reverse * coarseOutwardHalf;
      }
      if (ownsCoarse && coarseFluctuationHalf.size() != 0) {
        coarseMetricFluctuation +=
            2.0 * reverse * coarseFluctuationHalf;
      }
    }

    if (ownsCoarse) {
      for (int coarseNode = 0; coarseNode < nfp; ++coarseNode) {
        const int coarseVolumeNode =
            faceNodeIndices(mortar.coarse.localFace, coarseNode);
        addMetricFaceDelta(
            coarseLocal, mortar.coarse.localFace, coarseNode,
            stateAtNode(localState, coarseVolumeNode, coarseLocal),
            coarseMetricFlux.row(coarseNode).transpose());
        if (nonconservativeEquation != nullptr) {
          addMetricNonconservativeDelta(
              coarseLocal, mortar.coarse.localFace, coarseNode,
              coarseMetricFluctuation.row(coarseNode).transpose());
        }
      }
    }
  }

  const Eigen::MatrixXd& lift = reference_.liftMatrix();
  for (int variable = 0; variable < numVariables(); ++variable) {
    rhs.var(variable) -=
        lift * faceFluxDeltas[static_cast<std::size_t>(variable)];
  }
  addSourceTerm(rhs, localState, localElements, time);
  return rhs;
}

double AdaptiveDGSpatialOperator2D::estimateHyperbolicDt(
    const AdaptiveAMRState2D& state, double cfl) const {
  return estimateHyperbolicDt(state.solution(), state.geometry(),
                              state.connectivity(), cfl);
}

double AdaptiveDGSpatialOperator2D::estimateHyperbolicDt(
    const AdaptiveField2D& state,
    const AdaptiveLeafGeometry2D& geometry,
    const QuadForestConnectivity2D& connectivity,
    double cfl) const {
  validateState(state, geometry, connectivity);
  if (!(cfl > 0.0) || !std::isfinite(cfl)) {
    throw std::invalid_argument(
        "Adaptive estimateHyperbolicDt requires finite cfl > 0.");
  }

  const ElementGeometryCache2D& elements = geometry.elements();
  const double spectralScale =
      static_cast<double>(2 * reference_.degree() + 1);
  double maxTransportScale = 0.0;
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const Eigen::VectorXd nodalState =
          stateAtNode(state, node, element);
      const Eigen::Vector2d rDirection(elements.rx(node, element),
                                       elements.ry(node, element));
      const Eigen::Vector2d sDirection(elements.sx(node, element),
                                       elements.sy(node, element));
      const double waveSpeedR = equation().maxWaveSpeed(
          nodalState, nodalState, rDirection);
      const double waveSpeedS = equation().maxWaveSpeed(
          nodalState, nodalState, sDirection);
      const double transportScale = 0.5 * (waveSpeedR + waveSpeedS);
      if (!std::isfinite(transportScale) || transportScale < 0.0) {
        throw std::runtime_error(
            "Adaptive CFL estimation produced an invalid transport scale.");
      }
      maxTransportScale =
          std::max(maxTransportScale, transportScale);
    }
  }

  if (maxTransportScale == 0.0) {
    return std::numeric_limits<double>::infinity();
  }
  return cfl / (spectralScale * maxTransportScale);
}

double AdaptiveDGSpatialOperator2D::estimateDistributedHyperbolicDt(
    const Field2D& localState,
    const AdaptiveLeafGeometry2D& globalGeometry,
    const DistributedLeafDirectory2D& directory, double cfl,
    MPI_Comm communicator) const {
  if (globalGeometry.layout().numElements() !=
      directory.numGlobalLeaves()) {
    throw std::invalid_argument(
        "Distributed adaptive CFL global geometry/directory mismatch.");
  }
  for (const DistributedLeafRecord2D& leaf : directory.localRecords()) {
    if (leaf.globalLeafIndex < 0 ||
        leaf.globalLeafIndex >= directory.numGlobalLeaves() ||
        leaf.cell != globalGeometry.layout().cell(leaf.globalLeafIndex)) {
      throw std::invalid_argument(
          "Distributed adaptive CFL changed global leaf ordering.");
    }
  }
  return estimateDistributedHyperbolicDt(
      localState, extractOwnedGeometry(globalGeometry, directory),
      directory, cfl, communicator);
}

double AdaptiveDGSpatialOperator2D::estimateDistributedHyperbolicDt(
    const Field2D& localState,
    const ElementGeometryCache2D& localGeometry,
    const DistributedLeafDirectory2D& directory, double cfl,
    MPI_Comm communicator) const {
#if DGSEM_USE_MPI
  int communicatorRank = 0;
  int communicatorSize = 1;
  if (MPI_Comm_rank(communicator, &communicatorRank) != MPI_SUCCESS ||
      MPI_Comm_size(communicator, &communicatorSize) != MPI_SUCCESS) {
    throw std::runtime_error(
        "Distributed adaptive CFL could not query its communicator.");
  }
#else
  const int communicatorRank = 0;
  const int communicatorSize = 1;
#endif
  if (communicatorRank != directory.rank() ||
      communicatorSize != directory.size()) {
    throw std::invalid_argument(
        "Distributed adaptive CFL communicator/directory mismatch.");
  }
  if (!(cfl > 0.0) || !std::isfinite(cfl)) {
    throw std::invalid_argument(
        "Distributed adaptive CFL requires finite cfl > 0.");
  }
  if (localGeometry.rx.cols() != directory.numLocalLeaves() ||
      localGeometry.ry.cols() != directory.numLocalLeaves() ||
      localGeometry.sx.cols() != directory.numLocalLeaves() ||
      localGeometry.sy.cols() != directory.numLocalLeaves()) {
    throw std::invalid_argument(
        "Distributed adaptive CFL local geometry column mismatch.");
  }
  if (directory.numLocalLeaves() == 0) {
    if (!localState.empty()) {
      throw std::invalid_argument(
          "Distributed adaptive CFL expected an empty local field.");
    }
  } else if (localState.numVars() != numVariables() ||
             localState.numNodesPerElement() != numNodesPerElement() ||
             localState.numElements() != directory.numLocalLeaves()) {
    throw std::invalid_argument(
        "Distributed adaptive CFL local state shape mismatch.");
  }

  const ElementGeometryCache2D& elements = localGeometry;
  double localMaxTransportScale = 0.0;
  for (const DistributedLeafRecord2D& leaf : directory.localRecords()) {
    for (int node = 0; node < numNodesPerElement(); ++node) {
      const Eigen::VectorXd nodalState =
          stateAtNode(localState, node, leaf.ownerLocalIndex);
      const Eigen::Vector2d rDirection(
          elements.rx(node, leaf.ownerLocalIndex),
          elements.ry(node, leaf.ownerLocalIndex));
      const Eigen::Vector2d sDirection(
          elements.sx(node, leaf.ownerLocalIndex),
          elements.sy(node, leaf.ownerLocalIndex));
      double waveSpeedR = 0.0;
      double waveSpeedS = 0.0;
      try {
        waveSpeedR = equation().maxWaveSpeed(
            nodalState, nodalState, rDirection);
        waveSpeedS = equation().maxWaveSpeed(
            nodalState, nodalState, sDirection);
      } catch (const std::exception& error) {
        std::ostringstream message;
        message << "Distributed adaptive CFL state failure: rank="
                << directory.rank() << " cell=(root="
                << leaf.cell.rootId() << ",path="
                << leaf.cell.mortonPath() << ",level="
                << leaf.cell.level() << ") local_element="
                << leaf.ownerLocalIndex << " node=" << node
                << "; " << error.what();
        throw std::runtime_error(message.str());
      }
      const double transportScale = 0.5 * (waveSpeedR + waveSpeedS);
      if (!std::isfinite(transportScale) || transportScale < 0.0) {
        throw std::runtime_error(
            "Distributed adaptive CFL produced an invalid transport scale.");
      }
      localMaxTransportScale =
          std::max(localMaxTransportScale, transportScale);
    }
  }

  const double spectralScale =
      static_cast<double>(2 * reference_.degree() + 1);
  const double localDt =
      localMaxTransportScale == 0.0
          ? std::numeric_limits<double>::infinity()
          : cfl / (spectralScale * localMaxTransportScale);
  return mpiAllReduceMin(localDt, communicator);
}

}  // namespace dgsem
