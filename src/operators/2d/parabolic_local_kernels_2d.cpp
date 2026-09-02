#include "dgsem/operators/2d/parabolic_local_kernels_2d.hpp"

#include "dgsem/core/2d/mesh_2d.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace dgsem {
namespace {

Eigen::VectorXd fieldAtNode(const Field2D& field, int node, int element) {
  Eigen::VectorXd values(field.numVars());
  for (int variable = 0; variable < field.numVars(); ++variable) {
    values(variable) = field.var(variable)(node, element);
  }
  return values;
}

void validateFieldShape(const Field2D& field, int expectedVariables,
                        int expectedNodes, const char* context) {
  if (field.numVars() != expectedVariables ||
      field.numNodesPerElement() != expectedNodes ||
      field.numElements() < 1) {
    throw std::invalid_argument(std::string(context) +
                                ": field shape mismatch.");
  }
}

void validateMetricShape(const Eigen::MatrixXd& metric, int numNodes,
                         int numElements, const char* name,
                         const char* context) {
  if (metric.rows() != numNodes || metric.cols() != numElements) {
    throw std::invalid_argument(std::string(context) + ": " + name +
                                " metric shape mismatch.");
  }
}

void validateVolumeMetrics(const Eigen::MatrixXd& rx,
                           const Eigen::MatrixXd& sx,
                           const Eigen::MatrixXd& ry,
                           const Eigen::MatrixXd& sy,
                           int numNodes, int numElements,
                           const char* context) {
  validateMetricShape(rx, numNodes, numElements, "rx", context);
  validateMetricShape(sx, numNodes, numElements, "sx", context);
  validateMetricShape(ry, numNodes, numElements, "ry", context);
  validateMetricShape(sy, numNodes, numElements, "sy", context);
}

ParabolicGradient2D computeVolumeGradient(
    const OrthonormalLegendre2D& reference,
    const Field2D& gradientVariables,
    const Eigen::MatrixXd& rx,
    const Eigen::MatrixXd& sx,
    const Eigen::MatrixXd& ry,
    const Eigen::MatrixXd& sy) {
  validateFieldShape(gradientVariables, gradientVariables.numVars(),
                     reference.numNodes(),
                     "computeBR1VolumeGradient2D");
  validateVolumeMetrics(rx, sx, ry, sy,
                        gradientVariables.numNodesPerElement(),
                        gradientVariables.numElements(),
                        "computeBR1VolumeGradient2D");

  const Eigen::MatrixXd& derivativeR =
      reference.differentiationMatrixR();
  const Eigen::MatrixXd& derivativeS =
      reference.differentiationMatrixS();
  ParabolicGradient2D gradient(
      gradientVariables.numVars(),
      gradientVariables.numNodesPerElement(),
      gradientVariables.numElements());
  for (int variable = 0; variable < gradientVariables.numVars();
       ++variable) {
    const Eigen::MatrixXd derivativeReferenceR =
        derivativeR * gradientVariables.var(variable);
    const Eigen::MatrixXd derivativeReferenceS =
        derivativeS * gradientVariables.var(variable);
    gradient.dWdx().var(variable) =
        (rx.array() * derivativeReferenceR.array() +
         sx.array() * derivativeReferenceS.array())
            .matrix();
    gradient.dWdy().var(variable) =
        (ry.array() * derivativeReferenceR.array() +
         sy.array() * derivativeReferenceS.array())
            .matrix();
  }
  return gradient;
}

Field2D computeVolumeDivergence(
    const OrthonormalLegendre2D& reference,
    const ViscousFluxField2D& viscousFluxes,
    const Eigen::MatrixXd& rx,
    const Eigen::MatrixXd& sx,
    const Eigen::MatrixXd& ry,
    const Eigen::MatrixXd& sy) {
  viscousFluxes.fluxX.assertCompatible(
      viscousFluxes.fluxY, "computeViscousVolumeDivergence2D");
  validateFieldShape(viscousFluxes.fluxX,
                     viscousFluxes.fluxX.numVars(),
                     reference.numNodes(),
                     "computeViscousVolumeDivergence2D");
  validateVolumeMetrics(rx, sx, ry, sy,
                        viscousFluxes.fluxX.numNodesPerElement(),
                        viscousFluxes.fluxX.numElements(),
                        "computeViscousVolumeDivergence2D");

  const Eigen::MatrixXd& derivativeR =
      reference.differentiationMatrixR();
  const Eigen::MatrixXd& derivativeS =
      reference.differentiationMatrixS();
  Field2D divergence(
      viscousFluxes.fluxX.numVars(),
      viscousFluxes.fluxX.numNodesPerElement(),
      viscousFluxes.fluxX.numElements());
  for (int variable = 0; variable < divergence.numVars(); ++variable) {
    const Eigen::MatrixXd derivativeFluxXReferenceR =
        derivativeR * viscousFluxes.fluxX.var(variable);
    const Eigen::MatrixXd derivativeFluxXReferenceS =
        derivativeS * viscousFluxes.fluxX.var(variable);
    const Eigen::MatrixXd derivativeFluxYReferenceR =
        derivativeR * viscousFluxes.fluxY.var(variable);
    const Eigen::MatrixXd derivativeFluxYReferenceS =
        derivativeS * viscousFluxes.fluxY.var(variable);
    divergence.var(variable) =
        (rx.array() * derivativeFluxXReferenceR.array() +
         sx.array() * derivativeFluxXReferenceS.array() +
         ry.array() * derivativeFluxYReferenceR.array() +
         sy.array() * derivativeFluxYReferenceS.array())
            .matrix();
  }
  return divergence;
}

double estimateDt(const OrthonormalLegendre2D& reference,
                  const CompressibleViscousDiffusionModel2D& diffusion,
                  const Field2D& conservativeState,
                  const Eigen::MatrixXd& rx,
                  const Eigen::MatrixXd& sx,
                  const Eigen::MatrixXd& ry,
                  const Eigen::MatrixXd& sy,
                  double cflParabolic) {
  validateFieldShape(conservativeState, diffusion.numVars(),
                     reference.numNodes(), "estimateParabolicDt2D");
  validateVolumeMetrics(rx, sx, ry, sy,
                        conservativeState.numNodesPerElement(),
                        conservativeState.numElements(),
                        "estimateParabolicDt2D");
  if (cflParabolic <= 0.0) {
    throw std::invalid_argument(
        "estimateParabolicDt2D requires cflParabolic > 0.");
  }

  const double nodesPerDirection =
      static_cast<double>(reference.degree() + 1);
  const double spectralScale =
      nodesPerDirection * nodesPerDirection *
      nodesPerDirection * nodesPerDirection;
  double maximumDiffusiveScale = 0.0;
  for (int element = 0; element < conservativeState.numElements();
       ++element) {
    for (int node = 0; node < conservativeState.numNodesPerElement();
         ++node) {
      const double diffusivity =
          diffusion.maxDiffusivity(
              fieldAtNode(conservativeState, node, element));
      const double rMetricSquared =
          rx(node, element) * rx(node, element) +
          ry(node, element) * ry(node, element);
      const double sMetricSquared =
          sx(node, element) * sx(node, element) +
          sy(node, element) * sy(node, element);
      maximumDiffusiveScale = std::max(
          maximumDiffusiveScale,
          0.25 * diffusivity *
              (rMetricSquared + sMetricSquared));
    }
  }

  if (maximumDiffusiveScale == 0.0) {
    return std::numeric_limits<double>::infinity();
  }
  return cflParabolic /
         (spectralScale * maximumDiffusiveScale);
}

}  // namespace

Field2D computeNavierStokesGradientVariables2D(
    const CompressibleViscousDiffusionModel2D& diffusion,
    const Field2D& conservativeState) {
  validateFieldShape(conservativeState, diffusion.numVars(),
                     conservativeState.numNodesPerElement(),
                     "computeNavierStokesGradientVariables2D");
  Field2D gradientVariables(
      diffusion.numGradientVars(),
      conservativeState.numNodesPerElement(),
      conservativeState.numElements());
  for (int element = 0; element < conservativeState.numElements();
       ++element) {
    for (int node = 0; node < conservativeState.numNodesPerElement();
         ++node) {
      const Eigen::VectorXd transformed =
          diffusion.gradientVariables(
              fieldAtNode(conservativeState, node, element));
      for (int variable = 0; variable < diffusion.numGradientVars();
           ++variable) {
        gradientVariables.var(variable)(node, element) =
            transformed(variable);
      }
    }
  }
  return gradientVariables;
}

ParabolicGradient2D computeBR1VolumeGradient2D(
    const OrthonormalLegendre2D& reference,
    const Field2D& gradientVariables,
    const Mesh2D& mesh) {
  return computeVolumeGradient(
      reference, gradientVariables, mesh.rx(), mesh.sx(),
      mesh.ry(), mesh.sy());
}

ParabolicGradient2D computeBR1VolumeGradient2D(
    const OrthonormalLegendre2D& reference,
    const Field2D& gradientVariables,
    const ElementGeometryCache2D& geometry) {
  return computeVolumeGradient(
      reference, gradientVariables, geometry.rx, geometry.sx,
      geometry.ry, geometry.sy);
}

ViscousFluxField2D computeNavierStokesViscousFluxes2D(
    const CompressibleViscousDiffusionModel2D& diffusion,
    const Field2D& gradientVariables,
    const ParabolicGradient2D& gradient) {
  validateFieldShape(gradientVariables, diffusion.numGradientVars(),
                     gradientVariables.numNodesPerElement(),
                     "computeNavierStokesViscousFluxes2D");
  if (gradient.numGradientVars() != diffusion.numGradientVars() ||
      gradient.numNodesPerElement() !=
          gradientVariables.numNodesPerElement() ||
      gradient.numElements() != gradientVariables.numElements()) {
    throw std::invalid_argument(
        "computeNavierStokesViscousFluxes2D: gradient shape mismatch.");
  }

  ViscousFluxField2D result{
      Field2D(diffusion.numVars(),
              gradientVariables.numNodesPerElement(),
              gradientVariables.numElements()),
      Field2D(diffusion.numVars(),
              gradientVariables.numNodesPerElement(),
              gradientVariables.numElements())};
  for (int element = 0; element < gradientVariables.numElements();
       ++element) {
    for (int node = 0; node < gradientVariables.numNodesPerElement();
         ++node) {
      const Eigen::VectorXd variables =
          fieldAtNode(gradientVariables, node, element);
      const Eigen::VectorXd gradientX =
          fieldAtNode(gradient.dWdx(), node, element);
      const Eigen::VectorXd gradientY =
          fieldAtNode(gradient.dWdy(), node, element);
      const Eigen::VectorXd fluxX =
          diffusion.viscousFluxX(variables, gradientX, gradientY);
      const Eigen::VectorXd fluxY =
          diffusion.viscousFluxY(variables, gradientX, gradientY);
      for (int variable = 0; variable < diffusion.numVars();
           ++variable) {
        result.fluxX.var(variable)(node, element) = fluxX(variable);
        result.fluxY.var(variable)(node, element) = fluxY(variable);
      }
    }
  }
  return result;
}

Field2D computeViscousVolumeDivergence2D(
    const OrthonormalLegendre2D& reference,
    const ViscousFluxField2D& viscousFluxes,
    const Mesh2D& mesh) {
  return computeVolumeDivergence(
      reference, viscousFluxes, mesh.rx(), mesh.sx(),
      mesh.ry(), mesh.sy());
}

Field2D computeViscousVolumeDivergence2D(
    const OrthonormalLegendre2D& reference,
    const ViscousFluxField2D& viscousFluxes,
    const ElementGeometryCache2D& geometry) {
  return computeVolumeDivergence(
      reference, viscousFluxes, geometry.rx, geometry.sx,
      geometry.ry, geometry.sy);
}

double estimateParabolicDt2D(
    const OrthonormalLegendre2D& reference,
    const CompressibleViscousDiffusionModel2D& diffusion,
    const Field2D& conservativeState,
    const Mesh2D& mesh,
    double cflParabolic) {
  return estimateDt(reference, diffusion, conservativeState,
                    mesh.rx(), mesh.sx(), mesh.ry(), mesh.sy(),
                    cflParabolic);
}

double estimateParabolicDt2D(
    const OrthonormalLegendre2D& reference,
    const CompressibleViscousDiffusionModel2D& diffusion,
    const Field2D& conservativeState,
    const ElementGeometryCache2D& geometry,
    double cflParabolic) {
  return estimateDt(reference, diffusion, conservativeState,
                    geometry.rx, geometry.sx, geometry.ry, geometry.sy,
                    cflParabolic);
}

}  // namespace dgsem
