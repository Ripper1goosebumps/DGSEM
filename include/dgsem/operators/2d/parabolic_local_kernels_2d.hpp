#pragma once

#include "dgsem/core/2d/field_2d.hpp"
#include "dgsem/core/2d/mesh_geometry_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"
#include "dgsem/equations/2d/compressible_viscous_diffusion_model_2d.hpp"
#include "dgsem/operators/2d/parabolic_gradient_2d.hpp"

namespace dgsem {

class Mesh2D;

// Physical viscous fluxes evaluated at every volume node. This container is
// deliberately independent of mesh topology so the same local kernels can be
// used by fixed and adaptive operators.
struct ViscousFluxField2D {
  Field2D fluxX;
  Field2D fluxY;
};

Field2D computeNavierStokesGradientVariables2D(
    const CompressibleViscousDiffusionModel2D& diffusion,
    const Field2D& conservativeState);

ParabolicGradient2D computeBR1VolumeGradient2D(
    const OrthonormalLegendre2D& reference,
    const Field2D& gradientVariables,
    const Mesh2D& mesh);

ParabolicGradient2D computeBR1VolumeGradient2D(
    const OrthonormalLegendre2D& reference,
    const Field2D& gradientVariables,
    const ElementGeometryCache2D& geometry);

ViscousFluxField2D computeNavierStokesViscousFluxes2D(
    const CompressibleViscousDiffusionModel2D& diffusion,
    const Field2D& gradientVariables,
    const ParabolicGradient2D& gradient);

Field2D computeViscousVolumeDivergence2D(
    const OrthonormalLegendre2D& reference,
    const ViscousFluxField2D& viscousFluxes,
    const Mesh2D& mesh);

Field2D computeViscousVolumeDivergence2D(
    const OrthonormalLegendre2D& reference,
    const ViscousFluxField2D& viscousFluxes,
    const ElementGeometryCache2D& geometry);

double estimateParabolicDt2D(
    const OrthonormalLegendre2D& reference,
    const CompressibleViscousDiffusionModel2D& diffusion,
    const Field2D& conservativeState,
    const Mesh2D& mesh,
    double cflParabolic);

double estimateParabolicDt2D(
    const OrthonormalLegendre2D& reference,
    const CompressibleViscousDiffusionModel2D& diffusion,
    const Field2D& conservativeState,
    const ElementGeometryCache2D& geometry,
    double cflParabolic);

}  // namespace dgsem
