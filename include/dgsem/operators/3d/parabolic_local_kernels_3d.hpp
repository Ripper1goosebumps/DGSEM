#pragma once

#include "dgsem/core/3d/mesh_3d.hpp"
#include "dgsem/core/3d/reference_element_3d.hpp"
#include "dgsem/equations/3d/compressible_viscous_diffusion_model_3d.hpp"
#include "dgsem/operators/3d/parabolic_gradient_3d.hpp"

namespace dgsem {

struct ViscousFluxField3D {
  Field3D fluxX, fluxY, fluxZ;
};

// Finite positive nodal J and consistent inverse metrics Ja/J. Curved metrics
// must additionally satisfy the discrete metric identities and face traces;
// BR1 checks those once at operator construction.
void validateParabolicMesh3D(const OrthonormalLegendre3D& reference,
                            const Mesh3D& mesh);
// Retained for callers that explicitly require the old affine-only subset.
void validateAffineParabolicMesh3D(const OrthonormalLegendre3D& reference,
                                  const Mesh3D& mesh);
Field3D computeNavierStokesGradientVariables3D(
    const CompressibleViscousDiffusionModel3D& diffusion, const Field3D& state);
ParabolicGradient3D computeBR1VolumeGradient3D(
    const OrthonormalLegendre3D& reference, const Field3D& w, const Mesh3D& mesh);
ViscousFluxField3D computeNavierStokesViscousFluxes3D(
    const CompressibleViscousDiffusionModel3D& diffusion, const Field3D& w,
    const ParabolicGradient3D& gradient);
Field3D computeViscousVolumeDivergence3D(
    const OrthonormalLegendre3D& reference, const ViscousFluxField3D& flux,
    const Mesh3D& mesh);

// Conservative explicit BR1 scale: on orthogonal Cartesian cells,
// dt = CFL_v / ((N+1)^4 * max(nu * (1/hx^2+1/hy^2+1/hz^2))).
// Uses the maximum pointwise inverse-metric bound, including cross products,
// on affine or curved cells. A conservative explicit estimate, not a sharp
// spectral stability guarantee for arbitrarily distorted meshes.
// Zero diffusivity returns +infinity, not a disabled hyperbolic constraint.
double estimateParabolicDt3D(
    const OrthonormalLegendre3D& reference,
    const CompressibleViscousDiffusionModel3D& diffusion,
    const Field3D& state, const Mesh3D& mesh, double cflParabolic);

}  // namespace dgsem
