#include "dgsem/operators/3d/parabolic_local_kernels_3d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace dgsem {
namespace {

void validateField(const Field3D& field, int vars, int nodes, int elements) {
  if (field.empty() || field.numVars() != vars ||
      field.numNodesPerElement() != nodes || field.numElements() != elements) {
    throw std::invalid_argument("Parabolic3D: field shape mismatch.");
  }
  for (int v = 0; v < vars; ++v) {
    if (!field.var(v).allFinite()) {
      throw std::invalid_argument("Parabolic3D: field must be finite.");
    }
  }
}

void validateVector(const Eigen::VectorXd& value, int size) {
  if (value.size() != size || !value.allFinite()) {
    throw std::invalid_argument("Parabolic3D: invalid constitutive-model output.");
  }
}

}  // namespace

void validateParabolicMesh3D(const OrthonormalLegendre3D& reference,
                            const Mesh3D& mesh) {
  if (mesh.numElements() <= 0 || mesh.numNodesPerElement() != reference.numNodes() ||
      mesh.numFaceNodes() != reference.numFaceNodes()) {
    throw std::invalid_argument("Parabolic3D: reference/mesh shape mismatch.");
  }
  const Eigen::MatrixXd* metrics[] = {
      &mesh.jacobians(), &mesh.rx(), &mesh.sx(), &mesh.tx(),
      &mesh.ry(), &mesh.sy(), &mesh.ty(), &mesh.rz(), &mesh.sz(), &mesh.tz(),
      &mesh.ja1x(), &mesh.ja1y(), &mesh.ja1z(), &mesh.ja2x(), &mesh.ja2y(),
      &mesh.ja2z(), &mesh.ja3x(), &mesh.ja3y(), &mesh.ja3z()};
  for (const auto* metric : metrics) {
    if (metric->rows() != reference.numNodes() ||
        metric->cols() != mesh.numElements() || !metric->allFinite()) {
      throw std::invalid_argument("Parabolic3D: invalid mesh metrics.");
    }
  }
  if ((mesh.jacobians().array() <= 0.0).any()) {
    throw std::invalid_argument("Parabolic3D: require positive Jacobians.");
  }
  // Gradient and conservative divergence must use the same discrete metric
  // tensor. In particular, do not substitute pointwise cross-product inverse
  // metrics for invariant-curl Ja/J on a curved element.
  const int inverseIndex[] = {1,4,7,2,5,8,3,6,9};
  for (int e = 0; e < mesh.numElements(); ++e) {
    double scale = 0;
    for (int m = 10; m < 19; ++m)
      scale = std::max(scale, metrics[m]->col(e).cwiseAbs().maxCoeff());
    for (int m = 0; m < 9; ++m) {
      if ((metrics[10+m]->col(e).array() - mesh.jacobians().col(e).array() *
           metrics[inverseIndex[m]]->col(e).array()).abs().maxCoeff() > 2e-11*scale)
        throw std::invalid_argument("Parabolic3D: inverse metrics must equal discrete Ja/J.");
    }
  }
}

void validateAffineParabolicMesh3D(const OrthonormalLegendre3D& reference,
                                  const Mesh3D& mesh) {
  validateParabolicMesh3D(reference, mesh);
  const Eigen::MatrixXd* metrics[] = {
      &mesh.jacobians(), &mesh.rx(), &mesh.sx(), &mesh.tx(),
      &mesh.ry(), &mesh.sy(), &mesh.ty(), &mesh.rz(), &mesh.sz(), &mesh.tz(),
      &mesh.ja1x(), &mesh.ja1y(), &mesh.ja1z(), &mesh.ja2x(), &mesh.ja2y(),
      &mesh.ja2z(), &mesh.ja3x(), &mesh.ja3y(), &mesh.ja3z()};
  for (int e = 0; e < mesh.numElements(); ++e) {
    // Scale each tensor as a whole, allowing roundoff in zero off-diagonal
    // entries of an affine rotation without relaxing checks on small cells.
    double inverseScale = 0.0, contravariantScale = 0.0;
    for (int m = 1; m < 10; ++m) inverseScale = std::max(inverseScale, metrics[m]->col(e).cwiseAbs().maxCoeff());
    for (int m = 10; m < 19; ++m) contravariantScale = std::max(contravariantScale, metrics[m]->col(e).cwiseAbs().maxCoeff());
    for (int m = 0; m < 19; ++m) {
      const auto& metric = *metrics[m];
      const double scale = m == 0 ? metric.col(e).cwiseAbs().maxCoeff() :
          (m < 10 ? inverseScale : contravariantScale);
      if ((metric.col(e).array() - metric(0, e)).abs().maxCoeff() > 1.0e-11 * scale) {
        throw std::invalid_argument(
            "Parabolic3D: this caller explicitly requires affine element metrics.");
      }
    }
  }
}

Field3D computeNavierStokesGradientVariables3D(
    const CompressibleViscousDiffusionModel3D& diffusion, const Field3D& state) {
  validateField(state, diffusion.numVars(), state.numNodesPerElement(), state.numElements());
  Field3D w(diffusion.numGradientVars(), state.numNodesPerElement(), state.numElements());
  Eigen::VectorXd u(diffusion.numVars());
  for (int e = 0; e < state.numElements(); ++e) {
    for (int q = 0; q < state.numNodesPerElement(); ++q) {
      for (int v = 0; v < u.size(); ++v) u(v) = state.var(v)(q, e);
      const Eigen::VectorXd value = diffusion.gradientVariables(u);
      validateVector(value, w.numVars());
      for (int v = 0; v < w.numVars(); ++v) w.var(v)(q, e) = value(v);
    }
  }
  return w;
}

ParabolicGradient3D computeBR1VolumeGradient3D(
    const OrthonormalLegendre3D& reference, const Field3D& w, const Mesh3D& mesh) {
  validateParabolicMesh3D(reference, mesh);
  validateField(w, w.numVars(), reference.numNodes(), mesh.numElements());
  auto gradient = ParabolicGradient3D::zerosLike(w);
  const int n = reference.numNodes1D();
  const auto& d = reference.differentiationMatrix1D();
  for (int v = 0; v < w.numVars(); ++v) {
    for (int e = 0; e < mesh.numElements(); ++e) {
      for (int k = 0; k < n; ++k) for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
        const int q = i + n * (j + n * k);
        double dr = 0.0, ds = 0.0, dt = 0.0;
        // D*1=0 analytically. Evaluate D(W-W_q) to preserve a constant
        // species fraction EXACTLY, including Y=1 on a pure-material state.
        // A row-sum roundoff residual would otherwise create an artificial
        // diffusive flux of an exactly absent species.
        const double center = w.var(v)(q, e);
        for (int l = 0; l < n; ++l) {
          dr += d(i, l) * (w.var(v)(l + n * (j + n * k), e) - center);
          ds += d(j, l) * (w.var(v)(i + n * (l + n * k), e) - center);
          dt += d(k, l) * (w.var(v)(i + n * (j + n * l), e) - center);
        }
        // Transpose metric action AFTER differentiation, as in Trixi's
        // calc_volume_integral_gradient!, written here in strong SBP form.
        // Moving Ja inside D is not a discrete product rule on curved cells.
        gradient.dWdx().var(v)(q, e) = mesh.rx()(q, e) * dr + mesh.sx()(q, e) * ds + mesh.tx()(q, e) * dt;
        gradient.dWdy().var(v)(q, e) = mesh.ry()(q, e) * dr + mesh.sy()(q, e) * ds + mesh.ty()(q, e) * dt;
        gradient.dWdz().var(v)(q, e) = mesh.rz()(q, e) * dr + mesh.sz()(q, e) * ds + mesh.tz()(q, e) * dt;
      }
    }
  }
  return gradient;
}

ViscousFluxField3D computeNavierStokesViscousFluxes3D(
    const CompressibleViscousDiffusionModel3D& diffusion, const Field3D& w,
    const ParabolicGradient3D& gradient) {
  gradient.assertCompatible(gradient, "computeNavierStokesViscousFluxes3D");
  w.assertCompatible(gradient.dWdx(), "computeNavierStokesViscousFluxes3D");
  validateField(w, diffusion.numGradientVars(), w.numNodesPerElement(), w.numElements());
  validateField(gradient.dWdx(), w.numVars(), w.numNodesPerElement(), w.numElements());
  validateField(gradient.dWdy(), w.numVars(), w.numNodesPerElement(), w.numElements());
  validateField(gradient.dWdz(), w.numVars(), w.numNodesPerElement(), w.numElements());
  ViscousFluxField3D result{Field3D(diffusion.numVars(), w.numNodesPerElement(), w.numElements()),
      Field3D(diffusion.numVars(), w.numNodesPerElement(), w.numElements()),
      Field3D(diffusion.numVars(), w.numNodesPerElement(), w.numElements())};
  Eigen::VectorXd value(w.numVars()), dx(w.numVars()), dy(w.numVars()), dz(w.numVars());
  for (int e = 0; e < w.numElements(); ++e) for (int q = 0; q < w.numNodesPerElement(); ++q) {
    for (int v = 0; v < w.numVars(); ++v) {
      value(v) = w.var(v)(q, e);
      dx(v) = gradient.dWdx().var(v)(q, e);
      dy(v) = gradient.dWdy().var(v)(q, e);
      dz(v) = gradient.dWdz().var(v)(q, e);
    }
    const Eigen::VectorXd fx = diffusion.viscousFluxX(value, dx, dy, dz);
    const Eigen::VectorXd fy = diffusion.viscousFluxY(value, dx, dy, dz);
    const Eigen::VectorXd fz = diffusion.viscousFluxZ(value, dx, dy, dz);
    validateVector(fx, diffusion.numVars());
    validateVector(fy, diffusion.numVars());
    validateVector(fz, diffusion.numVars());
    for (int v = 0; v < diffusion.numVars(); ++v) {
      result.fluxX.var(v)(q, e) = fx(v);
      result.fluxY.var(v)(q, e) = fy(v);
      result.fluxZ.var(v)(q, e) = fz(v);
    }
  }
  return result;
}

Field3D computeViscousVolumeDivergence3D(
    const OrthonormalLegendre3D& reference, const ViscousFluxField3D& flux,
    const Mesh3D& mesh) {
  validateParabolicMesh3D(reference, mesh);
  flux.fluxX.assertCompatible(flux.fluxY, "computeViscousVolumeDivergence3D");
  flux.fluxX.assertCompatible(flux.fluxZ, "computeViscousVolumeDivergence3D");
  for (const auto* f : {&flux.fluxX, &flux.fluxY, &flux.fluxZ}) {
    validateField(*f, flux.fluxX.numVars(), reference.numNodes(), mesh.numElements());
  }
  auto rhs = Field3D::zerosLike(flux.fluxX);
  const int n = reference.numNodes1D();
  const auto& d = reference.differentiationMatrix1D();
  for (int v = 0; v < rhs.numVars(); ++v) for (int e = 0; e < mesh.numElements(); ++e) {
    for (int k = 0; k < n; ++k) for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
      const int q = i + n * (j + n * k);
      double divergence = 0.0;
      for (int l = 0; l < n; ++l) {
        const int qr = l + n * (j + n * k);
        const int qs = i + n * (l + n * k);
        const int qt = i + n * (j + n * l);
        divergence += d(i, l) * (mesh.ja1x()(qr, e) * flux.fluxX.var(v)(qr, e) +
            mesh.ja1y()(qr, e) * flux.fluxY.var(v)(qr, e) + mesh.ja1z()(qr, e) * flux.fluxZ.var(v)(qr, e));
        divergence += d(j, l) * (mesh.ja2x()(qs, e) * flux.fluxX.var(v)(qs, e) +
            mesh.ja2y()(qs, e) * flux.fluxY.var(v)(qs, e) + mesh.ja2z()(qs, e) * flux.fluxZ.var(v)(qs, e));
        divergence += d(k, l) * (mesh.ja3x()(qt, e) * flux.fluxX.var(v)(qt, e) +
            mesh.ja3y()(qt, e) * flux.fluxY.var(v)(qt, e) + mesh.ja3z()(qt, e) * flux.fluxZ.var(v)(qt, e));
      }
      rhs.var(v)(q, e) = divergence / mesh.jacobians()(q, e);
    }
  }
  return rhs;
}

double estimateParabolicDt3D(
    const OrthonormalLegendre3D& reference,
    const CompressibleViscousDiffusionModel3D& diffusion,
    const Field3D& state, const Mesh3D& mesh, double cflParabolic) {
  validateParabolicMesh3D(reference, mesh);
  validateField(state, diffusion.numVars(), reference.numNodes(), mesh.numElements());
  if (!std::isfinite(cflParabolic) || !(cflParabolic > 0.0)) {
    throw std::invalid_argument("estimateParabolicDt3D: require finite CFL > 0.");
  }
  const double n = reference.numNodes1D();
  const double degreeScale = n * n * n * n;
  double maximumRate = 0.0;
  Eigen::VectorXd u(diffusion.numVars());
  for (int e = 0; e < mesh.numElements(); ++e) {
    for (int q = 0; q < reference.numNodes(); ++q) {
      for (int v = 0; v < u.size(); ++v) u(v) = state.var(v)(q, e);
      const double nu = diffusion.maxDiffusivity(u);
      if (!std::isfinite(nu) || nu < 0.0) {
        throw std::invalid_argument("estimateParabolicDt3D: invalid diffusivity.");
      }
      Eigen::Matrix3d inverse;
      inverse << mesh.rx()(q,e), mesh.ry()(q,e), mesh.rz()(q,e),
                 mesh.sx()(q,e), mesh.sy()(q,e), mesh.sz()(q,e),
                 mesh.tx()(q,e), mesh.ty()(q,e), mesh.tz()(q,e);
      const Eigen::Matrix3d metric = inverse * inverse.transpose();
      const double rate = 0.25 * nu * metric.cwiseAbs().sum() * degreeScale;
      if (!std::isfinite(rate) || rate < 0.0) {
        throw std::overflow_error("estimateParabolicDt3D: non-finite diffusive rate.");
      }
      maximumRate = std::max(maximumRate, rate);
    }
  }
  if (maximumRate == 0.0) return std::numeric_limits<double>::infinity();
  const double dt = cflParabolic / maximumRate;
  if (!std::isfinite(dt) || !(dt > 0.0)) {
    throw std::overflow_error("estimateParabolicDt3D: time step overflow/underflow.");
  }
  return dt;
}

}  // namespace dgsem
