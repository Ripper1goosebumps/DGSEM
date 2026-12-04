#include "dgsem/operators/3d/adaptive_br1_parabolic_operator_3d.hpp"
#include "dgsem/core/3d/amr/dgsem_amr_transfer_3d.hpp"
#include "adaptive_volume_mesh_view_3d.hpp"
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace dgsem {
namespace {
struct Face {
  int element, localFace;
};
struct Interface {
  Face a, b;
  FacePermutation3D permutation;
};
struct Boundary {
  Face face;
  std::string name;
};
struct Mortar {
  Face coarse;
  std::array<Face, 4> fine;
  std::array<FacePermutation3D, 4> permutations;
};
Eigen::VectorXd node(const Field3D& u, int q, int e) {
  Eigen::VectorXd v(u.numVars());
  for (int k = 0; k < u.numVars(); ++k)
    v(k) = u.var(k)(q, e);
  return v;
}
void finite(const Eigen::VectorXd& value, int n, const char* what) {
  if (value.size() != n || !value.allFinite())
    throw std::invalid_argument(std::string("Adaptive BR1 invalid ") + what);
}
void validTime(double t) {
  if (!std::isfinite(t))
    throw std::invalid_argument("Adaptive BR1 nonfinite time.");
}
} // namespace
struct AdaptiveBR1ParabolicOperator3D::Storage {
  std::shared_ptr<const AdaptiveDGSpatialOperator3D> hyperbolic;
  std::shared_ptr<CompressibleViscousDiffusionModel3D> diffusion;
  std::shared_ptr<ParabolicBoundaryCondition3D> boundary;
  detail::AdaptiveVolumeMeshView3D mesh;
  DGSEMAMRTransfer3D transfer;
  std::vector<Interface> interfaces;
  std::vector<Boundary> boundaries;
  std::vector<Mortar> mortars;
  Storage(std::shared_ptr<const AdaptiveDGSpatialOperator3D> h,
          std::shared_ptr<CompressibleViscousDiffusionModel3D> d,
          std::shared_ptr<ParabolicBoundaryCondition3D> b)
      : hyperbolic(require(std::move(h))), diffusion(std::move(d)),
        boundary(std::move(b)), mesh(ref(), geometry()), transfer(ref()) {
    if (!diffusion || !boundary ||
        diffusion->numVars() != hyperbolic->numVariables() ||
        diffusion->numGradientVars() <= 0)
      throw std::invalid_argument(
          "Adaptive BR1 null or incompatible diffusion/boundary.");
    diffusion->validateForEquation(hyperbolic->equation());
    boundary->validateForDiffusion(*diffusion);
    validateParabolicMesh3D(ref(), mesh);
    auto face = [&](const AdaptiveFace3D& f) {
      return Face{hyperbolic->layout().contains(f.cell)
                      ? hyperbolic->layout().elementIndex(f.cell)
                      : -1,
                  f.localFace};
    };
    const auto& connectivity = hyperbolic->connectivity();
    for (const auto& f : connectivity.interfaces)
      interfaces.push_back(
          {face(f.primary), face(f.secondary), f.secondaryPermutation});
    for (const auto& f : connectivity.boundaryFaces) {
      if (const auto* registry =
              dynamic_cast<const ParabolicBoundaryRegistry3D*>(boundary.get()))
        if (!registry->hasBoundaryName(f.boundaryName))
          throw std::invalid_argument(
              "Missing adaptive BR1 physical boundary: " + f.boundaryName);
      boundaries.push_back({face(f.face), f.boundaryName});
    }
    for (const auto& f : connectivity.mortars) {
      Mortar m;
      m.coarse = face(f.coarse);
      m.permutations = f.finePermutations;
      for (int c = 0; c < 4; ++c)
        m.fine[c] = face(f.fineFaces[c]);
      mortars.push_back(m);
    }
  }
  static std::shared_ptr<const AdaptiveDGSpatialOperator3D>
  require(std::shared_ptr<const AdaptiveDGSpatialOperator3D> h) {
    if (!h)
      throw std::invalid_argument(
          "Adaptive BR1 requires an owning hyperbolic snapshot.");
    return h;
  }
  const OrthonormalLegendre3D& ref() const { return hyperbolic->reference(); }
  const AdaptiveLeafGeometry3D& geometry() const {
    return hyperbolic->geometry();
  }
  void validate(const AdaptiveField3D& u) const {
    if (u.layout() != hyperbolic->layout() ||
        u.numVars() != diffusion->numVars() ||
        u.numNodesPerElement() != ref().numNodes())
      throw std::invalid_argument("Adaptive BR1 state layout/shape mismatch.");
    for (int k = 0; k < u.numVars(); ++k)
      if (!u.var(k).allFinite())
        throw std::invalid_argument("Adaptive BR1 nonfinite state.");
  }
  int row(Face f, int u, int v) const {
    return f.localFace * ref().numFaceNodes() + ref().faceLocalNodeIndex(u, v);
  }
  int volume(Face f, int u, int v) const {
    return ref().faceNodeIndex(f.localFace, u, v);
  }
  Eigen::Vector3d normal(Face f, int u, int v) const {
    const auto& g = geometry().elements();
    int a = row(f, u, v);
    return {g.faceScaledNormalsX(a, f.element),
            g.faceScaledNormalsY(a, f.element),
            g.faceScaledNormalsZ(a, f.element)};
  }
  ParabolicFaceGeometry3D boundaryGeometry(const Boundary& b, int u,
                                           int v) const {
    const auto& g = geometry().elements();
    int a = row(b.face, u, v);
    const auto n = normal(b.face, u, v);
    return {b.name,
            b.face.element,
            b.face.localFace,
            ref().faceLocalNodeIndex(u, v),
            {g.faceNodeX(a, b.face.element), g.faceNodeY(a, b.face.element),
             g.faceNodeZ(a, b.face.element)},
            n / n.norm(),
            n.norm()};
  }
  Eigen::MatrixXd trace(const Field3D& w, Face f) const {
    Eigen::MatrixXd result(ref().numFaceNodes(), w.numVars());
    for (int v = 0; v < ref().numNodes1D(); ++v)
      for (int u = 0; u < ref().numNodes1D(); ++u)
        result.row(ref().faceLocalNodeIndex(u, v)) =
            node(w, volume(f, u, v), f.element).transpose();
    return result;
  }
  Eigen::MatrixXd project(const Eigen::MatrixXd& values, int c,
                          bool reverse) const {
    const auto& a =
        reverse ? ((c & 1) ? transfer.reverseUpper() : transfer.reverseLower())
                : ((c & 1) ? transfer.forwardUpper() : transfer.forwardLower());
    const auto& b =
        reverse ? ((c & 2) ? transfer.reverseUpper() : transfer.reverseLower())
                : ((c & 2) ? transfer.forwardUpper() : transfer.forwardLower());
    int n = ref().numNodes1D();
    Eigen::MatrixXd result(values.rows(), values.cols());
    for (int k = 0; k < values.cols(); ++k) {
      const Eigen::Map<const Eigen::MatrixXd> plane(values.col(k).data(), n, n);
      const Eigen::MatrixXd product = a * plane * b.transpose();
      result.col(k) =
          Eigen::Map<const Eigen::VectorXd>(product.data(), product.size());
    }
    return result;
  }
  void liftGradient(ParabolicGradient3D& gradient, Face f, int u, int v,
                    const Eigen::VectorXd& jump) const {
    if (!hyperbolic->ownsElement(f.element))
      return;
    int q = volume(f, u, v);
    const Eigen::Vector3d scale = ref().faceLiftScale(f.localFace) /
                                  geometry().elements().jacobian(q, f.element) *
                                  normal(f, u, v);
    for (int k = 0; k < diffusion->numGradientVars(); ++k) {
      gradient.dWdx().var(k)(q, f.element) += scale.x() * jump(k);
      gradient.dWdy().var(k)(q, f.element) += scale.y() * jump(k);
      gradient.dWdz().var(k)(q, f.element) += scale.z() * jump(k);
    }
  }
  ParabolicGradient3D gradient(const AdaptiveField3D& state, const Field3D& w,
                               double time) const {
    auto result = computeBR1VolumeGradient3D(ref(), w, mesh);
    int n = ref().numNodes1D();
    for (const auto& f : interfaces)
      for (int v = 0; v < n; ++v)
        for (int u = 0; u < n; ++u) {
          const auto p = f.permutation.matchedSecondaryCoordinates(u, v, n);
          const auto a = node(w, volume(f.a, u, v), f.a.element),
                     b = node(w, volume(f.b, p.first, p.second), f.b.element);
          const Eigen::VectorXd common = .5 * (a + b);
          liftGradient(result, f.a, u, v, common - a);
          liftGradient(result, f.b, p.first, p.second, common - b);
        }
    for (const auto& b : boundaries)
      for (int v = 0; v < n; ++v)
        for (int u = 0; u < n; ++u) {
          const int q = volume(b.face, u, v);
          const auto inside = node(w, q, b.face.element);
          const auto common = boundary->boundaryGradientVariablesWithState(
              *diffusion, boundaryGeometry(b, u, v),
              node(state.values(), q, b.face.element), inside, time);
          finite(common, diffusion->numGradientVars(),
                 "boundary gradient trace");
          liftGradient(result, b.face, u, v, common - inside);
        }
    for (const auto& m : mortars) {
      const auto coarse = trace(w, m.coarse);
      Eigen::MatrixXd coarseCommon =
          Eigen::MatrixXd::Zero(ref().numFaceNodes(), w.numVars());
      for (int c = 0; c < 4; ++c) {
        if (m.fine[c].element < 0 ||
            (!hyperbolic->ownsElement(m.coarse.element) &&
             !hyperbolic->ownsElement(m.fine[c].element)))
          continue;
        const Eigen::MatrixXd projected = project(coarse, c, false);
        Eigen::MatrixXd common(ref().numFaceNodes(), w.numVars());
        for (int v = 0; v < n; ++v)
          for (int u = 0; u < n; ++u) {
            const auto p =
                m.permutations[c].matchedSecondaryCoordinates(u, v, n);
            int a = ref().faceLocalNodeIndex(u, v);
            const auto fine = node(w, volume(m.fine[c], p.first, p.second),
                                   m.fine[c].element);
            common.row(a) = .5 * (projected.row(a) + fine.transpose());
            liftGradient(result, m.fine[c], p.first, p.second,
                         common.row(a).transpose() - fine);
          }
        // W* is a state-like trace: reverse weights already account for each
        // quadrant's area. No minus sign and no additional factor four.
        coarseCommon += project(common, c, true);
      }
      for (int v = 0; v < n; ++v)
        for (int u = 0; u < n; ++u) {
          int a = ref().faceLocalNodeIndex(u, v);
          liftGradient(result, m.coarse, u, v,
                       coarseCommon.row(a).transpose() -
                           coarse.row(a).transpose());
        }
    }
    for (const auto* field : {&result.dWdx(), &result.dWdy(), &result.dWdz()})
      for (int k = 0; k < field->numVars(); ++k)
        if (!field->var(k).allFinite())
          throw std::runtime_error("Nonfinite adaptive BR1 gradient.");
    return result;
  }
  Eigen::VectorXd normalFlux(const ViscousFluxField3D& f, int q, int e,
                             const Eigen::Vector3d& normal) const {
    return normal.x() * node(f.fluxX, q, e) + normal.y() * node(f.fluxY, q, e) +
           normal.z() * node(f.fluxZ, q, e);
  }
  void liftFlux(Field3D& rhs, const ViscousFluxField3D& flux, Face f, int u,
                int v, const Eigen::VectorXd& metric) const {
    if (!hyperbolic->ownsElement(f.element))
      return;
    int q = volume(f, u, v);
    const Eigen::VectorXd correction =
        metric - normalFlux(flux, q, f.element, normal(f, u, v));
    const double scale = ref().faceLiftScale(f.localFace) /
                         geometry().elements().jacobian(q, f.element);
    for (int k = 0; k < rhs.numVars(); ++k)
      rhs.var(k)(q, f.element) += scale * correction(k);
  }
  void surfaces(const AdaptiveField3D& state, const Field3D& w,
                const ParabolicGradient3D& gradient,
                const ViscousFluxField3D& flux, Field3D& rhs, double time,
                AdaptiveParabolicStatistics3D* stats) const {
    int n = ref().numNodes1D();
    for (const auto& f : interfaces)
      for (int v = 0; v < n; ++v)
        for (int u = 0; u < n; ++u) {
          const auto p = f.permutation.matchedSecondaryCoordinates(u, v, n);
          const auto normalA = normal(f.a, u, v);
          const Eigen::VectorXd common =
              .5 * (normalFlux(flux, volume(f.a, u, v), f.a.element, normalA) +
                    normalFlux(flux, volume(f.b, p.first, p.second),
                               f.b.element, normalA));
          liftFlux(rhs, flux, f.a, u, v, common);
          liftFlux(rhs, flux, f.b, p.first, p.second, -common);
        }
    for (const auto& b : boundaries)
      for (int v = 0; v < n; ++v)
        for (int u = 0; u < n; ++u) {
          int q = volume(b.face, u, v), e = b.face.element;
          const auto face = boundaryGeometry(b, u, v);
          const auto unit = boundary->normalViscousFluxWithState(
              *diffusion, face, node(state.values(), q, e), node(w, q, e),
              node(gradient.dWdx(), q, e), node(gradient.dWdy(), q, e),
              node(gradient.dWdz(), q, e), time);
          finite(unit, diffusion->numVars(), "boundary viscous flux");
          const Eigen::VectorXd metric = face.surfaceJacobian * unit;
          liftFlux(rhs, flux, b.face, u, v, metric);
          if (stats)
            stats->boundaryFluxIntegral +=
                ref().weights1D()(u) * ref().weights1D()(v) * metric;
        }
    for (const auto& m : mortars) {
      const auto cx = trace(flux.fluxX, m.coarse),
                 cy = trace(flux.fluxY, m.coarse),
                 cz = trace(flux.fluxZ, m.coarse);
      Eigen::MatrixXd coarseFlux =
          Eigen::MatrixXd::Zero(ref().numFaceNodes(), rhs.numVars());
      for (int c = 0; c < 4; ++c) {
        if (m.fine[c].element < 0 ||
            (!hyperbolic->ownsElement(m.coarse.element) &&
             !hyperbolic->ownsElement(m.fine[c].element)))
          continue;
        const auto px = project(cx, c, false), py = project(cy, c, false),
                   pz = project(cz, c, false);
        Eigen::MatrixXd fineFlux(ref().numFaceNodes(), rhs.numVars());
        for (int v = 0; v < n; ++v)
          for (int u = 0; u < n; ++u) {
            int a = ref().faceLocalNodeIndex(u, v);
            const auto p =
                m.permutations[c].matchedSecondaryCoordinates(u, v, n);
            const auto nf = normal(m.fine[c], p.first, p.second);
            const Eigen::VectorXd projected =
                (nf.x() * px.row(a) + nf.y() * py.row(a) + nf.z() * pz.row(a))
                    .transpose();
            const Eigen::VectorXd common =
                .5 * (projected +
                      normalFlux(flux, volume(m.fine[c], p.first, p.second),
                                 m.fine[c].element, nf));
            fineFlux.row(a) = common.transpose();
            liftFlux(rhs, flux, m.fine[c], p.first, p.second, common);
          }
        // Actual fine metric flux points outward from fine cells. Convert to
        // coarse direction/metric once; the reverse weights include 1/4.
        coarseFlux -= 4 * project(fineFlux, c, true);
      }
      for (int v = 0; v < n; ++v)
        for (int u = 0; u < n; ++u)
          liftFlux(rhs, flux, m.coarse, u, v,
                   coarseFlux.row(ref().faceLocalNodeIndex(u, v)).transpose());
    }
  }
};
AdaptiveBR1ParabolicOperator3D::AdaptiveBR1ParabolicOperator3D(
    std::shared_ptr<const AdaptiveDGSpatialOperator3D> h,
    std::shared_ptr<CompressibleViscousDiffusionModel3D> d,
    std::shared_ptr<ParabolicBoundaryCondition3D> b)
    : storage_(std::make_unique<Storage>(std::move(h), std::move(d),
                                         std::move(b))) {}
AdaptiveBR1ParabolicOperator3D::~AdaptiveBR1ParabolicOperator3D() = default;
AdaptiveBR1ParabolicOperator3D::AdaptiveBR1ParabolicOperator3D(
    AdaptiveBR1ParabolicOperator3D&&) noexcept = default;
AdaptiveBR1ParabolicOperator3D& AdaptiveBR1ParabolicOperator3D::operator=(
    AdaptiveBR1ParabolicOperator3D&&) noexcept = default;
const AdaptiveDGSpatialOperator3D&
AdaptiveBR1ParabolicOperator3D::hyperbolicOperator() const noexcept {
  return *storage_->hyperbolic;
}
const OrthonormalLegendre3D&
AdaptiveBR1ParabolicOperator3D::reference() const noexcept {
  return hyperbolicOperator().reference();
}
const AdaptiveLeafGeometry3D&
AdaptiveBR1ParabolicOperator3D::geometry() const noexcept {
  return hyperbolicOperator().geometry();
}
const AdaptiveLeafLayout3D&
AdaptiveBR1ParabolicOperator3D::layout() const noexcept {
  return hyperbolicOperator().layout();
}
const CompressibleViscousDiffusionModel3D&
AdaptiveBR1ParabolicOperator3D::diffusion() const noexcept {
  return *storage_->diffusion;
}
const ParabolicBoundaryCondition3D&
AdaptiveBR1ParabolicOperator3D::parabolicBoundary() const noexcept {
  return *storage_->boundary;
}
int AdaptiveBR1ParabolicOperator3D::numVariables() const noexcept {
  return diffusion().numVars();
}
int AdaptiveBR1ParabolicOperator3D::numGradientVariables() const noexcept {
  return diffusion().numGradientVars();
}
int AdaptiveBR1ParabolicOperator3D::numElements() const noexcept {
  return hyperbolicOperator().numElements();
}
int AdaptiveBR1ParabolicOperator3D::numNodesPerElement() const noexcept {
  return reference().numNodes();
}
AdaptiveField3D AdaptiveBR1ParabolicOperator3D::computeGradientVariables(
    const AdaptiveField3D& u) const {
  storage_->validate(u);
  AdaptiveField3D w(numGradientVariables(), numNodesPerElement(), layout());
  w.values() = computeNavierStokesGradientVariables3D(diffusion(), u.values());
  return w;
}
ParabolicGradient3D
AdaptiveBR1ParabolicOperator3D::computeGradient(const AdaptiveField3D& u,
                                                double time) const {
  validTime(time);
  return storage_->gradient(u, computeGradientVariables(u).values(), time);
}
AdaptiveField3D AdaptiveBR1ParabolicOperator3D::computeParabolicRHS(
    const AdaptiveField3D& u, double time,
    AdaptiveParabolicStatistics3D* stats) const {
  validTime(time);
  const auto w = computeGradientVariables(u);
  const auto gradient = storage_->gradient(u, w.values(), time);
  const auto flux =
      computeNavierStokesViscousFluxes3D(diffusion(), w.values(), gradient);
  return rhsFromFluxes(u, w, gradient, flux, time, stats);
}
AdaptiveField3D AdaptiveBR1ParabolicOperator3D::rhsFromFluxes(
    const AdaptiveField3D& u, const AdaptiveField3D& w,
    const ParabolicGradient3D& gradient, const ViscousFluxField3D& flux,
    double time, AdaptiveParabolicStatistics3D* stats) const {
  AdaptiveField3D rhs(numVariables(), numNodesPerElement(), layout());
  rhs.values() =
      computeViscousVolumeDivergence3D(reference(), flux, storage_->mesh);
  if (stats)
    stats->boundaryFluxIntegral = Eigen::VectorXd::Zero(numVariables());
  storage_->surfaces(u, w.values(), gradient, flux, rhs.values(), time, stats);
  for (int k = 0; k < numVariables(); ++k)
    if (!rhs.var(k).allFinite())
      throw std::runtime_error("Nonfinite adaptive BR1 RHS.");
  return rhs;
}
double
AdaptiveBR1ParabolicOperator3D::estimateParabolicDt(const AdaptiveField3D& u,
                                                    double cfl) const {
  storage_->validate(u);
  if (!std::isfinite(cfl) || cfl <= 0)
    throw std::invalid_argument("Adaptive BR1 CFL must be positive finite");
  double maximum = 0;
  const auto& g = geometry().elements();
  const double n = reference().numNodes1D();
  for (int e = 0; e < numElements(); ++e)
    if (hyperbolicOperator().ownsElement(e))
      for (int q = 0; q < numNodesPerElement(); ++q) {
        const double nu = diffusion().maxDiffusivity(node(u.values(), q, e));
        if (!std::isfinite(nu) || nu < 0)
          throw std::invalid_argument("Invalid adaptive diffusivity");
        Eigen::Matrix3d inverse;
        inverse << g.rx(q, e), g.ry(q, e), g.rz(q, e), g.sx(q, e), g.sy(q, e),
            g.sz(q, e), g.tx(q, e), g.ty(q, e), g.tz(q, e);
        const Eigen::Matrix3d metric = inverse * inverse.transpose();
        const double rate = .25 * nu * metric.cwiseAbs().sum() * n * n * n * n;
        if (!std::isfinite(rate) || rate < 0)
          throw std::overflow_error("Adaptive diffusive rate overflow");
        maximum = std::max(maximum, rate);
      }
  if (maximum == 0)
    return std::numeric_limits<double>::infinity();
  const double dt = cfl / maximum;
  if (!std::isfinite(dt) || dt <= 0)
    throw std::overflow_error("Adaptive viscous timestep overflow/underflow");
  return dt;
}
} // namespace dgsem
