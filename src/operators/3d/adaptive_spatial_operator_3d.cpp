#include "dgsem/operators/3d/adaptive_spatial_operator_3d.hpp"
#include "adaptive_volume_mesh_view_3d.hpp"
#include "dgsem/core/3d/amr/dgsem_amr_transfer_3d.hpp"
#include "dgsem/equations/3d/euler_3d.hpp"
#include "dgsem/equations/3d/nonconservative_equation_3d.hpp"
#include "dgsem/equations/3d/pressure_equilibrium_multicomponent_euler_3d.hpp"
#include "dgsem/operators/3d/pressure_equilibrium_volume_integral_3d.hpp"
#include "dgsem/limiters/3d/pressure_equilibrium_positivity_3d.hpp"
#include "dgsem/limiters/3d/hyperbolic_limiters_3d.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace dgsem {
namespace {
using LeafMeshView = detail::AdaptiveVolumeMeshView3D;
struct Face {
  int element, localFace;
};
struct InterfacePlan {
  Face a, b;
  FacePermutation3D permutation;
};
struct BoundaryPlan {
  Face face;
  std::string name;
};
struct MortarPlan {
  Face coarse;
  std::array<Face, 4> fine;
  std::array<FacePermutation3D, 4> permutations;
};
Eigen::VectorXd nodeState(const Field3D& state, int q, int e) {
  Eigen::VectorXd result(state.numVars());
  for (int v = 0; v < state.numVars(); ++v)
    result(v) = state.var(v)(q, e);
  return result;
}
void validateVector(const Eigen::VectorXd& q, int variables,
                    const char* context) {
  if (q.size() != variables || !q.allFinite())
    throw std::runtime_error(std::string(context) +
                             " returned invalid size or nonfinite values.");
}
Eigen::MatrixXd interpolation(const Eigen::VectorXd& from,
                              const Eigen::VectorXd& to) {
  Eigen::MatrixXd p(to.size(), from.size());
  for (int a = 0; a < to.size(); ++a)
    for (int i = 0; i < from.size(); ++i) {
      double l = 1;
      for (int j = 0; j < from.size(); ++j)
        if (i != j)
          l *= (to(a) - from(j)) / (from(i) - from(j));
      p(a, i) = l;
    }
  return p;
}
Eigen::VectorXd interpolateVolume(const Eigen::VectorXd& input,
                                  const Eigen::MatrixXd& p) {
  const int n = static_cast<int>(p.cols()), m = static_cast<int>(p.rows());
  const Eigen::Map<const Eigen::MatrixXd> lines(input.data(), n, n * n);
  const Eigen::MatrixXd first = p * lines;
  Eigen::MatrixXd second(m, m * n);
  for (int k = 0; k < n; ++k)
    second.middleCols(k * m, m).noalias() =
        first.middleCols(k * n, n) * p.transpose();
  const Eigen::Map<const Eigen::MatrixXd> planes(second.data(), m * m, n);
  const Eigen::MatrixXd third = planes * p.transpose();
  return Eigen::Map<const Eigen::VectorXd>(third.data(), third.size());
}
} // namespace

struct AdaptiveDGSpatialOperator3D::Storage {
  OrthonormalLegendre3D ref;
  AdaptiveLeafGeometry3D geometry;
  OctForestConnectivity3D connectivity;
  std::shared_ptr<HyperbolicEquation3D> equation;
  std::shared_ptr<HyperbolicNumericalFlux3D> flux;
  std::shared_ptr<HyperbolicBoundaryRegistry3D> boundary;
  std::shared_ptr<VolumeIntegral3D> volume;
  SourceTermFunction3D source;
  DGSEMAMRTransfer3D transfer;
  LeafMeshView mesh;
  std::vector<InterfacePlan> interfaces;
  std::vector<BoundaryPlan> boundaries;
  std::vector<MortarPlan> mortars;
  double physicalVolume = 0;
  std::vector<bool> owned;
  bool localOnly = false;

  Storage(OrthonormalLegendre3D r, AdaptiveLeafGeometry3D g,
          OctForestConnectivity3D c, std::shared_ptr<HyperbolicEquation3D> e,
          std::shared_ptr<HyperbolicNumericalFlux3D> f,
          std::shared_ptr<HyperbolicBoundaryRegistry3D> b,
          std::shared_ptr<VolumeIntegral3D> v, SourceTermFunction3D s,
          std::vector<bool> own = {}, bool local = false)
      : ref(std::move(r)), geometry(std::move(g)), connectivity(std::move(c)),
        equation(std::move(e)), flux(std::move(f)), boundary(std::move(b)),
        volume(std::move(v)), source(std::move(s)), transfer(ref),
        mesh(ref, geometry), owned(std::move(own)), localOnly(local) {
    if (!localOnly)
      owned.assign(geometry.layout().numElements(), true);
    if (owned.size() !=
        static_cast<std::size_t>(geometry.layout().numElements()))
      throw std::invalid_argument("Adaptive owned-mask size mismatch");
    if (!equation || !flux || !boundary || !volume)
      throw std::invalid_argument(
          "Adaptive spatial operator requires nonnull strategies.");
    const bool nc =
        dynamic_cast<const NonconservativeEquation3D*>(equation.get());
    if (nc &&
        (!dynamic_cast<const PressureEquilibriumMulticomponentEulerEquation3D*>(
             equation.get()) ||
         !flux->supportsNonconservativeEquation(*equation) ||
         !volume->supportsNonconservativeEquation(*equation)))
      throw std::invalid_argument(
          "Adaptive nonconservative assembly requires paired "
          "pressure-equilibrium flux and volume strategies.");
    if (!nc &&
        dynamic_cast<const PressureEquilibriumVolumeIntegral3D*>(volume.get()))
      throw std::invalid_argument(
          "Pressure-equilibrium volume requires its matching equation.");
    const auto& inner = innerVolume();
    auto dg = [](const VolumeIntegral3D& v) {
      return dynamic_cast<const StandardVolumeIntegral3D*>(&v) ||
             dynamic_cast<const FluxDifferencingVolumeIntegral3D*>(&v);
    };
    const auto* hg =
        dynamic_cast<const VolumeIntegralShockCapturingHG3D*>(&inner);
    if (!(dg(inner) ||
          dynamic_cast<const SubcellFiniteVolumeIntegral3D*>(&inner) ||
          (hg && dg(hg->defaultVolumeIntegral()) &&
           dg(hg->highOrderVolumeIntegral()))))
      throw std::invalid_argument("Unsupported adaptive volume strategy.");
    if (!localOnly)
      geometry.layout().validateCompletePartition();
    if (geometry.elements().x.rows() != ref.numNodes() ||
        geometry.elements().faceNodeX.rows() != 6 * ref.numFaceNodes())
      throw std::invalid_argument("Adaptive reference/geometry mismatch.");
    boundary->validateForEquation(*equation);
    std::vector<bool> covered(6ULL * geometry.layout().numElements(), false);
    auto face = [&](const AdaptiveFace3D& a) {
      if (a.localFace < 0 || a.localFace >= 6)
        throw std::invalid_argument("Invalid adaptive local face.");
      if (!geometry.layout().contains(a.cell)) {
        if (localOnly)
          return Face{-1, a.localFace};
        throw std::invalid_argument("Unknown adaptive face leaf");
      }
      const int element = geometry.elementIndex(a.cell);
      const std::size_t index = 6ULL * element + a.localFace;
      if (covered[index])
        throw std::invalid_argument("Duplicate adaptive face assembly.");
      covered[index] = true;
      return Face{element, a.localFace};
    };
    for (const auto& i : connectivity.interfaces) {
      if (i.primary.cell.level() != i.secondary.cell.level())
        throw std::invalid_argument(
            "Conforming interface has different leaf levels.");
      InterfacePlan plan{face(i.primary), face(i.secondary),
                         i.secondaryPermutation};
      checkInterface(plan, i.translation);
      interfaces.push_back(plan);
    }
    for (const auto& bnd : connectivity.boundaryFaces) {
      if (!boundary->hasBoundaryName(bnd.boundaryName))
        throw std::invalid_argument("Missing adaptive physical boundary: " +
                                    bnd.boundaryName);
      boundaries.push_back({face(bnd.face), bnd.boundaryName});
    }
    for (const auto& m : connectivity.mortars) {
      MortarPlan plan;
      plan.coarse = face(m.coarse);
      plan.permutations = m.finePermutations;
      for (int child = 0; child < 4; ++child) {
        if (m.fineFaces[child].cell.level() != m.coarse.cell.level() + 1)
          throw std::invalid_argument(
              "Mortar requires four one-level-finer faces.");
        plan.fine[child] = face(m.fineFaces[child]);
      }
      checkMortar(plan, m.coarseToFineTranslation);
      mortars.push_back(plan);
    }
    for (int e = 0; e < geometry.layout().numElements(); ++e)
      if (owned[e])
        for (int f = 0; f < 6; ++f)
          if (!covered[6 * e + f])
            throw std::invalid_argument(
                "Incomplete adaptive owned face assembly.");
    const auto& metrics = geometry.elements();
    for (int element = 0; element < geometry.layout().numElements();
         ++element) {
      if (owned[element])
        physicalVolume +=
            (ref.weights().array() * metrics.jacobian.col(element).array())
                .sum();
      // Current geometry path is affine: verify rather than silently using
      // affine analysis/CFL assumptions on a hand-constructed curved cache.
      for (const auto* metric :
           {&metrics.xr, &metrics.xs, &metrics.xt, &metrics.yr, &metrics.ys,
            &metrics.yt, &metrics.zr, &metrics.zs, &metrics.zt, &metrics.rx,
            &metrics.ry, &metrics.rz, &metrics.sx, &metrics.sy, &metrics.sz,
            &metrics.tx, &metrics.ty, &metrics.tz, &metrics.jacobian}) {
        const double scale =
            std::max(metric->col(element).cwiseAbs().maxCoeff(), 1e-30);
        if ((metric->col(element).array() - (*metric)(0, element))
                .abs()
                .maxCoeff() > 2e-10 * scale)
          throw std::invalid_argument("Adaptive geometry must be affine.");
      }
      for (int f = 0; f < 6; ++f)
        for (int v = 0; v < ref.numNodes1D(); ++v)
          for (int u = 0; u < ref.numNodes1D(); ++u) {
            const int q = ref.faceNodeIndex(f, u, v);
            Eigen::Vector3d metric;
            if (f / 2 == 0)
              metric = {metrics.ja1x(q, element), metrics.ja1y(q, element),
                        metrics.ja1z(q, element)};
            else if (f / 2 == 1)
              metric = {metrics.ja2x(q, element), metrics.ja2y(q, element),
                        metrics.ja2z(q, element)};
            else
              metric = {metrics.ja3x(q, element), metrics.ja3y(q, element),
                        metrics.ja3z(q, element)};
            metric *= f % 2 ? 1 : -1;
            const auto stored = normal({element, f}, u, v);
            const double scale = std::max(metric.norm(), stored.norm());
            if (!(scale > 0) || (metric - stored).norm() > 2e-10 * scale ||
                std::abs(
                    metrics.faceJacobians(row({element, f}, u, v), element) -
                    stored.norm()) > 2e-10 * scale)
              throw std::invalid_argument("Adaptive face metrics do not match "
                                          "volume contravariant metrics.");
          }
    }
    if (!std::isfinite(physicalVolume) || (!localOnly && physicalVolume <= 0))
      throw std::invalid_argument("Invalid adaptive domain volume.");
  }
  const VolumeIntegral3D& innerVolume() const {
    if (const auto* pe =
            dynamic_cast<const PressureEquilibriumVolumeIntegral3D*>(
                volume.get()))
      return pe->conservativeVolumeIntegral();
    return *volume;
  }
  Eigen::VectorXd weights(const AdaptiveField3D& state,
                          bool rawOnly = false) const {
    const auto* hg =
        dynamic_cast<const VolumeIntegralShockCapturingHG3D*>(&innerVolume());
    if (!hg)
      return dynamic_cast<const SubcellFiniteVolumeIntegral3D*>(&innerVolume())
                 ? Eigen::VectorXd(Eigen::VectorXd::Ones(state.numElements()))
                 : Eigen::VectorXd(Eigen::VectorXd::Zero(state.numElements()));
    if (hg->mode() == HybridVolumeMode3D::kFullFiniteVolume)
      return Eigen::VectorXd::Ones(state.numElements());
    const auto& indicator = hg->indicator();
    const HennemannGassnerShockIndicator3D rawIndicator(
        indicator.alphaMax(), indicator.alphaMin(), false,
        indicator.variable());
    const Eigen::VectorXd raw =
        rawIndicator.computeAlpha(ref, mesh, *equation, state.values());
    return rawOnly ? raw : smooth(raw);
  }
  Eigen::VectorXd smooth(const Eigen::VectorXd& raw) const {
    Eigen::VectorXd alpha = raw;
    const auto* hg =
        dynamic_cast<const VolumeIntegralShockCapturingHG3D*>(&innerVolume());
    if (!hg)
      return alpha;
    const auto& indicator = hg->indicator();
    if (indicator.alphaSmooth()) {
      auto smooth = [&](int a, int b) {
        alpha(a) = std::max(alpha(a), .5 * raw(b));
        alpha(b) = std::max(alpha(b), .5 * raw(a));
      };
      for (const auto& f : interfaces)
        smooth(f.a.element, f.b.element);
      for (const auto& m : mortars)
        for (const auto& fine : m.fine)
          if (fine.element >= 0)
            smooth(m.coarse.element, fine.element);
    }
    return alpha;
  }
  Field3D volumeRHS(const AdaptiveField3D& state,
                    const Eigen::VectorXd& alpha) const {
    if (const auto* hg = dynamic_cast<const VolumeIntegralShockCapturingHG3D*>(
            &innerVolume())) {
      if (const auto* pe =
              dynamic_cast<const PressureEquilibriumVolumeIntegral3D*>(
                  volume.get()))
        return pe->computeVolumeRHSWithBlendingWeights(ref, mesh, *equation,
                                                       state.values(), alpha);
      return hg->computeVolumeRHSWithBlendingWeights(ref, mesh, *equation,
                                                     state.values(), alpha);
    }
    return volume->computeVolumeRHS(ref, mesh, *equation, state.values());
  }
  void validate(const AdaptiveField3D& state) const {
    if (state.layout() != geometry.layout() ||
        state.numVars() != equation->numVars() ||
        state.numNodesPerElement() != ref.numNodes())
      throw std::invalid_argument("Adaptive state layout/shape mismatch.");
    for (int v = 0; v < state.numVars(); ++v)
      if (!state.var(v).allFinite())
        throw std::invalid_argument("Nonfinite adaptive state.");
  }
  int row(Face f, int u, int v) const {
    return f.localFace * ref.numFaceNodes() + ref.faceLocalNodeIndex(u, v);
  }
  Eigen::Vector3d position(Face f, int u, int v) const {
    const auto& g = geometry.elements();
    const int q = row(f, u, v);
    return {g.faceNodeX(q, f.element), g.faceNodeY(q, f.element),
            g.faceNodeZ(q, f.element)};
  }
  Eigen::Vector3d normal(Face f, int u, int v) const {
    const auto& g = geometry.elements();
    const int q = row(f, u, v);
    return {g.faceScaledNormalsX(q, f.element),
            g.faceScaledNormalsY(q, f.element),
            g.faceScaledNormalsZ(q, f.element)};
  }
  Eigen::MatrixXd project(const Eigen::MatrixXd& input, int child,
                          bool reverse) const {
    const auto& a =
        reverse
            ? ((child & 1) ? transfer.reverseUpper() : transfer.reverseLower())
            : ((child & 1) ? transfer.forwardUpper() : transfer.forwardLower());
    const auto& b =
        reverse
            ? ((child & 2) ? transfer.reverseUpper() : transfer.reverseLower())
            : ((child & 2) ? transfer.forwardUpper() : transfer.forwardLower());
    const int n = ref.numNodes1D();
    Eigen::MatrixXd result(input.rows(), input.cols());
    for (int v = 0; v < input.cols(); ++v) {
      const Eigen::Map<const Eigen::MatrixXd> plane(input.col(v).data(), n, n);
      const Eigen::MatrixXd output = a * plane * b.transpose();
      result.col(v) =
          Eigen::Map<const Eigen::VectorXd>(output.data(), output.size());
    }
    return result;
  }
  void checkPair(const Eigen::Vector3d& x, const Eigen::Vector3d& y,
                 const Eigen::Vector3d& translation, const Eigen::Vector3d& a,
                 const Eigen::Vector3d& b) const {
    if (!translation.allFinite() ||
        (x + translation - y).norm() >
            2e-10 *
                std::max({x.norm(), y.norm(), translation.norm(),
                          std::sqrt(a.norm()), std::sqrt(b.norm()), 1e-30}) ||
        (a + b).norm() > 2e-10 * std::max(a.norm(), b.norm()))
      throw std::invalid_argument(
          "Adaptive face coordinate, orientation or scaled-normal mismatch.");
  }
  void checkInterface(const InterfacePlan& f,
                      const Eigen::Vector3d& translation) const {
    for (int v = 0; v < ref.numNodes1D(); ++v)
      for (int u = 0; u < ref.numNodes1D(); ++u) {
        const auto q =
            f.permutation.matchedSecondaryCoordinates(u, v, ref.numNodes1D());
        checkPair(position(f.a, u, v), position(f.b, q.first, q.second),
                  translation, normal(f.a, u, v),
                  normal(f.b, q.first, q.second));
      }
  }
  void checkMortar(const MortarPlan& m,
                   const Eigen::Vector3d& translation) const {
    Eigen::MatrixXd coordinates(ref.numFaceNodes(), 3),
        normals(ref.numFaceNodes(), 3);
    for (int v = 0; v < ref.numNodes1D(); ++v)
      for (int u = 0; u < ref.numNodes1D(); ++u) {
        const int q = ref.faceLocalNodeIndex(u, v);
        coordinates.row(q) = position(m.coarse, u, v).transpose();
        normals.row(q) = normal(m.coarse, u, v).transpose();
      }
    for (int c = 0; c < 4; ++c) {
      if (m.fine[c].element < 0) {
        if (owned[m.coarse.element])
          throw std::invalid_argument(
              "Owned coarse mortar lacks fine geometry");
        continue;
      }
      const auto x = project(coordinates, c, false),
                 n = project(normals, c, false);
      for (int v = 0; v < ref.numNodes1D(); ++v)
        for (int u = 0; u < ref.numNodes1D(); ++u) {
          const auto q = m.permutations[c].matchedSecondaryCoordinates(
              u, v, ref.numNodes1D());
          const int i = ref.faceLocalNodeIndex(u, v);
          checkPair(x.row(i).transpose(),
                    position(m.fine[c], q.first, q.second), translation,
                    n.row(i).transpose(),
                    4 * normal(m.fine[c], q.first, q.second));
        }
    }
  }
  Eigen::MatrixXd trace(const Field3D& state, Face f) const {
    Eigen::MatrixXd result(ref.numFaceNodes(), state.numVars());
    for (int v = 0; v < ref.numNodes1D(); ++v)
      for (int u = 0; u < ref.numNodes1D(); ++u)
        result.row(ref.faceLocalNodeIndex(u, v)) =
            nodeState(state, ref.faceNodeIndex(f.localFace, u, v), f.element)
                .transpose();
    return result;
  }
  std::string context(Face face, int child, double time) const {
    const auto& id = geometry.layout().cell(face.element);
    std::ostringstream out;
    out << "root=" << id.rootId() << ", path=" << id.mortonPath()
        << ", level=" << id.level() << ", face=" << face.localFace
        << ", quadrant=" << child << ", time=" << std::fixed
        << std::setprecision(17) << time;
    return out.str();
  }
  void admissibleTrace(Eigen::MatrixXd& projected, const Field3D& state,
                       Face coarse, int child, double time,
                       AdaptiveRHSStatistics3D* stats,
                       const Eigen::MatrixXd* importedMeans = nullptr) const {
    const auto* euler = dynamic_cast<const EulerEquation3D*>(equation.get());
    const auto* pe =
        dynamic_cast<const PressureEquilibriumMulticomponentEulerEquation3D*>(
            equation.get());
    if (!euler && !pe)
      return;
    auto fail = [&](const std::string& text) {
      if (pe)
        throw PressureEquilibriumPositivityFailure3D(
            text + ": " + context(coarse, child, time));
      throw EulerPositivityFailure3D(text + ": " +
                                     context(coarse, child, time));
    };
    auto admissible = [&](const Eigen::VectorXd& q) {
      if (pe)
        return pe->isAdmissible(q, 0, 1e-12, 1e-12, 1e-12);
      return q.allFinite() && q(0) >= 1e-12 &&
             (euler->gamma() - 1) *
                     (q(4) - .5 * q.segment<3>(1).squaredNorm() / q(0)) >=
                 1e-12;
    };
    bool ok = true;
    for (int q = 0; q < projected.rows(); ++q)
      ok = ok && admissible(projected.row(q).transpose());
    if (ok)
      return;
    if (!projected.allFinite())
      fail("Nonfinite mortar projection");
    const Eigen::ArrayXd weights =
        ref.weights().array() *
        geometry.elements().jacobian.col(coarse.element).array();
    Eigen::VectorXd mean(equation->numVars());
    for (int v = 0; v < equation->numVars(); ++v)
      mean(v) = (weights * state.var(v).col(coarse.element).array()).sum() /
                weights.sum();
    if (!owned[coarse.element]) {
      if (!importedMeans)
        throw std::logic_error("Missing remote coarse mean");
      mean = importedMeans->col(coarse.element);
    }
    if (!admissible(mean))
      fail("Inadmissible coarse mean at mortar");
    double lo = 0, hi = 1;
    for (int iteration = 0; iteration < 60; ++iteration) {
      const double beta = .5 * (lo + hi);
      bool valid = true;
      for (int q = 0; q < projected.rows(); ++q)
        valid = valid &&
                admissible(mean + beta * (projected.row(q).transpose() - mean));
      if (valid)
        lo = beta;
      else
        hi = beta;
    }
    const double beta = (1 - 64 * std::numeric_limits<double>::epsilon()) * lo;
    for (int q = 0; q < projected.rows(); ++q)
      projected.row(q) =
          (mean + beta * (projected.row(q).transpose() - mean)).transpose();
    for (int q = 0; q < projected.rows(); ++q)
      if (!admissible(projected.row(q).transpose())) {
        // Near a floor, cancellation in kinetic energy may erase the bisection
        // margin. The already-validated mean is a safe whole-patch fallback.
        projected.rowwise() = mean.transpose();
        break;
      }
    if (stats) {
      if (pe)
        ++stats->limitedPressureEquilibriumMortarPatches;
      else
        ++stats->limitedEulerMortarPatches;
    }
  }
  void correction(Field3D& rhs, const Field3D& state, Face f, int u, int v,
                  const Eigen::VectorXd& metricFlux) const {
    if (f.element < 0 || !owned[f.element])
      return;
    const int q = ref.faceNodeIndex(f.localFace, u, v);
    const auto n = normal(f, u, v);
    const double sj = n.norm();
    const auto physical =
        equation->normalFlux(nodeState(state, q, f.element), n / sj);
    validateVector(physical, equation->numVars(), "Physical face flux");
    const double scale = ref.faceLiftScale(f.localFace) /
                         geometry.elements().jacobian(q, f.element);
    for (int variable = 0; variable < rhs.numVars(); ++variable)
      rhs.var(variable)(q, f.element) -=
          scale * (metricFlux(variable) - sj * physical(variable));
  }
  Eigen::VectorXd fluctuation(const Eigen::VectorXd& a,
                              const Eigen::VectorXd& b,
                              const Eigen::Vector3d& n) const {
    Eigen::VectorXd result =
        flux->nonconservativeFluctuation(*equation, a, b, n);
    validateVector(result, equation->numVars(),
                   "Adaptive nonconservative fluctuation");
    return result;
  }
  void addProduct(Field3D& rhs, Face f, int u, int v,
                  const Eigen::VectorXd& product) const {
    if (f.element < 0 || !owned[f.element])
      return;
    const int q = ref.faceNodeIndex(f.localFace, u, v);
    const double scale = ref.faceLiftScale(f.localFace) /
                         geometry.elements().jacobian(q, f.element);
    for (int k = 0; k < rhs.numVars(); ++k)
      rhs.var(k)(q, f.element) -= scale * product(k);
  }
  void addSurfaces(const Field3D& state, Field3D& rhs, double time,
                   AdaptiveRHSStatistics3D* stats,
                   const Eigen::MatrixXd* means = nullptr) const {
    const int n = ref.numNodes1D(), nv = equation->numVars();
    const bool nc =
        dynamic_cast<const NonconservativeEquation3D*>(equation.get());
    const auto* pe =
        dynamic_cast<const PressureEquilibriumMulticomponentEulerEquation3D*>(
            equation.get());
    for (const auto& f : interfaces)
      for (int v = 0; v < n; ++v)
        for (int u = 0; u < n; ++u) {
          const auto q = f.permutation.matchedSecondaryCoordinates(u, v, n);
          const auto a = nodeState(
              state, ref.faceNodeIndex(f.a.localFace, u, v), f.a.element);
          const auto b = nodeState(
              state, ref.faceNodeIndex(f.b.localFace, q.first, q.second),
              f.b.element);
          const auto normalA = normal(f.a, u, v);
          const double sj = normalA.norm();
          const Eigen::VectorXd metric =
              sj * flux->evaluate(*equation, a, b, normalA / sj);
          validateVector(metric, nv, "Adaptive interface flux");
          correction(rhs, state, f.a, u, v, metric);
          correction(rhs, state, f.b, q.first, q.second, -metric);
          if (nc) {
            addProduct(rhs, f.a, u, v, sj * fluctuation(a, b, normalA / sj));
            addProduct(rhs, f.b, q.first, q.second,
                       sj * fluctuation(b, a, -normalA / sj));
          }
        }
    for (const auto& b : boundaries)
      for (int v = 0; v < n; ++v)
        for (int u = 0; u < n; ++u) {
          const auto normalB = normal(b.face, u, v);
          const double sj = normalB.norm();
          const int q = ref.faceNodeIndex(b.face.localFace, u, v);
          HyperbolicFaceGeometry3D face{b.name,
                                        b.face.element,
                                        b.face.localFace,
                                        ref.faceLocalNodeIndex(u, v),
                                        position(b.face, u, v),
                                        normalB / sj,
                                        sj};
          const Eigen::VectorXd metric =
              sj * boundary->numericalFlux(*equation, *flux, face,
                                           nodeState(state, q, b.face.element),
                                           time);
          validateVector(metric, nv, "Adaptive boundary flux");
          correction(rhs, state, b.face, u, v, metric);
          if (nc) {
            const auto inside = nodeState(state, q, b.face.element);
            const auto outside =
                boundary->exteriorState(*equation, face, inside, time);
            addProduct(rhs, b.face, u, v,
                       sj * fluctuation(inside, outside, normalB / sj));
          }
        }
    for (const auto& m : mortars) {
      const auto coarseTrace = trace(state, m.coarse);
      Eigen::MatrixXd coarseFlux =
          Eigen::MatrixXd::Zero(ref.numFaceNodes(), nv);
      Eigen::MatrixXd coarseProduct =
          Eigen::MatrixXd::Zero(ref.numFaceNodes(), nv);
      for (int c = 0; c < 4; ++c) {
        if (m.fine[c].element < 0 ||
            (!owned[m.coarse.element] && !owned[m.fine[c].element]))
          continue;
        auto projected = project(coarseTrace, c, false);
        const Eigen::VectorXd rawTheta =
            pe ? Eigen::VectorXd(projected.col(pe->thetaIndex()))
               : Eigen::VectorXd();
        admissibleTrace(projected, state, m.coarse, c, time, stats, means);
        Eigen::MatrixXd fineFlux(ref.numFaceNodes(), nv);
        Eigen::MatrixXd product(ref.numFaceNodes(), nv);
        for (int v = 0; v < n; ++v)
          for (int u = 0; u < n; ++u) {
            const int aligned = ref.faceLocalNodeIndex(u, v);
            const auto q =
                m.permutations[c].matchedSecondaryCoordinates(u, v, n);
            const auto fine = nodeState(
                state,
                ref.faceNodeIndex(m.fine[c].localFace, q.first, q.second),
                m.fine[c].element);
            const auto nf = normal(m.fine[c], q.first, q.second);
            const double sj = nf.norm();
            const Eigen::VectorXd metric =
                sj * flux->evaluate(*equation, fine,
                                    projected.row(aligned).transpose(),
                                    nf / sj);
            validateVector(metric, nv, "Adaptive mortar flux");
            fineFlux.row(aligned) = metric.transpose();
            correction(rhs, state, m.fine[c], q.first, q.second, metric);
            if (nc) {
              const Eigen::VectorXd coarse = projected.row(aligned).transpose();
              addProduct(rhs, m.fine[c], q.first, q.second,
                         sj * fluctuation(fine, coarse, nf / sj));
              Eigen::VectorXd coarseProduct =
                  sj * fluctuation(coarse, fine, -nf / sj);
              // A repaired mortar trace differs from P(theta_coarse). The
              // strong advective product still uses the original coarse trace.
              // Restore this path segment before reverse projection. In
              // particular E_internal=p*theta then has the same surface update
              // as theta at a constant-pressure/velocity material contact.
              // Use the admissible projected velocity: raw partial densities
              // may be negative. Constant theta contributes exactly no jump.
              coarseProduct(pe->thetaIndex()) -=
                  pe->velocity(coarse).dot(nf) *
                  (coarse(pe->thetaIndex()) - rawTheta(aligned));
              product.row(aligned) = coarseProduct.transpose();
            }
          }
        // reverse matrices already contain 1/2 in each tangential direction.
        // Fine outward metric flux -> coarse outward flux: opposite sign and
        // factor four for the face-metric ratio, exactly once.
        coarseFlux.noalias() -= 4 * project(fineFlux, c, true);
        if (nc)
          coarseProduct.noalias() += 4 * project(product, c, true);
      }
      for (int v = 0; v < n; ++v)
        for (int u = 0; u < n; ++u) {
          correction(rhs, state, m.coarse, u, v,
                     coarseFlux.row(ref.faceLocalNodeIndex(u, v)).transpose());
          if (nc)
            addProduct(
                rhs, m.coarse, u, v,
                coarseProduct.row(ref.faceLocalNodeIndex(u, v)).transpose());
        }
    }
  }
};

AdaptiveDGSpatialOperator3D::AdaptiveDGSpatialOperator3D(
    OrthonormalLegendre3D reference, AdaptiveLeafGeometry3D geometry,
    OctForestConnectivity3D connectivity,
    std::shared_ptr<HyperbolicEquation3D> equation,
    std::shared_ptr<HyperbolicNumericalFlux3D> flux,
    std::shared_ptr<HyperbolicBoundaryRegistry3D> boundary,
    std::shared_ptr<VolumeIntegral3D> volume, SourceTermFunction3D source)
    : storage_(std::make_unique<Storage>(
          std::move(reference), std::move(geometry), std::move(connectivity),
          std::move(equation), std::move(flux), std::move(boundary),
          std::move(volume), std::move(source))) {}
AdaptiveDGSpatialOperator3D::AdaptiveDGSpatialOperator3D(
    OrthonormalLegendre3D r, AdaptiveLeafGeometry3D g,
    OctForestConnectivity3D c, std::shared_ptr<HyperbolicEquation3D> e,
    std::shared_ptr<HyperbolicNumericalFlux3D> f,
    std::shared_ptr<HyperbolicBoundaryRegistry3D> b,
    std::shared_ptr<VolumeIntegral3D> v, SourceTermFunction3D source,
    std::vector<bool> owned)
    : storage_(std::make_unique<Storage>(
          std::move(r), std::move(g), std::move(c), std::move(e), std::move(f),
          std::move(b), std::move(v), std::move(source), std::move(owned),
          true)) {}
bool AdaptiveDGSpatialOperator3D::ownsElement(int e) const noexcept {
  return e >= 0 && storage_->owned[e];
}
Eigen::VectorXd AdaptiveDGSpatialOperator3D::rawBlendingWeights(
    const AdaptiveField3D& u) const {
  storage_->validate(u);
  return storage_->weights(u, true);
}
Eigen::VectorXd AdaptiveDGSpatialOperator3D::smoothBlendingWeights(
    const Eigen::VectorXd& raw) const {
  return storage_->smooth(raw);
}
AdaptiveDGSpatialOperator3D::~AdaptiveDGSpatialOperator3D() = default;
AdaptiveDGSpatialOperator3D::AdaptiveDGSpatialOperator3D(
    AdaptiveDGSpatialOperator3D&&) noexcept = default;
AdaptiveDGSpatialOperator3D& AdaptiveDGSpatialOperator3D::operator=(
    AdaptiveDGSpatialOperator3D&&) noexcept = default;
int AdaptiveDGSpatialOperator3D::numVariables() const noexcept {
  return storage_->equation->numVars();
}
int AdaptiveDGSpatialOperator3D::numNodesPerElement() const noexcept {
  return storage_->ref.numNodes();
}
int AdaptiveDGSpatialOperator3D::numElements() const noexcept {
  return storage_->geometry.layout().numElements();
}
const OrthonormalLegendre3D&
AdaptiveDGSpatialOperator3D::reference() const noexcept {
  return storage_->ref;
}
const AdaptiveLeafGeometry3D&
AdaptiveDGSpatialOperator3D::geometry() const noexcept {
  return storage_->geometry;
}
const AdaptiveLeafLayout3D&
AdaptiveDGSpatialOperator3D::layout() const noexcept {
  return geometry().layout();
}
const OctForestConnectivity3D&
AdaptiveDGSpatialOperator3D::connectivity() const noexcept {
  return storage_->connectivity;
}
const HyperbolicEquation3D&
AdaptiveDGSpatialOperator3D::equation() const noexcept {
  return *storage_->equation;
}
const VolumeIntegral3D&
AdaptiveDGSpatialOperator3D::volumeIntegral() const noexcept {
  return *storage_->volume;
}
const HyperbolicNumericalFlux3D&
AdaptiveDGSpatialOperator3D::numericalFlux() const noexcept {
  return *storage_->flux;
}
double AdaptiveDGSpatialOperator3D::domainVolume() const noexcept {
  return storage_->physicalVolume;
}
AdaptiveField3D AdaptiveDGSpatialOperator3D::sample(
    const std::function<Eigen::VectorXd(double, double, double)>& f) const {
  if (!f)
    throw std::invalid_argument("Missing adaptive initializer.");
  AdaptiveField3D result(numVariables(), numNodesPerElement(), layout());
  const auto& g = geometry().elements();
  for (int e = 0; e < numElements(); ++e)
    for (int q = 0; q < numNodesPerElement(); ++q) {
      const auto value = f(g.x(q, e), g.y(q, e), g.z(q, e));
      validateVector(value, numVariables(), "Adaptive initializer");
      for (int v = 0; v < numVariables(); ++v)
        result.var(v)(q, e) = value(v);
    }
  return result;
}
AdaptiveField3D AdaptiveDGSpatialOperator3D::sampleScalar(
    const std::function<double(double, double, double)>& f) const {
  if (numVariables() != 1 || !f)
    throw std::invalid_argument(
        "Adaptive scalar initializer requires one variable.");
  return sample([&](double x, double y, double z) {
    Eigen::VectorXd q(1);
    q(0) = f(x, y, z);
    return q;
  });
}
AdaptiveField3D AdaptiveDGSpatialOperator3D::computeVolumeRHS(
    const AdaptiveField3D& state) const {
  storage_->validate(state);
  AdaptiveField3D result(numVariables(), numNodesPerElement(), layout());
  result.values() = storage_->volumeRHS(state, computeBlendingWeights(state));
  return result;
}
AdaptiveField3D
AdaptiveDGSpatialOperator3D::evaluateSourceTerm(const AdaptiveField3D& state,
                                                double time) const {
  storage_->validate(state);
  if (!std::isfinite(time))
    throw std::invalid_argument("Invalid adaptive stage time.");
  AdaptiveField3D result(numVariables(), numNodesPerElement(), layout());
  if (storage_->source) {
    const auto& g = geometry().elements();
    for (int e = 0; e < numElements(); ++e)
      if (storage_->owned[e])
        for (int q = 0; q < numNodesPerElement(); ++q) {
          const auto value = storage_->source(
              equation(), nodeState(state.values(), q, e),
              Eigen::Vector3d(g.x(q, e), g.y(q, e), g.z(q, e)), time);
          validateVector(value, numVariables(), "Adaptive source");
          for (int v = 0; v < numVariables(); ++v)
            result.var(v)(q, e) = value(v);
        }
  }
  return result;
}
Eigen::VectorXd AdaptiveDGSpatialOperator3D::computeBlendingWeights(
    const AdaptiveField3D& state) const {
  storage_->validate(state);
  return storage_->weights(state);
}
AdaptiveField3D
AdaptiveDGSpatialOperator3D::computeRHS(const AdaptiveField3D& state,
                                        double time,
                                        AdaptiveRHSStatistics3D* stats) const {
  return assemble(state, computeBlendingWeights(state), time, stats);
}
AdaptiveField3D AdaptiveDGSpatialOperator3D::computeRHSWithBlendingWeights(
    const AdaptiveField3D& state, const Eigen::VectorXd& alpha, double time,
    AdaptiveRHSStatistics3D* stats) const {
  storage_->validate(state);
  if (!dynamic_cast<const VolumeIntegralShockCapturingHG3D*>(
          &storage_->innerVolume()))
    throw std::invalid_argument(
        "Explicit adaptive blending weights require HG.");
  return assemble(state, alpha, time, stats);
}
AdaptiveField3D AdaptiveDGSpatialOperator3D::assemble(
    const AdaptiveField3D& state, const Eigen::VectorXd& alpha, double time,
    AdaptiveRHSStatistics3D* stats, const Eigen::MatrixXd* means) const {
  if (!std::isfinite(time))
    throw std::invalid_argument("Invalid adaptive stage time.");
  AdaptiveField3D result(numVariables(), numNodesPerElement(), layout());
  result.values() = storage_->volumeRHS(state, alpha);
  if (stats) {
    *stats = {};
    stats->alphaMin = alpha.minCoeff();
    stats->alphaMax = alpha.maxCoeff();
    stats->alphaMean = alpha.mean();
    stats->activeBlendedElements = (alpha.array() > 0).count();
  }
  storage_->addSurfaces(state.values(), result.values(), time, stats, means);
  if (storage_->source)
    result.values() += evaluateSourceTerm(state, time).values();
  for (int v = 0; v < numVariables(); ++v)
    if (!result.var(v).allFinite())
      throw std::runtime_error("Nonfinite adaptive RHS.");
  return result;
}
Eigen::VectorXd
AdaptiveDGSpatialOperator3D::integral(const AdaptiveField3D& state) const {
  storage_->validate(state);
  Eigen::VectorXd result = Eigen::VectorXd::Zero(numVariables());
  for (int e = 0; e < numElements(); ++e)
    if (storage_->owned[e])
      for (int v = 0; v < numVariables(); ++v)
        result(v) += (reference().weights().array() *
                      geometry().elements().jacobian.col(e).array() *
                      state.var(v).col(e).array())
                         .sum();
  return result;
}
double
AdaptiveDGSpatialOperator3D::estimateHyperbolicDt(const AdaptiveField3D& state,
                                                  double cfl) const {
  return estimateDt(state, cfl, nullptr);
}
double
AdaptiveDGSpatialOperator3D::estimateDt(const AdaptiveField3D& state,
                                        double cfl,
                                        const Eigen::MatrixXd* means) const {
  storage_->validate(state);
  if (!std::isfinite(cfl) || cfl <= 0)
    throw std::invalid_argument("Adaptive CFL must be positive finite.");
  const auto& g = geometry().elements();
  std::vector<std::array<double, 3>> speeds(numElements());
  const auto update = [&](int e, const Eigen::VectorXd& u) {
    if (e < 0 || !storage_->owned[e])
      return;
    const Eigen::Vector3d directions[3] = {
        {g.rx(0, e), g.ry(0, e), g.rz(0, e)},
        {g.sx(0, e), g.sy(0, e), g.sz(0, e)},
        {g.tx(0, e), g.ty(0, e), g.tz(0, e)}};
    for (int d = 0; d < 3; ++d) {
      const double speed = equation().maxWaveSpeed(u, u, directions[d]);
      if (!std::isfinite(speed) || speed < 0)
        throw std::runtime_error("Invalid adaptive wave speed.");
      speeds[e][d] = std::max(speeds[e][d], speed);
    }
  };
  for (int e = 0; e < numElements(); ++e)
    for (int q = 0; q < numNodesPerElement(); ++q)
      update(e, nodeState(state.values(), q, e));
  for (const auto& f : storage_->interfaces)
    for (int v = 0; v < reference().numNodes1D(); ++v)
      for (int u = 0; u < reference().numNodes1D(); ++u) {
        const auto q = f.permutation.matchedSecondaryCoordinates(
            u, v, reference().numNodes1D());
        update(f.a.element, nodeState(state.values(),
                                      reference().faceNodeIndex(
                                          f.b.localFace, q.first, q.second),
                                      f.b.element));
        update(f.b.element,
               nodeState(state.values(),
                         reference().faceNodeIndex(f.a.localFace, u, v),
                         f.a.element));
      }
  // A positive nodal Euler state can need trace scaling. Account for the
  // resulting mortar wave speeds on both sides, including the smaller cell.
  for (const auto& m : storage_->mortars) {
    const auto coarse = storage_->trace(state.values(), m.coarse);
    for (int c = 0; c < 4; ++c) {
      if (m.fine[c].element < 0 || (!storage_->owned[m.coarse.element] &&
                                    !storage_->owned[m.fine[c].element]))
        continue;
      auto projected = storage_->project(coarse, c, false);
      storage_->admissibleTrace(projected, state.values(), m.coarse, c, 0,
                                nullptr, means);
      for (int q = 0; q < projected.rows(); ++q) {
        update(m.coarse.element, projected.row(q).transpose());
        update(m.fine[c].element, projected.row(q).transpose());
        const int n = reference().numNodes1D();
        const auto fine =
            m.permutations[c].matchedSecondaryCoordinates(q % n, q / n, n);
        update(m.coarse.element,
               nodeState(state.values(),
                         reference().faceNodeIndex(m.fine[c].localFace,
                                                   fine.first, fine.second),
                         m.fine[c].element));
      }
    }
  }
  double maximum = 0;
  for (const auto& s : speeds)
    maximum = std::max(maximum, s[0] + s[1] + s[2]);
  return maximum == 0 ? std::numeric_limits<double>::infinity()
                      : 2 * cfl / (reference().numNodes1D() * maximum);
}
AdaptiveErrorNorms3D AdaptiveDGSpatialOperator3D::errorNorms(
    const AdaptiveField3D& state,
    const std::function<Eigen::VectorXd(double, double, double)>& exact,
    int degree) const {
  return transformedErrorNorms(state, exact, {}, numVariables(), degree);
}
AdaptiveErrorNorms3D AdaptiveDGSpatialOperator3D::transformedErrorNorms(
    const AdaptiveField3D& state,
    const std::function<Eigen::VectorXd(double, double, double)>& exact,
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& transform,
    int components, int degree) const {
  storage_->validate(state);
  if (!exact || components < 1 || (!transform && components != numVariables()))
    throw std::invalid_argument(
        "Invalid adaptive exact solution/observable shape.");
  if (degree == 0)
    degree = 2 * reference().degree() + 3;
  if (degree < reference().degree())
    throw std::invalid_argument(
        "Analysis degree must not undersample the solution.");
  const OrthonormalLegendre3D analysis(degree);
  const auto p = interpolation(reference().nodes1D(), analysis.nodes1D());
  AdaptiveErrorNorms3D result{Eigen::VectorXd::Zero(components),
                              Eigen::VectorXd::Zero(components), degree};
  const auto& g = geometry().elements();
  Eigen::VectorXd numerical;
  if (transform)
    numerical.resize(numVariables());
  for (int e = 0; e < numElements(); ++e) {
    if (!storage_->owned[e])
      continue;
    std::vector<Eigen::VectorXd> values;
    for (int v = 0; v < numVariables(); ++v)
      values.push_back(interpolateVolume(state.var(v).col(e), p));
    Eigen::Matrix3d a;
    a << g.xr(0, e), g.xs(0, e), g.xt(0, e), g.yr(0, e), g.ys(0, e), g.yt(0, e),
        g.zr(0, e), g.zs(0, e), g.zt(0, e);
    const Eigen::Vector3d center =
        Eigen::Vector3d(g.x(0, e), g.y(0, e), g.z(0, e)) +
        a * Eigen::Vector3d::Ones();
    for (int q = 0; q < analysis.numNodes(); ++q) {
      const Eigen::Vector3d x =
          center + a * Eigen::Vector3d(analysis.rNodes()(q),
                                       analysis.sNodes()(q),
                                       analysis.tNodes()(q));
      const auto expected = exact(x.x(), x.y(), x.z());
      validateVector(expected, numVariables(), "Adaptive exact solution");
      if (!transform) {
        for (int v = 0; v < numVariables(); ++v) {
          const double error = values[v](q) - expected(v);
          result.rmsL2(v) +=
              analysis.weights()(q) * g.jacobian(0, e) * error * error;
          result.linf(v) = std::max(result.linf(v), std::abs(error));
        }
        continue;
      }
      for (int v = 0; v < numVariables(); ++v)
        numerical(v) = values[v](q);
      const Eigen::VectorXd observed = transform(numerical),
                            observedExact = transform(expected);
      validateVector(observed, components, "Adaptive numerical observables");
      validateVector(observedExact, components, "Adaptive exact observables");
      for (int v = 0; v < components; ++v) {
        const double error = observed(v) - observedExact(v);
        result.rmsL2(v) +=
            analysis.weights()(q) * g.jacobian(0, e) * error * error;
        result.linf(v) = std::max(result.linf(v), std::abs(error));
      }
    }
  }
  result.rmsL2 = (result.rmsL2.array() / domainVolume()).sqrt().matrix();
  return result;
}
} // namespace dgsem
