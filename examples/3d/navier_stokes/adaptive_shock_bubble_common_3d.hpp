#pragma once
#include "dgsem3d.hpp"
#include "dgsem/core/3d/amr/shock_bubble_initialization_3d.hpp"
#include "dgsem/core/3d/amr/adaptive_mpi_collective_guard_3d.hpp"
#include "dgsem/io/3d/distributed_adaptive_vtu_output_3d.hpp"
#include <algorithm>
#include <array>
#include <cmath>

// Shared mechanics only. Case-specific physics and diagnostics stay in
// adapters.
namespace dgsem::examples::adaptive_shock_bubble {
using Equation = PressureEquilibriumMulticomponentEulerEquation3D;
inline Eigen::VectorXd node(const Field3D& f, int q, int e) {
  Eigen::VectorXd v(f.numVars());
  for (int j = 0; j < f.numVars(); ++j)
    v(j) = f.var(j)(q, e);
  return v;
}
inline Eigen::VectorXd globalVector(const Eigen::VectorXd& a, MPI_Comm comm) {
  auto b = amr_mpi3d::reduceVector(
      std::vector<double>(a.data(), a.data() + a.size()), comm);
  return Eigen::Map<const Eigen::VectorXd>(b.data(), b.size());
}
struct Discretization {
  DistributedAdaptiveDiscretization3D recipe;
  std::shared_ptr<HyperbolicBoundaryRegistry3D> boundary;
  std::shared_ptr<HyperbolicNumericalFlux3D> flux;
  std::shared_ptr<HyperbolicNumericalFlux3D> fvFlux;
};
struct BoundaryPoint {
  int element, node;
  double weight;
  HyperbolicFaceGeometry3D face;
};
struct SnapshotCache {
  std::vector<BoundaryPoint> boundary;
  std::vector<CartesianCellBounds3D> boxes;
  Eigen::VectorXd hmin;
};
inline SnapshotCache
snapshotCache(const DistributedAdaptiveDGSpatialOperator3D& op,
              const Mesh3D& roots) {
  SnapshotCache result;
  adaptiveMPICollectiveTry3D(
      op.communicator(), "Bubble AMR snapshot cache", [&] {
        result.hmin.resize(op.numElements());
        for (int e = 0; e < op.numElements(); ++e) {
          result.boxes.push_back(adaptiveCartesianCellBounds3D(op, e));
          result.hmin(e) =
              (result.boxes.back().high - result.boxes.back().low).minCoeff();
        }
        const auto c =
            OctForestConnectivityBuilder3D(roots.topology())
                .buildLocal(op.forest().knownLayout(), [&](const CellId3D& id) {
                  return op.forest().owns(id);
                });
        const auto& ref = op.reference();
        for (const auto& b : c.boundaryFaces)
          if (op.forest().owns(b.face.cell)) {
            const int e = op.layout().elementIndex(b.face.cell),
                      f = b.face.localFace;
            const auto g = op.localGeometry().faceGeometry(b.face.cell, f,
                                                           ref.numFaceNodes());
            for (int a = 0; a < ref.numFaceNodes(); ++a) {
              HyperbolicFaceGeometry3D face;
              face.boundaryName = b.boundaryName;
              face.element = e;
              face.localFace = f;
              face.localNode = a;
              face.coordinate = {g.x(a), g.y(a), g.z(a)};
              face.outwardNormal = {g.nx(a), g.ny(a), g.nz(a)};
              face.surfaceJacobian = g.sJ(a);
              result.boundary.push_back({e, ref.faceNodeIndices()(f, a),
                                         ref.faceWeights()(a) * g.sJ(a), face});
            }
          }
      });
  return result;
}
inline Eigen::VectorXd
advectiveBoundaryFlux(const DistributedAdaptiveDGSpatialOperator3D& op,
                      const AdaptiveField3D& u, const SnapshotCache& cache,
                      const HyperbolicBoundaryRegistry3D& boundary,
                      const HyperbolicNumericalFlux3D& flux, double time) {
  Eigen::VectorXd total = Eigen::VectorXd::Zero(7);
  for (const auto& b : cache.boundary)
    total += b.weight *
             boundary.numericalFlux(op.equation(), flux, b.face,
                                    node(u.values(), b.node, b.element), time);
  return total;
}
class BudgetHook final : public DistributedAdaptiveStageHook3D {
 public:
  BudgetHook(
      const DistributedAdaptivePressureEquilibriumPositivityHook3D& positive,
      const SnapshotCache& cache, const HyperbolicBoundaryRegistry3D& boundary,
      const HyperbolicNumericalFlux3D& flux)
      : positive_(positive), cache_(cache), boundary_(boundary), flux_(flux) {}
  void apply(const DistributedAdaptiveDGSpatialOperator3D& h,
             AdaptiveField3D& u) const override {
    positive_.apply(h, u);
  }
  void afterRHS(const DistributedAdaptiveDGSpatialOperator3D& h,
                const AdaptiveField3D& u, double t,
                const AdaptiveParabolicStatistics3D* stats) const override {
    if (count_ >= 3)
      throw std::logic_error("Bubble budget requires SSPRK3");
    fluxes_[count_] = advectiveBoundaryFlux(h, u, cache_, boundary_, flux_, t);
    if (stats)
      fluxes_[count_] -= stats->boundaryFluxIntegral;
    ++count_;
  }
  Eigen::VectorXd integrated(double dt) const {
    if (count_ != 3)
      throw std::logic_error("Incomplete SSPRK3 boundary budget");
    return dt * (fluxes_[0] / 6 + fluxes_[1] / 6 + (2. / 3) * fluxes_[2]);
  }

 private:
  const DistributedAdaptivePressureEquilibriumPositivityHook3D& positive_;
  const SnapshotCache& cache_;
  const HyperbolicBoundaryRegistry3D& boundary_;
  const HyperbolicNumericalFlux3D& flux_;
  mutable std::array<Eigen::VectorXd, 3> fluxes_;
  mutable int count_ = 0;
};
struct Accepted {
  AdaptiveField3D state;
  Eigen::VectorXd boundary;
  double dt;
  int rejected;
};
inline Accepted
advance(const DistributedAdaptiveRuntime3D& runtime,
        const AdaptiveField3D& initial, double time, double dt, bool viscous,
        const DistributedAdaptivePressureEquilibriumPositivityHook3D& positive,
        const SnapshotCache& cache,
        const HyperbolicBoundaryRegistry3D& boundary,
        const HyperbolicNumericalFlux3D& flux,
        AdaptivePositivityRetryOptions3D retry) {
  for (int rejected = 0;; ++rejected) {
    BudgetHook hook(positive, cache, boundary, flux);
    try {
      auto result = viscous
                        ? DistributedAdaptiveSSPRK3Integrator3D().advance(
                              *runtime.combined(), initial, time, dt, hook)
                        : DistributedAdaptiveSSPRK3Integrator3D().advance(
                              runtime.hyperbolic(), initial, time, dt, hook);
      return {std::move(result),
              globalVector(hook.integrated(dt),
                           runtime.hyperbolic().communicator()),
              dt, rejected};
    } catch (const HyperbolicPositivityFailure3D&) {
      if (rejected >= retry.maximumRetries ||
          dt * retry.reductionFactor < retry.minimumDt ||
          time + dt * retry.reductionFactor == time)
        throw;
      dt *= retry.reductionFactor;
    }
  }
}
inline double crossingTime(const DistributedAdaptiveDGSpatialOperator3D& op,
                           const AdaptiveField3D& u, const SnapshotCache& cache,
                           const Equation& eq) {
  double value = std::numeric_limits<double>::infinity();
  adaptiveMPICollectiveTry3D(
      op.communicator(), "Bubble AMR motion budget", [&] {
        for (int e = 0; e < u.numElements(); ++e)
          for (int q = 0; q < u.numNodesPerElement(); ++q) {
            const auto v = node(u.values(), q, e);
            value = std::min(value, cache.hmin(e) / (eq.soundSpeed(v) +
                                                     eq.velocity(v).norm()));
          }
      });
  return mpiAllReduceMin(value, op.communicator());
}
struct Located {
  int element = -1;
  Eigen::Vector3d logical;
  CellId3D cell;
};
inline Located locate(const AdaptiveLeafLayout3D& layout,
                      const Eigen::Vector3d& minimum,
                      const Eigen::Vector3d& maximum,
                      const std::array<int, 3>& roots, int maximumLevel,
                      const Eigen::Vector3d& x) {
  Eigen::Vector3d t;
  std::array<int, 3> root;
  for (int d = 0; d < 3; ++d) {
    double s = (x(d) - minimum(d)) / (maximum(d) - minimum(d)) * roots[d];
    const double nearest = std::round(s);
    if (std::abs(s - nearest) <= 64 * std::numeric_limits<double>::epsilon() *
                                     std::max(1., double(roots[d])))
      s = nearest;
    if (s < 0 || s > roots[d])
      throw std::invalid_argument("AMR sample outside domain");
    root[d] = std::min(roots[d] - 1, int(std::floor(s)));
    t(d) = s - root[d];
  }
  CellId3D id =
      CellId3D::root(root[0] + roots[0] * (root[1] + roots[1] * root[2]));
  for (int l = 0; l <= maximumLevel; ++l) {
    if (layout.contains(id))
      return {layout.elementIndex(id), 2 * t - Eigen::Vector3d::Ones(), id};
    if (l == maximumLevel)
      break;
    int digit = 0;
    for (int d = 0; d < 3; ++d) {
      double z = 2 * t(d), rounded = std::round(z);
      if (std::abs(z - rounded) < 64 * std::numeric_limits<double>::epsilon())
        z = rounded;
      int bit = std::min(1, int(std::floor(z)));
      digit |= bit << d;
      t(d) = z - bit;
    }
    id = id.child(static_cast<OctChild3D>(digit));
  }
  return {};
}
inline Eigen::VectorXd interpolate(const AdaptiveField3D& f,
                                   const OrthonormalLegendre3D& ref,
                                   const Located& point) {
  std::array<int, 3> low;
  Eigen::Vector3d fraction;
  for (int d = 0; d < 3; ++d) {
    const auto& nodes = ref.nodes1D();
    low[d] = std::clamp(
        int(std::upper_bound(nodes.data(), nodes.data() + nodes.size(),
                             point.logical(d)) -
            nodes.data()) -
            1,
        0, int(nodes.size()) - 2);
    fraction(d) = (point.logical(d) - nodes(low[d])) /
                  (nodes(low[d] + 1) - nodes(low[d]));
  }
  Eigen::VectorXd result = Eigen::VectorXd::Zero(f.numVars());
  for (int z = 0; z < 2; ++z)
    for (int y = 0; y < 2; ++y)
      for (int x = 0; x < 2; ++x) {
        double w = (x ? fraction(0) : 1 - fraction(0)) *
                   (y ? fraction(1) : 1 - fraction(1)) *
                   (z ? fraction(2) : 1 - fraction(2));
        result +=
            w * node(f.values(),
                     ref.volumeNodeIndex(low[0] + x, low[1] + y, low[2] + z),
                     point.element);
      }
  return result;
}
} // namespace dgsem::examples::adaptive_shock_bubble
