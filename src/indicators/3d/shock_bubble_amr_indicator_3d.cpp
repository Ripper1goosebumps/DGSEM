#include "dgsem/indicators/3d/shock_bubble_amr_indicator_3d.hpp"
#include "dgsem/core/3d/amr/adaptive_mpi_collective_guard_3d.hpp"
#include "dgsem/equations/3d/pressure_equilibrium_multicomponent_euler_3d.hpp"
#include <algorithm>
#include <cmath>
#include <map>

namespace dgsem {
namespace {
template <class F> void pairs(const OctForestConnectivity3D& c, F f) {
  for (const auto& p : c.interfaces)
    f(p.primary, p.secondary);
  for (const auto& m : c.mortars)
    for (const auto& p : m.fineFaces)
      f(m.coarse, p);
}
Eigen::VectorXd stateAt(const AdaptiveField3D& u, int q, int e) {
  Eigen::VectorXd v(u.numVars());
  for (int a = 0; a < u.numVars(); ++a)
    v(a) = u.var(a)(q, e);
  return v;
}
struct Primitive {
  double y, phi, p, rho, c;
  Eigen::Vector3d velocity;
};
Primitive primitive(const PressureEquilibriumMulticomponentEulerEquation3D& eq,
                    const Eigen::VectorXd& q) {
  const double rho = eq.density(q), a = q(4) * eq.gasConstants()(0),
               b = q(5) * eq.gasConstants()(1);
  return {q(5) / rho, b / (a + b),      eq.pressure(q),
          rho,        eq.soundSpeed(q), eq.velocity(q)};
}
} // namespace
void ShockBubbleAMRIndicatorConfig3D::validate() const {
  for (double s : {materialScale, pressureScale, densityScale, compressionScale,
                   vorticityScale, hgScale})
    if (!std::isfinite(s) || s <= 0)
      throw std::invalid_argument(
          "Positive finite shock-bubble AMR scales required");
  if (bufferLayers < 0 || bufferLayers > 8 || !std::isfinite(bufferDecay) ||
      bufferDecay <= 0 || bufferDecay > 1)
    throw std::invalid_argument("Invalid shock-bubble buffer layers/decay");
}
Eigen::VectorXd
bufferAdaptiveCellValues3D(const DistributedAdaptiveDGSpatialOperator3D& op,
                           const MeshTopology3D& roots,
                           const Eigen::VectorXd& input, int layers,
                           double decay) {
  adaptiveMPICollectiveTry3D(op.communicator(), "AMR buffer validation", [&] {
    if (input.size() != op.numElements() || !input.allFinite() ||
        (input.array() < 0).any() || layers < 0 || layers > 8 ||
        !std::isfinite(decay) || decay <= 0 || decay > 1)
      throw std::invalid_argument("Invalid AMR buffer input");
  });
  if (mpiAllReduceMin(layers, op.communicator()) !=
          mpiAllReduceMax(layers, op.communicator()) ||
      mpiAllReduceMin(decay, op.communicator()) !=
          mpiAllReduceMax(decay, op.communicator()))
    throw std::invalid_argument("AMR buffer layers/decay differ across ranks");
  auto result = input;
  if (!layers)
    return result;
  OctForestConnectivity3D c;
  adaptiveMPICollectiveTry3D(op.communicator(), "AMR buffer graph", [&] {
    c = OctForestConnectivityBuilder3D(roots).buildLocal(
        op.forest().knownLayout(),
        [&](const CellId3D& id) { return op.forest().owns(id); });
  });
  AdaptiveMPITraceExchange3D exchange(op.reference(), op.forest(), c, 1,
                                      op.communicator());
  AdaptiveField3D field(1, op.reference().numNodes(), op.layout());
  const Eigen::VectorXd zero = Eigen::VectorXd::Zero(op.numElements());
  for (int ring = 0; ring < layers; ++ring) {
    for (int e = 0; e < op.numElements(); ++e)
      field.var(0).col(e).setConstant(result(e));
    const auto remote =
        exchange.exchangeState(field, op.ownedJacobians(), zero);
    adaptiveMPICollectiveTry3D(op.communicator(), "AMR buffer dilation", [&] {
      std::map<CellId3D, double> values;
      for (int e = 0; e < op.numElements(); ++e)
        values.emplace(op.layout().cell(e), result(e));
      for (const auto& r : remote)
        // This exchange field is constant at every node of each cell. Read
        // its exact trace instead of recomputing a weighted mean: an integer
        // target such as level 3 can otherwise arrive as 3+roundoff, causing
        // an already maximally refined cell to request refinement forever.
        values[r.face.cell] = r.values(0, 0);
      auto next = result;
      pairs(c, [&](const AdaptiveFace3D& a, const AdaptiveFace3D& b) {
        if (op.forest().owns(a.cell))
          next(op.layout().elementIndex(a.cell)) =
              std::max(next(op.layout().elementIndex(a.cell)),
                       decay * values.at(b.cell));
        if (op.forest().owns(b.cell))
          next(op.layout().elementIndex(b.cell)) =
              std::max(next(op.layout().elementIndex(b.cell)),
                       decay * values.at(a.cell));
      });
      result = std::move(next);
    });
  }
  return result;
}
ShockBubbleAMRIndicators3D computeShockBubbleAMRIndicators3D(
    const DistributedAdaptiveDGSpatialOperator3D& op,
    const MeshTopology3D& roots, const AdaptiveField3D& u,
    ShockBubbleAMRIndicatorConfig3D config) {
  const auto* eq =
      dynamic_cast<const PressureEquilibriumMulticomponentEulerEquation3D*>(
          &op.equation());
  adaptiveMPICollectiveTry3D(
      op.communicator(), "Shock-bubble indicator validation", [&] {
        config.validate();
        if (!eq || u.numVars() != 7 || u.layout() != op.layout() ||
            u.numNodesPerElement() != op.reference().numNodes())
          throw std::invalid_argument(
              "Shock-bubble AMR requires a matching seven-variable "
              "pressure-equilibrium field");
      });
  std::vector<double> settings{
      config.materialScale,        config.pressureScale,
      config.densityScale,         config.compressionScale,
      config.vorticityScale,       config.hgScale,
      double(config.material),     double(config.pressure),
      double(config.density),      double(config.compression),
      double(config.vorticity),    double(config.hg),
      double(config.bufferLayers), config.bufferDecay};
  const auto maxima =
      amr_mpi3d::reduceVector(settings, op.communicator(), true);
  for (double& value : settings)
    value = -value;
  const auto negativeMinima =
      amr_mpi3d::reduceVector(settings, op.communicator(), true);
  for (std::size_t i = 0; i < maxima.size(); ++i)
    if (maxima[i] != -negativeMinima[i])
      throw std::invalid_argument(
          "Shock-bubble AMR settings differ across ranks");
  ShockBubbleAMRIndicators3D out;
  for (auto* a : {&out.material, &out.pressure, &out.density, &out.compression,
                  &out.vorticity, &out.hg, &out.combined, &out.buffered})
    a->setZero(op.numElements());
  // Always collective; an empty rank must participate in HG neighbor exchange.
  const auto alpha = op.computeBlendingWeights(u);
  const auto& ref = op.reference();
  const auto& g = op.localGeometry().elements();
  OctForestConnectivity3D connectivity;
  std::map<CellId3D, Primitive> means;
  adaptiveMPICollectiveTry3D(
      op.communicator(), "Shock-bubble volume signals", [&] {
        const int n = ref.numNodes1D();
        const auto& D = ref.differentiationMatrix1D();
        for (int e = 0; e < u.numElements(); ++e) {
          const int k = op.localKnownIndex(e);
          std::vector<Primitive> v;
          v.reserve(ref.numNodes());
          double ymin = 1, ymax = 0, fmin = 1, fmax = 0, pmin = 1e300, pmax = 0,
                 rmin = 1e300, rmax = 0;
          const Eigen::ArrayXd w =
              ref.weights().array() * g.jacobian.col(k).array();
          Eigen::VectorXd mean = Eigen::VectorXd::Zero(7);
          for (int q = 0; q < ref.numNodes(); ++q) {
            auto state = stateAt(u, q, e);
            auto a = primitive(*eq, state);
            v.push_back(a);
            mean += w(q) * state;
            ymin = std::min(ymin, a.y);
            ymax = std::max(ymax, a.y);
            fmin = std::min(fmin, a.phi);
            fmax = std::max(fmax, a.phi);
            pmin = std::min(pmin, a.p);
            pmax = std::max(pmax, a.p);
            rmin = std::min(rmin, a.rho);
            rmax = std::max(rmax, a.rho);
          }
          means.emplace(u.layout().cell(e), primitive(*eq, mean / w.sum()));
          out.material(e) =
              std::max(ymax - ymin, fmax - fmin) / config.materialScale;
          out.pressure(e) = (pmax - pmin) / pmax / config.pressureScale;
          out.density(e) = (rmax - rmin) / rmax / config.densityScale;
          out.hg(e) = alpha(e) / config.hgScale;
          const double h = std::cbrt(w.sum());
          for (int z = 0; z < n; ++z)
            for (int y = 0; y < n; ++y)
              for (int x = 0; x < n; ++x) {
                const int q = ref.volumeNodeIndex(x, y, z);
                Eigen::Matrix3d logical = Eigen::Matrix3d::Zero();
                for (int l = 0; l < n; ++l) {
                  logical.col(0) +=
                      D(x, l) * v[ref.volumeNodeIndex(l, y, z)].velocity;
                  logical.col(1) +=
                      D(y, l) * v[ref.volumeNodeIndex(x, l, z)].velocity;
                  logical.col(2) +=
                      D(z, l) * v[ref.volumeNodeIndex(x, y, l)].velocity;
                }
                Eigen::Matrix3d inverse;
                inverse << g.rx(q, k), g.ry(q, k), g.rz(q, k), g.sx(q, k),
                    g.sy(q, k), g.sz(q, k), g.tx(q, k), g.ty(q, k), g.tz(q, k);
                const Eigen::Matrix3d gradient = logical * inverse;
                const double scale = v[q].c + v[q].velocity.norm();
                const Eigen::Vector3d curl(gradient(2, 1) - gradient(1, 2),
                                           gradient(0, 2) - gradient(2, 0),
                                           gradient(1, 0) - gradient(0, 1));
                out.compression(e) = std::max(
                    out.compression(e), h * std::max(0., -gradient.trace()) /
                                            scale / config.compressionScale);
                out.vorticity(e) =
                    std::max(out.vorticity(e),
                             h * curl.norm() / scale / config.vorticityScale);
              }
        }
        connectivity = OctForestConnectivityBuilder3D(roots).buildLocal(
            op.forest().knownLayout(),
            [&](const CellId3D& id) { return op.forest().owns(id); });
      });
  AdaptiveMPITraceExchange3D exchange(ref, op.forest(), connectivity, 7,
                                      op.communicator());
  const auto remote = exchange.exchangeState(
      u, op.ownedJacobians(), Eigen::VectorXd::Zero(u.numElements()));
  adaptiveMPICollectiveTry3D(
      op.communicator(), "Shock-bubble face signals", [&] {
        for (const auto& r : remote)
          means.insert_or_assign(r.face.cell, primitive(*eq, r.mean));
        pairs(connectivity, [&](const AdaptiveFace3D& a,
                                const AdaptiveFace3D& b) {
          if (!op.forest().owns(a.cell) && !op.forest().owns(b.cell))
            return;
          const auto& va = means.at(a.cell);
          const auto& vb = means.at(b.cell);
          // At least one side is owned; its outward normal points toward the
          // other.
          const bool ownA = op.forest().owns(a.cell);
          const auto& f = ownA ? a : b;
          const auto& left = ownA ? va : vb;
          const auto& right = ownA ? vb : va;
          const auto face = op.localGeometry().faceGeometry(f.cell, f.localFace,
                                                            ref.numFaceNodes());
          const Eigen::Vector3d normal(face.nx(0), face.ny(0), face.nz(0)),
              du = right.velocity - left.velocity;
          const double speed = std::max(left.c + left.velocity.norm(),
                                        right.c + right.velocity.norm());
          auto update = [&](const CellId3D& id) {
            if (!op.forest().owns(id))
              return;
            const int e = op.layout().elementIndex(id);
            out.material(e) =
                std::max(out.material(e), std::max(std::abs(va.y - vb.y),
                                                   std::abs(va.phi - vb.phi)) /
                                              config.materialScale);
            out.pressure(e) = std::max(
                out.pressure(e), std::abs(va.p - vb.p) / std::max(va.p, vb.p) /
                                     config.pressureScale);
            out.density(e) =
                std::max(out.density(e), std::abs(va.rho - vb.rho) /
                                             std::max(va.rho, vb.rho) /
                                             config.densityScale);
            out.compression(e) = std::max(out.compression(e),
                                          std::max(0., -du.dot(normal)) /
                                              speed / config.compressionScale);
          };
          update(a.cell);
          update(b.cell);
        });
        for (int e = 0; e < u.numElements(); ++e)
          out.combined(e) =
              std::max({config.material ? out.material(e) : 0.,
                        config.pressure ? out.pressure(e) : 0.,
                        config.density ? out.density(e) : 0.,
                        config.compression ? out.compression(e) : 0.,
                        config.vorticity ? out.vorticity(e) : 0.,
                        config.hg ? out.hg(e) : 0.});
      });
  out.buffered = bufferAdaptiveCellValues3D(
      op, roots, out.combined, config.bufferLayers, config.bufferDecay);
  return out;
}
} // namespace dgsem
