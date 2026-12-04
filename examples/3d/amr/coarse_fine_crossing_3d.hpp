#pragma once
#include "dgsem3d.hpp"
#include "dgsem/core/3d/amr/adaptive_mpi_collective_guard_3d.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace dgsem::examples::amr_crossing3d {
using Equation = PressureEquilibriumMulticomponentEulerEquation3D;
struct Parameters {
  std::string problem = "contact";
  int axis = 0, direction = 1;
  double start = .2, finish = .8, mach = 1.5, heliumFraction = .5;
  double contactSpeed = 1, interfaceWidth = 0;
  void validate() const {
    if ((problem != "contact" && problem != "shock") || axis < 0 || axis > 2 ||
        (direction != 1 && direction != -1) || !std::isfinite(start) ||
        !std::isfinite(finish) || start <= 0 || start >= 1 || finish <= 0 ||
        finish >= 1 || direction * (finish - start) <= 0 ||
        !std::isfinite(mach) || mach <= 1 || !std::isfinite(heliumFraction) ||
        heliumFraction <= 0 || heliumFraction >= 1 ||
        !std::isfinite(contactSpeed) || contactSpeed <= 0 ||
        !std::isfinite(interfaceWidth) || interfaceWidth < 0 ||
        (problem == "shock" && interfaceWidth != 0))
      throw std::invalid_argument(
          "Invalid coarse/fine crossing physical parameters.");
  }
};
class Problem final {
 public:
  explicit Problem(Parameters p)
      : p_(std::move(p)),
        eq_(Eigen::Vector2d(1.4, 5. / 3), Eigen::Vector2d(1, 2077. / 287)) {
    p_.validate();
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
    if (p_.problem == "contact") {
      velocity(p_.axis) = p_.direction * p_.contactSpeed;
      behind_ = eq_.primitiveToConservative(
          velocity.x(), velocity.y(), velocity.z(), 1, Eigen::Vector2d(1, 0));
      ahead_ = eq_.primitiveToConservative(
          velocity.x(), velocity.y(), velocity.z(), 1,
          Eigen::Vector2d(0, 1 / eq_.gasConstants()(1)));
      speed_ = velocity(p_.axis);
    } else {
      const double R = (1 - p_.heliumFraction) * eq_.gasConstants()(0) +
                       p_.heliumFraction * eq_.gasConstants()(1);
      const double rho = 1 / R; // p=T=1 upstream.
      Eigen::Vector2d partial(rho * (1 - p_.heliumFraction),
                              rho * p_.heliumFraction);
      ahead_ = eq_.primitiveToConservative(0, 0, 0, 1, partial);
      const double gamma = eq_.mixtureGamma(ahead_), m2 = p_.mach * p_.mach;
      const double compression = (gamma + 1) * m2 / ((gamma - 1) * m2 + 2);
      const double pressure = 1 + 2 * gamma * (m2 - 1) / (gamma + 1);
      speed_ = p_.direction * p_.mach * eq_.soundSpeed(ahead_);
      velocity(p_.axis) = speed_ * (1 - 1 / compression);
      behind_ =
          eq_.primitiveToConservative(velocity.x(), velocity.y(), velocity.z(),
                                      pressure, compression * partial);
    }
  }
  const Parameters& parameters() const noexcept { return p_; }
  const Equation& equation() const noexcept { return eq_; }
  const Eigen::VectorXd& ahead() const noexcept { return ahead_; }
  const Eigen::VectorXd& behind() const noexcept { return behind_; }
  double speed() const noexcept { return speed_; }
  double position(double t) const noexcept { return p_.start + speed_ * t; }
  double finalTime() const noexcept { return (p_.finish - p_.start) / speed_; }
  double marker(double s, double t) const {
    const double distance = p_.direction * (s - position(t));
    if (p_.interfaceWidth > 0)
      return .5 * (1 + std::tanh(distance / p_.interfaceWidth));
    return distance < 0 ? 0. : distance > 0 ? 1. : .5;
  }
  double markerIntegral(double a, double b, double t) const {
    if (p_.interfaceWidth > 0) {
      auto logCosh = [](double x) {
        return std::abs(x) + std::log1p(std::exp(-2 * std::abs(x))) -
               std::log(2.);
      };
      const double w = p_.interfaceWidth, sign = p_.direction;
      const double value =
          .5 * (b - a) + .5 * w / sign *
                             (logCosh(sign * (b - position(t)) / w) -
                              logCosh(sign * (a - position(t)) / w));
      return std::clamp(value, 0., b - a);
    }
    return p_.direction > 0 ? std::clamp(b - position(t), 0., b - a)
                            : std::clamp(position(t) - a, 0., b - a);
  }
  Eigen::VectorXd exact(double s, double t) const {
    double f = marker(s, t);
    return (1 - f) * behind_ + f * ahead_;
  }
  Eigen::VectorXd mean(double a, double b, double t) const {
    const double f = markerIntegral(a, b, t) / (b - a);
    return (1 - f) * behind_ + f * ahead_;
  }

 private:
  Parameters p_;
  Equation eq_;
  Eigen::VectorXd ahead_, behind_;
  double speed_ = 0;
};
inline Eigen::VectorXd node(const AdaptiveField3D& u, int q, int e) {
  Eigen::VectorXd out(u.numVars());
  for (int v = 0; v < u.numVars(); ++v)
    out(v) = u.var(v)(q, e);
  return out;
}
inline const Eigen::MatrixXd& coordinates(const ElementGeometryCache3D& g,
                                          int axis) {
  return axis == 0 ? g.x : axis == 1 ? g.y : g.z;
}
inline std::shared_ptr<HyperbolicBoundaryRegistry3D>
boundaries(const std::shared_ptr<Problem>& problem) {
  auto registry = std::make_shared<HyperbolicBoundaryRegistry3D>();
  auto exact = std::make_shared<PressureEquilibriumAnalyticBoundary3D>(
      [=](const Eigen::Vector3d& x, double t) {
        return problem->exact(x(problem->parameters().axis), t);
      });
  const std::array<const char*, 6> names{
      {"left", "right", "bottom", "top", "back", "front"}};
  int axis = problem->parameters().axis;
  registry->registerBoundary(names[2 * axis], exact);
  registry->registerBoundary(names[2 * axis + 1], exact);
  return registry;
}
// Analytic cell-average initialization with a bound-preserving scalar marker.
// Only the initial field is sampled; evolving states are never reset to exact.
inline AdaptiveField3D
initialState(const DistributedAdaptiveDGSpatialOperator3D& op,
             const Problem& problem) {
  const auto& ref = op.reference();
  AdaptiveField3D out(7, ref.numNodes(), op.layout());
  adaptiveMPICollectiveTry3D(
      op.communicator(), "Crossing initial marker projection", [&] {
        const auto& g = op.localGeometry().elements();
        const auto& s = coordinates(g, problem.parameters().axis);
        const double sumWeights = ref.weights().sum();
        for (int e = 0; e < out.numElements(); ++e) {
          int k = op.localKnownIndex(e);
          double a = s.col(k).minCoeff(), b = s.col(k).maxCoeff();
          double average = problem.markerIntegral(a, b, 0) / (b - a);
          Eigen::VectorXd marker(ref.numNodes());
          for (int q = 0; q < ref.numNodes(); ++q)
            marker(q) = problem.marker(s(q, k), 0);
          marker.array() += average - ref.weights().dot(marker) / sumWeights;
          double beta = 1;
          for (int q = 0; q < ref.numNodes(); ++q) {
            double d = marker(q) - average;
            if (d > 0)
              beta = std::min(beta, (1 - average) / d);
            if (d < 0)
              beta = std::min(beta, -average / d);
          }
          beta = std::clamp(beta, 0., 1.);
          if (beta < 1)
            beta *= 1 - 64 * std::numeric_limits<double>::epsilon();
          for (int q = 0; q < ref.numNodes(); ++q) {
            double f = average == 0   ? 0.
                       : average == 1 ? 1.
                                      : average + beta * (marker(q) - average);
            Eigen::VectorXd value =
                (1 - f) * problem.behind() + f * problem.ahead();
            for (int v = 0; v < 7; ++v)
              out.var(v)(q, e) = value(v);
          }
        }
      });
  return out;
}
inline Eigen::VectorXd boundaryFluxLocal(
    const DistributedAdaptiveDGSpatialOperator3D& op, const AdaptiveField3D& u,
    const HyperbolicBoundaryRegistry3D& boundary,
    const HyperbolicNumericalFlux3D& flux, int axis, double time) {
  const auto& ref = op.reference();
  Eigen::VectorXd total = Eigen::VectorXd::Zero(7);
  const auto& g = op.localGeometry().elements();
  const auto& s = coordinates(g, axis);
  const std::array<const char*, 6> names{
      {"left", "right", "bottom", "top", "back", "front"}};
  for (int e = 0; e < u.numElements(); ++e)
    for (int side = 0; side < 2; ++side) {
      const int f = 2 * axis + side, k = op.localKnownIndex(e),
                first = ref.faceNodeIndex(f, 0, 0);
      if (std::abs(s(first, k) - side) >
          64 * std::numeric_limits<double>::epsilon())
        continue;
      const auto geometry = op.localGeometry().faceGeometry(
          u.layout().cell(e), f, ref.numFaceNodes());
      for (int j = 0; j < ref.numNodes1D(); ++j)
        for (int i = 0; i < ref.numNodes1D(); ++i) {
          int q = ref.faceNodeIndex(f, i, j), n = ref.faceLocalNodeIndex(i, j);
          HyperbolicFaceGeometry3D face;
          face.boundaryName = names[f];
          face.element = e;
          face.localFace = f;
          face.localNode = n;
          face.coordinate = {geometry.x(n), geometry.y(n), geometry.z(n)};
          face.outwardNormal = {geometry.nx(n), geometry.ny(n), geometry.nz(n)};
          face.surfaceJacobian = geometry.sJ(n);
          total += ref.weights1D()(i) * ref.weights1D()(j) *
                   face.surfaceJacobian *
                   boundary.numericalFlux(op.equation(), flux, face,
                                          node(u, q, e), time);
        }
    }
  return total;
}
class BudgetHook final : public DistributedAdaptiveStageHook3D {
 public:
  BudgetHook(
      const DistributedAdaptivePressureEquilibriumPositivityHook3D& positive,
      const HyperbolicBoundaryRegistry3D& boundary,
      const HyperbolicNumericalFlux3D& flux, int axis, double time, double dt)
      : positive_(positive), boundary_(boundary), flux_(flux), axis_(axis),
        time_(time), dt_(dt) {}
  void apply(const DistributedAdaptiveDGSpatialOperator3D& op,
             AdaptiveField3D& u) const override {
    positive_.apply(op, u);
    if (stage_ < 3) {
      const double offset[3] = {0, 1, .5};
      fluxes_[stage_] = boundaryFluxLocal(op, u, boundary_, flux_, axis_,
                                          time_ + offset[stage_] * dt_);
    }
    ++stage_;
  }
  Eigen::VectorXd integratedFlux() const {
    if (stage_ != 4)
      throw std::logic_error("Unexpected SSPRK3 stage-hook sequence.");
    return dt_ * (fluxes_[0] / 6 + fluxes_[1] / 6 + (2. / 3) * fluxes_[2]);
  }

 private:
  const DistributedAdaptivePressureEquilibriumPositivityHook3D& positive_;
  const HyperbolicBoundaryRegistry3D& boundary_;
  const HyperbolicNumericalFlux3D& flux_;
  int axis_;
  double time_, dt_;
  mutable int stage_ = 0;
  mutable std::array<Eigen::VectorXd, 3> fluxes_;
};
struct Accepted {
  AdaptiveField3D state;
  Eigen::VectorXd boundaryIntegral;
  double dt = 0;
  int rejected = 0;
};
inline Accepted advance(
    const DistributedAdaptiveDGSpatialOperator3D& op, const AdaptiveField3D& u,
    const DistributedAdaptivePressureEquilibriumPositivityHook3D& positive,
    const HyperbolicBoundaryRegistry3D& boundary,
    const HyperbolicNumericalFlux3D& flux, int axis, double time, double dt) {
  for (int attempt = 0;; ++attempt) {
    BudgetHook hook(positive, boundary, flux, axis, time, dt);
    try {
      auto next = DistributedAdaptiveSSPRK3Integrator3D().advance(op, u, time,
                                                                  dt, hook);
      Eigen::VectorXd local = hook.integratedFlux();
      std::vector<double> packed(local.data(), local.data() + local.size());
      const auto global = amr_mpi3d::reduceVector(packed, op.communicator());
      return {std::move(next),
              Eigen::Map<const Eigen::VectorXd>(global.data(), global.size()),
              dt, attempt};
    } catch (const HyperbolicPositivityFailure3D&) {
      if (attempt >= 8 || .5 * dt < 1e-14)
        throw;
      dt *= .5;
    }
  }
}
struct Crossing {
  double time = std::numeric_limits<double>::infinity(), position = 0;
  int from = -1, to = -1;
};
inline Crossing nextCrossing(const DistributedAdaptiveDGSpatialOperator3D& op,
                             const Mesh3D& roots, const Problem& problem,
                             double time) {
  Crossing local;
  const int axis = problem.parameters().axis;
  adaptiveMPICollectiveTry3D(
      op.communicator(), "Crossing mortar schedule", [&] {
        const auto c =
            OctForestConnectivityBuilder3D(roots.topology())
                .buildLocal(op.forest().knownLayout(), [&](const CellId3D& id) {
                  return op.forest().owns(id);
                });
        const auto& g = op.localGeometry().elements();
        const auto& s = coordinates(g, axis);
        for (const auto& m : c.mortars)
          if (op.forest().owns(m.coarse.cell) &&
              m.coarse.localFace / 2 == axis) {
            const int e = op.localGeometry().elementIndex(m.coarse.cell);
            const double position =
                s(op.reference().faceNodeIndex(m.coarse.localFace, 0, 0), e);
            const double hit =
                (position - problem.parameters().start) / problem.speed();
            if (hit > time + 1e-12 * std::max(1., std::abs(time)) &&
                hit < local.time) {
              bool coarseFirst = problem.parameters().direction *
                                     (m.coarse.localFace % 2 ? 1 : -1) >
                                 0;
              local = {hit, position,
                       coarseFirst ? m.coarse.cell.level()
                                   : m.coarse.cell.level() + 1,
                       coarseFirst ? m.coarse.cell.level() + 1
                                   : m.coarse.cell.level()};
            }
          }
      });
  Crossing result;
  result.time = mpiAllReduceMin(local.time, op.communicator());
  if (!std::isfinite(result.time))
    return result;
  const bool owns = std::abs(local.time - result.time) < 1e-12;
  result.position =
      mpiAllReduceMax(owns ? local.position : 0., op.communicator());
  result.from = static_cast<int>(
      mpiAllReduceMax(owns ? local.from : -1, op.communicator()));
  result.to = static_cast<int>(
      mpiAllReduceMax(owns ? local.to : -1, op.communicator()));
  return result;
}
struct Profile {
  // rho,p,T,u_normal,Y_He,theta,alpha,level,Q[0..6],invalid sample fraction.
  Eigen::MatrixXd values, span;
};
inline Eigen::VectorXd interpolationWeights(const OrthonormalLegendre3D& ref,
                                            double x) {
  const auto& nodes = ref.nodes1D();
  Eigen::VectorXd weights(nodes.size());
  for (int i = 0; i < nodes.size(); ++i)
    if (std::abs(x - nodes(i)) < 1e-13) {
      weights.setZero();
      weights(i) = 1;
      return weights;
    }
  for (int i = 0; i < nodes.size(); ++i) {
    double b = 1;
    for (int j = 0; j < nodes.size(); ++j)
      if (i != j)
        b /= nodes(i) - nodes(j);
    weights(i) = b / (x - nodes(i));
  }
  weights /= weights.sum();
  return weights;
}
inline Profile profile(const DistributedAdaptiveDGSpatialOperator3D& op,
                       const AdaptiveField3D& u, const Equation& eq, int axis,
                       int samples, double area, bool polynomial = false) {
  const auto alpha = op.computeBlendingWeights(u);
  const auto& ref = op.reference();
  std::vector<double> sums(samples * 17, 0), hi(samples * 6, -1e300),
      negativeLo(samples * 6, -1e300);
  adaptiveMPICollectiveTry3D(
      op.communicator(), "Crossing transverse profile", [&] {
        const auto& g = op.localGeometry().elements();
        const auto& s = coordinates(g, axis);
        for (int e = 0; e < u.numElements(); ++e) {
          const int k = op.localKnownIndex(e);
          const double a = s.col(k).minCoeff(), b = s.col(k).maxCoeff();
          int first =
                  std::max(0, static_cast<int>(std::ceil(a * samples - .5))),
              last = std::min(samples,
                              static_cast<int>(std::ceil(b * samples - .5)));
          const double crossJac = g.jacobian(0, k) * 2 / (b - a);
          for (int bin = first; bin < last; ++bin) {
            const double x = (bin + .5) / samples,
                         xi = 2 * (x - a) / (b - a) - 1;
            Eigen::VectorXd l = Eigen::VectorXd::Zero(ref.numNodes1D());
            if (polynomial)
              l = interpolationWeights(ref, xi);
            else {
              double edge = -1;
              int subcell = ref.numNodes1D() - 1;
              for (int n = 0; n < ref.numNodes1D(); ++n) {
                edge += ref.weights1D()(n);
                if (xi < edge) {
                  subcell = n;
                  break;
                }
              }
              l(subcell) = 1;
            }
            for (int j = 0; j < ref.numNodes1D(); ++j)
              for (int i = 0; i < ref.numNodes1D(); ++i) {
                Eigen::VectorXd state = Eigen::VectorXd::Zero(7);
                for (int n = 0; n < ref.numNodes1D(); ++n) {
                  int q = axis == 0   ? ref.volumeNodeIndex(n, i, j)
                          : axis == 1 ? ref.volumeNodeIndex(i, n, j)
                                      : ref.volumeNodeIndex(i, j, n);
                  for (int v = 0; v < 7; ++v)
                    state(v) += l(n) * u.var(v)(q, e);
                }
                // A DG polynomial near a discontinuity can overshoot between
                // its positive LGL nodes. Preserve the raw sample; do not clip
                // it merely to make diagnostic primitives evaluable.
                const double rho = state(4) + state(5), theta = state(6),
                             cv = state(4) * eq.heatCapacitiesCv()(0) +
                                  state(5) * eq.heatCapacitiesCv()(1);
                const double internal =
                    state(3) - .5 * state.head(3).squaredNorm() / rho;
                Eigen::VectorXd v(6);
                v << rho, internal / theta, internal / cv, state(axis) / rho,
                    state(5) / rho, theta;
                if (!v.allFinite())
                  throw std::runtime_error(
                      "Nonfinite off-node crossing diagnostic.");
                double w = crossJac * ref.weights1D()(i) * ref.weights1D()(j);
                sums[17 * bin] += w;
                for (int d = 0; d < 6; ++d) {
                  sums[17 * bin + 1 + d] += w * v(d);
                  hi[6 * bin + d] = std::max(hi[6 * bin + d], v(d));
                  negativeLo[6 * bin + d] =
                      std::max(negativeLo[6 * bin + d], -v(d));
                }
                sums[17 * bin + 7] += w * alpha(e);
                sums[17 * bin + 8] += w * u.layout().cell(e).level();
                for (int d = 0; d < 7; ++d)
                  sums[17 * bin + 9 + d] += w * state(d);
                if (!eq.isAdmissible(state, 0, 1e-12, 1e-12, 1e-12))
                  sums[17 * bin + 16] += w;
              }
          }
        }
      });
  sums = amr_mpi3d::reduceVector(sums, op.communicator());
  hi = amr_mpi3d::reduceVector(hi, op.communicator(), true);
  negativeLo = amr_mpi3d::reduceVector(negativeLo, op.communicator(), true);
  Profile out{Eigen::MatrixXd(16, samples), Eigen::MatrixXd(6, samples)};
  adaptiveMPICollectiveTry3D(
      op.communicator(), "Crossing profile coverage", [&] {
        for (int i = 0; i < samples; ++i) {
          if (std::abs(sums[17 * i] - area) > 1e-11 * area)
            throw std::runtime_error(
                "Incomplete/duplicate transverse profile coverage.");
          for (int d = 0; d < 16; ++d)
            out.values(d, i) = sums[17 * i + 1 + d] / sums[17 * i];
          for (int d = 0; d < 6; ++d)
            out.span(d, i) =
                std::max(0., hi[6 * i + d] + negativeLo[6 * i + d]);
        }
      });
  return out;
}
} // namespace dgsem::examples::amr_crossing3d
