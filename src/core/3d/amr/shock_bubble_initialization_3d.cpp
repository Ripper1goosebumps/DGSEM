#include "dgsem/core/3d/amr/shock_bubble_initialization_3d.hpp"
#include "dgsem/core/3d/amr/adaptive_mpi_collective_guard_3d.hpp"
#include "dgsem/equations/3d/pressure_equilibrium_multicomponent_euler_3d.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace dgsem {
namespace {
std::pair<double, double> radii(const CartesianCellBounds3D& b,
                                const Eigen::Vector3d& center) {
  double small = 0, large = 0;
  for (int d = 0; d < 3; ++d) {
    const double a = b.low(d) - center(d), c = b.high(d) - center(d);
    small += a > 0 ? a * a : c < 0 ? c * c : 0;
    large += std::max(a * a, c * c);
  }
  return {std::sqrt(small), std::sqrt(large)};
}
bool shell(const CartesianCellBounds3D& b, const Eigen::Vector3d& c, double low,
           double high) {
  auto r = radii(b, c);
  return r.second >= std::max(0., low) && r.first <= high;
}
} // namespace
CartesianCellBounds3D
adaptiveCartesianCellBounds3D(const DistributedAdaptiveDGSpatialOperator3D& op,
                              int e) {
  const auto& g = op.localGeometry().elements();
  const int k = op.localKnownIndex(e);
  CartesianCellBounds3D b{
      {g.x.col(k).minCoeff(), g.y.col(k).minCoeff(), g.z.col(k).minCoeff()},
      {g.x.col(k).maxCoeff(), g.y.col(k).maxCoeff(), g.z.col(k).maxCoeff()}};
  // This sampler represents Cartesian boxes; do not silently use an AABB as
  // the geometry of a rotated or sheared affine element.
  const auto& ref = op.reference();
  const Eigen::Vector3d half = .5 * (b.high - b.low),
                        mid = .5 * (b.high + b.low);
  for (int q = 0; q < ref.numNodes(); ++q) {
    const Eigen::Vector3d expected =
        mid + half.cwiseProduct(Eigen::Vector3d(
                  ref.rNodes()(q), ref.sNodes()(q), ref.tNodes()(q)));
    const Eigen::Vector3d actual(g.x(q, k), g.y(q, k), g.z(q, k));
    if ((actual - expected).norm() >
        256 * std::numeric_limits<double>::epsilon() *
            std::max(half.norm(), actual.norm()))
      throw std::invalid_argument(
          "Shock-bubble initializer requires axis-aligned Cartesian leaves");
  }
  return b;
}
void ShockBubbleInitialGeometry3D::validate() const {
  if (!bubbleCenter.allFinite() || !shockCenter.allFinite() ||
      !shockNormal.allFinite() || std::abs(shockNormal.norm() - 1) > 1e-12 ||
      interfaceLevel < 0 || shockLevel < 0 ||
      interfaceLevel > CellId3D::kMaxLevel ||
      shockLevel > CellId3D::kMaxLevel || !std::isfinite(bubbleRadiusMinimum) ||
      !std::isfinite(bubbleRadiusMaximum) || bubbleRadiusMinimum <= 0 ||
      bubbleRadiusMaximum < bubbleRadiusMinimum ||
      !std::isfinite(interfaceHalfWidth) || interfaceHalfWidth < 0 ||
      !std::isfinite(shockHalfWidth) || shockHalfWidth < 0 ||
      !std::isfinite(shockRadius) || shockRadius <= 0 ||
      !std::isfinite(shockPosition))
    throw std::invalid_argument("Invalid shock-bubble initial geometry");
}
int ShockBubbleInitialGeometry3D::targetLevel(
    const CartesianCellBounds3D& b) const {
  int level = 0;
  if (shell(b, bubbleCenter, bubbleRadiusMinimum - interfaceHalfWidth,
            bubbleRadiusMaximum + interfaceHalfWidth))
    level = interfaceLevel;
  bool hit = false;
  if (sphericalShock)
    hit = shell(b, shockCenter, shockRadius - shockHalfWidth,
                shockRadius + shockHalfWidth);
  else {
    double low = 0, high = 0;
    for (int d = 0; d < 3; ++d) {
      low += shockNormal(d) * (shockNormal(d) > 0 ? b.low(d) : b.high(d));
      high += shockNormal(d) * (shockNormal(d) > 0 ? b.high(d) : b.low(d));
    }
    hit = low <= shockPosition + shockHalfWidth &&
          high >= shockPosition - shockHalfWidth;
  }
  return hit ? std::max(level, shockLevel) : level;
}
AdaptiveField3D
sampleShockBubbleInitial3D(const DistributedAdaptiveDGSpatialOperator3D& op,
                           const ShockBubblePointInitializer3D& point,
                           const ShockBubbleMeanInitializer3D& average,
                           ShockBubbleInitialSamplingAudit3D* audit) {
  const auto* eq =
      dynamic_cast<const PressureEquilibriumMulticomponentEulerEquation3D*>(
          &op.equation());
  AdaptiveField3D result(7, op.reference().numNodes(), op.layout());
  ShockBubbleInitialSamplingAudit3D data;
  data.targetIntegral = Eigen::VectorXd::Zero(7);
  adaptiveMPICollectiveTry3D(
      op.communicator(), "Shock-bubble conservative initial sampling", [&] {
        if (!eq || !point || !average)
          throw std::invalid_argument(
              "Missing pressure-equilibrium initial sampling callbacks");
        const auto& ref = op.reference();
        const auto& g = op.localGeometry().elements();
        const auto admissible = [&](const Eigen::VectorXd& q) {
          return q.size() == 7 && eq->isAdmissible(q, 0, 1e-12, 1e-12, 1e-12);
        };
        for (int e = 0; e < op.numElements(); ++e) {
          const int k = op.localKnownIndex(e);
          const auto b = adaptiveCartesianCellBounds3D(op, e);
          const auto target = average(b);
          if (!admissible(target))
            throw std::runtime_error(
                "Non-admissible independently integrated initial mean");
          const Eigen::ArrayXd w =
              ref.weights().array() * g.jacobian.col(k).array();
          Eigen::MatrixXd nodes(7, ref.numNodes());
          Eigen::VectorXd mean = Eigen::VectorXd::Zero(7);
          double pmin = eq->pressure(target), pmax = pmin,
                 tmin = eq->temperature(target), tmax = tmin;
          for (int q = 0; q < ref.numNodes(); ++q) {
            const auto value = point({g.x(q, k), g.y(q, k), g.z(q, k)}, b);
            if (!admissible(value))
              throw std::runtime_error("Invalid initial nodal state");
            pmin = std::min(pmin, eq->pressure(value));
            pmax = std::max(pmax, eq->pressure(value));
            tmin = std::min(tmin, eq->temperature(value));
            tmax = std::max(tmax, eq->temperature(value));
            nodes.col(q) = value;
            mean += w(q) * value;
          }
          mean /= w.sum();
          double beta = 1;
          const double pTolerance =
                           128 * std::numeric_limits<double>::epsilon() * pmax,
                       tTolerance =
                           128 * std::numeric_limits<double>::epsilon() * tmax;
          auto bounded = [&](const Eigen::VectorXd& value) {
            if (!admissible(value))
              return false;
            const double p = eq->pressure(value), t = eq->temperature(value);
            return p >= pmin - pTolerance && p <= pmax + pTolerance &&
                   t >= tmin - tTolerance && t <= tmax + tTolerance;
          };
          auto allBounded = [&](double factor) {
            for (int q = 0; q < ref.numNodes(); ++q)
              if (!bounded(target + factor * (nodes.col(q) - mean)))
                return false;
            return true;
          };
          if (!allBounded(1)) {
            double low = 0, high = 1;
            // Maintain a feasible common factor; no assumption that separate
            // upper-pressure constraints form convex admissible sets is needed.
            for (int i = 0; i < 64; ++i) {
              double mid = .5 * (low + high);
              if (allBounded(mid))
                low = mid;
              else
                high = mid;
            }
            beta = low;
          }
          if (beta < 1)
            ++data.limitedElements;
          data.minimumScaling = std::min(data.minimumScaling, beta);
          Eigen::VectorXd finalMean = Eigen::VectorXd::Zero(7);
          for (int q = 0; q < ref.numNodes(); ++q) {
            const Eigen::VectorXd value = target + beta * (nodes.col(q) - mean);
            if (!bounded(value))
              throw std::runtime_error(
                  "Initial mean fit failed physical sampling bounds");
            for (int v = 0; v < 7; ++v)
              result.var(v)(q, e) = value(v);
            finalMean += w(q) * value;
          }
          finalMean /= w.sum();
          data.targetIntegral += w.sum() * target;
          for (int v = 0; v < 7; ++v)
            data.relativeMeanResidual =
                std::max(data.relativeMeanResidual,
                         std::abs(finalMean(v) - target(v)) /
                             std::max(1., std::abs(target(v))));
        }
      });
  auto global = amr_mpi3d::reduceVector(
      std::vector<double>(data.targetIntegral.data(),
                          data.targetIntegral.data() + 7),
      op.communicator());
  data.targetIntegral = Eigen::Map<const Eigen::VectorXd>(global.data(), 7);
  data.relativeMeanResidual =
      mpiAllReduceMax(data.relativeMeanResidual, op.communicator());
  data.minimumScaling = mpiAllReduceMin(data.minimumScaling, op.communicator());
  data.limitedElements =
      mpiAllReduceSum(data.limitedElements, op.communicator());
  if (audit)
    *audit = data;
  return result;
}
ShockBubbleInitialAMRResult3D
initializeShockBubbleAMR3D(DistributedAdaptiveRuntime3D& runtime,
                           const Mesh3D& roots,
                           const ShockBubbleInitialGeometry3D& geometry,
                           const ShockBubblePointInitializer3D& point,
                           const ShockBubbleMeanInitializer3D& average,
                           ShockBubbleInitialAMRConfig3D config,
                           const ShockBubbleInitialAMRObserver3D& observer) {
  // adapt() replaces the operator and frees its private communicator. Keep
  // our own duplicate alive across ALL refinement/resampling iterations.
  amr_mpi3d::Communicator communication(runtime.hyperbolic().communicator());
  const auto comm = communication.get();
  adaptiveMPICollectiveTry3D(
      comm, "Shock-bubble initial AMR configuration", [&] {
        geometry.validate();
        config.controller.validate();
        config.indicator.validate();
        if (config.controller.baseLevel != 0 || config.maximumPasses < 1 ||
            config.geometryBufferLayers < 0 ||
            config.geometryBufferLayers > 8 ||
            geometry.interfaceLevel > config.controller.maximumLevel ||
            geometry.shockLevel > config.controller.maximumLevel)
          throw std::invalid_argument(
              "Initial shock-bubble geometry/controller level mismatch");
      });
  ThreeLevelAMRController3D controller(config.controller);
  if (mpiAllReduceMin(config.maximumPasses, comm) !=
      mpiAllReduceMax(config.maximumPasses, comm))
    throw std::invalid_argument(
        "Initial AMR maximumPasses differs across ranks");
  if (mpiAllReduceMin(config.sampler ? 1. : 0., comm) !=
      mpiAllReduceMax(config.sampler ? 1. : 0., comm))
    throw std::invalid_argument("Initial AMR samplers differ across ranks");
  for (int pass = 0; pass < config.maximumPasses; ++pass) {
    const auto& op = runtime.hyperbolic();
    const auto indicators = computeShockBubbleAMRIndicators3D(
        op, roots.topology(), runtime.state(), config.indicator);
    Eigen::VectorXd levels(op.numElements());
    adaptiveMPICollectiveTry3D(
        comm, "Shock-bubble initial geometric levels", [&] {
          for (int e = 0; e < op.numElements(); ++e)
            levels(e) =
                geometry.targetLevel(adaptiveCartesianCellBounds3D(op, e));
        });
    levels = bufferAdaptiveCellValues3D(op, roots.topology(), levels,
                                        config.geometryBufferLayers, 1);
    auto decisions = controller.decisions(op.layout(), indicators.buffered);
    double requests = 0;
    for (int e = 0; e < op.numElements(); ++e) {
      const int currentLevel = op.layout().cell(e).level();
      if (currentLevel < config.controller.maximumLevel &&
          currentLevel < levels(e))
        decisions[e] = AMRDecision3D::kRefine;
      if (decisions[e] == AMRDecision3D::kCoarsen ||
          (currentLevel >= config.controller.maximumLevel &&
           decisions[e] == AMRDecision3D::kRefine))
        decisions[e] = AMRDecision3D::kKeep;
      requests += decisions[e] == AMRDecision3D::kRefine;
    }
    if (mpiAllReduceSum(requests, comm) == 0)
      return {pass, runtime.hyperbolic().integral(runtime.state())};
    const auto before = op.integral(runtime.state());
    auto options = config.adaptation;
    options.minimumLevel = 0;
    options.maximumLevel = config.controller.maximumLevel;
    ShockBubbleInitialAMRPass3D record;
    record.pass = pass + 1;
    record.adaptation = runtime.adapt(decisions, options);
    if (!record.adaptation.meshChanged())
      throw std::logic_error(
          "Initial shock-bubble AMR has refinement requests but no mesh "
          "change; check target levels and adaptation limits");
    record.revision = runtime.meshRevision();
    record.transferredIntegralChange =
        runtime.hyperbolic().integral(runtime.state()) - before;
    auto sampled = config.sampler
                       ? config.sampler(runtime.hyperbolic(), &record.sampling)
                       : sampleShockBubbleInitial3D(runtime.hyperbolic(), point,
                                                     average, &record.sampling);
    record.resampledIntegralChange =
        runtime.hyperbolic().integral(sampled) -
        runtime.hyperbolic().integral(runtime.state());
    runtime.acceptState(std::move(sampled));
    adaptiveMPICollectiveTry3D(comm, "Shock-bubble initial AMR observer", [&] {
      if (observer)
        observer(record);
    });
  }
  throw std::runtime_error(
      "Initial shock-bubble AMR did not settle within maximumPasses");
}
} // namespace dgsem
