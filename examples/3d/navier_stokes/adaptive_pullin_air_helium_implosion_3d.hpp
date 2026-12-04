#pragma once
#include "adaptive_shock_bubble_common_3d.hpp"
#include "pullin_air_helium_implosion_output_3d.hpp"
#include <unordered_set>
namespace dgsem::examples::adaptive_pullin {
namespace physical = dgsem::examples::pullin_implosion;
using namespace dgsem::examples::adaptive_shock_bubble;
using State = physical::State;
inline AdaptiveField3D
sampleInitial(const DistributedAdaptiveDGSpatialOperator3D& h,
              const physical::Problem& problem,
              ShockBubbleInitialSamplingAudit3D* audit = nullptr) {
  const auto& ref = h.reference();
  const auto& mesh = h.localGeometry().elements();
  const auto& p = problem.parameters();
  const int n = ref.numNodes1D(), count = ref.numNodes();

  ShockBubbleInitialSamplingAudit3D data;
  data.targetIntegral = State::Zero();
  AdaptiveField3D result(7, count, h.layout());
  adaptiveMPICollectiveTry3D(
      h.communicator(), "Pullin adaptive conservative nodal fit", [&] {
        Eigen::VectorXd weights(count);
        for (int k = 0; k < n; ++k)
          for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
              weights(i + n * (j + n * k)) = ref.weights1D()(i) *
                                             ref.weights1D()(j) *
                                             ref.weights1D()(k) / 8;
        const State air = problem.mixture(0), he = problem.mixture(1),
                    jump = he - air;
        for (int e = 0; e < h.numElements(); ++e) {
          const int known = h.localKnownIndex(e);
          const Eigen::Vector3d lo(mesh.x(0, known), mesh.y(0, known),
                                   mesh.z(0, known));
          const Eigen::Vector3d hi(mesh.x(count - 1, known),
                                   mesh.y(count - 1, known),
                                   mesh.z(count - 1, known));
          const double volume = (hi - lo).prod();
          double maximumRadius2 = 0;
          for (int d = 0; d < 3; ++d)
            maximumRadius2 += std::max(lo(d) * lo(d), hi(d) * hi(d));
          const State target =
              averageInitial(problem, lo, hi, p.projectionDepth);
          data.targetIntegral += volume * target;
          std::vector<State> nodes(count);
          State mean = State::Zero();
          for (int q = 0; q < count; ++q) {
            nodes[q] = problem.initial(
                {mesh.x(q, known), mesh.y(q, known), mesh.z(q, known)});
            mean += weights(q) * nodes[q];
          }
          if (maximumRadius2 < std::pow(p.radius * p.shockRatio, 2)) {

            const double targetX =
                std::clamp(problem.moleFraction(target), 0., 1.);
            std::vector<double> x(count);
            for (int q = 0; q < count; ++q)
              x[q] = problem.moleFraction(nodes[q]);
            // Weighted least-squares fit min sum w_i (X_i-X_i^point)^2,
            // subject to 0<=X_i<=1 and sum w_i X_i=<X>_quadrature.
            double left = -1, right = 1;
            for (int iteration = 0; iteration < 64; ++iteration) {
              const double shift = .5 * (left + right);
              double value = 0;
              for (int q = 0; q < count; ++q)
                value += weights(q) * std::clamp(x[q] + shift, 0., 1.);
              if (value < targetX)
                left = shift;
              else
                right = shift;
            }
            const double shift = .5 * (left + right);
            for (int q = 0; q < count; ++q) {
              const double corrected = targetX == 0 ? 0
                                       : targetX == 1
                                           ? 1
                                           : std::clamp(x[q] + shift, 0., 1.);

              nodes[q] = air + corrected * jump;
            }
          } else {
            // Shock-cut and exterior cells: retain the independent conservative
            // mean and contract the pointwise fluctuation only when positivity
            // requires it.
            const auto admissible = [](const State& q) {
              const double rho = q(4) + q(5);
              return q.allFinite() && q(4) >= 0 && q(5) >= 0 && rho > 0 &&
                     q(6) > 0 &&
                     q(3) - .5 * q.head<3>().squaredNorm() / rho > 0;
            };
            if (!admissible(target))
              throw std::runtime_error(
                  "Non-admissible initial quadrature mean.");
            double factor = 1;
            for (int q = 0; q < count; ++q)
              if (!admissible(target + factor * (nodes[q] - mean))) {
                double left = 0, right = factor;
                for (int iteration = 0; iteration < 64; ++iteration) {
                  const double middle = .5 * (left + right);
                  if (admissible(target + middle * (nodes[q] - mean)))
                    left = middle;
                  else
                    right = middle;
                }
                factor =
                    left * (1 - 32 * std::numeric_limits<double>::epsilon());
              }
            if (factor < 1)
              ++data.limitedElements;
            data.minimumScaling = std::min(data.minimumScaling, factor);
            for (auto& q : nodes)
              q = target + factor * (q - mean);
          }
          mean.setZero();
          for (int q = 0; q < count; ++q) {
            mean += weights(q) * nodes[q];
            for (int v = 0; v < 7; ++v)
              result.var(v)(q, e) = nodes[q](v);
          }
          for (int v = 0; v < 7; ++v)
            data.relativeMeanResidual =
                std::max(data.relativeMeanResidual,
                         std::abs(mean(v) - target(v)) /
                             std::max(1., std::abs(target(v))));
        }
      });
  data.targetIntegral = globalVector(data.targetIntegral, h.communicator());
  data.relativeMeanResidual =
      mpiAllReduceMax(data.relativeMeanResidual, h.communicator());
  data.minimumScaling = mpiAllReduceMin(data.minimumScaling, h.communicator());
  data.limitedElements =
      mpiAllReduceSum(data.limitedElements, h.communicator());
  if (audit)
    *audit = data;
  return result;
}

inline ShockBubbleInitialGeometry3D geometry(const physical::Problem& p,
                                             int levels) {
  ShockBubbleInitialGeometry3D g;
  g.bubbleRadiusMinimum = p.interface().minimumRadiusBound();
  g.bubbleRadiusMaximum = p.interface().maximumRadiusBound();
  g.interfaceHalfWidth =
      6 * p.parameters().radius * p.parameters().thicknessRatio;
  g.sphericalShock = true;
  g.shockRadius = p.parameters().radius * p.parameters().shockRatio;
  g.interfaceLevel = g.shockLevel = levels;
  return g;
}
inline Discretization
discretization(const OrthonormalLegendre3D& ref, const Mesh3D& roots,
               std::shared_ptr<const physical::Problem> problem, bool fullFV) {
  auto hb = std::make_shared<HyperbolicBoundaryRegistry3D>();
  auto pb = std::make_shared<ParabolicBoundaryRegistry3D>();
  for (const char* name : {"left", "right", "bottom", "top", "back", "front"})
    makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(
        [problem](const Eigen::Vector3d& x, double t) -> Eigen::VectorXd {
          return problem->background(x, t);
        })
        .registerBoundary(name, *hb, *pb);
  auto flux = std::make_shared<PressureEquilibriumHLLCFlux3D>();
  auto split = std::make_shared<FluxDifferencingVolumeIntegral3D>(
      std::make_shared<PressureEquilibriumSplitVolumeFlux3D>());
  auto hg = std::make_shared<VolumeIntegralShockCapturingHG3D>(
      HennemannGassnerShockIndicator3D(1, .001, true), split, flux, nullptr,
      SubcellFiniteVolumeReconstruction3D::kFirstOrder,
      fullFV ? HybridVolumeMode3D::kFullFiniteVolume
             : HybridVolumeMode3D::kIndicatorBlend);
  auto volume = std::make_shared<PressureEquilibriumVolumeIntegral3D>(
      hg, PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit);
  DistributedAdaptiveDiscretization3D recipe{
      ref, &roots, std::make_shared<Equation>(problem->equation()), flux};
  recipe.boundary = hb;
  recipe.volume = volume;
  recipe.diffusion = problem->diffusion();
  recipe.parabolicBoundary = pb;
  return {std::move(recipe), hb, flux, flux};
}
inline constexpr int variables = physical::plotVariables + 8;
inline std::vector<std::string> names() {
  std::vector<std::string> n = physical::plotNames;
  for (const char* s :
       {"eta_material", "eta_pressure", "eta_density", "eta_compression",
        "eta_vorticity", "eta_hg", "eta_combined", "eta_buffered"})
    n.push_back(s);
  return n;
}
struct Analysis {
  AdaptiveField3D fields;
  Eigen::VectorXd integral, rate, outward;
  Eigen::VectorXd minimum =
                      Eigen::VectorXd::Constant(physical::plotVariables, 1e300),
                  maximum = -minimum;
  Eigen::Vector3d center = Eigen::Vector3d::Zero(),
                  sigma = Eigen::Vector3d::Zero(),
                  bubbleMin = Eigen::Vector3d::Constant(1e300),
                  bubbleMax = -bubbleMin, hot = Eigen::Vector3d::Zero();
  double corePressure = 0, coreVolume = 0;
  double speciesVolume = 0, closureRms = 0, alphaVolumeMean = 0, alphaMax = 0,
         active = 0, contour = 0;
  std::vector<double> levels;
  double hmin = 1e300, hmax = 0;
  ShockBubbleAMRIndicators3D indicator;
  Analysis(const DistributedAdaptiveDGSpatialOperator3D& h, int maxLevel)
      : fields(variables, h.reference().numNodes(), h.layout()),
        levels(maxLevel + 1, 0) {}
};
inline Analysis analyze(const DistributedAdaptiveRuntime3D& runtime,
                        const Mesh3D& roots, const physical::Problem& problem,
                        const ShockBubbleAMRIndicatorConfig3D& sensor,
                        const SnapshotCache& cache,
                        const HyperbolicBoundaryRegistry3D& boundary,
                        const HyperbolicNumericalFlux3D& flux, bool viscous,
                        double time, int maxLevel) {
  const auto& h = runtime.hyperbolic();
  const auto& u = runtime.state();
  const auto comm = h.communicator();
  const auto& eq = problem.equation();
  Analysis a(h, maxLevel);
  a.indicator =
      computeShockBubbleAMRIndicators3D(h, roots.topology(), u, sensor);
  const auto gradient = runtime.parabolic()->computeGradient(u, time);
  const auto alpha = h.computeBlendingWeights(u);
  AdaptiveParabolicStatistics3D pStats;
  pStats.boundaryFluxIntegral = Eigen::VectorXd::Zero(7);
  const auto rhs =
      viscous ? runtime.combined()->computeRHS(u, time, nullptr, &pStats)
              : h.computeRHS(u, time);
  a.integral = h.integral(u);
  a.rate = h.integral(rhs);
  Eigen::VectorXd outward;
  adaptiveMPICollectiveTry3D(comm, "Bubble AMR analysis", [&] {
    outward = advectiveBoundaryFlux(h, u, cache, boundary, flux, time) -
              pStats.boundaryFluxIntegral;
    const auto& ref = h.reference();
    const auto& g = h.localGeometry().elements();
    for (int e = 0; e < u.numElements(); ++e) {
      ++a.levels[u.layout().cell(e).level()];
      a.active += alpha(e) > 0;
      a.alphaMax = std::max(a.alphaMax, alpha(e));
      a.hmin = std::min(a.hmin, cache.hmin(e));
      a.hmax = std::max(a.hmax,
                        (cache.boxes[e].high - cache.boxes[e].low).maxCoeff());
      const int k = h.localKnownIndex(e);
      for (int q = 0; q < ref.numNodes(); ++q) {
        const auto state = node(u.values(), q, e);
        const auto v = physical::plotValues(
            problem, state, node(gradient.dWdx(), q, e),
            node(gradient.dWdy(), q, e), node(gradient.dWdz(), q, e), alpha(e));
        for (int j = 0; j < physical::plotVariables; ++j)
          a.fields.var(j)(q, e) = v(j);
        int j = physical::plotVariables;
        for (const auto* f : {&a.indicator.material, &a.indicator.pressure,
                              &a.indicator.density, &a.indicator.compression,
                              &a.indicator.vorticity, &a.indicator.hg,
                              &a.indicator.combined, &a.indicator.buffered})
          a.fields.var(j++)(q, e) = (*f)(e);
        const Eigen::Vector3d x(g.x(q, k), g.y(q, k), g.z(q, k));
        const double weight = ref.weights()(q) * g.jacobian(q, k);
        a.minimum = a.minimum.cwiseMin(v);
        a.maximum = a.maximum.cwiseMax(v);
        a.speciesVolume += weight * v(7);
        a.center += weight * state(5) * x;
        a.sigma += weight * state(5) * x.cwiseProduct(x);
        a.closureRms += weight * v(11) * v(11);
        a.alphaVolumeMean += weight * alpha(e);
        if (x.norm() <= .25 * problem.parameters().radius) {
          a.corePressure += weight * v(4);
          a.coreVolume += weight;
        }
        if (v(6) >= .5) {
          ++a.contour;
          a.bubbleMin = a.bubbleMin.cwiseMin(x);
          a.bubbleMax = a.bubbleMax.cwiseMax(x);
        }
      }
    }
  });
  a.corePressure = mpiAllReduceSum(a.corePressure, comm);
  a.coreVolume = mpiAllReduceSum(a.coreVolume, comm);
  a.corePressure = a.coreVolume > 0 ? a.corePressure / a.coreVolume
                                    : std::numeric_limits<double>::quiet_NaN();
  a.outward = globalVector(outward, comm);
  std::vector<double> maxima(a.maximum.data(),
                             a.maximum.data() + a.maximum.size()),
      negativeMin(a.minimum.data(), a.minimum.data() + a.minimum.size());
  for (double& v : negativeMin)
    v = -v;
  maxima = amr_mpi3d::reduceVector(maxima, comm, true);
  negativeMin = amr_mpi3d::reduceVector(negativeMin, comm, true);
  a.maximum = Eigen::Map<const Eigen::VectorXd>(maxima.data(), maxima.size());
  a.minimum = -Eigen::Map<const Eigen::VectorXd>(negativeMin.data(),
                                                 negativeMin.size());
  a.center = globalVector(a.center, comm);
  a.sigma = globalVector(a.sigma, comm);
  if (a.integral(5) > 0) {
    a.center /= a.integral(5);
    a.sigma = (a.sigma / a.integral(5) - a.center.cwiseProduct(a.center))
                  .cwiseMax(0)
                  .cwiseSqrt();
  }
  a.speciesVolume = mpiAllReduceSum(a.speciesVolume, comm);
  a.closureRms =
      std::sqrt(mpiAllReduceSum(a.closureRms, comm) / h.domainVolume());
  a.alphaVolumeMean =
      mpiAllReduceSum(a.alphaVolumeMean, comm) / h.domainVolume();
  a.active = mpiAllReduceSum(a.active, comm) / h.forest().numGlobalLeaves();
  a.alphaMax = mpiAllReduceMax(a.alphaMax, comm);
  a.contour = mpiAllReduceSum(a.contour, comm);
  for (int d = 0; d < 3; ++d) {
    a.bubbleMin(d) = mpiAllReduceMin(a.bubbleMin(d), comm);
    a.bubbleMax(d) = mpiAllReduceMax(a.bubbleMax(d), comm);
  }
  a.levels = amr_mpi3d::reduceVector(a.levels, comm);
  a.hmin = mpiAllReduceMin(a.hmin, comm);
  a.hmax = mpiAllReduceMax(a.hmax, comm);
  // Select one rank/node at the true global nodal temperature maximum.
  Eigen::Vector3d localHot = Eigen::Vector3d::Zero();
  int ownsHot = 0;
  const auto& g = h.localGeometry().elements();
  for (int e = 0; e < u.numElements() && !ownsHot; ++e)
    for (int q = 0; q < h.reference().numNodes(); ++q)
      if (a.fields.var(5)(q, e) == a.maximum(5)) {
        const int k = h.localKnownIndex(e);
        localHot = {g.x(q, k), g.y(q, k), g.z(q, k)};
        ownsHot = 1;
        break;
      }
  const int rank = amr_mpi3d::rank(comm);
  const int winner =
      static_cast<int>(mpiAllReduceMin(ownsHot ? double(rank) : 1e300, comm));
  a.hot = globalVector(rank == winner ? Eigen::VectorXd(localHot)
                                      : Eigen::VectorXd::Zero(3),
                       comm);
  return a;
}

// A sparse owned octree walk, rebuilt lazily at report times after a revision.
// No global leaf table and no all-leaves scan for each angular ray.
struct InterfaceRays {
  struct Piece {
    int ray, element;
    double begin, end;
    CartesianCellBounds3D box;
  };
  std::vector<physical::AngularNode> directions;
  std::vector<Piece> ownedPieces;
  int polarCount, azimuthalCount;
  double half;
  InterfaceRays(const DistributedAdaptiveDGSpatialOperator3D& h,
                const physical::Parameters& p, const std::array<int, 3>& base,
                int maximumLevel, int polar, int azimuthal)
      : directions(physical::angularGrid(polar, azimuthal)), polarCount(polar),
        azimuthalCount(azimuthal), half(p.halfWidth) {
    adaptiveMPICollectiveTry3D(
        h.communicator(), "Pullin adaptive ray tree", [&] {
          std::unordered_set<CellId3D> prefixes;
          for (auto id : h.layout().leafCells()) {
            prefixes.insert(id);
            while (auto parent = id.parent()) {
              id = *parent;
              prefixes.insert(id);
            }
          }
          const Eigen::Vector3d minimum = Eigen::Vector3d::Constant(-half),
                                maximum = -minimum;
          for (int ray = 0; ray < int(directions.size()); ++ray) {
            const auto& n = directions[ray].direction;
            std::vector<double> cuts{0, half};
            for (int d = 0; d < 3; ++d)
              if (std::abs(n(d)) > 1e-14)
                for (int j = 1; j < base[d]; ++j) {
                  double r = (-half + 2 * half * j / base[d]) / n(d);
                  if (r > 0 && r < half)
                    cuts.push_back(r);
                }
            std::sort(cuts.begin(), cuts.end());
            cuts.erase(std::unique(cuts.begin(), cuts.end(),
                                   [&](double a, double b) {
                                     return std::abs(a - b) < 1e-13 * half;
                                   }),
                       cuts.end());
            auto walk = [&](auto&& self, CellId3D id,
                            const CartesianCellBounds3D& box, double begin,
                            double end) -> void {
              if (!prefixes.count(id))
                return;
              for (int d = 0; d < 3; ++d) {
                if (std::abs(n(d)) < 1e-14) {
                  if (box.low(d) > 0 || box.high(d) < 0)
                    return;
                } else {
                  double a = box.low(d) / n(d), b = box.high(d) / n(d);
                  if (a > b)
                    std::swap(a, b);
                  begin = std::max(begin, a);
                  end = std::min(end, b);
                }
              }
              if (end - begin < 1e-13 * half)
                return;
              if (h.layout().contains(id)) {
                const auto owned = adaptive_shock_bubble::locate(
                    h.layout(), minimum, maximum, base, maximumLevel,
                    .5 * (begin + end) * n);
                if (owned.element >= 0 && owned.cell == id)
                  ownedPieces.push_back({ray, owned.element, begin, end, box});
                return;
              }
              const Eigen::Vector3d mid = .5 * (box.low + box.high);
              for (int c = 0; c < 8; ++c) {
                CartesianCellBounds3D b = box;
                for (int d = 0; d < 3; ++d)
                  if (c & (1 << d))
                    b.low(d) = mid(d);
                  else
                    b.high(d) = mid(d);
                self(self, id.child(static_cast<OctChild3D>(c)), b, begin, end);
              }
            };
            for (std::size_t i = 1; i < cuts.size(); ++i) {
              Eigen::Vector3d x = .5 * (cuts[i - 1] + cuts[i]) * n;
              std::array<int, 3> root;
              for (int d = 0; d < 3; ++d) {
                double s = (x(d) + half) / (2 * half) * base[d];
                if (std::abs(s - std::round(s)) < 1e-12)
                  s = std::round(s);
                root[d] = std::clamp(int(std::floor(s)), 0, base[d] - 1);
              }
              CartesianCellBounds3D b;
              for (int d = 0; d < 3; ++d) {
                b.low(d) = -half + 2 * half * root[d] / base[d];
                b.high(d) = -half + 2 * half * (root[d] + 1) / base[d];
              }
              walk(walk,
                   CellId3D::root(root[0] +
                                  base[0] * (root[1] + base[1] * root[2])),
                   b, cuts[i - 1], cuts[i]);
            }
          }
        });
    std::vector<double> coverage(directions.size(), 0);
    for (const auto& piece : ownedPieces)
      coverage[piece.ray] += piece.end - piece.begin;
    coverage = amr_mpi3d::reduceVector(coverage, h.communicator());
    for (double length : coverage)
      if (std::abs(length - half) > 1e-10 * half)
        throw std::runtime_error(
            "Adaptive angular rays have missing/duplicate leaf coverage");
  }
  std::vector<double> radii(const AdaptiveField3D& u,
                            const OrthonormalLegendre3D& ref, MPI_Comm comm,
                            bool polynomial = true) const {
    std::vector<double> local(2 * directions.size(), 0);
    adaptiveMPICollectiveTry3D(comm, "Pullin adaptive DG interface roots", [&] {
      for (const auto& piece : ownedPieces) {
        const auto& n = directions[piece.ray].direction;
        const Eigen::Vector3d width = piece.box.high - piece.box.low;
        auto value = [&](double r) {
          const Eigen::Vector3d logical =
              2 * (r * n - piece.box.low).cwiseQuotient(width) -
              Eigen::Vector3d::Ones();
          const State q = polynomial
                              ? physical::interpolateDG(u.values(), ref,
                                                        piece.element, logical)
                              : physical::interpolate(u.values(), ref,
                                                      piece.element, logical);
          if (!q.allFinite())
            throw std::runtime_error(
                "Nonfinite adaptive interface interpolation");
          return .5 * (q(5) - q(4));
        };
        const int count = std::max(
            2, int(std::ceil((piece.end - piece.begin) / width.minCoeff() *
                             (4 * ref.degree() + 4))));
        double previous = value(piece.begin), previousR = piece.begin;
        for (int i = 0; i <= count; ++i) {
          double r = piece.begin + (piece.end - piece.begin) * i / count,
                 v = value(r);
          if (i == count && std::abs(piece.end - half) < 1e-12 * half && v >= 0)
            local[directions.size() + piece.ray] = 1;
          if (v >= 0)
            local[piece.ray] = std::max(local[piece.ray], r);
          if (i && previous * v < 0) {
            double a = previousR, b = r, fa = previous;
            for (int iteration = 0; iteration < 40; ++iteration) {
              double m = .5 * (a + b), fm = value(m);
              if ((fa > 0) == (fm > 0)) {
                a = m;
                fa = fm;
              } else
                b = m;
            }
            local[piece.ray] = std::max(local[piece.ray], .5 * (a + b));
          }
          previous = v;
          previousR = r;
        }
      }
    });
    auto result = amr_mpi3d::reduceVector(local, comm, true);
    for (std::size_t i = 0; i < directions.size(); ++i)
      if (result[directions.size() + i])
        result[i] = 0;
    result.resize(directions.size());
    return result;
  }
};

inline Eigen::MatrixXd
radialProfiles(const physical::Problem& problem,
               const DistributedAdaptiveDGSpatialOperator3D& h,
               const AdaptiveField3D& u, const Eigen::VectorXd& alpha,
               const std::array<int, 3>& base, int level, int points) {
  const auto directions = physical::profileDirections();
  Eigen::MatrixXd local = Eigen::MatrixXd::Zero(9, points * directions.size()),
                  result(local.rows(), local.cols());
  const double half = problem.parameters().halfWidth;
  adaptiveMPICollectiveTry3D(
      h.communicator(), "Pullin adaptive radial samples", [&] {
        for (int ray = 0; ray < int(directions.size()); ++ray)
          for (int j = 0; j < points; ++j) {
            auto point = adaptive_shock_bubble::locate(
                h.layout(), Eigen::Vector3d::Constant(-half),
                Eigen::Vector3d::Constant(half), base, level,
                half * j / (points - 1) * directions[ray]);
            if (point.element < 0)
              continue;
            const State q = physical::interpolate(u.values(), h.reference(),
                                                  point.element, point.logical);
            const auto& eq = problem.equation();
            local.col(ray * points + j) << eq.density(q),
                eq.velocity(q).dot(directions[ray]), eq.pressure(q),
                eq.temperature(q), eq.massFractions(q)(1),
                problem.moleFraction(q), eq.theta(q), alpha(point.element), 1;
          }
      });
#if DGSEM_USE_MPI
  amr_mpi3d::check(MPI_Allreduce(local.data(), result.data(), int(local.size()),
                                 MPI_DOUBLE, MPI_SUM, h.communicator()),
                   "Pullin adaptive profile reduction");
#else
  result = local;
#endif
  if (!result.allFinite() || (result.row(8).array() != 1).any())
    throw std::runtime_error("Invalid adaptive ray sample ownership/state");
  return result;
}
inline void writeInitializationAudit(
    const std::filesystem::path& directory,
    const DistributedAdaptiveDGSpatialOperator3D& h,
    const physical::Problem& problem, const AdaptiveField3D& u,
    const ShockBubbleInitialSamplingAudit3D& audit, const InterfaceRays& rays,
    const std::vector<double>& radii) {
  const auto linear = rays.radii(u, h.reference(), h.communicator(), false);
  double pError = 0, tError = 0, closure = 0, contacts = 0,
         fractionCorrection = 0;
  adaptiveMPICollectiveTry3D(
      h.communicator(), "Pullin adaptive equilibrium audit", [&] {
        for (int e = 0; e < u.numElements(); ++e) {
          const auto b = adaptiveCartesianCellBounds3D(h, e);
          double r2 = 0;
          for (int d = 0; d < 3; ++d)
            r2 += std::max(b.low(d) * b.low(d), b.high(d) * b.high(d));
          if (r2 >= std::pow(problem.parameters().radius *
                                 problem.parameters().shockRatio,
                             2))
            continue;
          ++contacts;
          for (int q = 0; q < u.numNodesPerElement(); ++q) {
            const State v = physical::stateAt(u.values(), q, e);
            const auto& eq = problem.equation();
            pError = std::max(
                pError,
                std::abs(eq.pressure(v) / problem.parameters().pressure - 1));
            tError =
                std::max(tError, std::abs(eq.temperature(v) /
                                              problem.parameters().temperature -
                                          1));
            closure = std::max(closure, std::abs(eq.pressureClosureMismatch(v) /
                                                 eq.pressure(v)));
            const auto& g = h.localGeometry().elements();
            const int k = h.localKnownIndex(e);
            fractionCorrection =
                std::max(fractionCorrection,
                         std::abs(problem.moleFraction(v) -
                                  problem.moleFraction(problem.initial(
                                      {g.x(q, k), g.y(q, k), g.z(q, k)}))));
          }
        }
      });
  contacts = mpiAllReduceSum(contacts, h.communicator());
  pError = mpiAllReduceMax(pError, h.communicator());
  tError = mpiAllReduceMax(tError, h.communicator());
  closure = mpiAllReduceMax(closure, h.communicator());
  fractionCorrection = mpiAllReduceMax(fractionCorrection, h.communicator());
  const auto integral = h.integral(u);
  adaptiveMPICollectiveTry3D(
      h.communicator(), "Pullin adaptive initial audit files", [&] {
        if (amr_mpi3d::rank(h.communicator()))
          return;
        std::ofstream surface(directory / "initial_interface_audit.csv"),
            summary(directory / "initialization_audit.csv");
        surface.exceptions(std::ios::failbit | std::ios::badbit);
        summary.exceptions(std::ios::failbit | std::ios::badbit);
        surface
            << "direction_x,direction_y,direction_z,weight,prescribed_radius,"
               "dg_radius,trilinear_radius,dg_valid,trilinear_valid\n"
            << std::setprecision(17);
        double bias = 0, square = 0, weight = 0;
        for (std::size_t i = 0; i < radii.size(); ++i) {
          const auto& n = rays.directions[i];
          double prescribed = problem.interface().radius(n.direction);
          surface << n.direction.x() << ',' << n.direction.y() << ','
                  << n.direction.z() << ',' << n.weight << ',' << prescribed
                  << ',' << radii[i] << ',' << linear[i] << ','
                  << (radii[i] > 0) << ',' << (linear[i] > 0) << '\n';
          if (radii[i] > 0) {
            weight += n.weight;
            bias += n.weight * (radii[i] - prescribed);
            square += n.weight * std::pow(radii[i] - prescribed, 2);
          }
        }
        const auto dg = physical::interfaceStatistics(rays, radii),
                   trilinear = physical::interfaceStatistics(rays, linear);
        const double nan = std::numeric_limits<double>::quiet_NaN();
        summary << "quantity,value\n"
                << std::setprecision(17) << "field_variance,"
                << problem.interface().fieldVariance() << "\ncontact_elements,"
                << contacts << "\ncontact_pressure_relative_linf,"
                << (contacts ? pError : nan)
                << "\ncontact_temperature_relative_linf,"
                << (contacts ? tError : nan)
                << "\ncontact_closure_relative_linf,"
                << (contacts ? closure : nan)
                << "\ncell_mean_scaled_linf_before_stage_hook,"
                << audit.relativeMeanResidual
                << "\nmaximum_nodal_mole_fraction_correction,"
                << fractionCorrection << "\nminimum_shock_fit_scaling,"
                << audit.minimumScaling << "\nlimited_shock_elements,"
                << audit.limitedElements << "\ndg_valid_weight,"
                << dg.validWeight << "\ndg_mean_radius," << dg.mean
                << "\ndg_radius_rms," << dg.rms << "\ntrilinear_valid_weight,"
                << trilinear.validWeight << "\ntrilinear_mean_radius,"
                << trilinear.mean << "\ntrilinear_radius_rms," << trilinear.rms
                << "\ndg_prescribed_radius_mean_bias,"
                << (weight ? bias / weight : nan)
                << "\ndg_prescribed_radius_rms_error,"
                << (weight ? std::sqrt(square / weight) : nan) << '\n';
        const char* names[] = {"momentum_x", "momentum_y", "momentum_z",
                               "energy",     "mass_air",   "mass_helium",
                               "theta"};
        for (int j = 0; j < 7; ++j)
          summary << "nodal_integral_" << names[j] << ',' << integral(j)
                  << "\nquadrature_target_" << names[j] << ','
                  << audit.targetIntegral(j)
                  << "\nprojection_integral_difference_" << names[j] << ','
                  << integral(j) - audit.targetIntegral(j) << '\n';
        std::cout << "Initialization audit: contact_elements = "
                  << static_cast<std::uint64_t>(contacts) << std::scientific
                  << std::setprecision(6)
                  << ", mean_residual = " << audit.relativeMeanResidual;
        if (contacts)
          std::cout << ", contact_p_relative_linf = " << pError
                    << ", contact_T_relative_linf = " << tError
                    << ", max_nodal_X_correction = " << fractionCorrection;
        else
          std::cout << ", contact p/T audit unavailable (no unshocked cells)";
        std::cout << '\n';
      });
}
} // namespace dgsem::examples::adaptive_pullin
