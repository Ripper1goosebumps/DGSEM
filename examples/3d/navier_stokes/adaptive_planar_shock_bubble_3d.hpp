#pragma once
#include "planar_shock_bubble_output_3d.hpp"
#include "dgsem/core/3d/amr/shock_bubble_initialization_3d.hpp"
#include "dgsem/core/3d/amr/adaptive_mpi_collective_guard_3d.hpp"
#include "dgsem/io/3d/distributed_adaptive_vtu_output_3d.hpp"
#include "adaptive_shock_bubble_common_3d.hpp"

namespace dgsem::examples::adaptive_planar_bubble {
namespace physical = dgsem::examples::planar_shock_bubble;
using Equation = physical::Equation;
using Budget = physical::Budget;
using namespace dgsem::examples::adaptive_shock_bubble;
struct Initializers {
  ShockBubblePointInitializer3D point;
  ShockBubbleMeanInitializer3D mean;
  ShockBubbleInitialGeometry3D geometry;
};
inline Initializers initializers(const std::shared_ptr<physical::Problem>& p,
                                 int levels) {
  Initializers result;
  const auto& v = p->parameters();
  result.geometry.bubbleCenter = v.center;
  result.geometry.bubbleRadiusMinimum = result.geometry.bubbleRadiusMaximum =
      v.radius;
  result.geometry.interfaceLevel = result.geometry.shockLevel = levels;
  result.geometry.shockPosition = v.shockPosition;
  result.point = [p](const Eigen::Vector3d& x,
                     const CartesianCellBounds3D& b) -> Eigen::VectorXd {
    const double shock = p->parameters().shockPosition;
    const double eps = 64 * std::numeric_limits<double>::epsilon() *
                       std::max({1., std::abs(shock), std::abs(x.x())});
    const bool behind = std::abs(x.x() - shock) <= eps
                            ? .5 * (b.low.x() + b.high.x()) < shock
                            : x.x() < shock;
    if (behind)
      return p->shocked();
    return (x - p->parameters().center).norm() < p->parameters().radius
               ? p->helium()
               : p->air();
  };
  result.mean = [p](const CartesianCellBounds3D& b) -> Eigen::VectorXd {
    const double shocked = std::clamp(
        (p->parameters().shockPosition - b.low.x()) / (b.high.x() - b.low.x()),
        0., 1.);
    const double bubble =
        std::min(1 - shocked, p->sphereFraction(b.low, b.high));
    return shocked * p->shocked() + bubble * p->helium() +
           (1 - shocked - bubble) * p->air();
  };
  return result;
}
inline Discretization
discretization(const OrthonormalLegendre3D& ref, const Mesh3D& roots,
               const std::shared_ptr<physical::Problem>& problem,
               const physical::Scheme& scheme) {
  auto hb = std::make_shared<HyperbolicBoundaryRegistry3D>();
  auto pb = std::make_shared<ParabolicBoundaryRegistry3D>();
  for (const char* name : {"left", "right", "bottom", "top", "back", "front"}) {
    if (problem->parameters().boundary == "characteristic")
      makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(
          [problem](const Eigen::Vector3d& x, double t) {
            return problem->background(x, t);
          })
          .registerBoundary(name, *hb, *pb);
    else {
      hb->registerBoundary(
          name, std::make_shared<PressureEquilibriumExtrapolateBoundary3D>());
      pb->registerBoundary(name,
                           std::make_shared<ExtrapolateParabolicBoundary3D>());
    }
  }
  auto flux = examples::air_helium_shock::flux(scheme.surface);
  auto fv = examples::air_helium_shock::flux(scheme.fv);
  std::shared_ptr<VolumeIntegral3D> volume =
      std::make_shared<StandardVolumeIntegral3D>();
  if (scheme.form == "split")
    volume = std::make_shared<FluxDifferencingVolumeIntegral3D>(
        std::make_shared<PressureEquilibriumSplitVolumeFlux3D>());
  if (scheme.mode != "dg")
    volume = std::make_shared<VolumeIntegralShockCapturingHG3D>(
        HennemannGassnerShockIndicator3D(scheme.alphaMax, scheme.alphaMin,
                                         scheme.smooth),
        volume, fv, nullptr, SubcellFiniteVolumeReconstruction3D::kFirstOrder,
        scheme.mode == "full-fv" ? HybridVolumeMode3D::kFullFiniteVolume
                                 : HybridVolumeMode3D::kIndicatorBlend);
  volume = std::make_shared<PressureEquilibriumVolumeIntegral3D>(
      volume, scheme.form == "split"
                  ? PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit
                  : PressureEquilibriumThetaVolumeForm3D::kStandardAdvective);
  DistributedAdaptiveDiscretization3D recipe{
      ref, &roots, std::make_shared<Equation>(problem->equation()), flux};
  recipe.boundary = hb;
  recipe.volume = volume;
  recipe.diffusion = problem->diffusion();
  recipe.parabolicBoundary = pb;
  return {std::move(recipe), hb, flux, fv};
}
inline constexpr int variables = physical::kPlotVariables + 8;
inline std::vector<std::string> names() {
  std::vector<std::string> n(physical::plotNames.begin(),
                             physical::plotNames.end());
  for (const char* s :
       {"eta_material", "eta_pressure", "eta_density", "eta_compression",
        "eta_vorticity", "eta_hg", "eta_combined", "eta_buffered"})
    n.push_back(s);
  return n;
}
struct Analysis {
  AdaptiveField3D fields;
  Eigen::VectorXd integral, rate, outward;
  Eigen::VectorXd minimum = Eigen::VectorXd::Constant(physical::kPlotVariables,
                                                      1e300),
                  maximum = -minimum;
  Eigen::Vector3d center = Eigen::Vector3d::Zero(),
                  sigma = Eigen::Vector3d::Zero(),
                  bubbleMin = Eigen::Vector3d::Constant(1e300),
                  bubbleMax = -bubbleMin, hot = Eigen::Vector3d::Zero();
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
        for (int j = 0; j < physical::kPlotVariables; ++j)
          a.fields.var(j)(q, e) = v(j);
        int j = physical::kPlotVariables;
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
        a.closureRms += weight * v(12) * v(12);
        a.alphaVolumeMean += weight * alpha(e);
        if (v(7) >= .5) {
          ++a.contour;
          a.bubbleMin = a.bubbleMin.cwiseMin(x);
          a.bubbleMax = a.bubbleMax.cwiseMax(x);
        }
      }
    }
  });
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
inline Located locate(const AdaptiveLeafLayout3D& layout,
                      const physical::Parameters& p,
                      const std::array<int, 3>& roots, int maximumLevel,
                      const Eigen::Vector3d& x) {
  return adaptive_shock_bubble::locate(layout, p.minimum, p.maximum, roots,
                                       maximumLevel, x);
}
inline void sampledCSV(const std::filesystem::path& path,
                       const DistributedAdaptiveDGSpatialOperator3D& h,
                       const AdaptiveField3D& fields,
                       const physical::Problem& problem,
                       const std::array<int, 3>& roots, int maxLevel, int nx,
                       int nr, double angleDegrees, double time,
                       std::uint64_t revision) {
  const auto comm = h.communicator();
  const int rank = amr_mpi3d::rank(comm);
  std::ofstream out;
  const auto n = names();
  const double angle = angleDegrees * std::acos(-1.) / 180;
  const auto& p = problem.parameters();
  const double half =
      std::min({p.maximum.y() - p.center.y(), p.center.y() - p.minimum.y(),
                p.maximum.z() - p.center.z(), p.center.z() - p.minimum.z()});
  auto coordinate = [&](int id) {
    double r = nr == 1 ? 0 : half * (2. * (id / nx) / (nr - 1) - 1);
    Eigen::Vector3d x =
        p.center + r * Eigen::Vector3d(0, std::cos(angle), std::sin(angle));
    x.x() =
        p.minimum.x() + (p.maximum.x() - p.minimum.x()) * (id % nx) / (nx - 1);
    return std::make_pair(x, r);
  };
  adaptiveMPICollectiveTry3D(comm, "AMR bubble sampled CSV open", [&] {
    if (rank)
      return;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path);
    out << "i,j,x,y,z,r,root_id,morton_path,level,owner_rank,mesh_revision";
    for (const auto& s : n)
      out << ',' << s;
    out << ",vorticity_normal,time,tau\n" << std::setprecision(17);
  });
  for (int first = 0; first < nx * nr; first += 2048) {
    const int count = std::min(2048, nx * nr - first);
    Eigen::MatrixXd local = Eigen::MatrixXd::Zero(fields.numVars() + 1, count),
                    global;
    std::vector<std::uint64_t> ids(4 * count, 0), globalIds(4 * count, 0);
    adaptiveMPICollectiveTry3D(comm, "AMR bubble sample ownership", [&] {
      if (rank == 0)
        global.resize(local.rows(), count);
      for (int i = 0; i < count; ++i) {
        const auto x = coordinate(first + i).first;
        const auto found = locate(h.layout(), p, roots, maxLevel, x);
        if (found.element < 0)
          continue;
        local.col(i).head(fields.numVars()) =
            interpolate(fields, h.reference(), found);
        local(fields.numVars(), i) = 1;
        ids[4 * i] = found.cell.rootId();
        ids[4 * i + 1] = found.cell.mortonPath();
        ids[4 * i + 2] = found.cell.level();
        ids[4 * i + 3] = rank;
      }
    });
#if DGSEM_USE_MPI
    amr_mpi3d::check(
        MPI_Reduce(local.data(), rank == 0 ? global.data() : nullptr,
                   int(local.size()), MPI_DOUBLE, MPI_SUM, 0, comm),
        "AMR bubble sample reduction");
    amr_mpi3d::check(MPI_Reduce(ids.data(), globalIds.data(), int(ids.size()),
                                MPI_UINT64_T, MPI_SUM, 0, comm),
                     "AMR bubble sample ID reduction");
#else
    global = local;
    globalIds = ids;
#endif
    adaptiveMPICollectiveTry3D(comm, "AMR bubble sample write", [&] {
      if (rank)
        return;
      for (int i = 0; i < count; ++i) {
        if (global(fields.numVars(), i) != 1 || !global.col(i).allFinite())
          throw std::runtime_error("Missing/duplicate/nonfinite AMR sample");
        const auto xr = coordinate(first + i);
        out << (first + i) % nx << ',' << (first + i) / nx << ','
            << xr.first.x() << ',' << xr.first.y() << ',' << xr.first.z() << ','
            << xr.second;
        for (int j = 0; j < 4; ++j)
          out << ',' << globalIds[4 * i + j];
        out << ',' << revision;
        for (int j = 0; j < fields.numVars(); ++j)
          out << ',' << global(j, i);
        out << ','
            << -std::sin(angle) * global(15, i) +
                   std::cos(angle) * global(16, i)
            << ',' << physical::decimal(time) << ',' << problem.tau(time)
            << '\n';
      }
    });
  }
}
} // namespace dgsem::examples::adaptive_planar_bubble
