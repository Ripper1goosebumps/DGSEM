#include "dgsem3d.hpp"
#include "dgsem/core/3d/amr/adaptive_mpi_collective_guard_3d.hpp"
#include "examples/3d/navier_stokes/pressure_equilibrium_ns_verification_3d.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <tuple>

namespace {
using namespace dgsem;
MPI_Comm comm = MPI_COMM_WORLD;
int rankId = 0, ranks = 1;
void check(bool value, const char* message) {
  if (mpiAllReduceMin(value ? 1. : 0., comm) == 0)
    throw std::runtime_error(message);
}
void near(double error, double tolerance, const char* message) {
  const double bad = !std::isfinite(error) ? 1. : 0.;
  check(bad == 0, message);
  if (mpiAllReduceMax(error, comm) > tolerance)
    throw std::runtime_error(message);
}
std::vector<CellId3D> split(const std::vector<CellId3D>& cells) {
  std::size_t count = cells.size() / ranks +
                      (static_cast<std::size_t>(rankId) < cells.size() % ranks),
              start = (cells.size() / ranks) * rankId +
                      std::min<std::size_t>(rankId, cells.size() % ranks);
  return {cells.begin() + start, cells.begin() + start + count};
}
OctForest3D smallForest() {
  OctForest3D f(1);
  f.refineUniformly(1);
  f.refineUnbalanced(f.leafCells().front());
  return f;
}
double distance(const AdaptiveField3D& local,
                const AdaptiveField3D& reference) {
  double error = 0;
  for (int e = 0; e < local.numElements(); ++e) {
    int k = reference.elementIndex(local.layout().cell(e));
    for (int v = 0; v < local.numVars(); ++v)
      error = std::max(error, (local.var(v).col(e) - reference.var(v).col(k))
                                  .cwiseAbs()
                                  .maxCoeff());
  }
  return error;
}
std::shared_ptr<AdaptiveDGSpatialOperator3D>
serial(const OrthonormalLegendre3D& ref, const Mesh3D& root,
       const OctForest3D& f, std::shared_ptr<HyperbolicEquation3D> eq,
       std::shared_ptr<HyperbolicNumericalFlux3D> flux,
       std::shared_ptr<VolumeIntegral3D> volume,
       SourceTermFunction3D source = {}) {
  return std::make_shared<AdaptiveDGSpatialOperator3D>(
      ref, buildAdaptiveLeafGeometry3D(root, f, ref),
      OctForestConnectivityBuilder3D(root.topology()).build(f), eq, flux,
      std::make_shared<HyperbolicBoundaryRegistry3D>(), volume, source);
}
std::shared_ptr<DistributedAdaptiveDGSpatialOperator3D>
distributed(const OrthonormalLegendre3D& ref, const Mesh3D& root,
            const OctForest3D& f, std::shared_ptr<HyperbolicEquation3D> eq,
            std::shared_ptr<HyperbolicNumericalFlux3D> flux,
            std::shared_ptr<VolumeIntegral3D> volume,
            SourceTermFunction3D source = {}, bool oneRankOwns = false) {
  auto cells = oneRankOwns
                   ? (rankId == 0 ? f.leafCells() : std::vector<CellId3D>{})
                   : split(f.leafCells());
  auto forest = discoverDistributedOctForest3D(root.topology(), cells, comm);
  return std::make_shared<DistributedAdaptiveDGSpatialOperator3D>(
      ref, root, std::move(forest), eq, flux,
      std::make_shared<HyperbolicBoundaryRegistry3D>(), volume, source, comm,
      7);
}
UnstructuredHexMesh3D orientedRoots(const OrthonormalLegendre3D& ref,
                                    FacePermutation3D permutation) {
  const auto inverse =
      permutation.swapUV
          ? FacePermutation3D{true, permutation.flipV, permutation.flipU}
          : permutation;
  const int determinant = (permutation.swapUV ? -1 : 1) *
                          (permutation.flipU ? -1 : 1) *
                          (permutation.flipV ? -1 : 1);
  const int bits[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
                          {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
  std::vector<MeshPoint3D> points;
  std::vector<HexElementNodes3D> elements(2);
  std::map<std::tuple<int, int, int>, int> indices;
  for (int root = 0; root < 2; ++root)
    for (int c = 0; c < 8; ++c) {
      int x = bits[c][0], y = bits[c][1], z = bits[c][2];
      if (root) {
        const auto yz = inverse.matchedSecondaryCoordinates(y, z, 2);
        y = yz.first;
        z = yz.second;
        x = determinant > 0 ? 1 + x : 2 - x;
      }
      const auto key = std::make_tuple(x, y, z);
      auto i = indices.find(key);
      if (i == indices.end()) {
        const int index = static_cast<int>(points.size());
        points.push_back(
            {double(x) + .25 * y + .1 * z, double(y) + .15 * z, double(z)});
        i = indices.emplace(key, index).first;
      }
      elements[root][c] = i->second;
    }
  std::map<std::array<int, 4>, int> faceCounts;
  for (const auto& e : elements)
    for (int f = 0; f < 6; ++f) {
      auto nodes = hexLocalFaceCornerNodes3D(e, f);
      std::sort(nodes.begin(), nodes.end());
      ++faceCounts[nodes];
    }
  std::vector<HexBoundaryFace3D> boundary;
  for (const auto& face : faceCounts)
    if (face.second == 1)
      boundary.push_back({face.first, "wall"});
  return UnstructuredHexMesh3D(points, elements, boundary, ref);
}
class ExtrapolateHyper final : public HyperbolicBoundaryCondition3D {
 public:
  std::string name() const override { return "MPIExtrapolateTest"; }
  void validateForEquation(const HyperbolicEquation3D&) const override {}
  Eigen::VectorXd exteriorState(const HyperbolicEquation3D&,
                                const HyperbolicFaceGeometry3D&,
                                const Eigen::VectorXd& q,
                                double) const override {
    return q;
  }
};
void rootOrientations() {
  OrthonormalLegendre3D ref(3);
  auto eq =
      std::make_shared<LinearAdvectionEquation3D>(Eigen::Vector3d(.7, -.4, .2));
  auto flux = std::make_shared<RusanovFlux3D>();
  auto volume = std::make_shared<StandardVolumeIntegral3D>();
  auto bc = std::make_shared<HyperbolicBoundaryRegistry3D>();
  bc->registerBoundary("wall", std::make_shared<ExtrapolateHyper>());
  for (int swap = 0; swap < 2; ++swap)
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b)
        for (int refined : {0, 1}) {
          const auto roots = orientedRoots(ref, {swap != 0, a != 0, b != 0});
          OctForest3D f(2);
          f.refineUnbalanced(CellId3D::root(refined));
          auto cells = split(f.leafCells());
          auto forest =
              discoverDistributedOctForest3D(roots.topology(), cells, comm);
          auto h = std::make_shared<DistributedAdaptiveDGSpatialOperator3D>(
              ref, roots, std::move(forest), eq, flux, bc, volume,
              SourceTermFunction3D{}, comm, 31);
          auto exact = [](double x, double y, double z) {
            return Eigen::VectorXd::Constant(1, 1 + .1 * x + .07 * y * y -
                                                    .02 * z * z * z +
                                                    .01 * x * y * z);
          };
          auto u = h->sample(exact);
          const auto rhs = h->computeRHS(u);
          double error = 0;
          const auto& g = h->localGeometry().elements();
          for (int e = 0; e < h->numElements(); ++e)
            for (int q = 0; q < ref.numNodes(); ++q) {
              int k = h->localKnownIndex(e);
              double x = g.x(q, k), y = g.y(q, k), z = g.z(q, k);
              const double expected = -.7 * (.1 + .01 * y * z) +
                                      .4 * (.14 * y + .01 * x * z) -
                                      .2 * (-.06 * z * z + .01 * x * y);
              error = std::max(error, std::abs(rhs.var(0)(q, e) - expected));
            }
          near(error, 2e-10, "Cross-root MPI face permutation/affine residual");
        }
}
void realWallMPI() {
  OrthonormalLegendre3D ref(3);
  CartesianHexMesh3D roots(0, 1, 0, 1, 0, 1, 1, 1, 1, ref, {true, false, true});
  auto f = smallForest();
  auto eq = std::make_shared<EulerEquation3D>(1.4);
  auto flux = std::make_shared<HLLCFlux3D>();
  auto volume = std::make_shared<StandardVolumeIntegral3D>();
  auto hb = std::make_shared<HyperbolicBoundaryRegistry3D>();
  auto wall = std::make_shared<SlipWallEulerBoundary3D>();
  hb->registerBoundary("bottom", wall);
  hb->registerBoundary("top", wall);
  auto pb = std::make_shared<ParabolicBoundaryRegistry3D>();
  pb->registerBoundary(
      "bottom",
      std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(1));
  pb->registerBoundary(
      "top", std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(1.5));
  auto forest = discoverDistributedOctForest3D(roots.topology(),
                                               split(f.leafCells()), comm);
  auto h = std::make_shared<DistributedAdaptiveDGSpatialOperator3D>(
      ref, roots, std::move(forest), eq, flux, hb, volume,
      SourceTermFunction3D{}, comm, 13);
  auto p = std::make_shared<DistributedAdaptiveBR1ParabolicOperator3D>(
      h, std::make_shared<CompressibleNavierStokesDiffusion3D>(*eq, .01, .72),
      pb);
  DistributedAdaptiveHyperbolicParabolicOperator3D ns(p);
  auto u = h->sample([&](double, double y, double) {
    return Eigen::VectorXd(
        eq->primitiveToConservative(1 / (1 + .5 * y), 0, 0, 0, 1));
  });
  auto rhs = ns.computeRHS(u);
  double error = 0;
  for (int v = 0; v < rhs.numVars(); ++v)
    if (rhs.numElements())
      error = std::max(error, rhs.var(v).cwiseAbs().maxCoeff());
  near(error, 3e-10, "MPI isothermal wall conduction residual");
  auto next = DistributedAdaptiveRK4Integrator3D().advance(
      ns, u, 0, 1e-5, NoOpDistributedAdaptiveStageHook3D{});
  near(distance(next, u), 1e-13, "MPI wall state preservation");
}
void scalar() {
  OrthonormalLegendre3D ref(3);
  CartesianHexMesh3D root(0, 1, 0, 1, 0, 1, 1, 1, 1, ref, {true, true, true});
  auto f = smallForest();
  auto eq =
      std::make_shared<LinearAdvectionEquation3D>(Eigen::Vector3d(.7, -.4, .2));
  auto flux = std::make_shared<RusanovFlux3D>();
  auto v = std::make_shared<StandardVolumeIntegral3D>();
  auto s = serial(ref, root, f, eq, flux, v);
  auto d = distributed(ref, root, f, eq, flux, v);
  auto exact = [](double x, double y, double z) {
    return Eigen::VectorXd::Constant(
        1, 1 + .1 * std::sin(6.283185307179586 * (x + y + z)));
  };
  const auto u = d->sample(exact), us = s->sample(exact);
  near(distance(u, us), 1e-14, "Distributed sampler mismatch");
  const auto rhs = d->computeRHS(u), rs = s->computeRHS(us);
  near(distance(rhs, rs), 3e-11,
       "Distributed scalar mortar RHS differs from serial");
  near(d->integral(rhs).norm(), 1e-12, "Distributed scalar conservation");
  near(std::abs(d->estimateHyperbolicDt(u, .05) -
                s->estimateHyperbolicDt(us, .05)),
       1e-15, "Distributed scalar CFL mismatch");
  const auto norms = d->errorNorms(u, exact), sn = s->errorNorms(us, exact);
  near((norms.rmsL2 - sn.rmsL2).norm(), 1e-14,
       "Distributed error norm mismatch");
  NoOpDistributedAdaptiveStageHook3D hook;
  const auto next =
      DistributedAdaptiveRK4Integrator3D().advance(*d, u, 0, .0001, hook);
  const auto ns = AdaptiveRK4Integrator3D().advance(*s, us, 0, .0001);
  near(distance(next, ns), 2e-13, "Distributed RK4 mismatch");
  check(d->localGeometry().layout().numElements() ==
            d->numElements() +
                static_cast<int>(d->forest().faceGhostCells().size()),
        "Topology halos unexpectedly received volume geometry");
  // Empty ranks and a completely remote coarse/fine family must participate.
  auto empty = distributed(ref, root, f, eq, flux, v, {}, true);
  auto z = empty->sample(exact);
  near(distance(empty->computeRHS(z), rs), 3e-11, "Empty rank RHS contract");
}
void pressureAndNS() {
  using Solution = examples::pe_ns3d::VerificationSolution3D;
  OrthonormalLegendre3D ref(2);
  CartesianHexMesh3D root(0, 1, 0, 1, 0, 1, 1, 1, 1, ref, {true, true, true});
  auto forest = smallForest();
  for (int mode = 0; mode < 3; ++mode) {
    Solution solution("mms");
    auto eq =
        std::make_shared<PressureEquilibriumMulticomponentEulerEquation3D>(
            solution.equation());
    auto flux = std::make_shared<PressureEquilibriumHLLCFlux3D>();
    std::shared_ptr<VolumeIntegral3D>
        high = std::make_shared<FluxDifferencingVolumeIntegral3D>(
            std::make_shared<PressureEquilibriumSplitVolumeFlux3D>()),
        inner = high;
    if (mode)
      inner = std::make_shared<VolumeIntegralShockCapturingHG3D>(
          HennemannGassnerShockIndicator3D(.5, .001, true), high, flux, high,
          SubcellFiniteVolumeReconstruction3D::kFirstOrder,
          mode == 2 ? HybridVolumeMode3D::kFullFiniteVolume
                    : HybridVolumeMode3D::kIndicatorBlend);
    auto volume = std::make_shared<PressureEquilibriumVolumeIntegral3D>(
        inner, PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit);
    auto source = [&](const HyperbolicEquation3D&, const Eigen::VectorXd&,
                      const Eigen::Vector3d& x,
                      double t) { return solution.source(x, t); };
    auto s = serial(ref, root, forest, eq, flux, volume, source);
    auto d = distributed(ref, root, forest, eq, flux, volume, source);
    auto exact = [&](double x, double y, double z) {
      return solution.conservative({x, y, z}, 0);
    };
    auto u = d->sample(exact), us = s->sample(exact);
    const auto alpha = d->computeBlendingWeights(u),
               as = s->computeBlendingWeights(us);
    double error = 0;
    for (int e = 0; e < u.numElements(); ++e)
      error = std::max(
          error, std::abs(alpha(e) - as(us.elementIndex(u.layout().cell(e)))));
    near(error, 1e-14, "MPI HG smoothing mismatch");
    near(distance(d->computeRHS(u), s->computeRHS(us)), 3e-10,
         "Pressure-equilibrium MPI hyperbolic RHS mismatch");
    auto dp = std::make_shared<DistributedAdaptiveBR1ParabolicOperator3D>(
        d, solution.diffusion());
    auto sp = std::make_shared<AdaptiveBR1ParabolicOperator3D>(
        s, solution.diffusion());
    const auto gradient = dp->computeGradient(u), gs = sp->computeGradient(us);
    error = 0;
    for (int e = 0; e < u.numElements(); ++e)
      for (int v = 0; v < gradient.numGradientVars(); ++v) {
        int k = us.elementIndex(u.layout().cell(e));
        error =
            std::max({error,
                      (gradient.dWdx().var(v).col(e) - gs.dWdx().var(v).col(k))
                          .cwiseAbs()
                          .maxCoeff(),
                      (gradient.dWdy().var(v).col(e) - gs.dWdy().var(v).col(k))
                          .cwiseAbs()
                          .maxCoeff(),
                      (gradient.dWdz().var(v).col(e) - gs.dWdz().var(v).col(k))
                          .cwiseAbs()
                          .maxCoeff()});
      }
    near(error, 1e-10, "MPI BR1 gradient mismatch");
    const auto viscous = dp->computeParabolicRHS(u);
    near(distance(viscous, sp->computeParabolicRHS(us)), 2e-10,
         "MPI BR1 flux exchange mismatch");
    near(d->integral(viscous).head(6).norm(), 1e-11,
         "MPI NS viscous conservation");
    double thetaError =
        viscous.numElements() ? viscous.var(6).cwiseAbs().maxCoeff() : 0;
    near(thetaError, 0, "MPI viscosity transported theta");
    DistributedAdaptiveHyperbolicParabolicOperator3D ns(dp);
    AdaptiveHyperbolicParabolicOperator3D sns(s, sp);
    near(distance(ns.computeRHS(u), sns.computeRHS(us)), 4e-10,
         "Combined MPI NS RHS mismatch");
    near(std::abs(ns.estimateHyperbolicParabolicDt(u, .05, .2) -
                  sns.estimateHyperbolicParabolicDt(us, .05, .2)),
         1e-14, "MPI NS CFL mismatch");
    DistributedAdaptivePressureEquilibriumPositivityHook3D hook;
    AdaptivePressureEquilibriumPositivityHook3D sh;
    auto un =
        DistributedAdaptiveRK4Integrator3D().advance(ns, u, 0, 1e-5, hook);
    auto sn = AdaptiveRK4Integrator3D().advance(sns, us, 0, 1e-5, sh);
    near(distance(un, sn), 3e-12, "MPI NS RK4 mismatch");
  }
}
void protectedMortar() {
  OrthonormalLegendre3D ref(3);
  CartesianHexMesh3D root(0, 1, 0, 1, 0, 1, 1, 1, 1, ref, {true, true, true});
  auto f = smallForest();
  auto eq = std::make_shared<PressureEquilibriumMulticomponentEulerEquation3D>(
      Eigen::Vector2d(1.4, 5. / 3), Eigen::Vector2d(1, 7));
  auto flux = std::make_shared<PressureEquilibriumRusanovFlux3D>();
  auto volume = std::make_shared<PressureEquilibriumVolumeIntegral3D>(
      std::make_shared<StandardVolumeIntegral3D>());
  auto s = serial(ref, root, f, eq, flux, volume);
  auto d = distributed(ref, root, f, eq, flux, volume);
  auto initial = [&](double, double, double) {
    return eq->primitiveToConservative(.4, -.3, .2, 1,
                                       Eigen::Vector2d(.7, .3 / 7));
  };
  auto us = s->sample(initial), u = d->sample(initial);
  auto modify = [&](AdaptiveField3D& state) {
    CellId3D coarse(0, 1, 1);
    if (!state.layout().contains(coarse))
      return;
    int e = state.elementIndex(coarse);
    for (int k = 0; k < 4; ++k)
      for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 4; ++i) {
          double phi = j == 0 ? 0. : 1.;
          auto q = eq->primitiveToConservative(
              .4, -.3, .2, 1, Eigen::Vector2d(1 - phi, phi / 7));
          for (int v = 0; v < 7; ++v)
            state.var(v)(ref.volumeNodeIndex(i, j, k), e) = q(v);
        }
  };
  modify(us);
  modify(u);
  AdaptiveRHSStatistics3D stats;
  auto rhs = d->computeRHS(u, .001, &stats);
  near(distance(rhs, s->computeRHS(us, .001)), 3e-9,
       "Remote coarse mean / protected theta mortar mismatch");
  check(mpiAllReduceMax(stats.limitedPressureEquilibriumMortarPatches, comm) >
            0,
        "MPI mortar guard was not exercised");
  near(d->integral(rhs).head(6).norm(), 2e-11,
       "Protected MPI mortar conservation");
}
double marker(const CellId3D& id, int v, int q) {
  return double(id.mortonPath() % 997) + .125 * v + .00001 * q + id.level();
}
void migration() {
  OctForest3D f(1);
  CellId3D leaf = CellId3D::root(0);
  for (int level = 0; level < 21; ++level) {
    f.refineUnbalanced(leaf);
    leaf = leaf.child(OctChild3D::kFrontUpperRight);
  }
  auto cells = split(f.leafCells());
  AdaptiveField3D u(7, 8, AdaptiveLeafLayout3D(1, cells));
  std::vector<std::uint64_t> weights;
  for (int e = 0; e < u.numElements(); ++e) {
    auto id = u.layout().cell(e);
    weights.push_back(1 + id.level() % 5);
    for (int v = 0; v < 7; ++v)
      for (int q = 0; q < 8; ++q)
        u.var(v)(q, e) = marker(id, v, q);
  }
  auto target = weightedMortonPartition3D(u.layout(), weights, comm);
  const auto saved = u;
  auto result = migrateAdaptiveField3D(u, target, comm, nullptr, 7);
  double error = 0;
  for (int e = 0; e < result.numElements(); ++e)
    for (int v = 0; v < 7; ++v)
      for (int q = 0; q < 8; ++q)
        error =
            std::max(error, std::abs(result.var(v)(q, e) -
                                     marker(result.layout().cell(e), v, q)));
  near(error, 0, "Chunked migration changed nodal values/independent theta");
  near(distance(u, saved), 0, "Migration mutated original state");
  check(mpiAllReduceSum(result.numElements(), comm) ==
            static_cast<double>(f.leafCells().size()),
        "Migration lost cells");
  bool high = false;
  for (const auto& id : result.layout().leafCells())
    high = high || id.mortonPath() > (std::uint64_t{1} << 53);
  check(mpiAllReduceMax(high ? 1. : 0., comm) > 0,
        "63-bit Morton path was not migrated");
  // Migrate a physical balanced mesh, rebuild halo/plans, then compare RHS.
  OrthonormalLegendre3D ref(2);
  CartesianHexMesh3D root(0, 1, 0, 1, 0, 1, 1, 1, 1, ref, {true, true, true});
  auto small = smallForest();
  auto eq =
      std::make_shared<LinearAdvectionEquation3D>(Eigen::Vector3d(.3, .2, -.1));
  auto flux = std::make_shared<RusanovFlux3D>();
  auto volume = std::make_shared<StandardVolumeIntegral3D>();
  auto d = distributed(ref, root, small, eq, flux, volume, {}, true);
  auto initial = [](double x, double y, double z) {
    return Eigen::VectorXd::Constant(
        1, 1 + .1 * std::sin(6.283185307179586 * (x + y + z)));
  };
  auto old = d->sample(initial);
  auto serialOp = serial(ref, root, small, eq, flux, volume);
  auto oracle = serialOp->sample(initial);
  auto partition = weightedMortonPartition3D(
      old.layout(), std::vector<std::uint64_t>(old.numElements(), 1), comm);
  auto moved = migrateAdaptiveField3D(old, partition, comm, nullptr, 7);
  auto newForest = discoverDistributedOctForest3D(
      root.topology(), moved.layout().leafCells(), comm);
  auto next = std::make_shared<DistributedAdaptiveDGSpatialOperator3D>(
      ref, root, std::move(newForest), eq, flux,
      std::make_shared<HyperbolicBoundaryRegistry3D>(), volume,
      SourceTermFunction3D{}, comm, 7);
  near(distance(next->computeRHS(moved), serialOp->computeRHS(oracle)), 2e-11,
       "Repartitioned/rebuilt MPI RHS mismatch");
  // More ranks than leaves: a one-cell migration changes the sole owner.
  std::vector<CellId3D> one = rankId == 0
                                  ? std::vector<CellId3D>{CellId3D::root(0)}
                                  : std::vector<CellId3D>{};
  AdaptiveField3D oneState(7, 8, AdaptiveLeafLayout3D(1, one));
  for (int e = 0; e < oneState.numElements(); ++e)
    for (int v = 0; v < 7; ++v)
      for (int q = 0; q < 8; ++q)
        oneState.var(v)(q, e) = marker(CellId3D::root(0), v, q);
  auto onePartition = weightedMortonPartition3D(
      oneState.layout(), std::vector<std::uint64_t>(oneState.numElements(), 1),
      comm);
  auto oneMoved =
      migrateAdaptiveField3D(oneState, onePartition, comm, nullptr, 7);
  auto oneForest = discoverDistributedOctForest3D(
      root.topology(), oneMoved.layout().leafCells(), comm);
  check(oneMoved.numElements() == (rankId == ranks - 1 ? 1 : 0) &&
            oneForest.numGlobalLeaves() == 1,
        "Empty-rank single-cell repartition failed");
}
class InjectHook final : public DistributedAdaptiveStageHook3D {
 public:
  bool programming = false;
  void apply(const DistributedAdaptiveDGSpatialOperator3D&,
             AdaptiveField3D& u) const override {
    if (rankId == 0 && u.numElements() > 0 && u.var(0).maxCoeff() > 1.0006) {
      if (programming)
        throw std::runtime_error("injected programming failure");
      throw HyperbolicPositivityFailure3D("injected local positivity failure");
    }
  }
};
void collectiveFailures() {
  OrthonormalLegendre3D ref(2);
  CartesianHexMesh3D root(0, 1, 0, 1, 0, 1, 1, 1, 1, ref, {true, true, true});
  OctForest3D f(1);
  auto eq =
      std::make_shared<LinearAdvectionEquation3D>(Eigen::Vector3d::Zero());
  auto flux = std::make_shared<RusanovFlux3D>();
  auto volume = std::make_shared<StandardVolumeIntegral3D>();
  auto source = [](const HyperbolicEquation3D&, const Eigen::VectorXd&,
                   const Eigen::Vector3d&,
                   double) { return Eigen::VectorXd::Ones(1).eval(); };
  auto d = distributed(ref, root, f, eq, flux, volume, source, true);
  auto u = d->sample(
      [](double, double, double) { return Eigen::VectorXd::Ones(1).eval(); });
  const auto saved = u;
  InjectHook hook;
  const auto accepted =
      advanceDistributedAdaptiveSSPRK3WithRetry(*d, u, 0, .001, hook);
  check(accepted.rejectedAttempts == 1 && accepted.dt == .0005,
        "All ranks did not reject/retry the same step");
  near(distance(u, saved), 0, "MPI rejected step mutated initial field");
  hook.programming = true;
  bool caught = false;
  try {
    advanceDistributedAdaptiveSSPRK3WithRetry(*d, u, 0, .001, hook);
  } catch (const HyperbolicPositivityFailure3D&) {
  } catch (const std::runtime_error& e) {
    caught = std::string(e.what()).find("injected programming failure") !=
             std::string::npos;
  }
  check(caught, "Programming failure was swallowed/retried as positivity");
  if (ranks > 1) {
    caught = false;
    try {
      DistributedAdaptiveRK4Integrator3D().advance(
          *d, u, 0, rankId == 0 ? .001 : .002,
          NoOpDistributedAdaptiveStageHook3D{});
    } catch (const std::exception&) {
      caught = true;
    }
    check(caught, "Different per-rank time steps were accepted");
  }
  auto failSource = [](const HyperbolicEquation3D&, const Eigen::VectorXd&,
                       const Eigen::Vector3d&, double t) {
    if (rankId == 0 && t > 0)
      throw std::runtime_error("injected stage source failure");
    return Eigen::VectorXd::Ones(1).eval();
  };
  auto broken = distributed(ref, root, f, eq, flux, volume, failSource, true);
  caught = false;
  try {
    DistributedAdaptiveRK4Integrator3D().advance(
        *broken, u, 0, .001, NoOpDistributedAdaptiveStageHook3D{});
  } catch (const std::exception& e) {
    caught = std::string(e.what()).find("injected stage source failure") !=
             std::string::npos;
  }
  check(caught, "Local source failure did not propagate to empty ranks");
  auto pe = std::make_shared<PressureEquilibriumMulticomponentEulerEquation3D>(
      Eigen::Vector2d(1.4, 5. / 3), Eigen::Vector2d(1, 7));
  auto pf = std::make_shared<PressureEquilibriumHLLCFlux3D>();
  auto pv = std::make_shared<PressureEquilibriumVolumeIntegral3D>(
      std::make_shared<StandardVolumeIntegral3D>());
  auto p = distributed(ref, root, f, pe, pf, pv, {}, true);
  auto q = p->sample([&](double, double, double) {
    return pe->primitiveToConservative(0, 0, 0, 1, Eigen::Vector2d(.7, .3 / 7));
  });
  if (rankId == 0)
    q.var(6).setConstant(-1);
  const auto original = q;
  caught = false;
  try {
    DistributedAdaptivePressureEquilibriumPositivityHook3D{}.apply(*p, q);
  } catch (const HyperbolicPositivityFailure3D&) {
    caught = true;
  }
  check(caught, "MPI invalid mean lost typed positivity failure");
  near(distance(q, original), 0,
       "MPI positivity failure was not transactional");
  OctForest3D unbalanced(1);
  auto deep = CellId3D::root(0);
  for (int level = 0; level < 4; ++level) {
    unbalanced.refineUnbalanced(deep);
    deep = deep.child(OctChild3D::kBackLowerLeft);
  }
  caught = false;
  try {
    discoverDistributedOctForest3D(root.topology(),
                                   split(unbalanced.leafCells()), comm);
  } catch (const std::exception&) {
    caught = true;
  }
  check(caught,
        "Unbalanced distributed octree was accepted without 2:1 matching");
}
} // namespace
int main(int argc, char** argv) {
  MPIEnvironment environment(argc, argv);
  rankId = environment.rank();
  ranks = environment.size();
  comm = environment.communicator();
  try {
    if (rankId == 0)
      std::cout << "Distributed native AMR regressions, ranks=" << ranks
                << std::endl;
    rootOrientations();
    realWallMPI();
    scalar();
    if (rankId == 0)
      std::cout << "scalar and empty ranks passed" << std::endl;
    pressureAndNS();
    if (rankId == 0)
      std::cout << "pressure equilibrium and BR1/NS passed" << std::endl;
    protectedMortar();
    migration();
    collectiveFailures();
#if DGSEM_USE_MPI
    if (ranks > 1) {
      MPI_Comm sub;
      MPI_Comm_split(comm, rankId % 2, rankId, &sub);
      auto original = comm;
      int oldRank = rankId, oldSize = ranks;
      comm = sub;
      MPI_Comm_rank(sub, &rankId);
      MPI_Comm_size(sub, &ranks);
      scalar();
      comm = original;
      rankId = oldRank;
      ranks = oldSize;
      MPI_Comm_free(&sub);
    }
#endif
    if (rankId == 0)
      std::cout << "Distributed AMR MPI/BR1/migration regressions passed.\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "rank " << rankId << ": " << e.what() << '\n';
    return 1;
  }
}
