#include "dgsem3d.hpp"
#include "dgsem/core/3d/amr/adaptive_mpi_collective_guard_3d.hpp"
#include "examples/3d/navier_stokes/pressure_equilibrium_ns_verification_3d.hpp"
#include <cmath>
#include <iostream>
#include <set>

namespace {
using namespace dgsem;
MPI_Comm comm = MPI_COMM_WORLD;
int rankId = 0, ranks = 1;
void check(bool ok, const char* message) {
  if (mpiAllReduceMin(ok ? 1. : 0., comm) == 0)
    throw std::runtime_error(message);
}
void near(double error, double tol, const char* message) {
  if (!std::isfinite(error) || error > tol)
    std::cerr << "rank " << rankId << ": " << message << ", error=" << error
              << ", tolerance=" << tol << '\n';
  check(std::isfinite(error) && error <= tol, message);
}
std::vector<CellId3D> split(const std::vector<CellId3D>& all) {
  std::size_t count =
      all.size() / ranks + (std::size_t(rankId) < all.size() % ranks);
  std::size_t start = (all.size() / ranks) * rankId +
                      std::min<std::size_t>(rankId, all.size() % ranks);
  return {all.begin() + start, all.begin() + start + count};
}
// Replication is deliberately confined to this tiny test oracle.
std::vector<CellId3D> collect(const std::vector<CellId3D>& local) {
  std::vector<std::vector<std::uint64_t>> send(ranks);
  for (auto& b : send)
    for (auto c : local)
      b.insert(b.end(), {c.rootId(), c.mortonPath(), std::uint64_t(c.level())});
  auto received = amr_mpi3d::exchange(send, comm, 750, 7);
  std::vector<CellId3D> all;
  for (const auto& b : received)
    for (std::size_t a = 0; a < b.size(); a += 3)
      all.emplace_back(static_cast<CellId3D::RootId>(b[a]), b[a + 1],
                       static_cast<int>(b[a + 2]));
  std::sort(all.begin(), all.end());
  return all;
}
OctForest3D reconstruct(std::size_t roots, const std::vector<CellId3D>& ids) {
  OctForest3D f(roots);
  std::set<CellId3D> leaves(ids.begin(), ids.end());
  for (int iteration = 0; iteration <= CellId3D::kMaxLevel; ++iteration) {
    std::vector<CellId3D> refine;
    for (auto c : f.leafCells())
      if (!leaves.count(c))
        refine.push_back(c);
    if (refine.empty())
      return f;
    f.refineUnbalanced(refine);
  }
  throw std::logic_error("Oracle reconstruction failed.");
}
AdaptiveField3D
sample(const OrthonormalLegendre3D& ref, const Mesh3D& roots,
       const std::vector<CellId3D>& ids, int vars,
       const std::function<Eigen::VectorXd(double, double, double)>& fn) {
  auto g = buildAdaptiveCellGeometry3D(roots, ids, ref);
  AdaptiveField3D u(vars, ref.numNodes(),
                    AdaptiveLeafLayout3D(roots.numElements(), ids));
  for (int e = 0; e < u.numElements(); ++e)
    for (int q = 0; q < ref.numNodes(); ++q) {
      auto v = fn(g.x(q, e), g.y(q, e), g.z(q, e));
      for (int k = 0; k < vars; ++k)
        u.var(k)(q, e) = v(k);
    }
  return u;
}
double distance(const AdaptiveField3D& local, const AdaptiveField3D& all) {
  double error = 0;
  for (int e = 0; e < local.numElements(); ++e)
    for (int v = 0; v < local.numVars(); ++v)
      error = std::max(
          error, (local.var(v).col(e) -
                  all.var(v).col(all.elementIndex(local.layout().cell(e))))
                     .cwiseAbs()
                     .maxCoeff());
  return error;
}
void controller() {
  ThreeLevelAMRControllerConfig3D c;
  c.baseLevel = 1;
  c.mediumLevel = 2;
  c.maximumLevel = 3;
  c.mediumThreshold = .2;
  c.maximumThreshold = .6;
  c.mediumCoarseningThreshold = .1;
  c.maximumCoarseningThreshold = .4;
  ThreeLevelAMRController3D controller(c);
  check(controller.decision({0, 0, 1}, .2) == AMRDecision3D::kKeep,
        "Controller strict medium threshold");
  check(controller.decision({0, 0, 1}, .21) == AMRDecision3D::kRefine,
        "Controller refinement");
  check(controller.decision({0, 0, 3}, .5) == AMRDecision3D::kKeep,
        "Controller upper hysteresis");
  check(controller.decision({0, 0, 2}, .15) == AMRDecision3D::kKeep,
        "Controller lower hysteresis");
  check(controller.decision({0, 0, 3}, .1) == AMRDecision3D::kCoarsen,
        "Controller coarsening");
  bool caught = false;
  try {
    controller.decision({0, 0, 1}, std::numeric_limits<double>::quiet_NaN());
  } catch (const std::invalid_argument&) {
    caught = true;
  }
  check(caught, "Nonfinite indicator accepted");
  auto ids = uniformDistributedLeaves3D(1, 1, comm);
  AdaptiveLeafLayout3D old(1, ids);
  ConsecutiveAMRCoarseningDelay3D delay(2);
  auto filtered = delay.filter(
      old, std::vector<AMRDecision3D>(ids.size(), AMRDecision3D::kCoarsen));
  check(std::all_of(filtered.begin(), filtered.end(),
                    [](auto d) { return d == AMRDecision3D::kKeep; }),
        "Coarsening delay first cycle");
  // Move the complete unchanged mesh to the last rank, including empty ranks.
  std::vector<CellId3D> all;
  if (rankId == ranks - 1)
    for (int i = 0; i < 8; ++i)
      all.emplace_back(0, i, 1);
  AdaptiveLeafLayout3D next(1, all);
  delay.redistribute(next, comm, 7);
  filtered = delay.filter(
      next, std::vector<AMRDecision3D>(all.size(), AMRDecision3D::kCoarsen));
  check(std::all_of(filtered.begin(), filtered.end(),
                    [](auto d) { return d == AMRDecision3D::kCoarsen; }),
        "Coarsening history lost on migration");
}
void scalarFamilies() {
  OrthonormalLegendre3D ref(3);
  CartesianHexMesh3D roots(0, 1, 0, 1, 0, 1, 1, 1, 1, ref, {true, true, true});
  OctForest3D initial(1);
  initial.refineUniformly(1);
  auto fn = [](double x, double y, double z) {
    return Eigen::VectorXd::Constant(1, 1 + x + x * y + .1 * z * z * z);
  };
  auto full = sample(ref, roots, initial.leafCells(), 1, fn);
  auto u = sample(ref, roots, split(initial.leafCells()), 1, fn);
  auto forest = discoverDistributedOctForest3D(roots.topology(),
                                               u.layout().leafCells(), comm);
  DistributedAMROptions3D o;
  o.maximumLevel = 3;
  o.chunkEntries = 7;
  o.repartition = false;
  auto coarse = adaptDistributedField3D(
      ref, roots, forest, u,
      std::vector<AMRDecision3D>(u.numElements(), AMRDecision3D::kCoarsen), o,
      nullptr, comm);
  check(coarse.statistics.newLeaves == 1 &&
            coarse.statistics.coarsenedParents == 1,
        "Cross-rank family did not collapse");
  check(coarse.state.numElements() == (rankId == 0 ? 1 : 0),
        "Coarsened parent did not stay on its anchor owner");
  OctForest3D single(1);
  auto exact = DGSEMAMRTransfer3D(ref).transferConservative(
      full, buildAdaptiveLeafGeometry3D(roots, initial, ref), single,
      buildAdaptiveLeafGeometry3D(roots, single, ref));
  near(distance(coarse.state, exact), 2e-13,
       "Cross-rank restriction differs from serial");
  o.repartition = true;
  auto refined = adaptDistributedField3D(
      ref, roots, coarse.forest, coarse.state,
      std::vector<AMRDecision3D>(coarse.state.numElements(),
                                 AMRDecision3D::kRefine),
      o, nullptr, comm);
  check(refined.statistics.newLeaves == 8,
        "Refinement of singly owned root failed");
  near(distance(refined.state, full), 3e-13,
       "Refine/coarsen polynomial reproduction");
  // Incomplete sibling requests must keep all eight cells.
  std::vector<AMRDecision3D> d(refined.state.numElements(),
                               AMRDecision3D::kCoarsen);
  for (int e = 0; e < refined.state.numElements(); ++e)
    if (refined.state.layout().cell(e).mortonPath() == 7)
      d[e] = AMRDecision3D::kKeep;
  auto partial = adaptDistributedField3D(ref, roots, refined.forest,
                                         refined.state, d, o, nullptr, comm);
  check(partial.statistics.newLeaves == 8 &&
            partial.statistics.incompleteCoarseningFamilies == 1,
        "Incomplete coarsening family accepted");
  near(distance(partial.state, full), 3e-13, "Unchanged cells not copied");
}
void balanceAndOracle() {
  OrthonormalLegendre3D ref(2);
  CartesianHexMesh3D roots(0, 2, 0, 1, 0, 1, 2, 1, 1, ref, {true, true, true});
  OctForest3D oldForest(2);
  oldForest.refineUniformly(1);
  auto leaves = oldForest.leafCells();
  std::vector<CellId3D> refine;
  for (auto c : leaves)
    if (c.rootId() == 0)
      refine.push_back(c);
  oldForest.refineUnbalanced(refine);
  auto fn = [](double x, double y, double z) {
    return Eigen::VectorXd::Constant(1, 2 + .2 * std::sin(x + 2 * y - z));
  };
  auto global = sample(ref, roots, oldForest.leafCells(), 1, fn);
  auto local = sample(ref, roots, split(oldForest.leafCells()), 1, fn);
  auto forest = discoverDistributedOctForest3D(
      roots.topology(), local.layout().leafCells(), comm);
  std::vector<AMRDecision3D> d(local.numElements(), AMRDecision3D::kKeep);
  for (int e = 0; e < local.numElements(); ++e) {
    auto c = local.layout().cell(e);
    auto p = logicalLocation3D(c);
    if (c.rootId() == 0 && p.x == 3 && p.y == 0 && p.z == 0)
      d[e] = AMRDecision3D::kRefine;
    if (c.rootId() == 1)
      d[e] = AMRDecision3D::kCoarsen;
  }
  DistributedAMROptions3D o;
  o.maximumLevel = 4;
  o.chunkEntries = 7;
  auto next =
      adaptDistributedField3D(ref, roots, forest, local, d, o, nullptr, comm);
  check(next.statistics.balanceRefinedParents > 0 &&
            next.statistics.balanceVetoedFamilies == 1,
        "Cross-root balance/veto not exercised");
  auto ids = collect(next.state.layout().leafCells());
  auto f = reconstruct(2, ids);
  OctForestConnectivityBuilder3D builder(roots.topology());
  check(builder.isTwoToOneBalanced(f),
        "Adaptation produced unbalanced candidate");
  auto expected = DGSEMAMRTransfer3D(ref).transferConservative(
      global, buildAdaptiveLeafGeometry3D(roots, oldForest, ref), f,
      buildAdaptiveLeafGeometry3D(roots, f, ref));
  near(distance(next.state, expected), 3e-13,
       "Balanced mixed projection differs from serial oracle");
  // Geometry/trace caches rebuilt from the adapted mesh must still give the
  // same scalar RHS as a complete serial snapshot.
  auto eq =
      std::make_shared<LinearAdvectionEquation3D>(Eigen::Vector3d(.4, -.3, .2));
  auto flux = std::make_shared<RusanovFlux3D>();
  auto distributed = std::make_shared<DistributedAdaptiveDGSpatialOperator3D>(
      ref, roots, std::move(next.forest), eq, flux,
      std::make_shared<HyperbolicBoundaryRegistry3D>(),
      std::make_shared<StandardVolumeIntegral3D>(), SourceTermFunction3D{},
      comm);
  AdaptiveDGSpatialOperator3D serial(ref,
                                     buildAdaptiveLeafGeometry3D(roots, f, ref),
                                     builder.build(f), eq, flux);
  near(distance(distributed->computeRHS(next.state),
                serial.computeRHS(expected)),
       3e-11, "Adapted MPI RHS differs from serial");
}
void pressureFamilies() {
  OrthonormalLegendre3D ref(3);
  CartesianHexMesh3D roots(0, 1, 0, 1, 0, 1, 1, 1, 1, ref, {true, true, true});
  PressureEquilibriumMulticomponentEulerEquation3D eq(
      Eigen::Vector2d(1.4, 5. / 3), Eigen::Vector2d(1, 2077. / 287));
  auto state = [&](double phi) {
    return eq.primitiveToConservative(
        .4, -.3, .2, 1, Eigen::Vector2d(1 - phi, phi / (2077. / 287)));
  };
  std::vector<CellId3D> owned;
  if (rankId == 0)
    owned = {CellId3D::root(0)};
  auto u = sample(ref, roots, owned, 7,
                  [&](double, double, double) { return state(.5); });
  if (rankId == 0)
    for (int k = 0; k < ref.numNodes1D(); ++k)
      for (int j = 0; j < ref.numNodes1D(); ++j)
        for (int i = 0; i < ref.numNodes1D(); ++i) {
          auto v = state(i == 0 ? 0. : 1.);
          v(6) += .01; // Truly independent theta must survive transfer, not be
                       // reset.
          int q = ref.volumeNodeIndex(i, j, k);
          for (int a = 0; a < 7; ++a)
            u.var(a)(q, 0) = v(a);
        }
  auto forest = discoverDistributedOctForest3D(roots.topology(), owned, comm);
  DistributedAMROptions3D o;
  o.maximumLevel = 2;
  o.chunkEntries = 7;
  auto next = adaptDistributedField3D(
      ref, roots, forest, u,
      std::vector<AMRDecision3D>(u.numElements(), AMRDecision3D::kRefine), o,
      &eq, comm);
  check(next.statistics.limitedRefinedFamilies == 1,
        "Family positivity scaling was not exercised");
  OctForest3D oldForest(1), newForest(1);
  newForest.refineUniformly(1);
  auto full = sample(ref, roots, oldForest.leafCells(), 7,
                     [&](double, double, double) { return state(.5); });
  for (int k = 0; k < ref.numNodes1D(); ++k)
    for (int j = 0; j < ref.numNodes1D(); ++j)
      for (int i = 0; i < ref.numNodes1D(); ++i) {
        auto v = state(i == 0 ? 0. : 1.);
        v(6) += .01;
        int q = ref.volumeNodeIndex(i, j, k);
        for (int a = 0; a < 7; ++a)
          full.var(a)(q, 0) = v(a);
      }
  auto expected = transferPressureEquilibriumWithPositivity3D(
      ref, eq, full, buildAdaptiveLeafGeometry3D(roots, oldForest, ref),
      newForest, buildAdaptiveLeafGeometry3D(roots, newForest, ref));
  near(distance(next.state, expected), 3e-12,
       "PE family projection/limiter differs from serial");
  auto coarse = adaptDistributedField3D(
      ref, roots, next.forest, next.state,
      std::vector<AMRDecision3D>(next.state.numElements(),
                                 AMRDecision3D::kCoarsen),
      o, &eq, comm);
  auto expectedCoarse = transferPressureEquilibriumWithPositivity3D(
      ref, eq, expected, buildAdaptiveLeafGeometry3D(roots, newForest, ref),
      oldForest, buildAdaptiveLeafGeometry3D(roots, oldForest, ref));
  near(distance(coarse.state, expectedCoarse), 3e-12,
       "PE crossing coarsening differs from serial");
  // Conservative transfer, including the independent theta integral.
  auto integrate = [&](const AdaptiveField3D& v) {
    auto g = buildAdaptiveCellGeometry3D(roots, v.layout().leafCells(), ref);
    std::vector<double> total(7, 0);
    for (int a = 0; a < 7; ++a)
      for (int e = 0; e < v.numElements(); ++e)
        total[a] += (ref.weights().array() * g.jacobian.col(e).array() *
                     v.var(a).col(e).array())
                        .sum();
    return amr_mpi3d::reduceVector(total, comm);
  };
  auto before = integrate(u), after = integrate(coarse.state);
  for (int a = 0; a < 7; ++a)
    near(std::abs(after[a] - before[a]), 3e-13, "PE transfer lost integral");
  auto discontinuous =
      sample(ref, roots, split(newForest.leafCells()), 7,
             [&](double, double, double) { return state(.5); });
  for (int e = 0; e < discontinuous.numElements(); ++e) {
    auto v = state(discontinuous.layout().cell(e).mortonPath() == 0 ? 0. : 1.);
    for (int a = 0; a < 7; ++a)
      discontinuous.var(a).col(e).setConstant(v(a));
  }
  auto discontinuousForest = discoverDistributedOctForest3D(
      roots.topology(), discontinuous.layout().leafCells(), comm);
  auto projected = adaptDistributedField3D(
      ref, roots, discontinuousForest, discontinuous,
      std::vector<AMRDecision3D>(discontinuous.numElements(),
                                 AMRDecision3D::kCoarsen),
      o, &eq, comm);
  check(projected.statistics.limitedCoarsenedParents == 1,
        "Coarsening positivity limiter not exercised");
  before = integrate(discontinuous);
  after = integrate(projected.state);
  for (int a = 0; a < 7; ++a)
    near(std::abs(after[a] - before[a]), 4e-13,
         "Limited coarsening lost integral");
}
void deepIds() {
  OrthonormalLegendre3D ref(2);
  CartesianHexMesh3D roots(0, 1, 0, 1, 0, 1, 1, 1, 1, ref);
  OctForest3D f(1);
  auto c = CellId3D::root(0);
  for (int level = 0; level < 20; ++level) {
    f.refineUnbalanced(c);
    c = c.child(OctChild3D::kFrontUpperRight);
  }
  auto u =
      sample(ref, roots, split(f.leafCells()), 1, [](double, double, double) {
        return Eigen::VectorXd::Constant(1, 2);
      });
  auto forest = discoverDistributedOctForest3D(roots.topology(),
                                               u.layout().leafCells(), comm);
  std::vector<AMRDecision3D> d(u.numElements(), AMRDecision3D::kKeep);
  for (int e = 0; e < u.numElements(); ++e)
    if (u.layout().cell(e) == c)
      d[e] = AMRDecision3D::kRefine;
  DistributedAMROptions3D o;
  o.chunkEntries = 7;
  auto next =
      adaptDistributedField3D(ref, roots, forest, u, d, o, nullptr, comm);
  check(next.statistics.newLeaves == 148, "Level-21 refinement count");
  double error = 0;
  for (int e = 0; e < next.state.numElements(); ++e)
    error = std::max(error,
                     (next.state.var(0).col(e).array() - 2).abs().maxCoeff());
  near(error, 3e-12, "Level-21 projection/64-bit IDs");
  d.assign(next.state.numElements(), AMRDecision3D::kKeep);
  for (int e = 0; e < next.state.numElements(); ++e)
    if (next.state.layout().cell(e).level() == 21)
      d[e] = AMRDecision3D::kCoarsen;
  auto restored = adaptDistributedField3D(ref, roots, next.forest, next.state,
                                          d, o, nullptr, comm);
  check(restored.statistics.newLeaves == 141 &&
            restored.statistics.coarsenedParents == 1,
        "Level-21 cross-rank coarsening");
}
void wallRuntime() {
  OrthonormalLegendre3D ref(3);
  CartesianHexMesh3D roots(0, 1, 0, 1, 0, 1, 1, 1, 1, ref, {true, false, true});
  auto eq = std::make_shared<EulerEquation3D>(1.4);
  DistributedAdaptiveDiscretization3D config{ref, &roots, eq,
                                             std::make_shared<HLLCFlux3D>()};
  auto wall = std::make_shared<SlipWallEulerBoundary3D>();
  config.boundary->registerBoundary("bottom", wall);
  config.boundary->registerBoundary("top", wall);
  auto pb = std::make_shared<ParabolicBoundaryRegistry3D>();
  pb->registerBoundary(
      "bottom",
      std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(1));
  pb->registerBoundary(
      "top", std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(1.5));
  config.parabolicBoundary = pb;
  config.diffusion =
      std::make_shared<CompressibleNavierStokesDiffusion3D>(*eq, .01, .72);
  auto ids = uniformDistributedLeaves3D(1, 1, comm);
  auto u = sample(ref, roots, ids, 5, [&](double, double y, double) {
    return Eigen::VectorXd(
        eq->primitiveToConservative(1 / (1 + .5 * y), 0, 0, 0, 1));
  });
  DistributedAdaptiveRuntime3D runtime(config, u, comm);
  DistributedAMROptions3D o;
  o.maximumLevel = 2;
  std::vector<AMRDecision3D> d(u.numElements(), AMRDecision3D::kKeep);
  for (int e = 0; e < u.numElements(); ++e)
    if (u.layout().cell(e).mortonPath() == 0)
      d[e] = AMRDecision3D::kRefine;
  runtime.adapt(d, o);
  const auto nextIds = collect(runtime.state().layout().leafCells());
  auto newForest = reconstruct(1, nextIds);
  OctForest3D oldForest(1);
  oldForest.refineUniformly(1);
  auto fn = [&](double, double y, double) {
    return Eigen::VectorXd(
        eq->primitiveToConservative(1 / (1 + .5 * y), 0, 0, 0, 1));
  };
  auto oldAll = sample(ref, roots, oldForest.leafCells(), 5, fn);
  auto projected = DGSEMAMRTransfer3D(ref).transferConservative(
      oldAll, buildAdaptiveLeafGeometry3D(roots, oldForest, ref), newForest,
      buildAdaptiveLeafGeometry3D(roots, newForest, ref));
  auto serialH = std::make_shared<AdaptiveDGSpatialOperator3D>(
      ref, buildAdaptiveLeafGeometry3D(roots, newForest, ref),
      OctForestConnectivityBuilder3D(roots.topology()).build(newForest), eq,
      config.flux, config.boundary);
  auto serialP = std::make_shared<AdaptiveBR1ParabolicOperator3D>(
      serialH, config.diffusion, pb);
  AdaptiveHyperbolicParabolicOperator3D serialNS(serialP);
  near(distance(runtime.combined()->computeRHS(runtime.state()),
                serialNS.computeRHS(projected)),
       3e-10, "Projected wall state MPI/serial residual");
  // rho=1/T is not a polynomial: transfer does not exactly preserve this
  // steady state. Resample to isolate the rebuilt wall/BR1 boundary operators.
  runtime.acceptState(runtime.hyperbolic().sample(fn));
  auto rhs = runtime.combined()->computeRHS(runtime.state());
  double error = 0;
  for (int v = 0; v < 5; ++v)
    if (rhs.numElements())
      error = std::max(error, rhs.var(v).cwiseAbs().maxCoeff());
  near(error, 4e-10, "Dynamic BR1 real-wall conduction residual");
}
void shockRuntime() {
  OrthonormalLegendre3D ref(2);
  CartesianHexMesh3D roots(0, 1, 0, 1, 0, 1, 1, 1, 1, ref, {true, true, true});
  auto eq = std::make_shared<PressureEquilibriumMulticomponentEulerEquation3D>(
      Eigen::Vector2d(1.4, 5. / 3), Eigen::Vector2d(1, 7.2));
  auto flux = std::make_shared<PressureEquilibriumHLLCFlux3D>();
  auto high = std::make_shared<FluxDifferencingVolumeIntegral3D>(
      std::make_shared<PressureEquilibriumSplitVolumeFlux3D>());
  auto hg = std::make_shared<VolumeIntegralShockCapturingHG3D>(
      HennemannGassnerShockIndicator3D(.5, .001, true), high, flux, high);
  DistributedAdaptiveDiscretization3D config{ref, &roots, eq, flux};
  config.volume = std::make_shared<PressureEquilibriumVolumeIntegral3D>(
      hg, PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit);
  auto ids = uniformDistributedLeaves3D(1, 1, comm);
  auto u = sample(ref, roots, ids, 7, [&](double x, double, double) {
    return eq->primitiveToConservative(0, 0, 0, x < .5 ? 4. : 1.,
                                       x < .5 ? Eigen::Vector2d(.9, .1)
                                              : Eigen::Vector2d(.1, .2));
  });
  DistributedAdaptiveRuntime3D runtime(config, u, comm);
  DistributedAdaptivePressureEquilibriumPositivityHook3D hook;
  const auto initial = runtime.hyperbolic().integral(u);
  DistributedAMROptions3D o;
  o.maximumLevel = 2;
  for (int cycle = 0; cycle < 3; ++cycle) {
    runtime.adapt(std::vector<AMRDecision3D>(runtime.state().numElements(),
                                             cycle == 1
                                                 ? AMRDecision3D::kCoarsen
                                                 : AMRDecision3D::kRefine),
                  o);
    auto next = advanceDistributedAdaptiveSSPRK3WithRetry(
        runtime.hyperbolic(), runtime.state(), cycle * 1e-6, 1e-6, hook);
    runtime.acceptState(std::move(next.state));
    near((runtime.hyperbolic().integral(runtime.state()) - initial)
             .head(6)
             .norm(),
         3e-12, "HG shock adaptation lost conservation");
  }
}
void runtimeAndRejection() {
  OrthonormalLegendre3D ref(2);
  CartesianHexMesh3D roots(0, 1, 0, 1, 0, 1, 1, 1, 1, ref, {true, true, true});
  auto solution =
      std::make_shared<examples::pe_ns3d::VerificationSolution3D>("diffusion");
  auto eq = std::make_shared<PressureEquilibriumMulticomponentEulerEquation3D>(
      solution->equation());
  auto flux = std::make_shared<PressureEquilibriumHLLCFlux3D>();
  auto high = std::make_shared<FluxDifferencingVolumeIntegral3D>(
      std::make_shared<PressureEquilibriumSplitVolumeFlux3D>());
  auto hg = std::make_shared<VolumeIntegralShockCapturingHG3D>(
      HennemannGassnerShockIndicator3D(.5, .001, true), high, flux, high);
  auto volume = std::make_shared<PressureEquilibriumVolumeIntegral3D>(
      hg, PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit);
  auto ids = uniformDistributedLeaves3D(1, 1, comm);
  auto u = sample(ref, roots, ids, 7, [&](double x, double y, double z) {
    return solution->conservative({x, y, z}, 0);
  });
  DistributedAdaptiveDiscretization3D config{ref, &roots, eq, flux};
  config.volume = volume;
  config.diffusion = solution->diffusion();
  DistributedAdaptiveRuntime3D runtime(config, u, comm);
  const auto initial = runtime.hyperbolic().integral(runtime.state());
  DistributedAdaptivePressureEquilibriumPositivityHook3D hook;
  double time = 0;
  DistributedAMROptions3D o;
  o.maximumLevel = 2;
  o.chunkEntries = 7;
  for (int cycle = 0; cycle < 4; ++cycle) {
    auto d = std::vector<AMRDecision3D>(runtime.state().numElements(),
                                        cycle % 2 ? AMRDecision3D::kCoarsen
                                                  : AMRDecision3D::kRefine);
    auto stats = runtime.adapt(d, o);
    check(stats.meshChanged() &&
              runtime.meshRevision() == std::uint64_t(cycle + 1),
          "Runtime publication/revision");
    // Repeated adaptation must rebuild BOTH BR1 phases, HG and joint CFL.
    double dt =
        std::min(1e-5, runtime.combined()->estimateHyperbolicParabolicDt(
                           runtime.state(), .04, .2));
    auto next = DistributedAdaptiveSSPRK3Integrator3D().advance(
        *runtime.combined(), runtime.state(), time, dt, hook);
    runtime.acceptState(std::move(next));
    time += dt;
    near((runtime.hyperbolic().integral(runtime.state()) - initial)
             .head(6)
             .norm(),
         5e-12, "Dynamic NS conservation after cycles");
    auto p = runtime.parabolic()->computeParabolicRHS(runtime.state(), time);
    near(runtime.hyperbolic().integral(p).cwiseAbs().maxCoeff(), 3e-12,
         "Dynamic BR1 periodic budget");
    near(p.var(6).size() ? p.var(6).cwiseAbs().maxCoeff() : 0, 0,
         "Theta acquired viscous flux");
  }
  const auto saved = runtime.state();
  auto revision = runtime.meshRevision();
  const auto* h = &runtime.hyperbolic();
  o.maximumGlobalLeaves = 1;
  bool caught = false;
  try {
    runtime.adapt(
        std::vector<AMRDecision3D>(saved.numElements(), AMRDecision3D::kRefine),
        o);
  } catch (const std::exception&) {
    caught = true;
  }
  check(caught && &runtime.hyperbolic() == h &&
            runtime.meshRevision() == revision,
        "Budget rejection published partial snapshot");
  near(distance(runtime.state(), saved), 0, "Budget failure changed old field");
  auto rhs = runtime.combined()->computeRHS(runtime.state(), time);
  check(rhs.numElements() == saved.numElements(),
        "Old operators unusable after rejection");
  o.maximumGlobalLeaves = 0;
  o.maximumLocalLeaves = 1;
  caught = false;
  try {
    runtime.adapt(
        std::vector<AMRDecision3D>(saved.numElements(), AMRDecision3D::kRefine),
        o);
  } catch (const std::exception&) {
    caught = true;
  }
  check(caught && &runtime.hyperbolic() == h &&
            runtime.meshRevision() == revision,
        "Local budget failure changed published snapshot");
  o.maximumLocalLeaves = 0;
  auto bad = saved;
  if (rankId == 0 && bad.numElements())
    bad.var(4)(0, 0) = -1;
  caught = false;
  try {
    adaptDistributedField3D(
        ref, roots, runtime.hyperbolic().forest(), bad,
        std::vector<AMRDecision3D>(bad.numElements(), AMRDecision3D::kKeep), o,
        eq.get(), comm);
  } catch (const HyperbolicPositivityFailure3D&) {
    caught = true;
  }
  check(caught, "One-rank invalid old PE node lost typed rejection");
  auto decisions =
      std::vector<AMRDecision3D>(saved.numElements(), AMRDecision3D::kKeep);
  if (rankId == 0 && !decisions.empty())
    decisions[0] = static_cast<AMRDecision3D>(42);
  bool expectedFailure =
      mpiAllReduceMax(rankId == 0 && !decisions.empty() ? 1. : 0., comm) > 0;
  caught = false;
  try {
    runtime.adapt(decisions, o);
  } catch (const std::exception&) {
    caught = true;
  }
  check(caught == expectedFailure,
        "One-rank invalid decision did not reject collectively");
  if (ranks > 1) {
    if (rankId == 0)
      o.maximumLevel = 3;
    caught = false;
    try {
      runtime.adapt(
          std::vector<AMRDecision3D>(saved.numElements(), AMRDecision3D::kKeep),
          o);
    } catch (const std::exception&) {
      caught = true;
    }
    check(caught, "Mismatched adaptation settings accepted");
  }
}
} // namespace
int main(int argc, char** argv) {
  dgsem::MPIEnvironment environment(argc, argv);
  rankId = environment.rank();
  ranks = environment.size();
  comm = environment.communicator();
  try {
    controller();
    scalarFamilies();
    balanceAndOracle();
    pressureFamilies();
    deepIds();
    wallRuntime();
    shockRuntime();
    runtimeAndRejection();
#if DGSEM_USE_MPI
    if (ranks > 1) {
      MPI_Comm sub;
      MPI_Comm_split(comm, rankId % 2, rankId, &sub);
      auto previous = comm;
      int oldRank = rankId, oldRanks = ranks;
      comm = sub;
      MPI_Comm_rank(comm, &rankId);
      MPI_Comm_size(comm, &ranks);
      scalarFamilies();
      comm = previous;
      rankId = oldRank;
      ranks = oldRanks;
      MPI_Comm_free(&sub);
    }
#endif
    if (rankId == 0)
      std::cout << "Dynamic native AMR3D refinement/coarsening/NS/rollback "
                   "passed, ranks="
                << ranks << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "rank " << rankId << ": " << e.what() << '\n';
    return 1;
  }
}
