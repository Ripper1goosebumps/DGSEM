#include "dgsem3d.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <tuple>

namespace {
using namespace dgsem;
using Equation = PressureEquilibriumMulticomponentEulerEquation3D;
const Eigen::Vector2d gammas(1.4, 5. / 3), gas(1, 2077. / 287);
const Eigen::Vector3d velocity(.4, -.3, .2);
void check(bool b, const char* m) {
  if (!b)
    throw std::runtime_error(m);
}
void near(double x, double tolerance, const char* m) {
  if (!std::isfinite(x) || std::abs(x) > tolerance)
    throw std::runtime_error(std::string(m) + ": " + std::to_string(x));
}
Eigen::VectorXd node(const AdaptiveField3D& u, int q, int e) {
  Eigen::VectorXd result(u.numVars());
  for (int k = 0; k < u.numVars(); ++k)
    result(k) = u.var(k)(q, e);
  return result;
}
Eigen::VectorXd state(const Equation& eq, double phi,
                      Eigen::Vector3d v = velocity, double p = 1) {
  return eq.primitiveToConservative(v.x(), v.y(), v.z(), p,
                                    Eigen::Vector2d(1 - phi, phi / gas(1)));
}
double difference(const Field3D& a, const Field3D& b) {
  double result = 0;
  for (int k = 0; k < a.numVars(); ++k)
    result = std::max(result, (a.var(k) - b.var(k)).cwiseAbs().maxCoeff());
  return result;
}
std::shared_ptr<VolumeIntegral3D>
volume(bool split, bool hg, std::shared_ptr<HyperbolicNumericalFlux3D> flux,
       bool smooth = true, bool fullFV = false) {
  std::shared_ptr<VolumeIntegral3D> high =
      std::make_shared<StandardVolumeIntegral3D>();
  if (split)
    high = std::make_shared<FluxDifferencingVolumeIntegral3D>(
        std::make_shared<PressureEquilibriumSplitVolumeFlux3D>());
  std::shared_ptr<VolumeIntegral3D> inner = high;
  if (hg)
    inner = std::make_shared<VolumeIntegralShockCapturingHG3D>(
        HennemannGassnerShockIndicator3D(.5, .001, smooth), high, flux, high,
        SubcellFiniteVolumeReconstruction3D::kFirstOrder,
        fullFV ? HybridVolumeMode3D::kFullFiniteVolume
               : HybridVolumeMode3D::kIndicatorBlend);
  return std::make_shared<PressureEquilibriumVolumeIntegral3D>(
      inner, split
                 ? PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit
                 : PressureEquilibriumThetaVolumeForm3D::kStandardAdvective);
}
using Exact = std::function<Eigen::VectorXd(const Eigen::Vector3d&, double)>;
class Boundary final : public HyperbolicBoundaryCondition3D {
 public:
  explicit Boundary(Exact f) : exact(std::move(f)) {}
  std::string name() const override { return "AMRPressureTest"; }
  void validateForEquation(const HyperbolicEquation3D&) const override {}
  Eigen::VectorXd exteriorState(const HyperbolicEquation3D&,
                                const HyperbolicFaceGeometry3D& f,
                                const Eigen::VectorXd& u,
                                double t) const override {
    return exact ? exact(f.coordinate, t) : u;
  }

 private:
  Exact exact;
};
std::shared_ptr<HyperbolicBoundaryRegistry3D> boundaries(Exact exact = {}) {
  auto result = std::make_shared<HyperbolicBoundaryRegistry3D>();
  for (const char* name :
       {"left", "right", "bottom", "top", "back", "front", "wall"})
    result->registerBoundary(name, std::make_shared<Boundary>(exact));
  return result;
}
std::unique_ptr<AdaptiveDGSpatialOperator3D>
make(const OrthonormalLegendre3D& ref, const Mesh3D& roots,
     const OctForest3D& forest, std::shared_ptr<Equation> eq,
     std::shared_ptr<HyperbolicNumericalFlux3D> flux,
     std::shared_ptr<VolumeIntegral3D> vol,
     std::shared_ptr<HyperbolicBoundaryRegistry3D> bc = boundaries(),
     SourceTermFunction3D source = {}) {
  return std::make_unique<AdaptiveDGSpatialOperator3D>(
      ref, buildAdaptiveLeafGeometry3D(roots, forest, ref),
      OctForestConnectivityBuilder3D(roots.topology()).build(forest), eq, flux,
      bc, vol, source);
}
void equilibriumRHS(const AdaptiveField3D& rhs) {
  for (int e = 0; e < rhs.numElements(); ++e) {
    const Eigen::VectorXd drho = rhs.var(4).col(e) + rhs.var(5).col(e);
    for (int d = 0; d < 3; ++d)
      near((rhs.var(d).col(e) - velocity(d) * drho).cwiseAbs().maxCoeff(),
           5e-10, "Contact velocity RHS");
    const Eigen::VectorXd internal =
        rhs.var(3).col(e) - .5 * velocity.squaredNorm() * drho;
    near((internal - rhs.var(6).col(e)).cwiseAbs().maxCoeff(), 5e-10,
         "Contact pressure RHS");
    const Eigen::VectorXd cv = 2.5 * rhs.var(4).col(e) +
                               (gas(1) / (gammas(1) - 1)) * rhs.var(5).col(e);
    near((internal - cv).cwiseAbs().maxCoeff(), 5e-10,
         "Contact temperature RHS");
  }
}
void contactAndConservation() {
  OrthonormalLegendre3D ref(3);
  CartesianHexMesh3D roots(0, 1, 0, 1, 0, 1, 1, 1, 1, ref, {true, true, true});
  OctForest3D forest(1);
  forest.refineUniformly(1);
  forest.refineUnbalanced(forest.leafCells().front());
  auto eq = std::make_shared<Equation>(gammas, gas);
  for (bool split : {false, true})
    for (bool hllc : {false, true}) {
      std::shared_ptr<HyperbolicNumericalFlux3D> flux =
          std::make_shared<PressureEquilibriumRusanovFlux3D>();
      if (hllc)
        flux = std::make_shared<PressureEquilibriumHLLCFlux3D>();
      auto op = make(ref, roots, forest, eq, flux, volume(split, true, flux));
      auto u = op->sample([&](double x, double y, double z) {
        return state(*eq, .5 + .45 * std::sin(6.283185307179586 * (x + y + z)));
      });
      for (double alpha : {0., .37, 1.}) {
        AdaptiveRHSStatistics3D stats;
        auto rhs = op->computeRHSWithBlendingWeights(
            u, Eigen::VectorXd::Constant(u.numElements(), alpha), 0, &stats);
        equilibriumRHS(rhs);
        near(op->integral(rhs).head(6).norm(), 2e-11,
             "Six-variable mortar conservation");
        near(stats.alphaMean - alpha, 1e-15, "Blending statistics");
      }
      // Deliberately independent theta and discontinuous random conservative
      // state.
      std::mt19937 gen(431);
      std::uniform_real_distribution<double> random(.1, .9);
      for (int e = 0; e < u.numElements(); ++e)
        for (int q = 0; q < ref.numNodes(); ++q) {
          auto v =
              state(*eq, random(gen), {random(gen), random(gen), random(gen)},
                    random(gen) + 1);
          v(6) *= 1.04;
          v(3) +=
              .04 * (v(3) - .5 * v.head<3>().squaredNorm() / eq->density(v));
          for (int k = 0; k < 7; ++k)
            u.var(k)(q, e) = v(k);
        }
      for (double a : {0., .4, 1.})
        near(op->integral(op->computeRHSWithBlendingWeights(
                              u, Eigen::VectorXd::Constant(u.numElements(), a)))
                 .head(6)
                 .norm(),
             3e-10, "Random PE conserved block");
      // Theta=constant must remain constant even across velocity/species jumps.
      for (int e = 0; e < u.numElements(); ++e)
        for (int q = 0; q < ref.numNodes(); ++q)
          u.var(6)(q, e) = 2;
      for (double a : {0., .4, 1.})
        near(op->computeRHSWithBlendingWeights(
                   u, Eigen::VectorXd::Constant(u.numElements(), a))
                 .var(6)
                 .cwiseAbs()
                 .maxCoeff(),
             2e-10, "Constant independent theta across velocity jumps");
      bool rejected = false;
      try {
        op->computeRHSWithBlendingWeights(
            u, Eigen::VectorXd::Constant(u.numElements(), 1.01));
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      check(rejected, "Invalid supplied blending weights were accepted");
    }
  auto flux = std::make_shared<PressureEquilibriumHLLCFlux3D>();
  auto op = make(ref, roots, forest, eq, flux, volume(true, true, flux));
  auto u = op->sample([&](double x, double, double) {
    return state(*eq, x < .5 ? 0. : 1., Eigen::Vector3d::Zero());
  });
  const auto rhs = op->computeRHS(u);
  for (int k = 0; k < 7; ++k)
    near(rhs.var(k).cwiseAbs().maxCoeff(), 1e-10,
         "Stationary sharp pure-species contact");
  // Evolve a smooth material contact through all six nonconforming directions.
  u = op->sample([&](double x, double y, double z) {
    return state(*eq, .5 + .2 * std::sin(6.283185307179586 * (x + y + z)));
  });
  const Eigen::VectorXd integral = op->integral(u);
  AdaptivePressureEquilibriumPositivityHook3D hook;
  for (int step = 0; step < 4; ++step)
    u = AdaptiveSSPRK3Integrator3D().advance(*op, u, step * .0001, .0001, hook);
  near((op->integral(u) - integral).head(6).norm(), 5e-13,
       "SSPRK contact conservation");
  for (int e = 0; e < u.numElements(); ++e)
    for (int q = 0; q < ref.numNodes(); ++q) {
      const auto v = node(u, q, e);
      near(eq->pressure(v) - 1, 1e-11, "Evolved contact pressure");
      near((eq->velocity(v) - velocity).norm(), 1e-11,
           "Evolved contact velocity");
      near(eq->temperature(v) - 1, 1e-11, "Evolved contact temperature");
    }
}
void conformingComparisonAndSmoothing() {
  OrthonormalLegendre3D ref(3);
  auto mesh = std::make_shared<CartesianHexMesh3D>(
      0, 1, 0, 1, 0, 1, 2, 2, 2, ref,
      CartesianPeriodicFaces3D{true, true, true});
  OctForest3D forest(8);
  auto eq = std::make_shared<Equation>(gammas, gas);
  auto flux = std::make_shared<PressureEquilibriumRusanovFlux3D>();
  for (bool split : {false, true}) {
    auto vol = volume(split, true, flux);
    auto op = make(ref, *mesh, forest, eq, flux, vol);
    DGSpatialOperator3D fixed(ref, mesh, eq, flux,
                              std::make_shared<HyperbolicBoundaryRegistry3D>(),
                              vol);
    auto u = op->sample([&](double x, double y, double z) {
      return state(*eq, .5 + .4 * std::sin(40 * x + 33 * y + 20 * z));
    });
    near(difference(op->computeRHS(u).values(),
                    fixed.computeHyperbolicRHS(u.values())),
         2e-10, "Conforming PE/HG compatibility");
  }
  CartesianHexMesh3D root(0, 1, 0, 1, 0, 1, 1, 1, 1, ref, {true, true, true});
  OctForest3D nonuniform(1);
  nonuniform.refineUniformly(1);
  nonuniform.refineUnbalanced(nonuniform.leafCells().front());
  auto raw =
      make(ref, root, nonuniform, eq, flux, volume(false, true, flux, false));
  auto smooth =
      make(ref, root, nonuniform, eq, flux, volume(false, true, flux, true));
  auto u = raw->sample([&](double, double, double) { return state(*eq, .3); });
  // Exactly one troubled coarse leaf; smooth values must not recursively
  // spread.
  const auto& g = raw->geometry().elements();
  int troubled = 0;
  for (int e = 0; e < u.numElements(); ++e)
    if (u.layout().cell(e).level() == 1) {
      troubled = e;
      break;
    }
  for (int q = 0; q < ref.numNodes(); ++q) {
    auto v = state(*eq, .5 + .45 * std::sin(62 * g.x(q, troubled) +
                                            49 * g.y(q, troubled) +
                                            35 * g.z(q, troubled)));
    for (int k = 0; k < 7; ++k)
      u.var(k)(q, troubled) = v(k);
  }
  const auto a = raw->computeBlendingWeights(u);
  Eigen::VectorXd expected = a;
  auto pair = [&](const CellId3D& x, const CellId3D& y) {
    int i = u.elementIndex(x), j = u.elementIndex(y);
    expected(i) = std::max(expected(i), .5 * a(j));
    expected(j) = std::max(expected(j), .5 * a(i));
  };
  for (const auto& f : smooth->connectivity().interfaces)
    pair(f.primary.cell, f.secondary.cell);
  for (const auto& m : smooth->connectivity().mortars)
    for (const auto& f : m.fineFaces)
      pair(m.coarse.cell, f.cell);
  check(a.maxCoeff() > .01, "Smoothing test did not excite HG indicator");
  near((smooth->computeBlendingWeights(u) - expected).norm(), 1e-15,
       "Mortar one-hop HG smoothing");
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
        points.push_back({double(x), double(y), double(z)});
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
void orientedThetaPolynomial() {
  OrthonormalLegendre3D ref(3);
  auto eq = std::make_shared<Equation>(gammas, gas);
  auto flux = std::make_shared<PressureEquilibriumRusanovFlux3D>();
  auto exact = [&](const Eigen::Vector3d& x, double t) {
    return state(*eq,
                 .25 + Eigen::Vector3d(.08, .04, -.03).dot(x - velocity * t));
  };
  for (int swap = 0; swap < 2; ++swap)
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b) {
        auto roots = orientedRoots(ref, {swap != 0, a != 0, b != 0});
        for (int fine : {0, 1})
          for (bool split : {false, true}) {
            OctForest3D forest(2);
            forest.refineUnbalanced(CellId3D::root(fine));
            auto op = make(ref, roots, forest, eq, flux,
                           volume(split, false, flux), boundaries(exact));
            auto u = op->sample([&](double x, double y, double z) {
              return exact({x, y, z}, 0);
            });
            const auto rhs = op->computeRHS(u);
            const double dphi = -Eigen::Vector3d(.08, .04, -.03).dot(velocity);
            const Eigen::VectorXd expected =
                dphi * (state(*eq, 1) - state(*eq, 0));
            for (int k = 0; k < 7; ++k)
              near((rhs.var(k).array() - expected(k)).abs().maxCoeff(), 1e-10,
                   "Oriented two-sided theta polynomial residual");
          }
      }
}
void positivityAndTransfer() {
  OrthonormalLegendre3D ref(3);
  CartesianHexMesh3D root(0, 1, 0, 1, 0, 1, 1, 1, 1, ref, {true, true, true});
  OctForest3D oldForest(1);
  auto eq = std::make_shared<Equation>(gammas, gas);
  auto flux = std::make_shared<PressureEquilibriumHLLCFlux3D>();
  auto op = make(ref, root, oldForest, eq, flux, volume(true, false, flux));
  auto u = op->sample([&](double, double, double) {
    auto v = state(*eq, .4);
    v(6) += .3;
    v(3) += .3;
    return v;
  });
  u.var(4)(0, 0) -= 2;
  u.var(5)(0, 0) += 2;
  const Eigen::VectorXd initial = op->integral(u);
  AdaptivePressureEquilibriumPositivityHook3D hook;
  hook.apply(*op, u);
  near((op->integral(u) - initial).norm(), 3e-14,
       "Stage positivity changed physical means");
  check(hook.cumulativeStatistics().limitedElements == 1,
        "Stage limiter was not exercised");
  for (int q = 0; q < ref.numNodes(); ++q)
    check(eq->isAdmissible(node(u, q, 0), 0, 1e-12, 1e-12, 1e-12),
          "Invalid limited state");
  check(std::abs(eq->pressureClosureMismatch(node(u, 0, 0))) > .001,
        "Independent theta was reset");
  for (int component : {3, 6}) {
    auto candidate = u;
    candidate.var(component)(0, 0) = -1;
    const Eigen::VectorXd before = op->integral(candidate);
    hook.apply(*op, candidate);
    near((op->integral(candidate) - before).norm(), 5e-14,
         "Energy/theta limiting changed means");
    for (int q = 0; q < ref.numNodes(); ++q)
      check(eq->isAdmissible(node(candidate, q, 0), 0, 1e-12, 1e-12, 1e-12),
            "Energy/theta floor failed");
  }
  auto bad = u;
  bad.var(6).setConstant(-1);
  const auto saved = bad;
  bool caught = false;
  try {
    hook.apply(*op, bad);
  } catch (const PressureEquilibriumPositivityFailure3D&) {
    caught = true;
  }
  check(caught && difference(bad.values(), saved.values()) == 0,
        "Stage failure was not atomic/typed");
  // Endpoint cardinal polynomial is nonnegative at all parent LGL nodes, but
  // its air mean in the right children is negative after polynomial transfer.
  for (int k = 0; k < ref.numNodes1D(); ++k)
    for (int j = 0; j < ref.numNodes1D(); ++j)
      for (int i = 0; i < ref.numNodes1D(); ++i) {
        const int q = ref.volumeNodeIndex(i, j, k);
        const auto v = state(*eq, i == 0 ? 0. : 1.);
        for (int a = 0; a < 7; ++a)
          u.var(a)(q, 0) = v(a);
      }
  const Eigen::VectorXd total = op->integral(u);
  for (int level : {1, 2}) {
    OctForest3D refined = oldForest;
    refined.refineUniformly(level);
    auto newGeometry = buildAdaptiveLeafGeometry3D(root, refined, ref);
    const auto raw = DGSEMAMRTransfer3D(ref).transferConservative(
        u, op->geometry(), refined, newGeometry);
    bool negativeMean = false;
    for (int e = 0; e < raw.numElements(); ++e) {
      const Eigen::ArrayXd w = ref.weights().array() *
                               newGeometry.elements().jacobian.col(e).array();
      negativeMean = negativeMean || (w * raw.var(4).col(e).array()).sum() < 0;
    }
    check(negativeMean, "Transfer test lacks negative child means");
    AdaptiveTransferPositivityStatistics3D stats;
    auto limited = transferPressureEquilibriumWithPositivity3D(
        ref, *eq, u, op->geometry(), refined, newGeometry, {}, &stats);
    auto refinedOp =
        make(ref, root, refined, eq, flux, volume(true, false, flux));
    near((refinedOp->integral(limited) - total).norm(), 2e-13,
         "Family limiter changed conserved/independent theta integrals");
    check(stats.refinedFamilies == 1 && stats.limitedRefinedFamilies == 1,
          "Eight-child family limiter was not exercised");
    for (int e = 0; e < limited.numElements(); ++e)
      for (int q = 0; q < ref.numNodes(); ++q) {
        const auto v = node(limited, q, e);
        check(eq->isAdmissible(v, 0, 1e-12, 1e-12, 1e-12),
              "Invalid refined state");
        near(eq->pressure(v) - 1, 1e-12, "Family limiter pressure equilibrium");
        near(eq->temperature(v) - 1, 1e-12,
             "Family limiter temperature equilibrium");
      }
    const auto restored = transferPressureEquilibriumWithPositivity3D(
        ref, *eq, limited, newGeometry, oldForest, op->geometry());
    near((op->integral(restored) - total).norm(), 3e-13,
         "Coarsening conservation");
    for (int q = 0; q < ref.numNodes(); ++q)
      check(eq->isAdmissible(node(restored, q, 0), 0, 1e-12, 1e-12, 1e-12),
            "Invalid coarsened state");
  }
  // Coarsening discontinuous admissible children can produce bad parent nodes.
  OctForest3D children(1);
  children.refineUniformly(1);
  auto childGeometry = buildAdaptiveLeafGeometry3D(root, children, ref);
  auto childOp = make(ref, root, children, eq, flux, volume(true, false, flux));
  auto piecewise = childOp->sample([&](double x, double y, double z) {
    return state(*eq, (x < .5 && y < .5 && z < .5) ? 0. : 1.);
  });
  AdaptiveTransferPositivityStatistics3D coarsening;
  auto restricted = transferPressureEquilibriumWithPositivity3D(
      ref, *eq, piecewise, childGeometry, oldForest, op->geometry(), {},
      &coarsening);
  check(coarsening.coarsenedCells == 1 && coarsening.limitedCoarsenedCells == 1,
        "Coarsening positivity was not exercised");
  near((op->integral(restricted) - childOp->integral(piecewise)).norm(), 2e-13,
       "Limited coarsening conservation");
  auto invalid = piecewise;
  invalid.var(6).setConstant(-1);
  const auto original = invalid;
  bool transferRejected = false;
  try {
    transferPressureEquilibriumWithPositivity3D(
        ref, *eq, invalid, childGeometry, oldForest, op->geometry());
  } catch (const PressureEquilibriumPositivityFailure3D&) {
    transferRejected = true;
  }
  check(transferRejected &&
            difference(invalid.values(), original.values()) == 0,
        "Invalid coarsening mean must reject candidate atomically");
}
void mortarSafety() {
  OrthonormalLegendre3D ref(3);
  CartesianHexMesh3D root(0, 1, 0, 1, 0, 1, 1, 1, 1, ref, {true, true, true});
  OctForest3D forest(1);
  forest.refineUniformly(1);
  forest.refineUnbalanced(forest.leafCells().front());
  auto eq = std::make_shared<Equation>(gammas, gas);
  auto flux = std::make_shared<PressureEquilibriumRusanovFlux3D>();
  auto op = make(ref, root, forest, eq, flux, volume(true, false, flux));
  auto u = op->sample([&](double, double, double) { return state(*eq, .3); });
  const auto& mortar = op->connectivity().mortars.front();
  int coarse = u.elementIndex(mortar.coarse.cell);
  // Endpoint cardinal profile in a coarse face tangential coordinate.
  for (int k = 0; k < 4; ++k)
    for (int j = 0; j < 4; ++j)
      for (int i = 0; i < 4; ++i) {
        const int tangential = mortar.coarse.localFace / 2 == 0 ? j : i;
        const auto v = state(*eq, tangential == 0 ? 0. : 1.);
        int q = ref.volumeNodeIndex(i, j, k);
        for (int a = 0; a < 7; ++a)
          u.var(a)(q, coarse) = v(a);
      }
  AdaptiveRHSStatistics3D stats;
  const auto rhs = op->computeRHS(u, .0125, &stats);
  check(stats.limitedPressureEquilibriumMortarPatches > 0,
        "PE mortar positivity not exercised");
  equilibriumRHS(rhs);
  near(op->integral(rhs).head(6).norm(), 1e-11, "Limited mortar conservation");
  check(op->estimateHyperbolicDt(u, .1) > 0, "Limited mortar CFL");
  u.var(6).col(coarse).setConstant(-1);
  bool failed = false;
  try {
    op->computeRHS(u, .0125);
  } catch (const PressureEquilibriumPositivityFailure3D& e) {
    failed = std::string(e.what()).find("root=") != std::string::npos;
  } catch (const std::exception&) {
  }
  // Invalid nodal states can fail before mortar projection in the volume
  // kernel; the dedicated stage limiter is responsible for rejecting these
  // inputs.
  if (!failed) {
    AdaptivePressureEquilibriumPositivityHook3D hook;
    try {
      hook.apply(*op, u);
    } catch (const PressureEquilibriumPositivityFailure3D&) {
      failed = true;
    }
  }
  check(failed, "Inadmissible mean was not rejected");
}
class RetryHook final : public AdaptiveHyperbolicStageHook3D {
 public:
  void apply(const AdaptiveDGSpatialOperator3D&,
             AdaptiveField3D& u) const override {
    if (u.var(0).maxCoeff() > .0006)
      throw PressureEquilibriumPositivityFailure3D("test retry");
  }
};
void stageTimeAndRetry() {
  OrthonormalLegendre3D ref(2);
  CartesianHexMesh3D root(0, 1, 0, 1, 0, 1, 1, 1, 1, ref);
  OctForest3D forest(1);
  auto eq = std::make_shared<Equation>(gammas, gas);
  auto flux = std::make_shared<PressureEquilibriumRusanovFlux3D>();
  std::vector<double> sourceTimes, boundaryTimes;
  auto exact = [&](const Eigen::Vector3d&, double t) {
    boundaryTimes.push_back(t);
    return state(*eq, .4, Eigen::Vector3d::Zero(), 1 + t);
  };
  auto source = [&](const HyperbolicEquation3D&, const Eigen::VectorXd& v,
                    const Eigen::Vector3d&, double t) {
    sourceTimes.push_back(t);
    auto s = Eigen::VectorXd::Zero(7).eval();
    s(3) = v(6);
    return s;
  };
  auto op = make(ref, root, forest, eq, flux, volume(false, false, flux),
                 boundaries(exact), source);
  auto u = op->sample([&](double, double, double) {
    return state(*eq, .4, Eigen::Vector3d::Zero());
  });
  const NoOpAdaptiveStageHook3D noop{};
  const auto result = AdaptiveRK4Integrator3D().advance(*op, u, 0, .01, noop);
  near(eq->pressure(node(result, 0, 0)) - (1 + .01), 2e-13,
       "RK4 source stage time");
  check(std::find(sourceTimes.begin(), sourceTimes.end(), .005) !=
                sourceTimes.end() &&
            std::find(boundaryTimes.begin(), boundaryTimes.end(), .01) !=
                boundaryTimes.end(),
        "Missing RK stage boundary/source times");
  sourceTimes.clear();
  boundaryTimes.clear();
  AdaptiveSSPRK3Integrator3D().advance(*op, u, 0, .01, noop);
  check(std::find(sourceTimes.begin(), sourceTimes.end(), .005) !=
                sourceTimes.end() &&
            std::find(boundaryTimes.begin(), boundaryTimes.end(), .01) !=
                boundaryTimes.end(),
        "SSPRK stage boundary/source times");
  auto force = [](const HyperbolicEquation3D&, const Eigen::VectorXd&,
                  const Eigen::Vector3d&, double) {
    auto s = Eigen::VectorXd::Zero(7).eval();
    s(0) = 1;
    return s;
  };
  auto retryOp = make(ref, root, forest, eq, flux, volume(false, false, flux),
                      boundaries(), force);
  const auto saved = u;
  RetryHook hook;
  const auto accepted =
      advanceAdaptiveSSPRK3WithRetry(*retryOp, u, 0, .001, hook);
  check(accepted.rejectedAttempts == 1 && accepted.dt == .0005,
        "Typed positivity retry step reduction");
  check(difference(u.values(), saved.values()) == 0,
        "Retry modified original state");
}
} // namespace
int main() {
  try {
    std::cout << "contact/conservation" << std::endl;
    contactAndConservation();
    std::cout << "conforming/smoothing" << std::endl;
    conformingComparisonAndSmoothing();
    std::cout << "oriented theta" << std::endl;
    orientedThetaPolynomial();
    std::cout << "positivity/transfer" << std::endl;
    positivityAndTransfer();
    std::cout << "mortar safety" << std::endl;
    mortarSafety();
    std::cout << "stage/retry" << std::endl;
    stageTimeAndRetry();
    std::cout << "Adaptive pressure-equilibrium/DG-FV/positivity regressions "
                 "passed.\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
