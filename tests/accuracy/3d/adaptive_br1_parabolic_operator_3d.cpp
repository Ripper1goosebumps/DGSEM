#include "dgsem3d.hpp"
#include "examples/3d/navier_stokes/pressure_equilibrium_ns_verification_3d.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <tuple>

namespace {
using namespace dgsem;
void check(bool v, const char* message) {
  if (!v)
    throw std::runtime_error(message);
}
void near(double value, double tolerance, const char* message) {
  if (!std::isfinite(value) || std::abs(value) > tolerance)
    throw std::runtime_error(std::string(message) + ": " +
                             std::to_string(value));
}
template <class F> void rejects(F f, const char* message) {
  bool caught = false;
  try {
    f();
  } catch (const std::exception&) {
    caught = true;
  }
  check(caught, message);
}
Eigen::VectorXd node(const Field3D& u, int q, int e) {
  Eigen::VectorXd v(u.numVars());
  for (int k = 0; k < u.numVars(); ++k)
    v(k) = u.var(k)(q, e);
  return v;
}
double norm(const Field3D& u) {
  double result = 0;
  for (int k = 0; k < u.numVars(); ++k) {
    check(u.var(k).allFinite(), "Nonfinite test field");
    result = std::max(result, u.var(k).cwiseAbs().maxCoeff());
  }
  return result;
}
double distance(const Field3D& a, const Field3D& b) { return norm(a - b); }
class ScalarDiffusion final : public CompressibleViscousDiffusionModel3D {
 public:
  explicit ScalarDiffusion(double nu = .07) : nu_(nu) {}
  int numVars() const noexcept override { return 1; }
  int numGradientVars() const noexcept override { return 1; }
  std::string name() const override { return "AMRTestScalarDiffusion"; }
  int velocityXGradientIndex() const noexcept override { return 0; }
  int velocityYGradientIndex() const noexcept override { return 0; }
  int velocityZGradientIndex() const noexcept override { return 0; }
  int temperatureGradientIndex() const noexcept override { return 0; }
  Eigen::VectorXd gradientVariables(const Eigen::VectorXd& q) const override {
    return q;
  }
  Eigen::VectorXd viscousFluxX(const Eigen::VectorXd&, const Eigen::VectorXd& x,
                               const Eigen::VectorXd&,
                               const Eigen::VectorXd&) const override {
    return nu_ * x;
  }
  Eigen::VectorXd viscousFluxY(const Eigen::VectorXd&, const Eigen::VectorXd&,
                               const Eigen::VectorXd& y,
                               const Eigen::VectorXd&) const override {
    return nu_ * y;
  }
  Eigen::VectorXd viscousFluxZ(const Eigen::VectorXd&, const Eigen::VectorXd&,
                               const Eigen::VectorXd&,
                               const Eigen::VectorXd& z) const override {
    return nu_ * z;
  }
  double maxDiffusivity(const Eigen::VectorXd&) const override { return nu_; }
  void validateForEquation(const HyperbolicEquation3D& eq) const override {
    if (!dynamic_cast<const LinearAdvectionEquation3D*>(&eq))
      throw std::invalid_argument("Scalar test mismatch");
  }

 private:
  double nu_;
};
using Exact = std::function<Eigen::VectorXd(const Eigen::Vector3d&, double)>;
using Grad = std::function<Eigen::MatrixXd(const Eigen::Vector3d&, double)>;
class HyperBoundary final : public HyperbolicBoundaryCondition3D {
 public:
  explicit HyperBoundary(Exact exact = {}) : exact_(std::move(exact)) {}
  std::string name() const override { return "AdaptiveBR1TestHyperBoundary"; }
  void validateForEquation(const HyperbolicEquation3D&) const override {}
  Eigen::VectorXd exteriorState(const HyperbolicEquation3D&,
                                const HyperbolicFaceGeometry3D& f,
                                const Eigen::VectorXd& u,
                                double t) const override {
    return exact_ ? exact_(f.coordinate, t) : u;
  }

 private:
  Exact exact_;
};
std::shared_ptr<HyperbolicBoundaryRegistry3D>
hyperBoundaries(Exact exact = {}) {
  auto r = std::make_shared<HyperbolicBoundaryRegistry3D>();
  for (const char* name :
       {"left", "right", "bottom", "top", "back", "front", "wall"})
    r->registerBoundary(name, std::make_shared<HyperBoundary>(exact));
  return r;
}
class AnalyticParabolicBoundary final : public ParabolicBoundaryCondition3D {
 public:
  AnalyticParabolicBoundary(Exact w, Grad dw)
      : w_(std::move(w)), dw_(std::move(dw)) {}
  std::string name() const override {
    return "AdaptiveBR1TestAnalyticBoundary";
  }
  Eigen::VectorXd
  boundaryGradientVariables(const CompressibleViscousDiffusionModel3D&,
                            const ParabolicFaceGeometry3D& f,
                            const Eigen::VectorXd&, double t) const override {
    return w_(f.coordinate, t);
  }
  Eigen::VectorXd
  normalViscousFlux(const CompressibleViscousDiffusionModel3D& d,
                    const ParabolicFaceGeometry3D& f, const Eigen::VectorXd&,
                    const Eigen::VectorXd&, const Eigen::VectorXd&,
                    const Eigen::VectorXd&, double t) const override {
    const Eigen::MatrixXd g = dw_(f.coordinate, t);
    return d.normalViscousFlux(w_(f.coordinate, t), g.col(0), g.col(1),
                               g.col(2), f.outwardNormal);
  }

 private:
  Exact w_;
  Grad dw_;
};
std::shared_ptr<AdaptiveDGSpatialOperator3D>
hyper(const OrthonormalLegendre3D& ref, const Mesh3D& roots,
      const OctForest3D& forest, std::shared_ptr<HyperbolicEquation3D> eq,
      std::shared_ptr<HyperbolicNumericalFlux3D> flux =
          std::make_shared<RusanovFlux3D>(),
      std::shared_ptr<VolumeIntegral3D> volume =
          std::make_shared<StandardVolumeIntegral3D>(),
      std::shared_ptr<HyperbolicBoundaryRegistry3D> bc = hyperBoundaries(),
      SourceTermFunction3D source = {}) {
  return std::make_shared<AdaptiveDGSpatialOperator3D>(
      ref, buildAdaptiveLeafGeometry3D(roots, forest, ref),
      OctForestConnectivityBuilder3D(roots.topology()).build(forest), eq, flux,
      bc, volume, source);
}
double polynomial(const Eigen::Vector3d& x) {
  return 1 + .1 * x.x() + .15 * x.y() * x.y() - .02 * x.z() * x.z() * x.z() +
         .01 * x.prod();
}
Eigen::MatrixXd polynomialGradient(const Eigen::Vector3d& x, double) {
  Eigen::MatrixXd g(1, 3);
  g << .1 + .01 * x.y() * x.z(), .3 * x.y() + .01 * x.x() * x.z(),
      -.06 * x.z() * x.z() + .01 * x.x() * x.y();
  return g;
}
void polynomialTest(const OrthonormalLegendre3D& ref, const Mesh3D& roots,
                    const OctForest3D& forest) {
  auto exact = [](const Eigen::Vector3d& x, double) {
    return Eigen::VectorXd::Constant(1, polynomial(x));
  };
  auto h = hyper(
      ref, roots, forest,
      std::make_shared<LinearAdvectionEquation3D>(Eigen::Vector3d::Zero()),
      std::make_shared<RusanovFlux3D>(),
      std::make_shared<StandardVolumeIntegral3D>(), hyperBoundaries(exact));
  AdaptiveBR1ParabolicOperator3D p(
      h, std::make_shared<ScalarDiffusion>(),
      std::make_shared<AnalyticParabolicBoundary>(exact, polynomialGradient));
  auto u = h->sampleScalar(
      [](double x, double y, double z) { return polynomial({x, y, z}); });
  const auto gradient = p.computeGradient(u, .01);
  AdaptiveParabolicStatistics3D stats;
  const auto rhs = p.computeParabolicRHS(u, .01, &stats);
  const auto& g = h->geometry().elements();
  for (int e = 0; e < u.numElements(); ++e)
    for (int q = 0; q < ref.numNodes(); ++q) {
      const auto expected =
          polynomialGradient({g.x(q, e), g.y(q, e), g.z(q, e)}, 0);
      near(gradient.dWdx().var(0)(q, e) - expected(0, 0), 2e-10,
           "Polynomial BR1 dx");
      near(gradient.dWdy().var(0)(q, e) - expected(0, 1), 2e-10,
           "Polynomial BR1 dy");
      near(gradient.dWdz().var(0)(q, e) - expected(0, 2), 2e-10,
           "Polynomial BR1 dz");
      near(rhs.var(0)(q, e) - .07 * (.3 - .12 * g.z(q, e)), 2e-9,
           "Polynomial BR1 Laplacian");
    }
  near((h->integral(rhs) - stats.boundaryFluxIntegral).norm(), 5e-12,
       "Physical boundary viscous budget");
  check(&p.geometry() == &h->geometry(),
        "BR1 duplicated the geometry snapshot");
  AdaptiveBR1ParabolicOperator3D moved(std::move(p));
  near(distance(rhs.values(), moved.computeParabolicRHS(u, .01).values()),
       1e-13, "Moved BR1 invalidated its volume view");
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
void polynomialAndOrientation() {
  OrthonormalLegendre3D ref(3);
  CartesianHexMesh3D roots(0, 3, 0, 3, 0, 3, 3, 3, 3, ref);
  OctForest3D forest(27);
  forest.refineUnbalanced(CellId3D::root(13));
  polynomialTest(ref, roots, forest);
  for (int swap = 0; swap < 2; ++swap)
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b) {
        auto oriented = orientedRoots(ref, {swap != 0, a != 0, b != 0});
        for (int fine : {0, 1}) {
          OctForest3D local(2);
          local.refineUnbalanced(CellId3D::root(fine));
          polynomialTest(ref, oriented, local);
        }
      }
}
void periodicDiffusion() {
  OrthonormalLegendre3D ref(3);
  CartesianHexMesh3D root(0, 1, 0, 1, 0, 1, 1, 1, 1, ref, {true, true, true});
  OctForest3D forest(1);
  forest.refineUniformly(1);
  forest.refineUnbalanced(forest.leafCells().front());
  auto h = hyper(
      ref, root, forest,
      std::make_shared<LinearAdvectionEquation3D>(Eigen::Vector3d::Zero()));
  auto p = std::make_shared<AdaptiveBR1ParabolicOperator3D>(
      h, std::make_shared<ScalarDiffusion>());
  auto u = h->sampleScalar([](double, double, double) { return 1.; });
  near(norm(p->computeParabolicRHS(u).values()), 5e-11, "BR1 constant state");
  std::mt19937 gen(241);
  std::uniform_real_distribution<double> random(-1, 1);
  for (int trial = 0; trial < 4; ++trial) {
    for (int e = 0; e < u.numElements(); ++e)
      for (int q = 0; q < ref.numNodes(); ++q)
        u.var(0)(q, e) = 1 + .2 * random(gen);
    AdaptiveParabolicStatistics3D stats;
    const auto rhs = p->computeParabolicRHS(u, 0, &stats);
    near(h->integral(rhs).norm(), 2e-12,
         "Periodic scalar diffusion conservation");
    near(stats.boundaryFluxIntegral.norm(), 0,
         "Periodic boundary flux should vanish");
    double rate = 0;
    for (int e = 0; e < u.numElements(); ++e)
      rate += (ref.weights().array() *
               h->geometry().elements().jacobian.col(e).array() *
               u.var(0).col(e).array() * rhs.var(0).col(e).array())
                  .sum();
    check(rate < 0,
          "Periodic diffusion did not dissipate random scalar fluctuations");
  }
  AdaptiveHyperbolicParabolicOperator3D ns(h, p);
  const NoOpAdaptiveStageHook3D hook{};
  const auto total = h->integral(u);
  const auto result =
      AdaptiveSSPRK3Integrator3D().advance(ns, u, 0, 1e-6, hook);
  near((h->integral(result) - total).norm(), 1e-13,
       "Diffusion time-step conservation");
  const double dt = p->estimateParabolicDt(u, .2);
  check(dt > 0 && std::isfinite(dt), "Parabolic dt invalid");
  near(p->estimateParabolicDt(u, .4) / dt - 2, 1e-14, "Parabolic CFL scaling");
  auto zero = std::make_shared<AdaptiveBR1ParabolicOperator3D>(
      h, std::make_shared<ScalarDiffusion>(0));
  check(std::isinf(zero->estimateParabolicDt(u, .2)),
        "Zero diffusion must give infinite parabolic dt");
  AdaptiveHyperbolicParabolicOperator3D zeroNs(h, zero);
  check(std::isinf(zeroNs.estimateHyperbolicParabolicDt(u, .1, .2)),
        "Zero transport should leave infinite zero-advection bound");
  rejects([&] { zeroNs.estimateHyperbolicParabolicDt(u, .1, -.2); },
          "Invalid viscous CFL was hidden");
  rejects(
      [&] { p->computeGradient(u, std::numeric_limits<double>::quiet_NaN()); },
      "Nonfinite stage time accepted");
}
void conformingComparison() {
  OrthonormalLegendre3D ref(3);
  auto roots = std::make_shared<CartesianHexMesh3D>(
      0, 1, 0, 1, 0, 1, 2, 2, 2, ref,
      CartesianPeriodicFaces3D{true, true, true});
  OctForest3D forest(8);
  auto eq = std::make_shared<EulerEquation3D>(1.4);
  auto diffusion =
      std::make_shared<CompressibleNavierStokesDiffusion3D>(*eq, .03, .72);
  auto h = hyper(ref, *roots, forest, eq);
  AdaptiveBR1ParabolicOperator3D adaptive(h, diffusion);
  BR1ParabolicOperator3D fixed(ref, roots, diffusion);
  auto u = h->sample([&](double x, double y, double z) {
    return Eigen::VectorXd(eq->primitiveToConservative(
        1 + .03 * std::sin(7 * x), .1 + .03 * std::sin(5 * y),
        .04 * std::cos(6 * z), .02 * std::sin(4 * x),
        1 + .1 * std::sin(3 * x + 5 * y + 7 * z)));
  });
  const auto a = adaptive.computeGradient(u),
             b = fixed.computeGradient(u.values());
  near(distance(a.dWdx(), b.dWdx()) + distance(a.dWdy(), b.dWdy()) +
           distance(a.dWdz(), b.dWdz()),
       1e-12, "Conforming gradient compatibility");
  near(distance(adaptive.computeParabolicRHS(u).values(),
                fixed.computeParabolicRHS(u.values())),
       2e-11, "Conforming viscous RHS compatibility");
  near(adaptive.estimateParabolicDt(u, .2) -
           fixed.estimateParabolicDt(u.values(), .2),
       1e-15, "Conforming parabolic dt compatibility");
}
void realWalls() {
  OrthonormalLegendre3D ref(3);
  CartesianHexMesh3D roots(0, 1, 0, 1, 0, 1, 1, 1, 1, ref, {true, false, true});
  OctForest3D forest(1);
  forest.refineUniformly(1);
  forest.refineUnbalanced(forest.leafCells().front());
  auto eq = std::make_shared<EulerEquation3D>(1.4);
  auto bc = std::make_shared<HyperbolicBoundaryRegistry3D>();
  auto wall = std::make_shared<SlipWallEulerBoundary3D>();
  bc->registerBoundary("bottom", wall);
  bc->registerBoundary("top", wall);
  auto h = hyper(ref, roots, forest, eq, std::make_shared<HLLCFlux3D>(),
                 std::make_shared<StandardVolumeIntegral3D>(), bc);
  auto diffusion =
      std::make_shared<CompressibleNavierStokesDiffusion3D>(*eq, .01, .72);
  auto boundaries = std::make_shared<ParabolicBoundaryRegistry3D>();
  boundaries->registerBoundary(
      "bottom",
      std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(1));
  boundaries->registerBoundary(
      "top", std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(1.5));
  auto p = std::make_shared<AdaptiveBR1ParabolicOperator3D>(h, diffusion,
                                                            boundaries);
  auto u = h->sample([&](double, double y, double) {
    return Eigen::VectorXd(
        eq->primitiveToConservative(1 / (1 + .5 * y), 0, 0, 0, 1));
  });
  const auto gradient = p->computeGradient(u);
  const int temperature = diffusion->temperatureGradientIndex();
  near(gradient.dWdx().var(temperature).cwiseAbs().maxCoeff(), 2e-12,
       "Wall conduction transverse gradient");
  near((gradient.dWdy().var(temperature).array() - .5).abs().maxCoeff(), 2e-12,
       "Wall conduction temperature gradient");
  AdaptiveParabolicStatistics3D stats;
  const auto viscous = p->computeParabolicRHS(u, 0, &stats);
  near(norm(viscous.values()), 2e-10, "Steady wall heat conduction residual");
  near(stats.boundaryFluxIntegral.norm(), 2e-13, "Steady wall net heat flux");
  AdaptiveHyperbolicParabolicOperator3D ns(h, p);
  const auto initial = u;
  const NoOpAdaptiveStageHook3D hook{};
  u = AdaptiveRK4Integrator3D().advance(ns, u, 0, 1e-5, hook);
  near(distance(u.values(), initial.values()), 3e-14, "Steady wall RK update");
  rejects([&] { AdaptiveBR1ParabolicOperator3D missing(h, diffusion); },
          "Missing parabolic boundary accepted");
  boundaries = std::make_shared<ParabolicBoundaryRegistry3D>();
  auto adiabatic =
      std::make_shared<NoSlipAdiabaticWallNavierStokesBoundary3D>();
  boundaries->registerBoundary("bottom", adiabatic);
  boundaries->registerBoundary("top", adiabatic);
  auto a = std::make_shared<AdaptiveBR1ParabolicOperator3D>(h, diffusion,
                                                            boundaries);
  a->computeParabolicRHS(initial, 0, &stats);
  near(stats.boundaryFluxIntegral(4), 2e-14,
       "Adiabatic stationary wall leaks energy");
  // Moving isothermal walls: viscous work must balance conduction. The
  // quadratic temperature cancels mu*(du/dy)^2 in the energy divergence.
  auto couetteBoundary = std::make_shared<ParabolicBoundaryRegistry3D>();
  couetteBoundary->registerBoundary(
      "bottom",
      std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(1));
  couetteBoundary->registerBoundary(
      "top", std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(
                 Eigen::Vector3d(.2, 0, 0), 1));
  auto couette = std::make_shared<AdaptiveBR1ParabolicOperator3D>(
      h, diffusion, couetteBoundary);
  const double amplitude = diffusion->dynamicViscosity() * .2 * .2 /
                           (2 * diffusion->thermalConductivity());
  auto profile = h->sample([&](double, double y, double) {
    return Eigen::VectorXd(eq->primitiveToConservative(
        1 / (1 + amplitude * y * (1 - y)), .2 * y, 0, 0, 1));
  });
  const auto couetteRhs = couette->computeParabolicRHS(profile, 0, &stats);
  near(norm(couetteRhs.values()), 2e-10, "Moving-wall work/conduction balance");
  near(stats.boundaryFluxIntegral.norm(), 2e-13,
       "Moving-wall net viscous flux");
}
void multicomponent() {
  using namespace dgsem::examples::pe_ns3d;
  OrthonormalLegendre3D ref(3);
  CartesianHexMesh3D root(0, 1, 0, 1, 0, 1, 1, 1, 1, ref, {true, true, true});
  OctForest3D forest(1);
  forest.refineUniformly(1);
  forest.refineUnbalanced(forest.leafCells().front());
  for (const std::string transport : {"constant", "mu-pr", "chapman-enskog"}) {
    VerificationSolution3D solution(transport == "chapman-enskog" ? "uniform"
                                                                  : "mms",
                                    .01, .02, .005, transport);
    auto eq = std::make_shared<Equation>(solution.equation());
    auto flux = std::make_shared<PressureEquilibriumHLLCFlux3D>();
    auto volume = std::make_shared<PressureEquilibriumVolumeIntegral3D>(
        std::make_shared<StandardVolumeIntegral3D>());
    auto h = hyper(ref, root, forest, eq, flux, volume);
    auto p = std::make_shared<AdaptiveBR1ParabolicOperator3D>(
        h, solution.diffusion());
    auto u = h->sample([&](double x, double y, double z) {
      return solution.conservative({x, y, z}, 0);
    });
    // Deliberately independent theta; retain the original caloric energy.
    u.var(6) *= 1.03;
    const auto saved = u;
    const auto rhs = p->computeParabolicRHS(u);
    near(h->integral(rhs).head(6).norm(), 2e-11,
         "Multicomponent viscous conservation");
    near((rhs.var(4) + rhs.var(5)).cwiseAbs().maxCoeff(), 1e-13,
         "Species diffusion changed total density");
    near(rhs.var(6).cwiseAbs().maxCoeff(), 0,
         "Viscous flux transported independent theta");
    check(distance(u.values(), saved.values()) == 0,
          "BR1 reset independent theta");
    if (transport == "chapman-enskog") {
      check(p->numGradientVariables() == 7,
            "Pressure-dependent transport lost constitutive p_theta variable");
      near(norm(rhs.values()), 1e-8,
           "Chapman-Enskog uniform flow preservation");
    } else
      check(norm(rhs.values()) > 1e-4,
            "Viscous multi-physics test did not excite fluxes");
    check(p->estimateParabolicDt(u, .2) > 0, "Multicomponent parabolic dt");
  }
  // Equal thermodynamic labels isolate an exact scalar species diffusion.
  VerificationSolution3D solution("diffusion");
  auto eq = std::make_shared<Equation>(solution.equation());
  auto flux = std::make_shared<PressureEquilibriumHLLCFlux3D>();
  auto volume = std::make_shared<PressureEquilibriumVolumeIntegral3D>(
      std::make_shared<StandardVolumeIntegral3D>());
  auto h = hyper(ref, root, forest, eq, flux, volume);
  auto p =
      std::make_shared<AdaptiveBR1ParabolicOperator3D>(h, solution.diffusion());
  auto u = h->sample([&](double x, double y, double z) {
    return solution.conservative({x, y, z}, 0);
  });
  AdaptiveHyperbolicParabolicOperator3D ns(h, p);
  const auto initial = h->integral(u);
  AdaptivePressureEquilibriumPositivityHook3D hook;
  auto next = advanceAdaptiveSSPRK3WithRetry(ns, u, 0, 1e-6, hook);
  near((h->integral(next.state) - initial).head(6).norm(), 5e-13,
       "Coupled multicomponent NS conservation");
  for (int e = 0; e < u.numElements(); ++e)
    for (int q = 0; q < ref.numNodes(); ++q) {
      const auto v = node(next.state.values(), q, e);
      near(eq->pressure(v) - 1, 5e-13, "Species diffusion pressure");
      near(eq->temperature(v) - 1, 5e-13, "Species diffusion temperature");
    }
}
void actualOpenBoundaries() {
  using Equation = PressureEquilibriumMulticomponentEulerEquation3D;
  OrthonormalLegendre3D ref(3);
  CartesianHexMesh3D roots(0, 1, 0, 1, 0, 1, 1, 1, 1, ref);
  OctForest3D forest(1);
  forest.refineUniformly(1);
  forest.refineUnbalanced(forest.leafCells().front());
  auto eq = std::make_shared<Equation>(Eigen::Vector2d(1.4, 5. / 3),
                                       Eigen::Vector2d(1, 7));
  auto flux = std::make_shared<PressureEquilibriumHLLCFlux3D>();
  auto volume = std::make_shared<PressureEquilibriumVolumeIntegral3D>(
      std::make_shared<StandardVolumeIntegral3D>());
  auto transport =
      std::make_shared<ConstantMuPrNoSpeciesDiffusion3D>(2, .01, .72);
  auto diffusion = std::make_shared<
      PressureEquilibriumMulticomponentNavierStokesDiffusion3D>(*eq, transport);
  for (double helium : {0., .3, 1.})
    for (auto treatment :
         {ViscousOpenBoundaryTreatment3D::kExtrapolate,
          ViscousOpenBoundaryTreatment3D::kZeroNormalGradient}) {
      auto q = eq->primitiveToConservative(
          .4, -.3, .2, 1, Eigen::Vector2d(1 - helium, helium / 7));
      q(6) *=
          1.02; // Deliberate independent theta at the characteristic boundary.
      auto hb = std::make_shared<HyperbolicBoundaryRegistry3D>();
      auto pb = std::make_shared<ParabolicBoundaryRegistry3D>();
      const auto pair =
          makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(q,
                                                                    treatment);
      for (const char* name :
           {"left", "right", "bottom", "top", "back", "front"})
        pair.registerBoundary(name, *hb, *pb);
      auto h = hyper(ref, roots, forest, eq, flux, volume, hb);
      auto p =
          std::make_shared<AdaptiveBR1ParabolicOperator3D>(h, diffusion, pb);
      AdaptiveHyperbolicParabolicOperator3D ns(h, p);
      const auto u = h->sample([&](double, double, double) { return q; });
      near(norm(ns.computeRHS(u, .03).values()), 2e-10,
           "Six-face actual characteristic NS uniform flow");
      AdaptivePressureEquilibriumPositivityHook3D hook;
      auto next = AdaptiveRK4Integrator3D().advance(ns, u, 0, 1e-6, hook);
      near(distance(next.values(), u.values()), 1e-14,
           "Characteristic NS reset independent theta/uniform state");
    }
}
class StateBoundary final : public ParabolicBoundaryCondition3D {
 public:
  mutable std::vector<double> gradientTimes, fluxTimes, energies;
  std::string name() const override { return "StatefulAdaptiveBR1Boundary"; }
  Eigen::VectorXd
  boundaryGradientVariables(const CompressibleViscousDiffusionModel3D&,
                            const ParabolicFaceGeometry3D&,
                            const Eigen::VectorXd&, double) const override {
    throw std::logic_error("State-less gradient boundary called");
  }
  Eigen::VectorXd
  normalViscousFlux(const CompressibleViscousDiffusionModel3D&,
                    const ParabolicFaceGeometry3D&, const Eigen::VectorXd&,
                    const Eigen::VectorXd&, const Eigen::VectorXd&,
                    const Eigen::VectorXd&, double) const override {
    throw std::logic_error("State-less flux boundary called");
  }
  Eigen::VectorXd boundaryGradientVariablesWithState(
      const CompressibleViscousDiffusionModel3D& d,
      const ParabolicFaceGeometry3D&, const Eigen::VectorXd& q,
      const Eigen::VectorXd& w, double t) const override {
    near((d.gradientVariables(q) - w).norm(), 1e-14,
         "Boundary W does not belong to actual stage Q");
    gradientTimes.push_back(t);
    energies.push_back(q(3));
    return w;
  }
  Eigen::VectorXd
  normalViscousFluxWithState(const CompressibleViscousDiffusionModel3D& d,
                             const ParabolicFaceGeometry3D& f,
                             const Eigen::VectorXd& q, const Eigen::VectorXd& w,
                             const Eigen::VectorXd& x, const Eigen::VectorXd& y,
                             const Eigen::VectorXd& z,
                             double t) const override {
    near((d.gradientVariables(q) - w).norm(), 1e-14,
         "Flux boundary lost actual Q");
    fluxTimes.push_back(t);
    return d.normalViscousFlux(w, x, y, z, f.outwardNormal);
  }
};
class RejectHook final : public AdaptiveHyperbolicStageHook3D {
 public:
  void apply(const AdaptiveDGSpatialOperator3D&,
             AdaptiveField3D& u) const override {
    if (u.var(3).maxCoeff() > 2.7 * (1 + .0006 + .0006 * .0006))
      throw PressureEquilibriumPositivityFailure3D("Typed NS retry test");
  }
};
void stateBoundariesAndTime() {
  using Equation = PressureEquilibriumMulticomponentEulerEquation3D;
  OrthonormalLegendre3D ref(2);
  CartesianHexMesh3D root(0, 1, 0, 1, 0, 1, 1, 1, 1, ref);
  OctForest3D forest(1);
  forest.refineUniformly(1);
  forest.refineUnbalanced(forest.leafCells().front());
  auto eq = std::make_shared<Equation>(Eigen::Vector2d(1.4, 5. / 3),
                                       Eigen::Vector2d(1, 7));
  auto flux = std::make_shared<PressureEquilibriumHLLCFlux3D>();
  auto volume = std::make_shared<PressureEquilibriumVolumeIntegral3D>(
      std::make_shared<StandardVolumeIntegral3D>());
  auto source = [](const HyperbolicEquation3D&, const Eigen::VectorXd& u,
                   const Eigen::Vector3d&, double t) {
    auto v = Eigen::VectorXd::Zero(7).eval();
    v(3) = u(6) * (1 + 2 * t);
    return v;
  };
  auto h =
      hyper(ref, root, forest, eq, flux, volume, hyperBoundaries(), source);
  auto boundary = std::make_shared<StateBoundary>();
  auto transport = std::make_shared<ConstantMulticomponentTransport3D>(
      .01, .02, Eigen::Vector2d::Constant(.005));
  auto model = std::make_shared<
      PressureEquilibriumMulticomponentNavierStokesDiffusion3D>(*eq, transport);
  auto p = std::make_shared<AdaptiveBR1ParabolicOperator3D>(h, model, boundary);
  AdaptiveHyperbolicParabolicOperator3D ns(h, p);
  auto u = h->sample([&](double, double, double) {
    return eq->primitiveToConservativeWithTheta(0, 0, 0, 1,
                                                Eigen::Vector2d(.6, .1), 2.7);
  });
  const auto saved = u;
  AdaptivePressureEquilibriumPositivityHook3D hook;
  const auto next = AdaptiveRK4Integrator3D().advance(ns, u, 0, .002, hook);
  for (int e = 0; e < u.numElements(); ++e)
    for (int q = 0; q < ref.numNodes(); ++q)
      near(eq->pressure(node(next.values(), q, e)) - (1 + .002 + .002 * .002),
           2e-12, "NS RK4 source counted incorrectly");
  check(std::find(boundary->gradientTimes.begin(),
                  boundary->gradientTimes.end(),
                  .001) != boundary->gradientTimes.end() &&
            std::find(boundary->fluxTimes.begin(), boundary->fluxTimes.end(),
                      .002) != boundary->fluxTimes.end(),
        "NS BR1 boundary stage times");
  check(*std::max_element(boundary->energies.begin(),
                          boundary->energies.end()) > 2.7,
        "BR1 boundary was given initial Q at all stages");
  check(distance(u.values(), saved.values()) == 0,
        "NS integrator mutated initial state");
  const auto retried =
      advanceAdaptiveSSPRK3WithRetry(ns, u, 0, .001, RejectHook{});
  check(retried.rejectedAttempts == 1 && retried.dt == .0005,
        "NS positivity retry did not roll back/reduce dt");
  check(distance(u.values(), saved.values()) == 0,
        "Rejected NS step changed initial field");
  auto other =
      hyper(ref, root, forest, eq, flux, volume, hyperBoundaries(), source);
  rejects([&] { AdaptiveHyperbolicParabolicOperator3D invalid(other, p); },
          "Mixed immutable snapshots were accepted");
  rejects(
      [&] {
        AdaptiveBR1ParabolicOperator3D invalid(
            h, std::make_shared<CompressibleNavierStokesDiffusion3D>(
                   EulerEquation3D(1.4), .01, .72));
      },
      "Incompatible diffusion equation was accepted");
  std::weak_ptr<const AdaptiveDGSpatialOperator3D> lifetime = h;
  h.reset();
  check(!lifetime.expired(), "BR1 did not retain shared geometry lifetime");
}
} // namespace
int main() {
  try {
    std::cout << "polynomials/orientations" << std::endl;
    polynomialAndOrientation();
    std::cout << "periodic diffusion" << std::endl;
    periodicDiffusion();
    std::cout << "conforming NS" << std::endl;
    conformingComparison();
    std::cout << "viscous walls" << std::endl;
    realWalls();
    std::cout << "multicomponent NS" << std::endl;
    multicomponent();
    std::cout << "actual characteristic boundaries" << std::endl;
    actualOpenBoundaries();
    std::cout << "stage boundaries/retry" << std::endl;
    stateBoundariesAndTime();
    std::cout << "Adaptive BR1 / NS regressions passed.\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
