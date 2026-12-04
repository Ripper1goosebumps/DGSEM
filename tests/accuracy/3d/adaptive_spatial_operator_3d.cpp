#include "dgsem/time/3d/adaptive_time_integrator_3d.hpp"
#include "dgsem/core/3d/hexa/cartesian_hex_mesh_3d.hpp"
#include "dgsem/core/3d/hexa/unstructured_hex_mesh_3d.hpp"
#include "dgsem/equations/3d/euler_3d.hpp"
#include "dgsem/boundaries/3d/euler_boundary_3d.hpp"
#include "dgsem/equations/3d/pressure_equilibrium_multicomponent_euler_3d.hpp"
#include "dgsem/limiters/3d/hyperbolic_limiters_3d.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <tuple>

namespace {
using namespace dgsem;
constexpr double pi = 3.14159265358979323846;
const Eigen::Vector3d velocity(.7, -.4, .2);
void check(bool value, const char* message) {
  if (!value)
    throw std::runtime_error(message);
}
void near(double a, double b, double tolerance, const char* message) {
  if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) > tolerance)
    throw std::runtime_error(std::string(message) + ": " + std::to_string(a) +
                             " vs " + std::to_string(b));
}
template <class F> void rejects(F&& f, const char* message) {
  bool caught = false;
  try {
    f();
  } catch (const std::exception&) {
    caught = true;
  }
  check(caught, message);
}
double norm(const AdaptiveField3D& u) {
  double result = 0;
  for (int v = 0; v < u.numVars(); ++v)
    result = std::max(result, u.var(v).cwiseAbs().maxCoeff());
  return result;
}
double distance(const Field3D& a, const Field3D& b) {
  double result = 0;
  for (int v = 0; v < a.numVars(); ++v)
    result = std::max(result, (a.var(v) - b.var(v)).cwiseAbs().maxCoeff());
  return result;
}
using Exact = std::function<Eigen::VectorXd(const Eigen::Vector3d&, double)>;
class TestBoundary final : public HyperbolicBoundaryCondition3D {
 public:
  explicit TestBoundary(Exact f = {}) : exact_(std::move(f)) {}
  std::string name() const override { return "AMRTestBoundary"; }
  void validateForEquation(const HyperbolicEquation3D&) const override {}
  Eigen::VectorXd exteriorState(const HyperbolicEquation3D&,
                                const HyperbolicFaceGeometry3D& face,
                                const Eigen::VectorXd& inside,
                                double t) const override {
    return exact_ ? exact_(face.coordinate, t) : inside;
  }

 private:
  Exact exact_;
};
std::shared_ptr<HyperbolicBoundaryRegistry3D> boundaries(Exact exact = {}) {
  auto result = std::make_shared<HyperbolicBoundaryRegistry3D>();
  auto boundary = std::make_shared<TestBoundary>(std::move(exact));
  for (const char* name :
       {"left", "right", "bottom", "top", "back", "front", "wall"})
    result->registerBoundary(name, boundary);
  return result;
}
std::unique_ptr<AdaptiveDGSpatialOperator3D>
make(const OrthonormalLegendre3D& ref, const Mesh3D& roots,
     const OctForest3D& forest, std::shared_ptr<HyperbolicEquation3D> equation,
     std::shared_ptr<VolumeIntegral3D> volume =
         std::make_shared<StandardVolumeIntegral3D>(),
     std::shared_ptr<HyperbolicBoundaryRegistry3D> boundary = boundaries(),
     std::shared_ptr<HyperbolicNumericalFlux3D> flux =
         std::make_shared<RusanovFlux3D>(),
     SourceTermFunction3D source = {}) {
  return std::make_unique<AdaptiveDGSpatialOperator3D>(
      ref, buildAdaptiveLeafGeometry3D(roots, forest, ref),
      OctForestConnectivityBuilder3D(roots.topology()).build(forest),
      std::move(equation), std::move(flux), std::move(boundary),
      std::move(volume), std::move(source));
}
double polynomial(double x, double y, double z) {
  return 1 + .1 * x + .15 * y * y - .05 * z * z * z + .02 * x * y * z;
}
double derivative(double x, double y, double z) {
  return -velocity.dot(Eigen::Vector3d(.1 + .02 * y * z, .3 * y + .02 * x * z,
                                       -.15 * z * z + .02 * x * y));
}
void testScalarPolynomialAndBoundaries() {
  const OrthonormalLegendre3D ref(3);
  const CartesianHexMesh3D roots(0, 3, 0, 3, 0, 3, 3, 3, 3, ref);
  OctForest3D forest(27);
  forest.refineUnbalanced(CellId3D::root(13));
  auto equation = std::make_shared<LinearAdvectionEquation3D>(velocity);
  const auto bc = boundaries([](const Eigen::Vector3d& x, double) {
    Eigen::VectorXd q(1);
    q(0) = polynomial(x.x(), x.y(), x.z());
    return q;
  });
  auto spatial = make(ref, roots, forest, equation,
                      std::make_shared<StandardVolumeIntegral3D>(), bc);
  check(spatial->connectivity().mortars.size() == 6,
        "Polynomial test lacks all mortar directions");
  const auto state = spatial->sampleScalar(polynomial),
             rhs = spatial->computeRHS(state);
  const auto& g = spatial->geometry().elements();
  double error = 0;
  for (int e = 0; e < state.numElements(); ++e)
    for (int q = 0; q < ref.numNodes(); ++q)
      error = std::max(error,
                       std::abs(rhs.var(0)(q, e) -
                                derivative(g.x(q, e), g.y(q, e), g.z(q, e))));
  near(error, 0, 3e-11,
       "Exact polynomial residual across six mortar directions");
  const auto analysis =
      spatial->errorNorms(state, [](double x, double y, double z) {
        Eigen::VectorXd q(1);
        q(0) = polynomial(x, y, z);
        return q;
      });
  near(analysis.rmsL2(0), 0, 2e-12, "Overintegrated polynomial L2 analysis");
  near(analysis.linf(0), 0, 1e-11, "Overintegrated polynomial Linf analysis");
  auto fd = make(ref, roots, forest, equation,
                 std::make_shared<FluxDifferencingVolumeIntegral3D>(), bc);
  near(distance(rhs.values(), fd->computeRHS(state).values()), 0, 3e-11,
       "Scalar standard/central split equivalence");
  // The volume-only view points into the stable heap snapshot after a move.
  AdaptiveDGSpatialOperator3D moved = std::move(*spatial);
  near(distance(rhs.values(), moved.computeRHS(state).values()), 0, 1e-13,
       "Moved operator invalidated cached geometry view");
}
void testFreeStreamAndConservation() {
  const OrthonormalLegendre3D ref(3);
  const CartesianHexMesh3D roots(0, 1, 0, 1, 0, 1, 2, 2, 2, ref,
                                 {true, true, true});
  OctForest3D forest(8);
  forest.refineUnbalanced(CellId3D::root(0));
  std::mt19937 random(894);
  std::uniform_real_distribution<double> noise(-1, 1);
  auto scalar = std::make_shared<LinearAdvectionEquation3D>(velocity);
  auto advection = make(ref, roots, forest, scalar);
  const auto one =
      advection->sampleScalar([](double, double, double) { return 1.3; });
  near(norm(advection->computeRHS(one)), 0, 2e-11,
       "Scalar free stream at periodic mortars");
  auto arbitrary = one;
  for (int e = 0; e < arbitrary.numElements(); ++e)
    for (int q = 0; q < ref.numNodes(); ++q)
      arbitrary.var(0)(q, e) = noise(random);
  near(advection->integral(advection->computeRHS(arbitrary))(0), 0, 2e-11,
       "Arbitrary discontinuous scalar conservation");
  auto euler = std::make_shared<EulerEquation3D>(1.4);
  const std::vector<std::shared_ptr<HyperbolicNumericalFlux3D>> fluxes = {
      std::make_shared<RusanovFlux3D>(), std::make_shared<HLLFlux3D>(),
      std::make_shared<HLLCFlux3D>(),
      std::make_shared<EulerRanochaRusanovFlux3D>()};
  for (const auto& flux : fluxes)
    for (int mode : {0, 1, 2, 3}) {
      const bool split = mode == 1;
      std::shared_ptr<VolumeIntegral3D> volume =
          split ? std::shared_ptr<VolumeIntegral3D>(
                      std::make_shared<FluxDifferencingVolumeIntegral3D>(
                          std::make_shared<EulerRanochaFlux3D>()))
                : std::shared_ptr<VolumeIntegral3D>(
                      std::make_shared<StandardVolumeIntegral3D>());
      if (mode == 2)
        volume = std::make_shared<SubcellFiniteVolumeIntegral3D>(flux);
      if (mode == 3)
        volume = std::make_shared<VolumeIntegralShockCapturingHG3D>(
            HennemannGassnerShockIndicator3D(), volume, flux, volume);
      auto spatial =
          make(ref, roots, forest, euler, volume, boundaries(), flux);
      auto constant = spatial->sample([&](double, double, double) {
        return Eigen::VectorXd(
            euler->primitiveToConservative(1, .2, -.1, .3, 1));
      });
      near(norm(spatial->computeRHS(constant)), 0, 4e-11, "Euler free stream");
      auto state = constant;
      for (int e = 0; e < state.numElements(); ++e)
        for (int q = 0; q < ref.numNodes(); ++q) {
          const Eigen::VectorXd value = euler->primitiveToConservative(
              1 + .1 * noise(random), .1 * noise(random), .1 * noise(random),
              .1 * noise(random), 1 + .1 * noise(random));
          for (int v = 0; v < 5; ++v)
            state.var(v)(q, e) = value(v);
        }
      const auto rate = spatial->integral(spatial->computeRHS(state));
      near(rate.cwiseAbs().maxCoeff(), 0, 7e-11,
           "All five Euler conservation rates");
    }
  const CartesianHexMesh3D physical(0, 1, 0, 1, 0, 1, 2, 2, 2, ref);
  auto open = make(ref, physical, forest, euler);
  const auto state = open->sample([&](double x, double y, double z) {
    return Eigen::VectorXd(euler->primitiveToConservative(
        1 + .1 * x, .1 + .1 * y, -.2, .3, 1 + .1 * z));
  });
  Eigen::VectorXd outward = Eigen::VectorXd::Zero(5);
  for (const auto& f : open->connectivity().boundaryFaces) {
    const int e = state.elementIndex(f.face.cell);
    const auto face = open->geometry().faceGeometry(
        f.face.cell, f.face.localFace, ref.numFaceNodes());
    for (int v = 0; v < ref.numNodes1D(); ++v)
      for (int u = 0; u < ref.numNodes1D(); ++u) {
        const int q = ref.faceNodeIndex(f.face.localFace, u, v),
                  i = ref.faceLocalNodeIndex(u, v);
        Eigen::VectorXd value(5);
        for (int a = 0; a < 5; ++a)
          value(a) = state.var(a)(q, e);
        outward +=
            ref.faceWeights()(i) * face.sJ(i) *
            euler->normalFlux(value, {face.nx(i), face.ny(i), face.nz(i)});
      }
  }
  near(
      (open->integral(open->computeRHS(state)) + outward).cwiseAbs().maxCoeff(),
      0, 8e-11, "Open-boundary conservative flux budget");
  auto walls = std::make_shared<HyperbolicBoundaryRegistry3D>();
  for (const char* name : {"left", "right", "bottom", "top", "back", "front"})
    walls->registerBoundary(name, std::make_shared<SlipWallEulerBoundary3D>());
  auto closed = make(ref, physical, forest, euler,
                     std::make_shared<FluxDifferencingVolumeIntegral3D>(
                         std::make_shared<EulerRanochaFlux3D>()),
                     walls);
  const auto rest = closed->sample([&](double, double, double) {
    return Eigen::VectorXd(euler->primitiveToConservative(1, 0, 0, 0, 1));
  });
  near(norm(closed->computeRHS(rest)), 0, 4e-11,
       "Existing Euler slip-wall pairing");
}
void testConformingEquivalence() {
  const OrthonormalLegendre3D ref(3);
  const CartesianHexMesh3D root(0, 1, 0, 1, 0, 1, 1, 1, 1, ref,
                                {true, true, true});
  auto mesh = std::make_shared<CartesianHexMesh3D>(
      0, 1, 0, 1, 0, 1, 2, 2, 2, ref,
      CartesianPeriodicFaces3D{true, true, true});
  OctForest3D forest(1);
  forest.refineUniformly(1);
  for (bool eulerMode : {false, true})
    for (int mode : {0, 1, 2, 3}) {
      const bool split = mode == 1;
      auto euler = std::make_shared<EulerEquation3D>(1.4);
      std::shared_ptr<HyperbolicEquation3D> equation =
          eulerMode
              ? std::shared_ptr<HyperbolicEquation3D>(euler)
              : std::shared_ptr<HyperbolicEquation3D>(
                    std::make_shared<LinearAdvectionEquation3D>(velocity));
      auto flux = std::make_shared<RusanovFlux3D>();
      auto bc = boundaries();
      std::shared_ptr<VolumeIntegral3D> volume =
          std::make_shared<StandardVolumeIntegral3D>();
      if (split)
        volume = std::make_shared<FluxDifferencingVolumeIntegral3D>(
            eulerMode ? std::shared_ptr<VolumeFlux3D>(
                            std::make_shared<EulerRanochaFlux3D>())
                      : std::shared_ptr<VolumeFlux3D>(
                            std::make_shared<CentralVolumeFlux3D>()));
      auto adaptive = make(ref, root, forest, equation, volume, bc, flux);
      DGSpatialOperator3D fixed(ref, mesh, equation, flux, bc, volume);
      const auto initial = [&](double x, double y,
                               double z) -> Eigen::VectorXd {
        if (eulerMode)
          return euler->primitiveToConservative(
              1 + .05 * std::sin(2 * pi * (x + y + z)),
              .2 + .03 * std::cos(2 * pi * y), -.1, .3,
              1 + .01 * std::sin(2 * pi * z));
        Eigen::VectorXd q(1);
        q(0) = std::sin(2 * pi * (x + y + z));
        return q;
      };
      const auto state = adaptive->sample(initial);
      const auto regular = fixed.sample(initial);
      near(distance(state.values(), regular), 0, 1e-14,
           "Uniform leaf ordering");
      near(distance(adaptive->computeRHS(state).values(),
                    fixed.computeHyperbolicRHS(regular)),
           0, 5e-11, "Conforming adaptive/static RHS equivalence");
      near(adaptive->estimateHyperbolicDt(state, .08),
           fixed.estimateHyperbolicDt(regular, .08), 2e-14,
           "Conforming CFL equivalence");
    }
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
void testOrientedMortarResiduals() {
  const OrthonormalLegendre3D ref(3);
  auto scalar = std::make_shared<LinearAdvectionEquation3D>(velocity);
  auto euler = std::make_shared<EulerEquation3D>(1.4);
  for (int swap = 0; swap < 2; ++swap)
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b) {
        const auto roots = orientedRoots(ref, {swap != 0, a != 0, b != 0});
        for (int refined : {0, 1}) {
          OctForest3D forest(2);
          forest.refineUnbalanced(CellId3D::root(refined));
          auto scalarBC = boundaries([](const Eigen::Vector3d& x, double) {
            Eigen::VectorXd q(1);
            q(0) = polynomial(x.x(), x.y(), x.z());
            return q;
          });
          auto spatial =
              make(ref, roots, forest, scalar,
                   std::make_shared<StandardVolumeIntegral3D>(), scalarBC);
          const auto state = spatial->sampleScalar(polynomial),
                     rhs = spatial->computeRHS(state);
          const auto& g = spatial->geometry().elements();
          double error = 0;
          for (int e = 0; e < state.numElements(); ++e)
            for (int q = 0; q < ref.numNodes(); ++q)
              error = std::max(
                  error, std::abs(rhs.var(0)(q, e) -
                                  derivative(g.x(q, e), g.y(q, e), g.z(q, e))));
          near(error, 0, 5e-11, "Oriented scalar mortar residual");
          auto exact = [&](const Eigen::Vector3d& x, double) {
            return Eigen::VectorXd(euler->primitiveToConservative(
                1 + .1 * x.x() + .05 * x.y() + .02 * x.z(), velocity.x(),
                velocity.y(), velocity.z(), 1));
          };
          auto flow = make(ref, roots, forest, euler,
                           std::make_shared<StandardVolumeIntegral3D>(),
                           boundaries(exact));
          const auto u = flow->sample([&](double x, double y, double z) {
            return exact({x, y, z}, 0);
          }),
                     du = flow->computeRHS(u);
          const double drho = -velocity.dot(Eigen::Vector3d(.1, .05, .02));
          Eigen::VectorXd expected(5);
          expected << drho, drho * velocity.x(), drho * velocity.y(),
              drho * velocity.z(), .5 * drho * velocity.squaredNorm();
          for (int v = 0; v < 5; ++v)
            near((du.var(v).array() - expected(v)).abs().maxCoeff(), 0, 8e-11,
                 "Oriented Euler entropy-polynomial residual");
        }
      }
}
void testTraceSafetyAndValidation() {
  const OrthonormalLegendre3D ref(3);
  const CartesianHexMesh3D roots(0, 2, 0, 1, 0, 1, 2, 1, 1, ref);
  OctForest3D forest(2);
  forest.refineUnbalanced(CellId3D::root(1));
  auto euler = std::make_shared<EulerEquation3D>(1.4);
  auto spatial = make(ref, roots, forest, euler);
  auto u = spatial->sample([&](double, double, double) {
    return Eigen::VectorXd(euler->primitiveToConservative(1, 0, 0, 0, 1));
  });
  const int coarse = u.elementIndex(CellId3D::root(0));
  for (int q = 0; q < ref.numNodes(); ++q) {
    const double s = ref.sNodes()(q);
    u.var(0)(q, coarse) = 1.24875 * s * s - .24875;
  }
  AdaptiveRHSStatistics3D statistics;
  const auto rhs = spatial->computeRHS(u, .125, &statistics);
  check(statistics.limitedEulerMortarPatches > 0,
        "Positive nodal state did not exercise trace scaling");
  check(std::isfinite(norm(rhs)), "Trace repair produced nonfinite flux");
  check(spatial->estimateHyperbolicDt(u, .08) < 1e-6,
        "CFL omitted repaired mortar wave speeds");
  const auto invalid = [&] {
    auto bad = u;
    bad.var(4).col(coarse).setConstant(1e-14 / (euler->gamma() - 1));
    try {
      spatial->computeRHS(bad, .125);
    } catch (const EulerPositivityFailure3D& error) {
      const std::string message = error.what();
      check(message.find("quadrant=") != std::string::npos &&
                message.find("root=") != std::string::npos,
            "Missing mortar failure context");
      return;
    }
    throw std::runtime_error("Inadmissible coarse mean accepted");
  };
  invalid();
  rejects(
      [&] {
        make(ref, roots, forest, euler,
             std::make_shared<StandardVolumeIntegral3D>(),
             std::make_shared<HyperbolicBoundaryRegistry3D>());
      },
      "Missing physical boundaries accepted");
  auto fv = make(ref, roots, forest, euler,
                 std::make_shared<SubcellFiniteVolumeIntegral3D>());
  near(norm(fv->computeRHS(fv->sample([&](double, double, double) {
         return Eigen::VectorXd(euler->primitiveToConservative(1, 0, 0, 0, 1));
       }))),
       0, 2e-10, "FV free-stream preservation on mortars");
  auto topology =
      OctForestConnectivityBuilder3D(roots.topology()).build(forest);
  topology.mortars[0].fineFaces[1] = topology.mortars[0].fineFaces[0];
  rejects(
      [&] {
        AdaptiveDGSpatialOperator3D op(
            ref, buildAdaptiveLeafGeometry3D(roots, forest, ref), topology,
            euler, std::make_shared<RusanovFlux3D>(), boundaries());
      },
      "Duplicate mortar face accepted");
  Eigen::Vector2d gammas(1.4, 5. / 3), gas(1, 2.5);
  rejects(
      [&] {
        make(ref, roots, forest,
             std::make_shared<PressureEquilibriumMulticomponentEulerEquation3D>(
                 gammas, gas));
      },
      "Unpaired nonconservative strategies accepted");
}
void testStageTimeAndBoundaryTime() {
  const OrthonormalLegendre3D ref(2);
  const CartesianHexMesh3D roots(0, 1, 0, 1, 0, 1, 2, 1, 1, ref);
  OctForest3D forest(2);
  forest.refineUnbalanced(CellId3D::root(0));
  auto zero =
      std::make_shared<LinearAdvectionEquation3D>(Eigen::Vector3d::Zero());
  std::vector<double> times;
  SourceTermFunction3D source = [&](const auto&, const auto&, const auto&,
                                    double time) {
    times.push_back(time);
    Eigen::VectorXd q(1);
    q(0) = time;
    return q;
  };
  auto spatial = make(ref, roots, forest, zero,
                      std::make_shared<StandardVolumeIntegral3D>(),
                      boundaries(), std::make_shared<RusanovFlux3D>(), source);
  const auto initial =
      spatial->sampleScalar([](double, double, double) { return .3; });
  const AdaptiveRK4Integrator3D rk{};
  const auto result = rk.advance(*spatial, initial, .2, .04);
  near((result.var(0).array() - (.3 + .5 * (.24 * .24 - .2 * .2)))
           .abs()
           .maxCoeff(),
       0, 2e-14, "Source not evaluated at RK stages");
  check(std::any_of(times.begin(), times.end(),
                    [](double t) { return std::abs(t - .24) < 1e-14; }) &&
            std::any_of(times.begin(), times.end(),
                        [](double t) { return std::abs(t - .22) < 1e-14; }),
        "Missing stage source times");
  check(std::isinf(spatial->estimateHyperbolicDt(initial, .1)),
        "Zero-speed CFL");
  rejects([&] { rk.advance(*spatial, initial, 0, -1); },
          "Negative time step accepted");
  auto exact = [](const Eigen::Vector3d& x, double t) {
    Eigen::VectorXd q(1);
    q(0) = 1 + .1 * (x.x() - velocity.x() * t) +
           .2 * (x.y() - velocity.y() * t) - .05 * (x.z() - velocity.z() * t);
    return q;
  };
  auto moving = make(
      ref, roots, forest, std::make_shared<LinearAdvectionEquation3D>(velocity),
      std::make_shared<StandardVolumeIntegral3D>(), boundaries(exact));
  double time = .3;
  auto state = moving->sample(
      [&](double x, double y, double z) { return exact({x, y, z}, time); });
  for (int step = 0; step < 3; ++step) {
    state = rk.advance(*moving, state, time, .01);
    time += .01;
  }
  const auto errors =
      moving->errorNorms(state, [&](double x, double y, double z) {
        return exact({x, y, z}, time);
      });
  near(errors.linf(0), 0, 5e-12, "Time-dependent boundary stage evaluation");
  SourceTermFunction3D failing = [](const auto&, const auto&, const auto&,
                                    double t) {
    if (t > .2)
      throw std::runtime_error("Intentional stage failure");
    return Eigen::VectorXd::Ones(1).eval();
  };
  auto abort = make(ref, roots, forest, zero,
                    std::make_shared<StandardVolumeIntegral3D>(), boundaries(),
                    std::make_shared<RusanovFlux3D>(), failing);
  rejects([&] { rk.advance(*abort, initial, .2, .04); },
          "Stage failure was hidden");
  near((initial.var(0).array() - .3).abs().maxCoeff(), 0, 0,
       "Failed RK stage changed input");
}
double advectionError(int k) {
  const OrthonormalLegendre3D ref(2);
  const CartesianHexMesh3D roots(0, 1, 0, 1, 0, 1, 1, 1, 1, ref,
                                 {true, true, true});
  int level = 0;
  for (int n = k; n > 1; n /= 2)
    ++level;
  OctForest3D forest(1);
  forest.refineUniformly(level);
  std::vector<CellId3D> requests;
  for (const auto& id : forest.leafCells()) {
    const auto p = logicalLocation3D(id);
    if (p.x < static_cast<unsigned>(k / 2) &&
        p.y < static_cast<unsigned>(k / 2) &&
        p.z < static_cast<unsigned>(k / 2))
      requests.push_back(id);
  }
  OctForestConnectivityBuilder3D(roots.topology())
      .refineBalanced(forest, requests, level + 1);
  auto spatial = make(ref, roots, forest,
                      std::make_shared<LinearAdvectionEquation3D>(velocity));
  const auto exact = [](double x, double y, double z, double t) {
    return 1 + .1 * std::sin(2 * pi * (x + y + z - velocity.sum() * t));
  };
  auto state = spatial->sampleScalar(
      [&](double x, double y, double z) { return exact(x, y, z, 0); });
  const double initial = spatial->integral(state)(0);
  double time = 0;
  const double end = .02;
  AdaptiveRK4Integrator3D rk;
  while (time < end) {
    const double dt =
        std::min(end - time, spatial->estimateHyperbolicDt(state, .08));
    state = rk.advance(*spatial, state, time, dt);
    time += dt;
  }
  near(spatial->integral(state)(0), initial, 5e-13,
       "Advection time evolution conservation");
  const auto error =
      spatial->errorNorms(state, [&](double x, double y, double z) {
        Eigen::VectorXd q(1);
        q(0) = exact(x, y, z, end);
        return q;
      });
  return error.rmsL2(0);
}
void testSmoothEvolution() {
  const double coarse = advectionError(2), fine = advectionError(4),
               order = std::log(coarse / fine) / std::log(2.);
  std::cout << "N=2 short-time nonconforming advection: error2=" << coarse
            << ", error4=" << fine << ", order=" << order << '\n';
  check(order > 2.2,
        "Nonconforming scalar refinement lost expected high-order trend");
}
} // namespace
int main() {
  try {
    testScalarPolynomialAndBoundaries();
    std::cout << "Scalar polynomial residual and analysis: PASS\n";
    testFreeStreamAndConservation();
    std::cout << "Periodic free stream and scalar/Euler conservation: PASS\n";
    testConformingEquivalence();
    std::cout << "Existing conforming operator equivalence: PASS\n";
    testOrientedMortarResiduals();
    std::cout << "Eight orientations and both coarse roles: PASS\n";
    testTraceSafetyAndValidation();
    std::cout << "Euler mortar trace safety and validation: PASS\n";
    testStageTimeAndBoundaryTime();
    std::cout << "RK stages and boundary times: PASS\n";
    testSmoothEvolution();
    std::cout << "Smooth coarse/fine evolution: PASS\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
