#include "tests/common/test_utils_3d.hpp"

#include <iostream>

namespace {
using namespace dgsem;
using dgsem::test::require;
template <class F> void invalid(F&& f) {
  bool caught = false;
  try { f(); } catch (const std::invalid_argument&) { caught = true; }
  require(caught, "Expected incompatible-operator rejection.");
}
void close(const Field3D& a, const Field3D& b, double tol) {
  a.assertCompatible(b, "NS composition test");
  for (int v = 0; v < a.numVars(); ++v) {
    require(a.var(v).allFinite() && b.var(v).allFinite() &&
        (a.var(v)-b.var(v)).cwiseAbs().maxCoeff() <= tol, "Incorrect combined RHS.");
  }
}

void compositionTests() {
  const OrthonormalLegendre3D reference(3);
  auto mesh = std::make_shared<CartesianHexMesh3D>(-1,1,-1,1,-1,1,2,2,2,reference,
      CartesianPeriodicFaces3D{true,true,true});
  auto equation = std::make_shared<EulerEquation3D>(1.4);
  const SourceTermFunction3D source = [](const HyperbolicEquation3D&, const Eigen::VectorXd&,
                                        const Eigen::Vector3d& x, double t) {
    Eigen::VectorXd s(5); s << .1+t, .2*x(0), -.3*x(1), .4*x(2), 1+2*t; return s;
  };
  for (bool split : {false, true}) {
    std::shared_ptr<VolumeIntegral3D> volume = std::make_shared<StandardVolumeIntegral3D>();
    if (split) volume = std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<EulerRanochaFlux3D>());
    DGSpatialOperator3D hyper(reference, mesh, equation, std::make_shared<RusanovFlux3D>(),
        std::make_shared<HyperbolicBoundaryRegistry3D>(), volume, source);
    auto model = std::make_shared<CompressibleNavierStokesDiffusion3D>(*equation, .05, .72);
    auto parabolic = std::make_shared<BR1ParabolicOperator3D>(reference, mesh, model);
    DGHyperbolicParabolicOperator3D combined(hyper, parabolic);
    const auto state = hyper.sample([&](double x, double y, double z) {
      return equation->primitiveToConservative(2+.1*std::sin(3.141592653589793*x),
          .2*std::cos(3.141592653589793*y), .1*std::sin(3.141592653589793*z),
          .15*std::cos(3.141592653589793*x), 2+.1*std::sin(3.141592653589793*(x+y+z)));
    });
    constexpr double t = .43;
    close(combined.computeRHS(state, t), hyper.computeHyperbolicRHS(state, t) + parabolic->computeParabolicRHS(state, t), 0);
    close(combined.computeHyperbolicRHS(state, t), hyper.computeHyperbolicRHS(state, t), 0);
    close(combined.computeParabolicRHS(state), parabolic->computeParabolicRHS(state), 0);
    DGSpatialOperator3D noSource(reference, mesh, equation, std::make_shared<RusanovFlux3D>(),
        std::make_shared<HyperbolicBoundaryRegistry3D>(), volume);
    close(combined.computeRHS(state,t) - noSource.computeHyperbolicRHS(state,t) - parabolic->computeParabolicRHS(state,t),
          hyper.evaluateSourceTerm(state,t), 3e-14);
    auto zero = std::make_shared<BR1ParabolicOperator3D>(reference, mesh,
        std::make_shared<CompressibleNavierStokesDiffusion3D>(*equation, 0, .72));
    DGHyperbolicParabolicOperator3D inviscid(hyper, zero);
    close(inviscid.computeRHS(state,t), hyper.computeHyperbolicRHS(state,t), 0);
    require(&combined.mesh() == mesh.get() && combined.numVariables() == 5 &&
            combined.numNodesPerElement() == 64 && combined.numElements() == 8,
            "Incorrect composed operator metadata.");
    invalid([&] { DGHyperbolicParabolicOperator3D bad(hyper, nullptr); });
    auto otherMesh = std::make_shared<CartesianHexMesh3D>(-1,1,-1,1,-1,1,2,2,2,reference,
        CartesianPeriodicFaces3D{true,true,true});
    invalid([&] { DGHyperbolicParabolicOperator3D bad(hyper,
        std::make_shared<BR1ParabolicOperator3D>(reference, otherMesh, model)); });
    invalid([&] { DGHyperbolicParabolicOperator3D bad(hyper,
        std::make_shared<BR1ParabolicOperator3D>(reference, mesh,
            std::make_shared<CompressibleNavierStokesDiffusion3D>(EulerEquation3D(1.67), .05, .72))); });
  }
}
}  // namespace

int main() {
  compositionTests();
  std::cout << "3D serial hyperbolic/parabolic composition tests passed\n";
}
