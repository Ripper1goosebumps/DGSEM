#include "tests/common/test_utils_3d.hpp"
#include "examples/3d/navier_stokes/air_helium_mixing_options_3d.hpp"
#include <iostream>
#include <chrono>

namespace {
using dgsem::test::require;
namespace mixing = dgsem::examples::air_helium;
using namespace dgsem;

template<class F> void invalid(F&& f) {
  bool caught = false; try { f(); } catch (const std::exception&) { caught = true; }
  require(caught, "Invalid mixing/reference input was accepted.");
}

void scalarDiffusion() {
  const mixing::Equation eq(Eigen::Vector2d(1.4, 1.4), Eigen::Vector2d(1, 1));
  auto model = std::make_shared<mixing::Diffusion>(eq, std::make_shared<ConstantMulticomponentTransport3D>(
      0, 0, Eigen::Vector2d::Constant(0.02)));
  const auto initial = [&](double phase) {
    const double y = 0.4 + 0.1 * std::sin(2 * mixing::pi * phase);
    return eq.primitiveToConservative(0.3, 0, 0, 1, Eigen::Vector2d(1 - y, y));
  };
  double previous = 0;
  for (int points : {16, 32, 64}) {
    mixing::Reference1D reference(model, Eigen::Vector3d::UnitX(), 1, points, initial);
    reference.advance(0.03, 0.15, 0.1);
    double error = 0;
    for (int i = 0; i < points; ++i) {
      const double exact = 0.4 + 0.1 * std::exp(-4 * mixing::pi * mixing::pi * 0.02 * 0.03) *
          std::sin(2 * mixing::pi * (double(i) / points - 0.3 * 0.03));
      error += std::pow(reference.values()(5, i) - exact, 2);
      require(std::abs(eq.density(reference.values().col(i)) - 1) < 2e-14 &&
          std::abs(eq.pressure(reference.values().col(i)) - 1) < 2e-14,
          "FD4 scalar reduction changed constant density/pressure.");
    }
    error = std::sqrt(error / points);
    if (previous) require(std::log2(previous / error) > 3.8, "Independent FD4/RK4 failed fourth-order scalar diffusion verification.");
    previous = error;
  }
}

void physicalModel() {
  mixing::Parameters p; p.width = 0.12; p.yLow = 0.2; p.yHigh = 0.8; p.end = 1e-8;
  for (const auto* transport : {"constant", "chapman-enskog"}) {
    p.transport = transport; mixing::Problem problem(p);
    for (double phase : {0.02, 0.17, 0.35, 0.61}) {
      const auto q = problem.initial(phase);
      require(std::abs(problem.equation().pressure(q) - p.pressure) < 1e-9 &&
          std::abs(problem.equation().temperature(q) - p.temperature) < 1e-10,
          "Air/He initialization is not pressure/temperature balanced.");
      for (int d = 0; d < 3; ++d) {
        Eigen::Vector3d x(0.21, 0.31, 0.41); x(d) += p.length;
        require(problem.initial(x).isApprox(problem.initial(x - p.length * Eigen::Vector3d::Unit(d)), 2e-14),
            "Double mixing layer does not match periodic faces.");
      }
    }
    mixing::Reference1D reference(problem.diffusion(), p.normal(), p.normalPeriod(), 32,
        [&](double phase) { return problem.initial(phase); });
    const auto rhs = reference.rhs(reference.values());
    for (int v = 0; v < 6; ++v) require(std::abs(rhs.row(v).sum()) < 2e-12 *
        (1 + rhs.row(v).cwiseAbs().sum()), "Reference conservative flux divergences do not telescope.");
    require(rhs.row(6).isZero(0) && rhs.row(3).norm() > 1 && rhs.row(5).norm() > 1e-5,
        "Initial species/enthalpy coupling or zero-velocity theta advection was not exercised.");
    reference.advance(p.end);
    double mismatch = 0;
    for (int i = 0; i < 32; ++i) {
      const auto q = reference.values().col(i).eval();
      mismatch = std::max(mismatch, std::abs(q(6) - problem.equation().thermodynamicTheta(q.segment<2>(4))));
    }
    require(mismatch > 1e-9, "Numerical reference silently reset independent theta from composition.");
    auto tilted = p; tilted.direction = "diagonal"; mixing::Problem diagonal(tilted);
    require(std::abs(tilted.normalPeriod() * std::sqrt(3.) - p.length) < 1e-16,
        "Oblique periodic normal length is incorrect.");
    for (double phase : {0.03, 0.33, 0.77}) {
      const Eigen::Vector3d x = p.length * Eigen::Vector3d::Ones() * phase / 3;
      require(diagonal.initial(x).isApprox(problem.initial(phase), 2e-14), "Oblique phase initial condition mismatch.");
    }
    const auto file = std::filesystem::temp_directory_path() / ("dgsem_air_he_reference_test_" + p.transport +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".csv");
    const auto pair = mixing::computeReference(problem, 16, 0.25, 0.12, 1000);
    mixing::writeReference(file, problem, pair); const auto loaded = mixing::readReference(file, problem);
    require(loaded.fine.isApprox(pair.fine, 2e-16) && loaded.coarse.isApprox(pair.coarse, 2e-16),
        "Reference CSV does not preserve full independent conservative state.");
    auto wrong = p; wrong.end *= 2;
    invalid([&] { mixing::readReference(file, mixing::Problem(wrong)); });
    std::filesystem::remove(file);
  }
  invalid([&] { auto bad = p; bad.yLow = -1; mixing::Problem problem(bad); });
  invalid([&] { auto bad = p; bad.direction = "arbitrary"; mixing::Problem problem(bad); });
  const mixing::Problem problem(p);
  invalid([&] { mixing::Reference1D reference(problem.diffusion(), p.normal(), p.length, -1,
      [&](double phase) { return problem.initial(phase); }); });
}

void defaultInitialization() {
  const OrthonormalLegendre3D ref(3), analysis(9);
  const auto& line = ref.lineReference();
  const Eigen::MatrixXd inverse = line.vandermonde().colPivHouseholderQr().solve(
      Eigen::MatrixXd::Identity(line.numNodes(), line.numNodes()));
  Eigen::MatrixXd p(analysis.numNodes1D(), line.numNodes());
  for (int q = 0; q < p.rows(); ++q) p.row(q) = line.evalBasis(analysis.nodes1D()(q)).transpose() * inverse;
  for (const auto* direction : {"x", "diagonal"}) for (int k : {10, 20, 40}) {
    mixing::Parameters parameters; parameters.direction = direction; const mixing::Problem problem(parameters);
    // The phase only depends on the sum of global cell indices, modulo k.
    // These k representative cells cover every distinct polynomial in the
    // production cube without allocating or evolving that cube locally.
    for (int e = 0; e < k; ++e) {
      std::array<Eigen::VectorXd, 7> nodal, post;
      for (auto& values : nodal) values.resize(ref.numNodes());
      for (int q = 0; q < ref.numNodes(); ++q) {
        const Eigen::Vector3d x = parameters.length / k * Eigen::Vector3d(
            e + 0.5 * (ref.rNodes()(q) + 1), 0.5 * (ref.sNodes()(q) + 1), 0.5 * (ref.tNodes()(q) + 1));
        const auto state = problem.initial(x);
        for (int v = 0; v < 7; ++v) nodal[v](q) = state(v);
      }
      for (int v = 0; v < 7; ++v) post[v] = mixing::tensorInterpolate(nodal[v], p);
      for (int q = 0; q < analysis.numNodes(); ++q) {
        Eigen::VectorXd state(7); for (int v = 0; v < 7; ++v) state(v) = post[v](q);
        const auto message = std::string("Production initial polynomial loses admissibility: ") + direction + ", K=" + std::to_string(k);
        require(problem.equation().isAdmissible(state, 0, 1e-12, 1e-12, 1e-14), message.c_str());
      }
    }
  }
}
}  // namespace

int main() {
  try {
    scalarDiffusion(); physicalModel(); defaultInitialization();
    std::cout << "Air/He FD4 reference accuracy, periodicity, conservation, independent theta and CSV checks passed.\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
