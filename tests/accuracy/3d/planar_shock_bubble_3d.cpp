#include "examples/3d/navier_stokes/planar_shock_bubble_output_3d.hpp"
#include "tests/common/test_utils_3d.hpp"

#include <iostream>

namespace {
using namespace dgsem;
using dgsem::test::require;
namespace bubble = dgsem::examples::planar_shock_bubble;

double distance(const Field3D& a, const Field3D& b) {
  a.assertCompatible(b, "bubble MPI comparison"); double difference = 0;
  for (int v = 0; v < a.numVars(); ++v) {
    require(a.var(v).allFinite() && b.var(v).allFinite(), "Nonfinite bubble field.");
    difference = std::max(difference, (a.var(v) - b.var(v)).cwiseAbs().maxCoeff() /
        std::max(1., b.var(v).cwiseAbs().maxCoeff()));
  }
  return difference;
}
StaticLocalMesh3D mesh(const bubble::Parameters& p, const OrthonormalLegendre3D& ref,
    std::array<int, 3> dims, int rank, int ranks) {
  return buildStaticLocalCartesianMesh3D(p.minimum.x(), p.maximum.x(), p.minimum.y(), p.maximum.y(),
      p.minimum.z(), p.maximum.z(), dims[0], dims[1], dims[2], ref,
      StaticElementPartition3D(dims[0], dims[1], dims[2], rank, ranks));
}
void physics() {
  bubble::Parameters p; const bubble::Problem problem(p); const auto& eq = problem.equation();
  require(std::abs(eq.density(problem.air()) - 1.204512078339058) < 2e-14 &&
      std::abs(eq.density(problem.helium()) - .16645361444372042) < 2e-14,
      "JFM pre-shock EOS properties differ from the 293 K prescription.");
  require(std::abs(eq.pressure(problem.shocked()) - 316613.17955814913) < 2e-8 &&
      std::abs(eq.velocityX(problem.shocked()) - 310.2002710730381) < 2e-11,
      "JFM incident shock is incorrect.");
  const Eigen::Vector3d normal = Eigen::Vector3d::UnitX();
  const auto f1 = eq.normalFlux(problem.air(), normal), f2 = eq.normalFlux(problem.shocked(), normal);
  const Eigen::VectorXd jump = f2 - f1 - problem.shockSpeed() * (problem.shocked() - problem.air());
  for (int v = 0; v < 6; ++v)
    require(std::abs(jump(v)) / std::max({1., std::abs(f1(v)), std::abs(f2(v))}) < 2e-14,
        "Incident shock violates conservative Rankine-Hugoniot conditions.");
  require(problem.air()(5) == 0 && problem.helium()(4) == 0 && problem.shocked()(5) == 0,
      "Pure gas initial states contain invented trace species.");
  for (double f : {0., .001, .1, .5, .9, 1.}) {
    const auto q = problem.mixture(f);
    require(std::abs(eq.pressure(q) / p.pressure - 1) < 1e-14 &&
        std::abs(eq.temperature(q) / p.temperature - 1) < 1e-14 &&
        std::abs(problem.moleFraction(q) - f) < 1e-14 && eq.velocity(q).isZero(0),
        "Volume-average initialization violates common p/T or confuses volume and mass fraction.");
  }
  require(std::abs(eq.massFractions(problem.mixture(.5))(1) - .5) > .3,
      "Volume fraction was silently interpreted as helium mass fraction.");
  require(std::abs(problem.impactTime() - .00005136584406842702) < 1e-17 &&
      std::abs(problem.physicalTime(25) - .000523836082163665) < 1e-16 &&
      std::abs(problem.tau(problem.physicalTime(2)) - 2) < 1e-14,
      "Shock-to-center distance or impact-relative clock is incorrect.");
  require((problem.background({.01, 0, 0}, 0) - problem.shocked()).norm() == 0 &&
      (problem.background({.03, 0, 0}, 0) - problem.air()).norm() == 0 &&
      (problem.background({.03, 0, 0}, .0001) - problem.shocked()).norm() == 0,
      "Characteristic farfield reference does not follow the incident shock.");
}

void geometry(const MPIEnvironment& mpi) {
  const bubble::Problem problem({}); const auto& p = problem.parameters();
  const OrthonormalLegendre3D ref(3);
  const auto local = mesh(p, ref, {16, 8, 8}, mpi.rank(), mpi.size());
  const auto u = bubble::sample(problem, ref, local.mesh());
  double volume = 0, pureAir = 0, pureHe = 0, cut = 0;
  for (int e = 0; e < u.numElements(); ++e) for (int q = 0; q < ref.numNodes(); ++q) {
    const auto state = bubble::stateAt(u, q, e); const double f = problem.moleFraction(state);
    volume += ref.weights()(q) * local.mesh().jacobians()(q, e) * f;
    pureAir += f == 0; pureHe += f == 1; cut += f > 0 && f < 1;
    require(problem.equation().isAdmissible(state, 0, 1e-12), "Geometric initialization is inadmissible.");
    if (problem.equation().velocityX(state) == 0)
      require(std::abs(problem.equation().temperature(state) / p.temperature - 1) < 1e-14 &&
          std::abs(problem.equation().pressure(state) / p.pressure - 1) < 1e-14,
          "Cut-sphere initial p/T equilibrium failed.");
  }
  volume = mpiAllReduceSum(volume, mpi.communicator());
  require(std::abs(volume / problem.analyticVolume() - 1) < .03,
      "Subcell geometric sphere volume is inconsistent with its analytic volume.");
  for (double count : {pureAir, pureHe, cut})
    require(mpiAllReduceSum(count, mpi.communicator()) > 0, "Geometry test did not cover pure and cut subcells.");

  // Interpolation must reproduce affine fields, preserve convex bounds and
  // select one element deterministically on grid faces, including the box end.
  const std::array<int, 3> dims{{16, 8, 8}};
  Field3D fields(bubble::kPlotVariables, ref.numNodes(), u.numElements());
  for (int e = 0; e < u.numElements(); ++e) for (int q = 0; q < ref.numNodes(); ++q)
    for (int v = 0; v < fields.numVars(); ++v)
      fields.var(v)(q, e) = 2 + local.mesh().x()(q, e) + 3 * local.mesh().y()(q, e) - local.mesh().z()(q, e);
  for (const Eigen::Vector3d x : {p.minimum, p.maximum, p.center, Eigen::Vector3d(.05, .012, -.007)}) {
    Eigen::Vector3d logical; const int g = bubble::pointElement(p, dims, x, logical);
    const bool own = local.partition().ownsGlobalElement(g);
    require(mpiAllReduceSum(own ? 1 : 0, mpi.communicator()) == 1, "Sample point has missing/duplicate MPI ownership.");
    if (own) {
      const auto value = bubble::interpolateLinear(fields, ref, local.localElement(g), logical);
      require(std::abs(value(0) - (2 + x.x() + 3 * x.y() - x.z())) < 2e-14,
          "Trilinear slice sampling does not reproduce an affine field.");
    }
  }
}

void inflowTemperature() {
  const OrthonormalLegendre3D ref(3);
  const auto mesh = std::make_shared<CartesianHexMesh3D>(
      0, 1, 0, 1, 0, 1, 1, 1, 1, ref, CartesianPeriodicFaces3D{false, true, true});
  const auto equation = std::make_shared<bubble::Equation>(
      Eigen::Vector2d(1.4, 5.0 / 3.0), Eigen::Vector2d(287, 2077));
  constexpr double speed = 2000, pressure = 86100, end = .002;
  const auto inflow = equation->primitiveToConservative(
      speed, 0, 0, pressure, Eigen::Vector2d(1, 0));
  Field3D initial(7, ref.numNodes(), 1), uniform(7, ref.numNodes(), 1);
  for (int v = 0; v < uniform.numVars(); ++v) uniform.var(v).setConstant(inflow(v));
  for (int q = 0; q < ref.numNodes(); ++q) {
    const auto state = equation->primitiveToConservative(
        speed, 0, 0, pressure, Eigen::Vector2d(1 + .2 * mesh->x()(q, 0), 0));
    for (int v = 0; v < initial.numVars(); ++v) initial.var(v)(q, 0) = state(v);
  }

  // The exact solution transports an isobaric density slope out of the box.
  // The prescribed inflow replaces it with uniform 300 K air, so T <= 300 K.
  for (bool characteristic : {false, true}) {
    const auto boundary = std::make_shared<HyperbolicBoundaryRegistry3D>();
    const auto extrapolate = std::make_shared<PressureEquilibriumExtrapolateBoundary3D>();
    boundary->registerBoundary("right", extrapolate);
    if (characteristic)
      boundary->registerBoundary("left", makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(inflow).hyperbolic);
    else
      boundary->registerBoundary("left", extrapolate);
    const auto flux = std::make_shared<PressureEquilibriumHLLCFlux3D>();
    const auto split = std::make_shared<FluxDifferencingVolumeIntegral3D>(
        std::make_shared<PressureEquilibriumSplitVolumeFlux3D>());
    const auto hg = std::make_shared<VolumeIntegralShockCapturingHG3D>(
        HennemannGassnerShockIndicator3D(1, .001, true), split, flux);
    const auto volume = std::make_shared<PressureEquilibriumVolumeIntegral3D>(
        hg, PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit);
    const DGSpatialOperator3D spatial(ref, mesh, equation, flux, boundary, volume);
    const DGSolver3D solver(spatial, std::make_shared<SSPRK3Integrator3D>(),
        std::make_shared<PressureEquilibriumPositivityHook3D>());
    auto state = initial;
    double time = 0, temperatureMax = 300;
    while (time < end) {
      const double dt = std::min(end - time, solver.estimateHyperbolicDt(state, .08));
      time += solver.advanceOneStepHyperbolicWithRetry(state, time, dt).acceptedTimeStep;
      for (int q = 0; q < ref.numNodes(); ++q)
        temperatureMax = std::max(temperatureMax, equation->temperature(bubble::stateAt(state, q, 0)));
    }
    require(flux->fallbackCount() == 0, "The smooth inflow regression unexpectedly used a flux fallback.");
    if (characteristic) {
      require(temperatureMax < 310, "The characteristic inflow produced an excessive temperature overshoot.");
      require(distance(state, uniform) < 1e-3,
          "The prescribed inflow did not replace the outgoing density perturbation.");
    } else {
      require(std::abs(temperatureMax / 1500 - 1) < 1e-8,
          "The extrapolation control did not reproduce the continued density slope.");
    }
  }
}

void coupled(const MPIEnvironment& mpi) {
  bubble::Parameters p; const OrthonormalLegendre3D ref(2);
  for (const char* transport : {"inviscid", "chapman-enskog"}) {
    p.transport = transport; const bubble::Problem problem(p);
    const auto local = mesh(p, ref, {8, 4, 4}, mpi.rank(), mpi.size());
    const auto global = mesh(p, ref, {8, 4, 4}, 0, 1);
    const MPIInterfaceExchangeCache3D exchange(local, ref, mpi.communicator());
    const auto all = bubble::sample(problem, ref, global.mesh());
    const auto initial = bubble::sample(problem, ref, local.mesh());
    require(mpiAllReduceMax(distance(initial, extractLocalField3D(all, local)), mpi.communicator()) < 1e-14,
        "Local initialization depends on MPI partition.");
    for (const char* mode : {"hybrid", "full-fv"}) {
      bubble::Scheme scheme; scheme.mode = mode;
      const auto s = bubble::makeSystem(ref, local, problem, scheme);
      const auto serial = bubble::makeSystem(ref, global, problem, scheme);
      require(bool(s.coupled) == (p.transport != "inviscid"), "Inviscid mode still advances the BR1 operator.");
      const auto actual = s.coupled ? s.coupled->computeRHSWithMPIInterfaceFaces(initial, 0, local, exchange) :
          s.hyperbolic->computeHyperbolicRHSWithMPIInterfaceFaces(initial, 0, local, exchange);
      const auto expected = serial.coupled ? serial.coupled->computeRHS(all, 0) : serial.hyperbolic->computeHyperbolicRHS(all, 0);
      require(mpiAllReduceMax(distance(actual, extractLocalField3D(expected, local)), mpi.communicator()) < 5e-12,
          "Spherical-interface MPI RHS differs from serial.");
      const auto gradient = s.br1->computeGradientWithMPIInterfaceFaces(initial, 0, local, exchange);
      const auto alpha = bubble::blending(s, initial, local, exchange);
      const auto d = bubble::analyze(problem, s, initial, 0, gradient, alpha, local, exchange);
      require(d.relativeBalance.cwiseAbs().maxCoeff() < 5e-12 && d.maximum(13) > 0,
          "Six-face open conservative budgets or shock activation failed.");
      const auto& hot = d.temperaturePeak;
      require(hot.globalElement >= 0 && hot.globalElement < all.numElements() &&
          hot.node >= 0 && hot.node < ref.numNodes(), "Invalid global temperature peak location.");
      const auto hotState = bubble::stateAt(all, hot.node, hot.globalElement);
      require(std::abs(problem.equation().temperature(hotState) - d.maximum(5)) < 1e-10 &&
          std::abs(problem.equation().density(hotState) - hot.density) < 1e-12,
          "Temperature peak and its reported state are from different nodes.");
      auto u = initial, reference = all;
      auto hook = std::make_shared<PressureEquilibriumPositivityHook3D>(0, 1e-12, 1e-12, 1e-12, 1e-7);
      auto serialHook = std::make_shared<PressureEquilibriumPositivityHook3D>(0, 1e-12, 1e-12, 1e-12, 1e-7);
      const double dt = p.transport == "inviscid" ? 1e-9 : 1e-11;
      if (s.coupled) {
        auto method = std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>();
        DGHyperbolicParabolicSolver3D solver(*s.coupled, method, hook), target(*serial.coupled, method, serialHook);
        solver.advanceOneStepWithMPIInterfaceFaces(u, 0, dt, local, exchange);
        target.advanceOneStep(reference, 0, dt);
      } else {
        auto method = std::make_shared<SSPRK3Integrator3D>();
        DGSolver3D solver(*s.hyperbolic, method, hook), target(*serial.hyperbolic, method, serialHook);
        solver.advanceOneStepHyperbolicWithMPIInterfaceFaces(u, 0, dt, local, exchange);
        target.advanceOneStepHyperbolic(reference, 0, dt);
      }
      require(mpiAllReduceMax(distance(u, extractLocalField3D(reference, local)), mpi.communicator()) < 5e-12,
          "Spherical bubble stage positivity/RK depends on MPI partition.");
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  const MPIEnvironment mpi(argc, argv);
  try {
    physics(); geometry(mpi); inflowTemperature(); coupled(mpi);
    if (mpi.isRoot()) std::cout << "Planar shock/bubble EOS, RH, geometry, inflow temperature, MPI and open budgets verified\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Rank " << mpi.rank() << ": " << e.what() << '\n'; return 1;
  }
}
