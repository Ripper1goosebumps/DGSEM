#include "examples/3d/navier_stokes/air_helium_shock_interface_3d.hpp"
#include "tests/common/test_utils_3d.hpp"

#include <iostream>

namespace {
using namespace dgsem;
using dgsem::test::require;
namespace shock = dgsem::examples::air_helium_shock;

double relativeDistance(const Field3D& a, const Field3D& b) {
  a.assertCompatible(b, "shock/interface comparison"); double result = 0;
  for (int v = 0; v < a.numVars(); ++v) {
    require(a.var(v).allFinite() && b.var(v).allFinite(), "Nonfinite shock/interface state.");
    result = std::max(result, (a.var(v) - b.var(v)).cwiseAbs().maxCoeff() /
        std::max(1., b.var(v).cwiseAbs().maxCoeff()));
  }
  return result;
}
void initialStates() {
  for (int axis = 0; axis < 3; ++axis) {
    shock::Parameters p; p.axis = axis; p.yLeft = 0; p.yRight = 1; shock::Problem problem(p);
    const auto& eq = problem.equation();
    const auto before = problem.ambient(), after = problem.shockedState();
    const Eigen::VectorXd jump = eq.normalFlux(after, p.normal()) - eq.normalFlux(before, p.normal()) -
        problem.shockSpeed() * (after - before);
    require(jump.head<6>().cwiseAbs().maxCoeff() < 3e-7, "Incident shock violates conservative Rankine--Hugoniot relations.");
    require(after(5) == 0 && before(5) == 0 && std::abs(after(6) - before(6)) < 1e-14,
        "Pure air shock invented helium or changed theta.");
    require(std::abs(eq.density(after) / eq.density(before) - 1.8620689655172413) < 1e-13,
        "Mach 1.5 compression is incorrect.");
    require(problem.nominalImpactTime() > 0.000005 && problem.nominalImpactTime() < 0.000006,
        "SI incident travel time is incorrect.");
    const auto helium = problem.initial(0.9);
    require(helium(4) == 0 && eq.massFractions(helium)(1) == 1, "Absent air was replaced with a trace species.");
    p.problem = "contact"; shock::Problem contact(p);
    for (double x : {0.1, 0.485, 0.5, 0.515, 0.9}) {
      const auto q = contact.initial(x);
      require(std::abs(eq.pressure(q) / p.pressure - 1) < 2e-15 &&
          std::abs(eq.temperature(q) / p.temperature - 1) < 2e-15 && eq.velocity(q).norm() == 0,
          "Initial material layer is not at uniform p/T/velocity.");
    }
    p.interfaceWidth = 0; shock::Problem sharp(p);
    require(sharp.initial(0.49)(5) == 0 && sharp.initial(0.51)(4) == 0, "Sharp material interface is not pure.");
    p.yLeft = 0.02; p.yRight = 0.98; p.problem = "shock-interface";
    shock::Problem mixture(p);
    const auto q1 = mixture.ambient(p.yLeft), q2 = mixture.shockedState();
    const Eigen::VectorXd mixedJump = eq.normalFlux(q2, p.normal()) - eq.normalFlux(q1, p.normal()) -
        mixture.shockSpeed() * (q2 - q1);
    require(mixedJump.head<6>().cwiseAbs().maxCoeff() < 3e-7 && std::abs(q2(6) - q1(6)) < 2e-15,
        "Mixture incident shock does not use its actual gamma/R/composition.");
    p.problem = "shock-mixture"; shock::Problem single(p);
    require(single.hasIncidentShock() && !single.hasMaterialLayer() &&
        (single.shockedState() - q2).norm() == 0 && single.shockSpeed() == mixture.shockSpeed(),
        "Isolated mixture shock does not match the interaction's incident shock.");
    for (double fraction : {0.1, 0.4, 0.5, 0.9})
      require(std::abs(eq.massFractions(single.initial(fraction))(1) - p.yLeft) < 1e-15,
          "Isolated mixture shock contains a material layer or silently uses pure air.");
    p.problem = "shock"; shock::Problem legacy(p);
    require(legacy.initialHelium(0.9) == 0 && legacy.upstreamFraction() == 0,
        "Legacy pure-air shock semantics changed.");
  }
}
void coupled(const MPIEnvironment& mpi, int axis) {
  shock::Parameters p; p.axis = axis; p.interfaceWidth = 0.08;
  const OrthonormalLegendre3D ref(2);
  std::array<int, 3> dims{{2, 2, 2}}; dims[axis] = 6;
  const auto makeMesh = [&](int rank, int ranks) {
    return buildStaticLocalCartesianMesh3D(0, p.length, 0, p.length, 0, p.length, dims[0], dims[1], dims[2], ref,
        StaticElementPartition3D(dims[0], dims[1], dims[2], rank, ranks), shock::periodicFaces(axis));
  };
  const auto local = makeMesh(mpi.rank(), mpi.size()), global = makeMesh(0, 1);
  const MPIInterfaceExchangeCache3D exchange(local, ref, mpi.communicator());
  for (const char* transport : {"constant", "chapman-enskog", "inviscid"}) {
    p.transport = transport; shock::Problem problem(p);
    const auto all = shock::sample(problem, ref, global.mesh());
    const auto u = extractLocalField3D(all, local);
    for (const char* mode : {"hybrid", "full-fv"}) {
      shock::Scheme scheme; scheme.mode = mode;
      const auto system = shock::makeSystem(ref, local, problem, scheme);
      const auto serial = shock::makeSystem(ref, global, problem, scheme);
      const auto rhs = system.spatial->computeRHSWithMPIInterfaceFaces(u, 0, local, exchange);
      const auto expected = extractLocalField3D(serial.spatial->computeRHS(all, 0), local);
      require(mpiAllReduceMax(relativeDistance(rhs, expected), mpi.communicator()) < 2e-12,
          "Shock/interface MPI RHS differs from serial.");
      const auto adv = system.spatial->hyperbolicOperator().computeHyperbolicRHSWithMPIInterfaceFaces(u, 0, local, exchange);
      const auto visc = system.br1->computeParabolicRHSWithMPIInterfaceFaces(u, 0, local, exchange);
      require(mpiAllReduceMax(relativeDistance(rhs, adv + visc), mpi.communicator()) < 1e-14,
          "HG scaled/omitted physical multicomponent transport.");
      if (p.transport == "inviscid") require(relativeDistance(rhs, adv) == 0, "Zero transport did not recover Euler exactly.");
      const auto gradient = system.br1->computeGradientWithMPIInterfaceFaces(u, 0, local, exchange);
      const auto alpha = shock::blending(system, u, local, exchange);
      const auto d = shock::analyze(problem, system, u, 0, gradient, alpha, local, exchange);
      require(d.relativeBalance.cwiseAbs().maxCoeff() < 5e-12, "Open-boundary conservative rate budget failed.");
      require(d.speciesFluxSum == 0 && d.thetaFlux == 0, "Species sum/theta viscous flux is nonzero.");
      require(d.alphaMax > 0, "Incident shock did not activate HG/FV.");
      if (p.transport != "inviscid") require(d.jHe > 0 && d.enthalpy > 0 && d.heat > 0,
          "Shock/interface did not exercise all physical scalar transport channels.");
      if (axis == 0 && p.transport == "chapman-enskog" && scheme.mode == "hybrid") {
        for (const auto& method : std::vector<std::shared_ptr<HyperbolicParabolicTimeIntegrator3D>>{
            std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>(), std::make_shared<RK4HyperbolicParabolicIntegrator3D>(),
            std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>()}) {
          auto actual = u, target = all;
          DGHyperbolicParabolicSolver3D solver(*system.spatial, method, std::make_shared<PressureEquilibriumPositivityHook3D>());
          DGHyperbolicParabolicSolver3D serialSolver(*serial.spatial, method, std::make_shared<PressureEquilibriumPositivityHook3D>());
          solver.advanceOneStepWithMPIInterfaceFaces(actual, 0, 0.000000001, local, exchange);
          serialSolver.advanceOneStep(target, 0, 0.000000001);
          require(mpiAllReduceMax(relativeDistance(actual, extractLocalField3D(target, local)), mpi.communicator()) < 5e-13,
              "Coupled seven-variable shock RK stages depend on MPI partition.");
        }
      }
    }
  }
  // Uniform mixture at the same open boundaries must stay uniform, even when
  // full-FV is selected and temperature/pressure-dependent transport is enabled.
  p.problem = "uniform"; p.transport = "chapman-enskog"; shock::Problem uniform(p);
  shock::Scheme scheme; scheme.mode = "full-fv";
  const auto system = shock::makeSystem(ref, local, uniform, scheme);
  const auto u = shock::sample(uniform, ref, local.mesh());
  const auto rhs = system.spatial->computeRHSWithMPIInterfaceFaces(u, 0, local, exchange);
  require(mpiAllReduceMax(relativeDistance(rhs, Field3D::zerosLike(rhs)), mpi.communicator()) < 2e-5,
      "Uniform open-boundary multicomponent flow has a large residual.");
  if (axis == 0) {
    // BR1 diffusion is not a positivity-preserving operator at pure plateaus.
    // With mean repair disabled, retries must still reject the invalid state.
    p.problem = "contact"; p.yLeft = 0; p.yRight = 1;
    shock::Problem pure(p); const auto pureSystem = shock::makeSystem(ref, local, pure, scheme);
    auto state = shock::sample(pure, ref, local.mesh()); const auto original = state;
    const auto pureRhs = pureSystem.spatial->computeRHSWithMPIInterfaceFaces(state, 0, local, exchange);
    double negativeMeanRate = 0;
    for (int e = 0; e < state.numElements(); ++e) {
      const Eigen::ArrayXd weights = ref.weights().array() * local.mesh().jacobians().col(e).array();
      for (int v : {4, 5}) if (state.var(v).col(e).isZero(0))
        negativeMeanRate = std::min(negativeMeanRate,
            (weights * pureRhs.var(v).col(e).array()).sum() / weights.sum());
    }
    require(mpiAllReduceMin(negativeMeanRate, mpi.communicator()) < -1e-8,
        "Pure-plateau limitation test no longer exercises a negative mean derivative; reassess the documented restriction.");
    DGHyperbolicParabolicSolver3D solver(*pureSystem.spatial, std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>(),
        std::make_shared<PressureEquilibriumPositivityHook3D>());
    HyperbolicParabolicStepRetryOptions3D retry; retry.maximumAttempts = 2;
    bool failed = false;
    try { solver.advanceOneStepWithMPIInterfaceFacesAndRetry(state, 0, 0.000000001, local, exchange, retry); }
    catch (const HyperbolicPositivityFailure3D&) { failed = true; }
    require(mpiAllReduceMin(failed ? 1. : 0., mpi.communicator()) == 1 && relativeDistance(state, original) == 0,
        "Pure-plateau BR1 failure was hidden or committed an invalid state.");
    const auto serialPure=shock::makeSystem(ref,global,pure,scheme);
    const auto all=shock::sample(pure,ref,global.mesh());
    for(const auto& method:std::vector<std::shared_ptr<HyperbolicParabolicTimeIntegrator3D>>{
        std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>(),std::make_shared<RK4HyperbolicParabolicIntegrator3D>(),
        std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>()}) {
      auto actual=original,expected=all;
      auto repair=std::make_shared<PressureEquilibriumPositivityHook3D>(0,1e-12,1e-12,1e-12,1e-7);
      DGHyperbolicParabolicSolver3D fixed(*pureSystem.spatial,method,repair),
          reference(*serialPure.spatial,method,std::make_shared<PressureEquilibriumPositivityHook3D>(0,1e-12,1e-12,1e-12,1e-7));
      const auto a=fixed.advanceOneStepWithMPIInterfaceFacesAndRetry(actual,0,0.000000001,local,exchange);
      const auto b=reference.advanceOneStepWithRetry(expected,0,0.000000001);
      require(a.acceptedTimeStep==b.acceptedTimeStep &&
          mpiAllReduceMax(relativeDistance(actual,extractLocalField3D(expected,local)),mpi.communicator())<2e-12,
          "Repaired pure-species RK/retry depends on MPI partition.");
      const auto stats=repair->globalCumulativeStatistics(mpi.communicator());
      require(stats.meanRepairedElements>0 && stats.redistributedSpeciesMass>0,"Pure BR1 step did not exercise conservative mean repair.");
      for(int e=0;e<actual.numElements();++e)for(int q=0;q<ref.numNodes();++q)
        require(pure.equation().isAdmissible(shock::stateAt(actual,q,e),0,1e-12,1e-12),"Repaired pure NS step is inadmissible.");
    }
  }
}
void planarPreservation(const MPIEnvironment& mpi) {
  const OrthonormalLegendre3D ref(3);
  for (int axis = 0; axis < 3; ++axis) {
    shock::Parameters p; p.axis = axis; p.interfaceWidth = 0;
    shock::Problem problem(p); std::array<int, 3> dims{{2, 2, 2}}; dims[axis] = 10;
    // Both the shock and sharp material surface coincide with element faces.
    const auto local = buildStaticLocalCartesianMesh3D(0, p.length, 0, p.length, 0, p.length,
        dims[0], dims[1], dims[2], ref, StaticElementPartition3D(dims[0], dims[1], dims[2], mpi.rank(), mpi.size()),
        shock::periodicFaces(axis));
    const MPIInterfaceExchangeCache3D exchange(local, ref, mpi.communicator());
    const auto system = shock::makeSystem(ref, local, problem, shock::Scheme{});
    const auto u = shock::sample(problem, ref, local.mesh());
    const auto rhs = system.spatial->computeRHSWithMPIInterfaceFaces(u, 0, local, exchange);
    double transverse = 0;
    for (int d = 0; d < 3; ++d) if (d != axis) transverse = std::max(transverse, rhs.var(d).cwiseAbs().maxCoeff());
    require(mpiAllReduceMax(transverse, mpi.communicator()) < 0.0001,
        "Face-aligned planar shock/material sampling generates transverse momentum.");
  }
}

void isolationChecks(const MPIEnvironment& mpi) {
  shock::Parameters p;
  const OrthonormalLegendre3D ref(3);
  const auto makeMesh = [&](int rank, int ranks) {
    return buildStaticLocalCartesianMesh3D(0, p.length, 0, p.length, 0, p.length, 10, 2, 2, ref,
        StaticElementPartition3D(10, 2, 2, rank, ranks), shock::periodicFaces(0));
  };
  const auto local = makeMesh(mpi.rank(), mpi.size()), global = makeMesh(0, 1);
  const MPIInterfaceExchangeCache3D exchange(local, ref, mpi.communicator());
  for (const char* name : {"contact", "shock-mixture"}) for (const char* transport : {"chapman-enskog", "inviscid"}) {
    p.problem = name; p.transport = transport;
    shock::Problem problem(p); shock::Scheme scheme;
    const auto system = shock::makeSystem(ref, local, problem, scheme);
    const auto serial = shock::makeSystem(ref, global, problem, scheme);
    const auto all = shock::sample(problem, ref, global.mesh());
    const auto initial = extractLocalField3D(all, local);
    auto actual = initial, expected = all;
    const auto method = std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>();
    DGHyperbolicParabolicSolver3D solver(*system.spatial, method,
        std::make_shared<PressureEquilibriumPositivityHook3D>());
    DGHyperbolicParabolicSolver3D reference(*serial.spatial, method,
        std::make_shared<PressureEquilibriumPositivityHook3D>());
    solver.advanceOneStepWithMPIInterfaceFaces(actual, 0, 1e-10, local, exchange);
    reference.advanceOneStep(expected, 0, 1e-10);
    require(mpiAllReduceMax(relativeDistance(actual, extractLocalField3D(expected, local)), mpi.communicator()) < 2e-12,
        "Isolated contact/single-shock RK step depends on MPI partition.");
    const auto gradient = system.br1->computeGradientWithMPIInterfaceFaces(actual, 1e-10, local, exchange);
    const auto alpha = shock::blending(system, actual, local, exchange);
    const auto d = shock::analyze(problem, system, actual, 1e-10, gradient, alpha, local, exchange);
    require(d.relativeBalance.cwiseAbs().maxCoeff() < 5e-12 && d.speciesFluxSum == 0 && d.thetaFlux == 0,
        "Isolated NS conservative budget/species/theta invariant failed.");
    require(d.closureMeanAbsolute <= d.closureRms + 1e-14 && d.closureRms <= d.closureRelative + 1e-14 &&
        d.temperaturePeakPosition >= 0 && d.temperaturePeakPosition <= p.length &&
        d.closurePeakPosition >= 0 && d.closurePeakPosition <= p.length,
        "Invalid global closure norm or extremum location.");
    if (p.problem == "shock-mixture")
      require(d.initialSpeciesRangeViolation < 2e-13 && d.jHe < 1e-10 && d.closureRelative < 2e-12,
          "Constant-composition shock generates species diffusion or EOS/theta mismatch.");
    if (p.problem == "contact" && p.transport == "inviscid")
      require(mpiAllReduceMax(relativeDistance(actual, initial), mpi.communicator()) < 2e-12 &&
          d.pressureAmbientDeviation / p.pressure < 2e-12,
          "Inviscid static material layer does not retain pressure/velocity equilibrium.");
    if (p.problem == "contact" && p.transport == "chapman-enskog")
      require(d.jHe > 0 && d.enthalpy > 0, "Isolated material layer does not exercise species diffusion/enthalpy.");
  }

  // One off-rank node has a known temperature maximum and relative closure.
  // Analytic volume weights catch rank-local norms or lost MPI peak positions.
  p.problem = "uniform"; p.transport = "inviscid";
  shock::Problem problem(p);
  const auto system = shock::makeSystem(ref, local, problem, shock::Scheme{});
  auto state = shock::sample(problem, ref, local.mesh());
  const int selected = global.mesh().numElements() - 1;
  auto point = problem.ambient(0.5); point(3) *= 5. / 3; point(6) *= 1.1;
  for (int e = 0; e < state.numElements(); ++e) if (local.globalElement(e) == selected)
    for (int v = 0; v < 7; ++v) state.var(v)(0, e) = point(v);
  const auto gradient = system.br1->computeGradientWithMPIInterfaceFaces(state, 0, local, exchange);
  const auto d = shock::analyze(problem, system, state, 0, gradient,
      shock::blending(system, state, local, exchange), local, exchange);
  const double fraction = ref.weights()(0) * global.mesh().jacobians()(0, selected) / std::pow(p.length, 3);
  const double position = global.mesh().x()(0, selected);
  require(std::abs(d.maximum(2) - 500) < 1e-10 && std::abs(d.closureRelative - 0.1) < 2e-14 &&
      std::abs(d.closureMeanAbsolute - 0.1 * fraction) < 2e-14 &&
      std::abs(d.closureRms - 0.1 * std::sqrt(fraction)) < 2e-14 &&
      std::abs(d.temperaturePeakPosition - position) < 1e-14 &&
      std::abs(d.closurePeakPosition - position) < 1e-14,
      "Global physical-weight closure diagnostics or remote extremum coordinates are incorrect.");
}
}  // namespace

int main(int argc, char** argv) {
  const dgsem::MPIEnvironment mpi(argc, argv);
  try {
    initialStates();
    planarPreservation(mpi);
    isolationChecks(mpi);
    for (int axis = 0; axis < 3; ++axis) coupled(mpi, axis);
    if (mpi.isRoot()) std::cout << "Air-helium incident RH, pure species, coupled HG/BR1 budgets and MPI/RK checks passed.\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Rank " << mpi.rank() << ": " << e.what() << '\n'; return 1;
  }
}
