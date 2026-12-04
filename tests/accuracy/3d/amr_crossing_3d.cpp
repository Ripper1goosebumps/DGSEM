#include "examples/3d/amr/coarse_fine_crossing_3d.hpp"
#include <iostream>

int main(int argc, char** argv) {
  using namespace dgsem;
  using namespace dgsem::examples::amr_crossing3d;
  MPIEnvironment mpi(argc, argv);
  const auto comm = mpi.communicator();
  auto require = [&](bool good, const char* message) {
    if (mpiAllReduceMin(good ? 1. : 0., comm) == 0)
      throw std::runtime_error(message);
  };
  auto near = [&](double error, double tolerance, const char* message) {
    require(std::isfinite(error) && error < tolerance, message);
  };
  try {
    const OrthonormalLegendre3D ref(3);
    for (int axis = 0; axis < 3; ++axis)
      for (int direction : {-1, 1})
        for (const std::string name : {"contact", "shock"}) {
          Parameters p;
          p.problem = name;
          p.axis = axis;
          p.direction = direction;
          p.start = direction > 0 ? .47 : .53;
          p.finish = direction > 0 ? .8 : .2;
          auto problem = std::make_shared<Problem>(p);
          auto eq = std::make_shared<Equation>(problem->equation());
          const Eigen::Vector3d normal = Eigen::Vector3d::Unit(axis);
          const Eigen::VectorXd jump =
              eq->normalFlux(problem->behind(), normal) -
              eq->normalFlux(problem->ahead(), normal) -
              problem->speed() * (problem->behind() - problem->ahead());
          near(jump.head(6).cwiseAbs().maxCoeff(), 3e-13,
               "Analytic contact/shock violates conservative jump conditions");
          if (name == "shock")
            near(std::abs(problem->behind()(6) - problem->ahead()(6)), 2e-15,
                 "Homogeneous-mixture shock changed independent theta");
          std::array<int, 3> counts{{1, 1, 1}};
          counts[axis] = 2;
          std::array<double, 3> lengths{{.25, .25, .25}};
          lengths[axis] = 1;
          std::array<bool, 3> periodic{{true, true, true}};
          periodic[axis] = false;
          CartesianHexMesh3D roots(0, lengths[0], 0, lengths[1], 0, lengths[2],
                                   counts[0], counts[1], counts[2], ref,
                                   {periodic[0], periodic[1], periodic[2]});
          auto ids = uniformDistributedLeaves3D(2, 0, comm);
          std::vector<CellId3D> leaves;
          for (auto id : ids) {
            if (id.rootId() == 1)
              for (int child = 0; child < 8; ++child)
                leaves.push_back(id.child(static_cast<OctChild3D>(child)));
            else
              leaves.push_back(id);
          }
          auto forest =
              discoverDistributedOctForest3D(roots.topology(), leaves, comm);
          auto flux = std::make_shared<PressureEquilibriumHLLCFlux3D>();
          auto boundary = boundaries(problem);
          auto volume = std::make_shared<PressureEquilibriumVolumeIntegral3D>(
              std::make_shared<FluxDifferencingVolumeIntegral3D>(
                  std::make_shared<PressureEquilibriumSplitVolumeFlux3D>()),
              PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit);
          DistributedAdaptiveDGSpatialOperator3D initialOperator(
              ref, roots, std::move(forest), eq, flux, boundary, volume,
              SourceTermFunction3D{}, comm);
          auto u = initialState(initialOperator, *problem);
          const auto expected = Eigen::VectorXd(.0625 * problem->mean(0, 1, 0));
          near((initialOperator.integral(u) - expected).cwiseAbs().maxCoeff(),
               3e-15, "Cut-cell initialization biased the analytic integral");
          const auto hit = nextCrossing(initialOperator, roots, *problem, 0);
          near(std::abs(hit.time - (.5 - p.start) / problem->speed()), 2e-14,
               "Incorrect mortar crossing time");
          require(hit.from == (direction > 0 ? 0 : 1) &&
                      hit.to == (direction > 0 ? 1 : 0),
                  "Incorrect coarse/fine propagation direction");
          const auto rhs = initialOperator.computeRHS(u, 0);
          auto local =
              boundaryFluxLocal(initialOperator, u, *boundary, *flux, axis, 0);
          auto values = amr_mpi3d::reduceVector(
              std::vector<double>(local.data(), local.data() + local.size()),
              comm);
          const Eigen::VectorXd fluxIntegral =
              Eigen::Map<const Eigen::VectorXd>(values.data(), values.size());
          near((initialOperator.integral(rhs) + fluxIntegral)
                   .head(6)
                   .cwiseAbs()
                   .maxCoeff(),
               2e-13,
               "Mortar RHS violates independently integrated open-boundary "
               "flux");
          DistributedAdaptivePressureEquilibriumPositivityHook3D positive;
          auto step = advance(initialOperator, u, positive, *boundary, *flux,
                              axis, 0, 1e-5);
          const Eigen::VectorXd change = initialOperator.integral(step.state) -
                                         initialOperator.integral(u) +
                                         step.boundaryIntegral;
          near(change.head(6).cwiseAbs().maxCoeff(), 4e-15,
               "SSPRK3 stage-weighted boundary budget is inconsistent");
          DistributedAdaptiveDiscretization3D recipe{ref, &roots, eq, flux};
          recipe.volume = volume;
          recipe.boundary = boundary;
          DistributedAdaptiveRuntime3D runtime(recipe, std::move(step.state),
                                               comm);
          const auto before = runtime.hyperbolic().integral(runtime.state());
          std::vector<AMRDecision3D> requests(runtime.state().numElements());
          for (int e = 0; e < runtime.state().numElements(); ++e)
            requests[e] = runtime.state().layout().cell(e).level()
                              ? AMRDecision3D::kCoarsen
                              : AMRDecision3D::kRefine;
          DistributedAMROptions3D options;
          options.maximumLevel = 1;
          const auto stats = runtime.adapt(requests, options);
          require(stats.requestedRefinedParents == 1 &&
                      stats.coarsenedParents == 1,
                  "Discontinuity transfer did not refine and coarsen actual "
                  "families");
          near((runtime.hyperbolic().integral(runtime.state()) - before)
                   .cwiseAbs()
                   .maxCoeff(),
               4e-15, "Refine/coarsen/migration changed an integral");
          auto line = profile(runtime.hyperbolic(), runtime.state(), *eq, axis,
                              64, .0625);
          near(line.span.cwiseAbs().maxCoeff(), 2e-13,
               "Transverse variation introduced at coarse/fine interface");
          near(line.values.row(15).cwiseAbs().maxCoeff(), 1e-14,
               "Bounded nodal profile reports invalid states");
          if (name == "contact") {
            near((line.values.row(1).array() - 1).abs().maxCoeff(), 2e-13,
                 "Pressure equilibrium lost through material transfer");
            near((line.values.row(2).array() - 1).abs().maxCoeff(), 2e-13,
                 "Temperature equilibrium lost through material transfer");
          }
        }
    // Check the analytic tanh average independently using midpoint quadrature.
    Parameters smooth;
    smooth.interfaceWidth = .03;
    Problem problem(smooth);
    double integral = 0;
    const int points = 10000;
    for (int i = 0; i < points; ++i)
      integral += problem.marker((i + .5) / points, 0) / points;
    near(std::abs(integral - problem.markerIntegral(0, 1, 0)), 2e-12,
         "Smooth contact reference average is inconsistent");
    if (mpi.isRoot())
      std::cout << "AMR crossing: exact jumps, cut-cell means, both "
                   "directions/all axes, "
                   "open flux budgets, discontinuity transfers and transverse "
                   "symmetry passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "rank " << mpi.rank() << ": " << error.what() << '\n';
    return 1;
  }
}
