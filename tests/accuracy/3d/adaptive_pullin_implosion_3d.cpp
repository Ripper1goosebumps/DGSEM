#include "examples/3d/navier_stokes/adaptive_pullin_air_helium_implosion_3d.hpp"
#include <iostream>

int main(int argc, char** argv) {
  using namespace dgsem;
  namespace model = examples::adaptive_pullin;
  namespace physical = examples::pullin_implosion;
  MPIEnvironment mpi(argc, argv);
  const auto comm = mpi.communicator();
  auto require = [&](bool good, const char* message) {
    if (mpiAllReduceMin(good ? 1. : 0., comm) == 0)
      throw std::runtime_error(message);
  };
  try {
    physical::Parameters p;
    p.endTime = 8e-9;
    p.dominantDegree = 4;
    p.projectionDepth = 1;
    p.backgroundOptions.intervals = 64;
    p.backgroundOptions.tableIntervals = 32;
    p.backgroundOptions.timeIntervals = 2;
    auto background = physical::prepareBackgroundWithMPI(p, mpi);
    auto problem = std::make_shared<physical::Problem>(p, background);
    OrthonormalLegendre3D ref(2);
    CartesianHexMesh3D roots(-p.halfWidth, p.halfWidth, -p.halfWidth,
                             p.halfWidth, -p.halfWidth, p.halfWidth, 2, 2, 2,
                             ref);
    auto setup = model::discretization(ref, roots, problem, false);
    auto forest = discoverDistributedOctForest3D(
        roots.topology(), uniformDistributedLeaves3D(8, 0, comm), comm);
    auto op = std::make_unique<DistributedAdaptiveDGSpatialOperator3D>(
        ref, roots, std::move(forest), setup.recipe.equation, setup.flux,
        setup.boundary, setup.recipe.volume, SourceTermFunction3D{}, comm);
    ShockBubbleInitialSamplingAudit3D audit;
    auto field = model::sampleInitial(*op, *problem, &audit);
    const auto original = physical::sampleInitial(*problem, ref, roots);
    double difference = 0;
    for (int e = 0; e < field.numElements(); ++e)
      for (int v = 0; v < 7; ++v)
        difference = std::max(
            difference, ((field.var(v).col(e) -
                          original.var(v).col(field.layout().cell(e).rootId()))
                             .array()
                             .abs() /
                         (1 + original.var(v)
                                  .col(field.layout().cell(e).rootId())
                                  .array()
                                  .abs()))
                            .maxCoeff());
    require(mpiAllReduceMax(difference, comm) < 3e-13 &&
                audit.relativeMeanResidual < 3e-13,
            "Adaptive Pullin initialization differs from original conservative "
            "nodal fit");
    // Full stage-time boundary coverage, including cube corners beyond the
    // sphere.
    for (double t : {0., .5 * p.endTime, p.endTime})
      require(problem->background(Eigen::Vector3d::Constant(p.halfWidth), t)
                  .allFinite(),
              "Full time-window background does not cover cube corner");
    op.reset();
    DistributedAdaptiveRuntime3D runtime(setup.recipe, std::move(field), comm);
    DistributedAdaptivePressureEquilibriumPositivityHook3D positive({}, 1e-7);
    auto cache = model::snapshotCache(runtime.hyperbolic(), roots);
    const auto initial = runtime.hyperbolic().integral(runtime.state());
    auto step =
        model::advance(runtime, runtime.state(), 0, 1e-10, true, positive,
                       cache, *setup.boundary, *setup.flux, {});
    runtime.acceptState(std::move(step.state));
    const Eigen::VectorXd budget =
        runtime.hyperbolic().integral(runtime.state()) - initial +
        step.boundary;
    bool balanced = true;
    for (int j = 0; j < 6; ++j)
      balanced = balanced && std::abs(budget(j)) <
                                 3e-13 * std::max(1., std::abs(initial(j)));
    require(balanced,
            "Pullin NS accepted-stage physical boundary budget failed");

    // Exact polynomial material sphere: test roots independently of the flow.
    // Independent nonuniform theta also detects accidental EOS reconstruction.
    auto manufactured = runtime.hyperbolic().sample(
        [&](double x, double y, double z) -> Eigen::VectorXd {
          Eigen::VectorXd q = Eigen::VectorXd::Zero(7);
          q(3) = 1e5;
          q(4) = 4;
          q(5) = 4 + (p.radius * p.radius - x * x - y * y - z * z) /
                         (p.halfWidth * p.halfWidth);
          q(6) = 2 + .1 * x / p.halfWidth;
          return q;
        });
    runtime.acceptState(std::move(manufactured));
    DistributedAMROptions3D options;
    options.maximumLevel = 1;
    std::vector<AMRDecision3D> mark(runtime.state().numElements(),
                                    AMRDecision3D::kKeep);
    for (int e = 0; e < int(mark.size()); ++e)
      if (runtime.state().layout().cell(e).rootId() == 7)
        mark[e] = AMRDecision3D::kRefine;
    runtime.adapt(mark, options);
    for (int pass = 0; pass < 2; ++pass) {
      const auto& h = runtime.hyperbolic();
      model::InterfaceRays rays(h, p, {{2, 2, 2}}, 1, 6, 12);
      const auto radii = rays.radii(runtime.state(), ref, comm);
      double error = 0;
      for (double r : radii)
        error = std::max(error, std::abs(r - p.radius));
      const auto shape = physical::interfaceStatistics(rays, radii);
      require(error < 2e-11 && shape.valid == 72 &&
                  std::abs(shape.validWeight - 1) < 1e-12,
              "Adaptive DG sphere root/coverage is wrong across nonconforming "
              "or MPI faces");
      auto profiles = model::radialProfiles(
          *problem, h, runtime.state(),
          h.computeBlendingWeights(runtime.state()), {{2, 2, 2}}, 1, 17);
      require(profiles.allFinite(),
              "Adaptive radial samples lost unique ownership");
      double thetaError = 0;
      const auto& g = h.localGeometry().elements();
      for (int e = 0; e < h.numElements(); ++e)
        for (int q = 0; q < ref.numNodes(); ++q)
          thetaError = std::max(
              thetaError,
              std::abs(runtime.state().var(6)(q, e) -
                       (2 + .1 * g.x(q, h.localKnownIndex(e)) / p.halfWidth)));
      require(mpiAllReduceMax(thetaError, comm) < 2e-12,
              "AMR transfer reconstructed independent theta");
      if (pass == 0) {
        std::vector<AMRDecision3D> decisions(h.numElements(),
                                             AMRDecision3D::kKeep);
        for (int e = 0; e < h.numElements(); ++e) {
          const auto id = h.layout().cell(e);
          if (id.rootId() == 7)
            decisions[e] = AMRDecision3D::kCoarsen;
          if (id.rootId() == 0)
            decisions[e] = AMRDecision3D::kRefine;
        }
        const auto before = h.integral(runtime.state());
        auto changed = runtime.adapt(decisions, options);
        require(
            changed.requestedRefinedParents == 1 &&
                changed.coarsenedParents == 1,
            "Pullin ray cache test did not refine and coarsen actual leaves");
        const Eigen::VectorXd delta =
            runtime.hyperbolic().integral(runtime.state()) - before;
        require(delta.cwiseAbs().maxCoeff() < 1e-10,
                "Pullin mesh rebuild changed integrated conservative "
                "variables/theta");
      }
    }
    if (mpi.isRoot())
      std::cout
          << "Adaptive Pullin: nodal initialization parity, full-time radial "
             "boundary, NS stage budget, polynomial sphere rays, "
             "refinement/coarsening/migration and independent theta passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "rank " << mpi.rank() << ": " << e.what() << '\n';
    return 1;
  }
}
