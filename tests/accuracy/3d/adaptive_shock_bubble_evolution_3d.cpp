#include "examples/3d/navier_stokes/adaptive_planar_shock_bubble_3d.hpp"
#include <iostream>

int main(int argc, char** argv) {
  using namespace dgsem;
  namespace bubble = examples::adaptive_planar_bubble;
  MPIEnvironment mpi(argc, argv);
  const auto comm = mpi.communicator();
  auto require = [&](bool good, const char* message) {
    if (mpiAllReduceMin(good ? 1. : 0., comm) == 0)
      throw std::runtime_error(message);
  };
  try {
    OrthonormalLegendre3D ref(2);
    for (bool viscous : {false, true}) {
      examples::planar_shock_bubble::Parameters p;
      p.transport = viscous ? "chapman-enskog" : "inviscid";
      auto problem =
          std::make_shared<examples::planar_shock_bubble::Problem>(p);
      CartesianHexMesh3D roots(p.minimum.x(), p.maximum.x(), p.minimum.y(),
                               p.maximum.y(), p.minimum.z(), p.maximum.z(), 2,
                               1, 1, ref);
      auto setup = bubble::discretization(
          ref, roots, problem, examples::planar_shock_bubble::Scheme{});
      auto ids = uniformDistributedLeaves3D(2, 0, comm);
      std::vector<CellId3D> leaves;
      for (auto id : ids)
        if (id.rootId() == 1)
          for (int c = 0; c < 8; ++c)
            leaves.push_back(id.child(static_cast<OctChild3D>(c)));
        else
          leaves.push_back(id);
      auto forest =
          discoverDistributedOctForest3D(roots.topology(), leaves, comm);
      auto op = std::make_unique<DistributedAdaptiveDGSpatialOperator3D>(
          ref, roots, std::move(forest), setup.recipe.equation, setup.flux,
          setup.boundary, setup.recipe.volume, SourceTermFunction3D{}, comm);
      const auto& eq = problem->equation();
      auto field = op->sample([&](double x, double y,
                                  double z) -> Eigen::VectorXd {
        const double s = (x - p.minimum.x()) / (p.maximum.x() - p.minimum.x()),
                     fraction = .2 + .03 * s;
        const double pressure = p.pressure * (1 + .01 * s),
                     temperature = p.temperature * (1 + .02 * s);
        const double gas = (1 - fraction) * eq.gasConstants()(0) +
                           fraction * eq.gasConstants()(1);
        const double rho = pressure / (gas * temperature);
        return eq.primitiveToConservative(
            20 + 2 * s, 1 + y, 2 + z, pressure,
            rho * Eigen::Vector2d(1 - fraction, fraction));
      });
      op.reset();
      DistributedAdaptiveRuntime3D runtime(setup.recipe, std::move(field),
                                           comm);
      DistributedAdaptivePressureEquilibriumPositivityHook3D positive;
      Eigen::VectorXd integrated = Eigen::VectorXd::Zero(7);
      const auto baseline = runtime.hyperbolic().integral(runtime.state());
      for (int stage = 0; stage < 2; ++stage) {
        const auto cache = bubble::snapshotCache(runtime.hyperbolic(), roots);
        AdaptiveParabolicStatistics3D stats;
        runtime.parabolic()->computeParabolicRHS(runtime.state(), stage * 1e-10,
                                                 &stats);
        const double viscousBoundary =
            mpiAllReduceMax(stats.boundaryFluxIntegral.norm(), comm);
        if (viscous)
          require(viscousBoundary > 1e-12,
                  "NS budget test did not exercise nonzero physical boundary "
                  "transport");
        const auto before = runtime.hyperbolic().integral(runtime.state());
        auto step = bubble::advance(runtime, runtime.state(), stage * 1e-10,
                                    1e-10, viscous, positive, cache,
                                    *setup.boundary, *setup.flux, {});
        integrated += step.boundary;
        runtime.acceptState(std::move(step.state));
        const Eigen::VectorXd residual =
            runtime.hyperbolic().integral(runtime.state()) - baseline +
            integrated;
        bool balanced = true;
        for (int j = 0; j < 6; ++j)
          balanced =
              balanced && std::abs(residual(j)) <
                              3e-13 * std::max(1., std::abs(baseline(j)));
        require(balanced, "Accepted SSPRK3 boundary budget fails before/after "
                          "an NS mesh rebuild");
        if (stage == 0) {
          std::vector<AMRDecision3D> request(runtime.state().numElements());
          for (int e = 0; e < runtime.state().numElements(); ++e)
            request[e] = runtime.state().layout().cell(e).level()
                             ? AMRDecision3D::kCoarsen
                             : AMRDecision3D::kRefine;
          const auto old = runtime.hyperbolic().integral(runtime.state());
          DistributedAMROptions3D options;
          options.maximumLevel = 1;
          auto changed = runtime.adapt(request, options);
          require(
              changed.requestedRefinedParents == 1 &&
                  changed.coarsenedParents == 1,
              "Evolution did not rebuild both refined and coarsened NS caches");
          const Eigen::VectorXd delta =
              runtime.hyperbolic().integral(runtime.state()) - old;
          require(delta.cwiseAbs().maxCoeff() < 1e-10,
                  "Evolution transfer changed physical integrals");
        }
      }
      // Sampling ownership includes coarse/fine/root faces and the upper box
      // boundary. A globally unique positive-side leaf must own every point.
      for (double s : {0., .25, .5, .75, 1.}) {
        Eigen::Vector3d x = p.minimum + s * (p.maximum - p.minimum);
        const auto found =
            bubble::locate(runtime.state().layout(), p, {{2, 1, 1}}, 1, x);
        const double owners =
            mpiAllReduceSum(found.element >= 0 ? 1. : 0., comm);
        require(owners == 1,
                "Adaptive sampling has duplicate/missing interface ownership");
      }
      // Nodal writer is generic in the variable count and shares binary/zlib
      // encoding with fixed meshes. One element's 27 LGL nodes must survive.
      const auto directory =
          std::filesystem::temp_directory_path() /
          ("dgsem_adaptive_solution_" + std::to_string(mpi.size()) + "_" +
           std::to_string(viscous));
      AdaptiveField3D plot(2, ref.numNodes(), runtime.state().layout());
      const auto& h = runtime.hyperbolic();
      const auto& g = h.localGeometry().elements();
      for (int e = 0; e < plot.numElements(); ++e)
        for (int q = 0; q < ref.numNodes(); ++q) {
          int k = h.localKnownIndex(e);
          plot.var(0)(q, e) = g.x(q, k) + 2 * g.y(q, k);
          plot.var(1)(q, e) = 1;
        }
      VtuOutputOptions3D options;
      for (const std::string mode : {"ascii", "binary", "zlib"}) {
        if (mode == "zlib" && !vtuZlibCompressionAvailable3D())
          continue;
        options.format = mode == "ascii" ? VtuDataFormat3D::kAscii
                                         : VtuDataFormat3D::kAppendedRaw;
        options.compression =
            mode == "zlib" ? VtuCompression3D::kZlib : VtuCompression3D::kNone;
        writeDistributedAdaptiveSolutionVtu3D(
            directory / (mode + ".pvtu"), h, plot, {"linear", "constant"}, .125,
            runtime.meshRevision(), options);
      }
      std::ifstream input(mpiVtuPiecePath3D(directory, "ascii", mpi.rank()));
      std::stringstream contents;
      contents << input.rdbuf();
      const auto text = contents.str();
      require(text.find("NumberOfPoints=\"" +
                        std::to_string(plot.numElements() * ref.numNodes()) +
                        "\"") != std::string::npos &&
                  text.find("Name=\"morton_path\"") != std::string::npos &&
                  text.find("global_element_id") == std::string::npos &&
                  text.find("Name=\"mesh_revision\"") != std::string::npos,
              "Adaptive nodal output lost points or stable metadata");
      if (mpi.size() > 1) {
        bool caught = false;
        try {
          writeDistributedAdaptiveSolutionVtu3D(
              directory / "invalid.pvtu", h, plot,
              {mpi.isRoot() ? "a" : "b", "constant"}, 0, 0, options);
        } catch (const std::exception&) {
          caught = true;
        }
        require(caught,
                "Rank-dependent adaptive solution schemas were accepted");
      }
    }
    if (mpi.isRoot())
      std::cout << "Adaptive shock-bubble evolution: inviscid/NS stage "
                   "budgets, rebuilt BR1, unique sampling and nodal "
                   "ASCII/binary/zlib output passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "rank " << mpi.rank() << ": " << e.what() << '\n';
    return 1;
  }
}
