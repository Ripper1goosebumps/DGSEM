#include "dgsem3d.hpp"
#include "dgsem/core/3d/amr/adaptive_mpi_collective_guard_3d.hpp"
#include <iostream>

int main(int argc, char** argv) {
  using namespace dgsem;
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
    auto eq =
        std::make_shared<PressureEquilibriumMulticomponentEulerEquation3D>(
            Eigen::Vector2d(1.4, 5. / 3), Eigen::Vector2d(1, 2077. / 287));
    const auto air =
        eq->primitiveToConservative(0, 0, 0, 1, Eigen::Vector2d(1, 0));
    const auto he = eq->primitiveToConservative(
        0, 0, 0, 1, Eigen::Vector2d(0, 287. / 2077));
    const OrthonormalLegendre3D ref(2);
    auto boundary = std::make_shared<HyperbolicBoundaryRegistry3D>();
    for (const char* name : {"left", "right", "bottom", "top", "back", "front"})
      boundary->registerBoundary(
          name, std::make_shared<PressureEquilibriumExtrapolateBoundary3D>());
    CartesianHexMesh3D roots(0, 1, 0, 1, 0, 1, 4, 1, 1, ref);
    auto make = [&](const std::vector<CellId3D>& ids) {
      auto f = discoverDistributedOctForest3D(roots.topology(), ids, comm);
      auto volume = std::make_shared<PressureEquilibriumVolumeIntegral3D>(
          std::make_shared<FluxDifferencingVolumeIntegral3D>(
              std::make_shared<PressureEquilibriumSplitVolumeFlux3D>()),
          PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit);
      return std::make_unique<DistributedAdaptiveDGSpatialOperator3D>(
          ref, roots, std::move(f), eq,
          std::make_shared<PressureEquilibriumHLLCFlux3D>(), boundary, volume,
          SourceTermFunction3D{}, comm);
    };
    auto ids = uniformDistributedLeaves3D(4, 0, comm);
    auto op = make(ids);
    auto constant = op->sample([&](double, double, double) { return air; });
    ShockBubbleAMRIndicatorConfig3D config;
    config.hg = false;
    config.bufferLayers = 0;
    auto quiet = computeShockBubbleAMRIndicators3D(*op, roots.topology(),
                                                   constant, config);
    near(quiet.combined.size() ? quiet.combined.maxCoeff() : 0, 2e-13,
         "Uniform state spuriously activates shock-bubble AMR");
    auto contact = constant;
    for (int e = 0; e < contact.numElements(); ++e)
      for (int q = 0; q < ref.numNodes(); ++q)
        for (int v = 0; v < 7; ++v)
          contact.var(v)(q, e) =
              contact.layout().cell(e).rootId() < 2 ? air(v) : he(v);
    const auto material = computeShockBubbleAMRIndicators3D(
        *op, roots.topology(), contact, config);
    bool contactDetected = true;
    for (int e = 0; e < contact.numElements(); ++e) {
      const auto root = contact.layout().cell(e).rootId();
      contactDetected =
          contactDetected &&
          material.material(e) > (root == 1 || root == 2 ? 9.9 : -1);
    }
    require(contactDetected, "Face-aligned material jump was missed");
    near(material.pressure.size() ? material.pressure.maxCoeff() : 0, 1e-13,
         "Material contact misidentified as a pressure jump");
    Eigen::VectorXd seed = Eigen::VectorXd::Zero(op->numElements());
    for (int e = 0; e < seed.size(); ++e)
      if (op->layout().cell(e).rootId() == 0)
        seed(e) = 8;
    const auto buffer =
        bufferAdaptiveCellValues3D(*op, roots.topology(), seed, 2, .5);
    double bufferError = 0;
    for (int e = 0; e < seed.size(); ++e) {
      const double expected[] = {8, 4, 2, 0};
      bufferError = std::max(
          bufferError,
          std::abs(buffer(e) - expected[op->layout().cell(e).rootId()]));
    }
    near(bufferError, 1e-14,
         "MPI buffer is not a synchronous two-hop dilation");
    // Level metadata must cross MPI faces without weighted-mean roundoff.
    // The former mean-based exchange turned 3 into 3+eps on N=3 cells with
    // SI-sized geometry, so initial AMR kept issuing impossible requests at
    // max_level=3. Test non-power-of-two levels and fractional decay as well.
    {
      const OrthonormalLegendre3D cubic(3);
      CartesianHexMesh3D dimensional(0,.4064,-.1016,.1016,-.1016,.1016,
                                    4,2,2,cubic);
      auto f=discoverDistributedOctForest3D(dimensional.topology(),
          uniformDistributedLeaves3D(16,0,comm),comm);
      DistributedAdaptiveDGSpatialOperator3D scalar(
          cubic,dimensional,std::move(f),eq,
          std::make_shared<PressureEquilibriumHLLCFlux3D>(),boundary,
          std::make_shared<PressureEquilibriumVolumeIntegral3D>(
              std::make_shared<StandardVolumeIntegral3D>()),
          SourceTermFunction3D{},comm);
      for(double value:{3.,5.,6.,.3}) {
        const auto seed=Eigen::VectorXd::Constant(scalar.numElements(),value);
        const auto exact=bufferAdaptiveCellValues3D(
            scalar,dimensional.topology(),seed,2,1);
        require((exact.array()==value).all(),
                "MPI scalar buffering changed constant level metadata");
      }
    }
    auto shock = constant;
    const double mach = 1.5,
                 compression = 2.4 * mach * mach / (.4 * mach * mach + 2),
                 pBehind = 1 + 2 * 1.4 * (mach * mach - 1) / 2.4;
    const auto post = eq->primitiveToConservative(
        mach * std::sqrt(1.4) * (1 - 1 / compression), 0, 0, pBehind,
        Eigen::Vector2d(compression, 0));
    for (int e = 0; e < shock.numElements(); ++e)
      for (int q = 0; q < ref.numNodes(); ++q)
        for (int v = 0; v < 7; ++v)
          shock.var(v)(q, e) =
              shock.layout().cell(e).rootId() < 2 ? post(v) : air(v);
    const auto shocked =
        computeShockBubbleAMRIndicators3D(*op, roots.topology(), shock, config);
    bool shockDetected = true;
    for (int e = 0; e < shock.numElements(); ++e)
      if (shock.layout().cell(e).rootId() == 1 ||
          shock.layout().cell(e).rootId() == 2)
        shockDetected = shockDetected && shocked.pressure(e) > 1 &&
                        shocked.compression(e) > 0;
    require(shockDetected,
            "Face-aligned shock pressure/compression jump was missed");
    near(shocked.material.size() ? shocked.material.maxCoeff() : 0, 1e-14,
         "Homogeneous shock creates a material-interface signal");
    ShockBubblePointInitializer3D shockPoint =
        [&](const Eigen::Vector3d& x,
            const CartesianCellBounds3D&) -> Eigen::VectorXd {
      return x.x() < .37 ? post : air;
    };
    ShockBubbleMeanInitializer3D shockMean =
        [&](const CartesianCellBounds3D& b) -> Eigen::VectorXd {
      const double fraction =
          std::clamp((.37 - b.low.x()) / (b.high.x() - b.low.x()), 0., 1.);
      return fraction * post + (1 - fraction) * air;
    };
    ShockBubbleInitialSamplingAudit3D shockAudit;
    const auto projectedShock =
        sampleShockBubbleInitial3D(*op, shockPoint, shockMean, &shockAudit);
    double boundViolation = 0;
    for (int e = 0; e < projectedShock.numElements(); ++e)
      for (int q = 0; q < ref.numNodes(); ++q) {
        Eigen::VectorXd v(7);
        for (int a = 0; a < 7; ++a)
          v(a) = projectedShock.var(a)(q, e);
        const double p = eq->pressure(v), T = eq->temperature(v);
        boundViolation = std::max({boundViolation, 1 - p, p - pBehind, 1 - T,
                                   T - eq->temperature(post)});
      }
    near(boundViolation, 2e-12,
         "Conservative shock startup fit created extra p/T overshoot");
    near(shockAudit.relativeMeanResidual, 2e-14,
         "Bounded shock startup changed the independent mean");
    // Same jump on four-fine-face mortars, including empty owner ranks.
    std::vector<CellId3D> split;
    for (auto id : ids)
      if (id.rootId() == 2)
        for (int c = 0; c < 8; ++c)
          split.push_back(id.child(static_cast<OctChild3D>(c)));
      else
        split.push_back(id);
    auto mortar = make(split);
    auto sharp = mortar->sample([&](double, double, double) { return air; });
    for (int e = 0; e < sharp.numElements(); ++e)
      for (int q = 0; q < ref.numNodes(); ++q)
        for (int v = 0; v < 7; ++v)
          sharp.var(v)(q, e) =
              sharp.layout().cell(e).rootId() < 2 ? air(v) : he(v);
    const auto m = computeShockBubbleAMRIndicators3D(*mortar, roots.topology(),
                                                     sharp, config);
    double detectedFine = 0;
    for (int e = 0; e < sharp.numElements(); ++e)
      if (sharp.layout().cell(e).rootId() == 2 && m.material(e) > 9.9)
        ++detectedFine;
    near(std::abs(mpiAllReduceSum(detectedFine, comm) - 4), 1e-14,
         "Material sensor did not reach all four fine mortar faces");

    ShockBubbleInitialGeometry3D geometry;
    geometry.bubbleCenter = {.213, .317, .411};
    geometry.bubbleRadiusMinimum = geometry.bubbleRadiusMaximum = .01;
    geometry.interfaceLevel = 2;
    geometry.shockLevel = 0;
    geometry.shockPosition = 2;
    require(geometry.targetLevel(
                {Eigen::Vector3d::Zero(), Eigen::Vector3d::Ones()}) == 2,
            "Subcell bubble hidden between nodes was missed by geometry");
    require(geometry.targetLevel(
                {Eigen::Vector3d::Constant(.8), Eigen::Vector3d::Ones()}) == 0,
            "Sphere geometry marks a far-field box");
    geometry.bubbleRadiusMinimum = .005;
    geometry.bubbleRadiusMaximum = .02;
    require(geometry.targetLevel({{.222, .312, .406}, {.225, .322, .416}}) == 2,
            "Perturbation envelope was not protected");

    ShockBubblePointInitializer3D point =
        [&](const Eigen::Vector3d& x,
            const CartesianCellBounds3D&) -> Eigen::VectorXd {
      const double f = .2 + .1 * std::pow(x.x(), 4);
      return (1 - f) * air + f * he;
    };
    ShockBubbleMeanInitializer3D average =
        [&](const CartesianCellBounds3D& b) -> Eigen::VectorXd {
      const double f =
          .2 + .1 * (std::pow(b.high.x(), 5) - std::pow(b.low.x(), 5)) /
                   (5 * (b.high.x() - b.low.x()));
      return (1 - f) * air + f * he;
    };
    ShockBubbleInitialSamplingAudit3D audit;
    auto initial = sampleShockBubbleInitial3D(*op, point, average, &audit);
    near(audit.relativeMeanResidual, 2e-14,
         "Conservative startup mean fit is inconsistent");
    near((op->integral(initial) -
          average({Eigen::Vector3d::Zero(), Eigen::Vector3d::Ones()}))
             .cwiseAbs()
             .maxCoeff(),
         2e-14, "Initial projection biases species/energy/theta integrals");
    DistributedAdaptiveDiscretization3D recipe{
        ref, &roots, eq, std::make_shared<PressureEquilibriumHLLCFlux3D>()};
    recipe.boundary = boundary;
    recipe.volume = std::make_shared<PressureEquilibriumVolumeIntegral3D>(
        std::make_shared<FluxDifferencingVolumeIntegral3D>(
            std::make_shared<PressureEquilibriumSplitVolumeFlux3D>()),
        PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit);
    DistributedAdaptiveRuntime3D runtime(recipe, std::move(initial), comm);
    ShockBubbleInitialAMRConfig3D options;
    options.indicator.material = options.indicator.pressure =
        options.indicator.density = options.indicator.compression =
            options.indicator.vorticity = options.indicator.hg = false;
    options.geometryBufferLayers = 0;
    options.adaptation.maximumGlobalLeaves = 10000;
    int observed = 0;
    const auto initialized = initializeShockBubbleAMR3D(
        runtime, roots, geometry, point, average, options,
        [&](const ShockBubbleInitialAMRPass3D& p) {
          ++observed;
          near(p.transferredIntegralChange.cwiseAbs().maxCoeff(), 3e-14,
               "Startup transfer is not conservative");
          near(p.sampling.relativeMeanResidual, 3e-14,
               "Resampled initial mean residual grew");
        });
    require(initialized.passes >= 2 && observed == initialized.passes,
            "Initial AMR did not iterate to the target level");
    const auto fresh =
        sampleShockBubbleInitial3D(runtime.hyperbolic(), point, average);
    near((fresh.var(5) - runtime.state().var(5)).norm(), 1e-14,
         "Settled initial field was not resampled");
    near((initialized.baselineIntegral -
          runtime.hyperbolic().integral(runtime.state()))
             .norm(),
         1e-14, "Conservation baseline does not use the final initial mesh");
    double pError = 0, tError = 0;
    for (int e = 0; e < runtime.state().numElements(); ++e)
      for (int q = 0; q < ref.numNodes(); ++q) {
        Eigen::VectorXd v(7);
        for (int j = 0; j < 7; ++j)
          v(j) = runtime.state().var(j)(q, e);
        pError = std::max(pError, std::abs(eq->pressure(v) - 1));
        tError = std::max(tError, std::abs(eq->temperature(v) - 1));
      }
    near(pError, 3e-14,
         "Initial refinement destroys contact pressure equilibrium");
    near(tError, 3e-14,
         "Initial refinement destroys contact temperature equilibrium");
    // Exact solid-body rotation: physical curl is (0,0,0.2). Both unit and
    // millimetre boxes must give the same dimensionless result; empty ranks
    // participate even though there is only one global leaf.
    for (double length : {1., .001}) {
      CartesianHexMesh3D box(0, length, 0, length, 0, length, 1, 1, 1, ref);
      auto f = discoverDistributedOctForest3D(
          box.topology(), uniformDistributedLeaves3D(1, 0, comm), comm);
      DistributedAdaptiveDGSpatialOperator3D rotation(
          ref, box, std::move(f), eq,
          std::make_shared<PressureEquilibriumHLLCFlux3D>(), boundary,
          recipe.volume);
      auto u =
          rotation.sample([&](double x, double y, double) -> Eigen::VectorXd {
            return eq->primitiveToConservative(-.1 * (y / length - .5),
                                               .1 * (x / length - .5), 0, 1,
                                               Eigen::Vector2d(1, 0));
          });
      const auto vort = computeShockBubbleAMRIndicators3D(
          rotation, box.topology(), u, config);
      const double measured = mpiAllReduceMax(
          vort.vorticity.size() ? vort.vorticity.maxCoeff() : 0, comm);
      near(std::abs(measured - .2 / std::sqrt(1.4) / config.vorticityScale),
           2e-12,
           "Physical curl indicator has incorrect metrics or length "
           "normalization");
      near(vort.compression.size() ? vort.compression.maxCoeff() : 0, 1e-13,
           "Solid-body rotation creates a compression signal");
    }
    if (mpi.size() > 1) {
      bool caught = false;
      try {
        bufferAdaptiveCellValues3D(*op, roots.topology(), seed, 1,
                                   mpi.isRoot() ? .5 : 1.);
      } catch (const std::exception&) {
        caught = true;
      }
      require(caught, "Rank-dependent buffer settings were accepted");
      std::map<std::string, Eigen::VectorXd> fields;
      fields[mpi.isRoot() ? "a" : "b"] =
          Eigen::VectorXd::Zero(runtime.state().numElements());
      caught = false;
      try {
        writeDistributedAdaptiveVtu3D(std::filesystem::temp_directory_path() /
                                          "dgsem_shock_bubble_schema_test.pvtu",
                                      runtime.hyperbolic(), runtime.state(), 0,
                                      0, fields);
      } catch (const std::exception&) {
        caught = true;
      }
      require(caught, "Inconsistent MPI VTK diagnostic names were accepted");
    }
    if (mpi.isRoot())
      std::cout << "Shock-bubble AMR: uniform/contact/mortar sensors, "
                   "distributed buffers, hidden geometry, conservative "
                   "sampling and iterative startup passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "rank " << mpi.rank() << ": " << e.what() << '\n';
    return 1;
  }
}
