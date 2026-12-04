#include "dgsem3d.hpp"
#include <cmath>
#include <iostream>

int main(int argc, char** argv) {
  using namespace dgsem;
  MPIEnvironment environment(argc, argv);
  const auto comm = environment.communicator();
  auto require = [&](bool ok, const char* message) {
    if (mpiAllReduceMin(ok ? 1. : 0., comm) == 0)
      throw std::runtime_error(message);
  };
  try {
    const OrthonormalLegendre3D ref(1);
    const CartesianHexMesh3D roots(0, 1, 0, 1, 0, 1, 1, 1, 1, ref,
                                   {true, true, true});
    OctForest3D forest(1);
    forest.refineUniformly(1);
    auto eq = std::make_shared<LinearAdvectionEquation3D>(
        Eigen::Vector3d(.4, -.3, .2));
    auto flux = std::make_shared<RusanovFlux3D>();
    auto exact = [](double x, double y, double z) {
      return Eigen::VectorXd::Constant(1, 1 + x + .5 * y + z);
    };
    auto transform = [](const Eigen::VectorXd& q) {
      Eigen::Vector2d out(q(0), q(0) * q(0));
      return Eigen::VectorXd(out);
    };
    for (bool oneOwner : {false, true}) {
      auto ids = uniformDistributedLeaves3D(1, 1, comm);
      if (oneOwner)
        ids =
            environment.isRoot() ? forest.leafCells() : std::vector<CellId3D>{};
      auto local = discoverDistributedOctForest3D(roots.topology(), ids, comm);
      DistributedAdaptiveDGSpatialOperator3D op(
          ref, roots, std::move(local), eq, flux,
          std::make_shared<HyperbolicBoundaryRegistry3D>(),
          std::make_shared<StandardVolumeIntegral3D>(), SourceTermFunction3D{},
          comm);
      auto u = op.sample(exact);
      auto zero = op.transformedErrorNorms(u, exact, transform, 2);
      require(zero.rmsL2.maxCoeff() < 2e-14 && zero.linf.maxCoeff() < 2e-14,
              "Nonlinear observable was transformed before interpolation");
      const double a = .01;
      auto shifted = [&](double x, double y, double z) {
        return Eigen::VectorXd((exact(x, y, z).array() + a).matrix());
      };
      auto error = op.transformedErrorNorms(u, shifted, transform, 2);
      const double expected =
          std::sqrt(4 * a * a * 5.25 + 4 * a * a * a * 2.25 + std::pow(a, 4));
      require(std::abs(error.rmsL2(0) - a) < 2e-14 &&
                  std::abs(error.linf(0) - a) < 2e-14 &&
                  std::abs(error.rmsL2(1) - expected) < 2e-14 &&
                  std::abs(error.linf(1) - (7 * a + a * a)) < 2e-14,
              "Transformed RMS L2/Linf differs from analytic integral");
      AdaptiveDGSpatialOperator3D serial(
          ref, buildAdaptiveLeafGeometry3D(roots, forest, ref),
          OctForestConnectivityBuilder3D(roots.topology()).build(forest), eq,
          flux);
      auto reference = serial.transformedErrorNorms(serial.sample(exact),
                                                    shifted, transform, 2);
      require((reference.rmsL2 - error.rmsL2).norm() < 2e-14 &&
                  (reference.linf - error.linf).norm() < 2e-14,
              "Serial/MPI observable analysis mismatch");
      auto raw = op.errorNorms(u, shifted);
      require(std::abs(raw.rmsL2(0) - a) < 2e-14,
              "Existing conservative error API changed");
      bool caught = false;
      try {
        op.transformedErrorNorms(
            u, exact, [](const Eigen::VectorXd& q) { return q; }, 2);
      } catch (const std::exception&) {
        caught = true;
      }
      require(caught, "Invalid observable result shape accepted");
      if (environment.size() > 1) {
        caught = false;
        try {
          op.transformedErrorNorms(u, exact, transform,
                                   environment.isRoot() ? 2 : 3);
        } catch (const std::exception&) {
          caught = true;
        }
        require(caught, "Rank-dependent analysis shape accepted");
      }
    }
    if (environment.isRoot())
      std::cout << "Adaptive nonlinear observable analysis passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "rank " << environment.rank() << ": " << e.what() << '\n';
    return 1;
  }
}
