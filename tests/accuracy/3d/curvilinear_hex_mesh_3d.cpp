#include "tests/common/3d/test_utils_3d.hpp"

#include "dgsem3d.hpp"

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

template <typename Exception, typename Function>
bool throws(Function&& function) {
  try {
    function();
  } catch (const Exception&) {
    return true;
  }
  return false;
}

Eigen::Vector3d periodicWarp(double xi, double eta, double zeta) {
  const double warp =
      std::sin(kPi * xi) * std::sin(kPi * eta) * std::sin(kPi * zeta);
  return {xi + 0.08 * warp, eta - 0.06 * warp, zeta + 0.05 * warp};
}

double maxAbs(const dgsem::Field3D& field) {
  double maximum = 0.0;
  for (int variable = 0; variable < field.numVars(); ++variable) {
    maximum = std::max(
        maximum, field.var(variable).cwiseAbs().maxCoeff());
  }
  return maximum;
}

double scalarIntegral(const dgsem::DGSpatialOperator3D& spatial,
                      const dgsem::Field3D& field) {
  double integral = 0.0;
  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      integral += spatial.reference().weights()(node) *
                  spatial.mesh().jacobians()(node, element) *
                  field.var(0)(node, element);
    }
  }
  return integral;
}

Eigen::Vector3d scaledNormalAt(const dgsem::Mesh3D& mesh, int faceRow,
                               int element) {
  return {mesh.faceScaledNormalsX()(faceRow, element),
          mesh.faceScaledNormalsY()(faceRow, element),
          mesh.faceScaledNormalsZ()(faceRow, element)};
}

void requireExactCommonFaceMetrics(
    const dgsem::OrthonormalLegendre3D& reference,
    const dgsem::Mesh3D& mesh) {
  using dgsem::test::require;
  const dgsem::MeshComputationCache3D cache =
      dgsem::buildMeshComputationCache3D(mesh.topology());
  const int numFaceNodes = reference.numFaceNodes();
  for (const dgsem::InterfaceCache3D& interface : cache.interfaces) {
    for (int primaryNode = 0; primaryNode < numFaceNodes; ++primaryNode) {
      const int u = primaryNode % reference.numNodes1D();
      const int v = primaryNode / reference.numNodes1D();
      const int secondaryNode = interface.matchedSecondaryNode(
          u, v, reference.numNodes1D());
      const Eigen::Vector3d primary = scaledNormalAt(
          mesh, interface.primaryLocalFace * numFaceNodes + primaryNode,
          interface.primaryElement);
      const Eigen::Vector3d secondary = scaledNormalAt(
          mesh, interface.secondaryLocalFace * numFaceNodes + secondaryNode,
          interface.secondaryElement);
      require((primary + secondary).cwiseAbs().maxCoeff() == 0.0,
              "Conforming face scaled normals are not exact negatives.");
    }
  }
}

void testIdentityMappingMatchesCartesian() {
  using dgsem::test::requireNear;

  const dgsem::OrthonormalLegendre3D reference(4);
  const dgsem::CartesianHexMesh3D cartesian(
      -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 2, 3, 2, reference,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  const dgsem::CurvilinearHexMesh3D mapped(
      2, 3, 2, reference,
      [](double xi, double eta, double zeta) {
        return Eigen::Vector3d(xi, eta, zeta);
      },
      dgsem::CartesianPeriodicFaces3D{true, true, true});

#define DGSEM_REQUIRE_MATRIX_NEAR(accessor)                              \
  requireNear((mapped.accessor() - cartesian.accessor()).norm(), 0.0,   \
              2.0e-12, "Identity curvilinear " #accessor              \
                       " does not match Cartesian geometry.")
  DGSEM_REQUIRE_MATRIX_NEAR(x);
  DGSEM_REQUIRE_MATRIX_NEAR(y);
  DGSEM_REQUIRE_MATRIX_NEAR(z);
  DGSEM_REQUIRE_MATRIX_NEAR(jacobians);
  DGSEM_REQUIRE_MATRIX_NEAR(ja1x);
  DGSEM_REQUIRE_MATRIX_NEAR(ja1y);
  DGSEM_REQUIRE_MATRIX_NEAR(ja1z);
  DGSEM_REQUIRE_MATRIX_NEAR(ja2x);
  DGSEM_REQUIRE_MATRIX_NEAR(ja2y);
  DGSEM_REQUIRE_MATRIX_NEAR(ja2z);
  DGSEM_REQUIRE_MATRIX_NEAR(ja3x);
  DGSEM_REQUIRE_MATRIX_NEAR(ja3y);
  DGSEM_REQUIRE_MATRIX_NEAR(ja3z);
  DGSEM_REQUIRE_MATRIX_NEAR(faceNormalsX);
  DGSEM_REQUIRE_MATRIX_NEAR(faceNormalsY);
  DGSEM_REQUIRE_MATRIX_NEAR(faceNormalsZ);
  DGSEM_REQUIRE_MATRIX_NEAR(faceJacobians);
  DGSEM_REQUIRE_MATRIX_NEAR(faceScaledNormalsX);
  DGSEM_REQUIRE_MATRIX_NEAR(faceScaledNormalsY);
  DGSEM_REQUIRE_MATRIX_NEAR(faceScaledNormalsZ);
#undef DGSEM_REQUIRE_MATRIX_NEAR
}

void testCommonMetricsAcrossDegreesAndMeshScales() {
  using dgsem::test::require;
  for (int degree = 2; degree <= 5; ++degree) {
    const dgsem::OrthonormalLegendre3D reference(degree);
    for (int meshSize : {2, 4}) {
      std::shared_ptr<dgsem::CurvilinearHexMesh3D> mesh;
      try {
        mesh = std::make_shared<dgsem::CurvilinearHexMesh3D>(
            meshSize, meshSize, meshSize, reference, periodicWarp,
            dgsem::CartesianPeriodicFaces3D{true, true, true});
      } catch (const std::exception& exception) {
        throw std::runtime_error(
            "Degree/mesh-scale geometry construction failed for N=" +
            std::to_string(degree) + ", K=" + std::to_string(meshSize) +
            ": " + exception.what());
      }
      requireExactCommonFaceMetrics(reference, *mesh);
      require(dgsem::maxDiscreteMetricIdentityResidual3D(reference, *mesh) <
                  8.0e-11,
              "Degree/mesh-scale metric identity regression failed.");

      auto equation =
          std::make_shared<dgsem::LinearAdvectionEquation3D>(
              Eigen::Vector3d(0.7, -0.4, 0.2));
      auto surfaceFlux = std::make_shared<dgsem::RusanovFlux3D>();
      auto boundary =
          std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
      dgsem::DGSpatialOperator3D spatial(reference, mesh, equation,
                                         surfaceFlux, boundary);
      const dgsem::Field3D state = spatial.sampleScalar(
          [](double, double, double) { return 1.25; });
      require(maxAbs(spatial.computeHyperbolicRHS(state)) < 8.0e-10,
              "Degree/mesh-scale curved free-stream regression failed.");
    }
  }
}

void testIndependentGeometryAndSolutionDegrees() {
  using dgsem::test::require;
  for (int solutionDegree = 2; solutionDegree <= 5; ++solutionDegree) {
    const int geometryDegree = solutionDegree <= 3 ? 5 : 2;
    const dgsem::OrthonormalLegendre3D solutionReference(solutionDegree);
    const dgsem::OrthonormalLegendre3D geometryReference(geometryDegree);
    std::shared_ptr<dgsem::CurvilinearHexMesh3D> mesh;
    try {
      mesh = std::make_shared<dgsem::CurvilinearHexMesh3D>(
          3, 3, 3, solutionReference, geometryReference, periodicWarp,
          dgsem::CartesianPeriodicFaces3D{true, true, true});
    } catch (const std::exception& exception) {
      throw std::runtime_error(
          "Mixed-degree geometry construction failed for solution N=" +
          std::to_string(solutionDegree) + ", geometry N=" +
          std::to_string(geometryDegree) + ": " + exception.what());
    }
    require(mesh->geometryDegree() == geometryDegree,
            "Curvilinear mesh did not retain its independent geometry "
            "degree.");
    require(mesh->numNodesPerElement() == solutionReference.numNodes(),
            "Curvilinear mesh node count does not follow solution degree.");
    requireExactCommonFaceMetrics(solutionReference, *mesh);
    require(dgsem::maxDiscreteMetricIdentityResidual3D(solutionReference,
                                                       *mesh) < 8.0e-11,
            "Mixed-degree invariant-curl metrics violate the metric "
            "identity.");

    auto equation = std::make_shared<dgsem::LinearAdvectionEquation3D>(
        Eigen::Vector3d(0.7, -0.4, 0.2));
    auto surfaceFlux = std::make_shared<dgsem::RusanovFlux3D>();
    auto boundary =
        std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
    dgsem::DGSpatialOperator3D spatial(
        solutionReference, mesh, equation, surfaceFlux, boundary);
    const dgsem::Field3D state = spatial.sampleScalar(
        [](double, double, double) { return 0.875; });
    require(maxAbs(spatial.computeHyperbolicRHS(state)) < 8.0e-10,
            "Mixed geometry/solution degree failed free-stream "
            "preservation.");
  }
}

void testRigidMotionInvariance() {
  using dgsem::test::require;
  const dgsem::OrthonormalLegendre3D reference(4);
  const Eigen::AngleAxisd rotation1(
      0.37, Eigen::Vector3d(1.0, 2.0, -1.0).normalized());
  const Eigen::AngleAxisd rotation2(
      -0.21, Eigen::Vector3d(-2.0, 1.0, 3.0).normalized());
  const Eigen::Matrix3d rotation = (rotation1 * rotation2).toRotationMatrix();
  const Eigen::Vector3d translation(1.0e5, -2.0e5, 3.0e5);
  const auto movedWarp = [=](double xi, double eta,
                             double zeta) -> Eigen::Vector3d {
    return rotation * periodicWarp(xi, eta, zeta) + translation;
  };
  std::shared_ptr<dgsem::CurvilinearHexMesh3D> baseMesh;
  std::shared_ptr<dgsem::CurvilinearHexMesh3D> movedMesh;
  try {
    baseMesh = std::make_shared<dgsem::CurvilinearHexMesh3D>(
        3, 3, 3, reference, periodicWarp,
        dgsem::CartesianPeriodicFaces3D{true, true, true});
    movedMesh = std::make_shared<dgsem::CurvilinearHexMesh3D>(
        3, 3, 3, reference, movedWarp,
        dgsem::CartesianPeriodicFaces3D{true, true, true});
  } catch (const std::exception& exception) {
    throw std::runtime_error(std::string("Rigid-motion geometry failed: ") +
                             exception.what());
  }
  const Eigen::Vector3d velocity(0.7, -0.4, 0.2);
  auto baseEquation =
      std::make_shared<dgsem::LinearAdvectionEquation3D>(velocity);
  auto movedEquation =
      std::make_shared<dgsem::LinearAdvectionEquation3D>(rotation * velocity);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  dgsem::DGSpatialOperator3D baseSpatial(reference, baseMesh, baseEquation,
                                         surfaceFlux, boundary);
  dgsem::DGSpatialOperator3D movedSpatial(reference, movedMesh, movedEquation,
                                          surfaceFlux, boundary);
  const auto profile = [](const Eigen::Vector3d& point) {
    return 1.0 + 0.1 * std::sin(kPi *
                                (point.x() + 0.7 * point.y() -
                                 0.4 * point.z()));
  };
  const dgsem::Field3D baseState = baseSpatial.sampleScalar(
      [&](double x, double y, double z) {
        return profile(Eigen::Vector3d(x, y, z));
      });
  const dgsem::Field3D movedState = movedSpatial.sampleScalar(
      [&](double x, double y, double z) {
        return profile(rotation.transpose() *
                       (Eigen::Vector3d(x, y, z) - translation));
      });
  const dgsem::Field3D baseRhs =
      baseSpatial.computeHyperbolicRHS(baseState);
  const dgsem::Field3D movedRhs =
      movedSpatial.computeHyperbolicRHS(movedState);
  double maximumDifference = 0.0;
  for (int variable = 0; variable < baseRhs.numVars(); ++variable) {
    maximumDifference = std::max(
        maximumDifference,
        (baseRhs.var(variable) - movedRhs.var(variable))
            .cwiseAbs()
            .maxCoeff());
  }
  require(maximumDifference < 2.0e-8,
          "Rigid rotation/translation changed the semi-discrete error.");
}

void testTranslatedAffineRotationFaceCompatibility() {
  using dgsem::test::require;

  const Eigen::Vector3d transverse1 =
      Eigen::Vector3d(1.0, -1.0, 0.0).normalized();
  const Eigen::Vector3d transverse2 =
      Eigen::Vector3d(1.0, 1.0, -2.0).normalized();
  const Eigen::Vector3d axis =
      Eigen::Vector3d(1.0, 1.0, 1.0).normalized();
  const auto rotatedMapping =
      [=](double xi, double eta, double zeta) {
        return 10.0 * (xi * transverse1 + eta * transverse2 +
                       zeta * axis);
      };

  const dgsem::OrthonormalLegendre3D reference(3);
  auto mesh = std::make_shared<dgsem::CurvilinearHexMesh3D>(
      16, 2, 2, reference, rotatedMapping,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation3D>(
      transverse1 + transverse2);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  dgsem::DGSpatialOperator3D spatial(reference, mesh, equation, surfaceFlux,
                                     boundary);
  const dgsem::Field3D state = spatial.sampleScalar(
      [](double, double, double) { return 1.0; });
  require(maxAbs(spatial.computeHyperbolicRHS(state)) < 2.0e-10,
          "Fine affine-rotated mesh failed interface compatibility or "
          "free-stream preservation.");
}

void testCurvedMetricIdentitiesAndFreeStreams() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre3D reference(4);
  auto mesh = std::make_shared<dgsem::CurvilinearHexMesh3D>(
      3, 3, 3, reference, periodicWarp,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  require(mesh->geometryDegree() == reference.degree(),
          "Curvilinear geometry degree must match the DG degree.");
  require(mesh->jacobians().minCoeff() > 0.0,
          "Periodic curved mesh contains a non-positive Jacobian.");
  require(mesh->jacobians().maxCoeff() - mesh->jacobians().minCoeff() >
              1.0e-4,
          "Periodic curved mapping did not create non-affine geometry.");
  require(dgsem::maxDiscreteMetricIdentityResidual3D(reference, *mesh) <
              3.0e-11,
          "Invariant-curl metrics do not satisfy the discrete metric "
          "identities.");

  auto scalarEquation = std::make_shared<dgsem::LinearAdvectionEquation3D>(
      Eigen::Vector3d(0.7, -0.4, 0.2));
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  dgsem::DGSpatialOperator3D scalarStandard(
      reference, mesh, scalarEquation, surfaceFlux, boundary);
  const dgsem::Field3D scalarState = scalarStandard.sampleScalar(
      [](double, double, double) { return 1.25; });
  require(maxAbs(scalarStandard.computeHyperbolicRHS(scalarState)) <
              2.0e-10,
          "Standard DGSEM failed to preserve a scalar free stream on the "
          "curved mesh.");

  auto centralVolume =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral3D>();
  dgsem::DGSpatialOperator3D scalarSplit(
      reference, mesh, scalarEquation, surfaceFlux, boundary, centralVolume);
  require(maxAbs(scalarSplit.computeHyperbolicRHS(scalarState)) < 2.0e-10,
          "Flux-differencing DGSEM failed to preserve a scalar free stream "
          "on the curved mesh.");

  auto eulerEquation = std::make_shared<dgsem::EulerEquation3D>(1.4);
  auto ranochaVolume =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral3D>(
          std::make_shared<dgsem::EulerRanochaFlux3D>());
  dgsem::DGSpatialOperator3D eulerSpatial(
      reference, mesh, eulerEquation, surfaceFlux, boundary, ranochaVolume);
  const dgsem::EulerState3D freeStream =
      eulerEquation->primitiveToConservative(1.1, 0.3, -0.12, 0.08, 0.95);
  const dgsem::Field3D eulerState = eulerSpatial.sample(
      [&](double, double, double) { return freeStream; });
  require(maxAbs(eulerSpatial.computeHyperbolicRHS(eulerState)) < 8.0e-10,
          "Ranocha flux-differencing DGSEM failed to preserve an Euler free "
          "stream on the curved mesh.");
}

void testCurvedLinearAdvectionTimeMarch() {
  using dgsem::test::require;

  constexpr double endTime = 0.002;
  const Eigen::Vector3d velocity(0.7, -0.4, 0.2);
  const dgsem::OrthonormalLegendre3D reference(3);
  auto mesh = std::make_shared<dgsem::CurvilinearHexMesh3D>(
      3, 3, 3, reference, periodicWarp,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  auto equation =
      std::make_shared<dgsem::LinearAdvectionEquation3D>(velocity);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  dgsem::DGSpatialOperator3D spatial(reference, mesh, equation, surfaceFlux,
                                     boundary);
  auto integrator =
      std::make_shared<dgsem::CarpenterKennedy2N54Integrator3D>();
  dgsem::DGSolver3D solver(spatial, integrator);

  const auto profile = [](double x, double y, double z) {
    return 1.0 + 0.2 * std::sin(kPi * (x + y + z));
  };
  const dgsem::Field3D initial = spatial.sampleScalar(profile);
  dgsem::Field3D numerical = initial;
  solver.advanceOneStepHyperbolic(numerical, 0.0, endTime);
  const dgsem::Field3D exact = spatial.sampleScalar(
      [&](double x, double y, double z) {
        return profile(x - velocity(0) * endTime,
                       y - velocity(1) * endTime,
                       z - velocity(2) * endTime);
      });

  const double error = solver.variableL2Norm(numerical - exact, 0);
  const double massChange =
      scalarIntegral(spatial, numerical) - scalarIntegral(spatial, initial);
  require(std::isfinite(error) && error < 2.0e-3,
          "Curved-mesh linear advection time march exceeded its error "
          "tolerance.");
  require(std::abs(massChange) < 3.0e-12,
          "Curved-mesh linear advection time march did not conserve mass.");
}

void testMappingValidation() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre3D reference(3);
  require(throws<std::invalid_argument>([&] {
            const dgsem::CurvilinearHexMesh3D invalid(
                1, 1, 1, reference, dgsem::CurvilinearHexMapping3D{});
            (void)invalid;
          }),
          "CurvilinearHexMesh3D should reject an empty mapping.");
  require(throws<std::invalid_argument>([&] {
            const dgsem::CurvilinearHexMesh3D invalid(
                1, 1, 1, reference,
                [](double, double, double) {
                  return Eigen::Vector3d(
                      std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0);
                });
            (void)invalid;
          }),
          "CurvilinearHexMesh3D should reject non-finite coordinates.");
  require(throws<std::invalid_argument>([&] {
            const dgsem::CurvilinearHexMesh3D invalid(
                2, 2, 2, reference,
                [](double xi, double eta, double zeta) {
                  return Eigen::Vector3d(-xi, eta, zeta);
                });
            (void)invalid;
          }),
          "CurvilinearHexMesh3D should reject an orientation-reversing "
          "mapping.");
  require(throws<std::invalid_argument>([&] {
            const dgsem::CurvilinearHexMesh3D invalid(
                2, 2, 2, reference,
                [](double xi, double eta, double zeta) {
                  return Eigen::Vector3d(xi * (1.0 + 0.1 * eta), eta,
                                         zeta);
                },
                dgsem::CartesianPeriodicFaces3D{true, false, false});
            (void)invalid;
          }),
          "CurvilinearHexMesh3D should reject non-translational periodic "
          "faces.");
}

}  // namespace

int main() {
  testIdentityMappingMatchesCartesian();
  testTranslatedAffineRotationFaceCompatibility();
  testCommonMetricsAcrossDegreesAndMeshScales();
  testIndependentGeometryAndSolutionDegrees();
  testRigidMotionInvariance();
  testCurvedMetricIdentitiesAndFreeStreams();
  testCurvedLinearAdvectionTimeMarch();
  testMappingValidation();
  return 0;
}
