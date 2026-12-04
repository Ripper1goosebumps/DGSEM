#include "tests/common/test_utils_3d.hpp"

#include "dgsem/cartesian_hex_mesh_3d.hpp"
#include "dgsem/hex_geometry_3d.hpp"
#include "dgsem/hex_mesh_generator_3d.hpp"
#include "dgsem/mesh_topology_3d.hpp"
#include "dgsem/static_element_partition_3d.hpp"
#include "dgsem/static_local_mesh_3d.hpp"

#include <Eigen/Dense>

#include <array>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kTolerance = 2.0e-12;

template <typename Exception, typename Function>
bool throws(Function&& function) {
  try {
    function();
  } catch (const Exception&) {
    return true;
  }
  return false;
}

int countBoundary(const dgsem::MeshTopology3D& topology,
                  const std::string& name) {
  int count = 0;
  for (const std::string& boundaryName : topology.faceBoundaryNames) {
    count += boundaryName == name ? 1 : 0;
  }
  return count;
}

void testFacePermutations() {
  using dgsem::test::require;

  constexpr int n = 4;
  std::set<std::vector<int>> distinctPermutations;
  for (int swap = 0; swap < 2; ++swap) {
    for (int flipU = 0; flipU < 2; ++flipU) {
      for (int flipV = 0; flipV < 2; ++flipV) {
        const dgsem::FacePermutation3D permutation{
            swap != 0, flipU != 0, flipV != 0};
        std::vector<int> mapping;
        std::set<int> image;
        for (int v = 0; v < n; ++v) {
          for (int u = 0; u < n; ++u) {
            const int secondary =
                permutation.matchedSecondaryNode(u, v, n);
            mapping.push_back(secondary);
            image.insert(secondary);
          }
        }
        require(static_cast<int>(image.size()) == n * n,
                "Every 3D face orientation must be a bijection.");
        distinctPermutations.insert(mapping);
      }
    }
  }
  require(distinctPermutations.size() == 8,
          "FacePermutation3D must represent all eight square symmetries.");

  const dgsem::FacePermutation3D swapAndFlip{true, true, false};
  const auto [u, v] = swapAndFlip.matchedSecondaryCoordinates(1, 2, n);
  require(u == 1 && v == 1,
          "FacePermutation3D swap/flip transform order changed.");
  require(throws<std::invalid_argument>(
              [&] { swapAndFlip.matchedSecondaryNode(0, 0, 0); }),
          "FacePermutation3D should reject an empty face grid.");
  require(throws<std::out_of_range>(
              [&] { swapAndFlip.matchedSecondaryNode(n, 0, n); }),
          "FacePermutation3D should reject invalid face coordinates.");
}

void testCartesianTopologyAndGeometry(
    const dgsem::OrthonormalLegendre3D& reference) {
  using dgsem::test::require;
  using dgsem::test::requireNear;

  constexpr double xMin = -1.0;
  constexpr double xMax = 3.0;
  constexpr double yMin = -2.0;
  constexpr double yMax = 2.5;
  constexpr double zMin = 1.0;
  constexpr double zMax = 5.0;
  constexpr int nx = 2;
  constexpr int ny = 3;
  constexpr int nz = 4;
  constexpr int expectedElements = 24;
  constexpr int expectedNodes = 60;
  constexpr int expectedFaces = 98;
  constexpr double dx = 2.0;
  constexpr double dy = 1.5;
  constexpr double dz = 1.0;
  constexpr double expectedJacobian = dx * dy * dz / 8.0;

  const dgsem::CartesianHexMesh3D mesh(
      xMin, xMax, yMin, yMax, zMin, zMax, nx, ny, nz, reference);
  const dgsem::MeshTopology3D& topology = mesh.topology();

  require(mesh.numElements() == expectedElements &&
              mesh.numGlobalNodes() == expectedNodes &&
              mesh.numFaces() == expectedFaces,
          "CartesianHexMesh3D count regression.");
  require(mesh.numElementsX() == nx && mesh.numElementsY() == ny &&
              mesh.numElementsZ() == nz,
          "CartesianHexMesh3D directional count regression.");
  requireNear(mesh.dx(), dx, 0.0, "CartesianHexMesh3D dx mismatch.");
  requireNear(mesh.dy(), dy, 0.0, "CartesianHexMesh3D dy mismatch.");
  requireNear(mesh.dz(), dz, 0.0, "CartesianHexMesh3D dz mismatch.");
  require(topology.elementToNode.rows() == 8 &&
              topology.elementToNode.cols() == expectedElements &&
              topology.faceToNode.rows() == 4 &&
              topology.faceToNode.cols() == expectedFaces &&
              topology.elementToFace.rows() == 6,
          "CartesianHexMesh3D connectivity shape regression.");

  const std::array<int, 8> expectedElement0 = {0, 1, 4, 3, 12, 13, 16, 15};
  for (int corner = 0; corner < 8; ++corner) {
    require(topology.elementToNode(corner, 0) == expectedElement0[corner],
            "Cartesian hexahedron corner ordering changed.");
  }
  const std::array<int, 4> expectedXFace0 = {0, 3, 15, 12};
  const std::array<int, 4> expectedYFace0 = {0, 1, 13, 12};
  const std::array<int, 4> expectedZFace0 = {0, 1, 4, 3};
  const int firstYFace = (nx + 1) * ny * nz;
  const int firstZFace = firstYFace + nx * (ny + 1) * nz;
  for (int corner = 0; corner < 4; ++corner) {
    require(topology.faceToNode(corner, 0) == expectedXFace0[corner],
            "x-face corner ordering changed.");
    require(topology.faceToNode(corner, firstYFace) == expectedYFace0[corner],
            "y-face corner ordering changed.");
    require(topology.faceToNode(corner, firstZFace) == expectedZFace0[corner],
            "z-face corner ordering changed.");
  }

  require(countBoundary(topology, "left") == ny * nz &&
              countBoundary(topology, "right") == ny * nz &&
              countBoundary(topology, "bottom") == nx * nz &&
              countBoundary(topology, "top") == nx * nz &&
              countBoundary(topology, "back") == nx * ny &&
              countBoundary(topology, "front") == nx * ny,
          "CartesianHexMesh3D boundary-face counts changed.");

  int numBoundaryFaces = 0;
  int numInteriorFaces = 0;
  for (int face = 0; face < topology.numFaces; ++face) {
    const bool hasFirst = topology.faceToElement(0, face) >= 0;
    const bool hasSecond = topology.faceToElement(1, face) >= 0;
    require(hasFirst || hasSecond,
            "Every Cartesian face must have at least one adjacent element.");
    numBoundaryFaces += hasFirst != hasSecond ? 1 : 0;
    numInteriorFaces += hasFirst && hasSecond ? 1 : 0;
  }
  require(numBoundaryFaces == 52 && numInteriorFaces == 46,
          "CartesianHexMesh3D boundary/interior partition changed.");

  for (int element = 0; element < topology.numElements; ++element) {
    std::set<int> elementFaces;
    for (int localFace = 0; localFace < 6; ++localFace) {
      const int face = topology.elementToFace(localFace, element);
      require(face >= 0 && face < topology.numFaces,
              "Cartesian element has an invalid face id.");
      require(topology.faceToElement(0, face) == element ||
                  topology.faceToElement(1, face) == element,
              "Element/face adjacency must be reciprocal.");
      elementFaces.insert(face);
    }
    require(elementFaces.size() == 6,
            "A Cartesian hexahedron must own six distinct faces.");
  }

  require(mesh.jacobians().rows() == reference.numNodes() &&
              mesh.jacobians().cols() == mesh.numElements(),
          "CartesianHexMesh3D geometry-cache shape mismatch.");
  requireNear((mesh.jacobians().array() - expectedJacobian).abs().maxCoeff(),
              0.0, kTolerance, "Cartesian hexahedron Jacobian mismatch.");
  requireNear((mesh.xr().array() - dx / 2.0).abs().maxCoeff(), 0.0,
              kTolerance, "Cartesian xr metric mismatch.");
  requireNear(mesh.xs().cwiseAbs().maxCoeff(), 0.0, kTolerance,
              "Cartesian xs metric should vanish.");
  requireNear(mesh.xt().cwiseAbs().maxCoeff(), 0.0, kTolerance,
              "Cartesian xt metric should vanish.");
  requireNear((mesh.ys().array() - dy / 2.0).abs().maxCoeff(), 0.0,
              kTolerance, "Cartesian ys metric mismatch.");
  requireNear((mesh.zt().array() - dz / 2.0).abs().maxCoeff(), 0.0,
              kTolerance, "Cartesian zt metric mismatch.");
  requireNear((mesh.rx().array() - 2.0 / dx).abs().maxCoeff(), 0.0,
              kTolerance, "Cartesian rx inverse metric mismatch.");
  requireNear((mesh.sy().array() - 2.0 / dy).abs().maxCoeff(), 0.0,
              kTolerance, "Cartesian sy inverse metric mismatch.");
  requireNear((mesh.tz().array() - 2.0 / dz).abs().maxCoeff(), 0.0,
              kTolerance, "Cartesian tz inverse metric mismatch.");

  requireNear((mesh.ja1x().array() - dy * dz / 4.0).abs().maxCoeff(),
              0.0, kTolerance, "Cartesian Ja1 x-component mismatch.");
  requireNear(mesh.ja1y().cwiseAbs().maxCoeff(), 0.0, kTolerance,
              "Cartesian Ja1 y-component should vanish.");
  requireNear((mesh.ja2y().array() - dx * dz / 4.0).abs().maxCoeff(),
              0.0, kTolerance, "Cartesian Ja2 y-component mismatch.");
  requireNear((mesh.ja3z().array() - dx * dy / 4.0).abs().maxCoeff(),
              0.0, kTolerance, "Cartesian Ja3 z-component mismatch.");

  double totalVolume = 0.0;
  for (int element = 0; element < mesh.numElements(); ++element) {
    totalVolume +=
        (reference.weights().array() * mesh.jacobians().col(element).array()).sum();
  }
  requireNear(totalVolume, (xMax - xMin) * (yMax - yMin) * (zMax - zMin),
              2.0e-11, "CartesianHexMesh3D integrated volume mismatch.");

  const std::array<Eigen::Vector3d, 6> expectedNormals = {
      Eigen::Vector3d(-1.0, 0.0, 0.0), Eigen::Vector3d(1.0, 0.0, 0.0),
      Eigen::Vector3d(0.0, -1.0, 0.0), Eigen::Vector3d(0.0, 1.0, 0.0),
      Eigen::Vector3d(0.0, 0.0, -1.0), Eigen::Vector3d(0.0, 0.0, 1.0)};
  const std::array<double, 6> expectedSurfaceJacobians = {
      dy * dz / 4.0, dy * dz / 4.0, dx * dz / 4.0,
      dx * dz / 4.0, dx * dy / 4.0, dx * dy / 4.0};
  for (int localFace = 0; localFace < 6; ++localFace) {
    const dgsem::FaceGeometry3D face = mesh.faceGeometry(0, localFace);
    require(face.x.size() == reference.numFaceNodes(),
            "Extracted hexahedron face-node count mismatch.");
    for (int node = 0; node < reference.numFaceNodes(); ++node) {
      requireNear(face.nx(node), expectedNormals[localFace].x(), kTolerance,
                  "Cartesian face normal x-component mismatch.");
      requireNear(face.ny(node), expectedNormals[localFace].y(), kTolerance,
                  "Cartesian face normal y-component mismatch.");
      requireNear(face.nz(node), expectedNormals[localFace].z(), kTolerance,
                  "Cartesian face normal z-component mismatch.");
      requireNear(face.sJ(node), expectedSurfaceJacobians[localFace],
                  kTolerance, "Cartesian face surface Jacobian mismatch.");
      requireNear(face.scaledNormalX(node),
                  expectedSurfaceJacobians[localFace] *
                      expectedNormals[localFace].x(),
                  kTolerance, "Cartesian scaled normal x mismatch.");
      requireNear(face.scaledNormalY(node),
                  expectedSurfaceJacobians[localFace] *
                      expectedNormals[localFace].y(),
                  kTolerance, "Cartesian scaled normal y mismatch.");
      requireNear(face.scaledNormalZ(node),
                  expectedSurfaceJacobians[localFace] *
                      expectedNormals[localFace].z(),
                  kTolerance, "Cartesian scaled normal z mismatch.");
    }
  }
  require(throws<std::out_of_range>([&] { mesh.faceGeometry(-1, 0); }),
          "Face geometry extraction should reject an invalid element.");
  require(throws<std::out_of_range>([&] { mesh.faceGeometry(0, 6); }),
          "Face geometry extraction should reject an invalid local face.");
}

void testCartesianPeriodicity(const dgsem::OrthonormalLegendre3D& reference) {
  using dgsem::test::require;
  using dgsem::test::requireNear;

  constexpr int nx = 2;
  constexpr int ny = 3;
  constexpr int nz = 4;
  const dgsem::CartesianHexMesh3D mesh(
      -1.0, 3.0, -2.0, 2.5, 1.0, 5.0, nx, ny, nz, reference,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  const dgsem::MeshTopology3D& topology = mesh.topology();
  require(static_cast<int>(topology.periodicFacePairs.size()) ==
              ny * nz + nx * nz + nx * ny,
          "Cartesian 3D periodic-pair count mismatch.");
  require(countBoundary(topology, "left") == 0 &&
              countBoundary(topology, "right") == 0 &&
              countBoundary(topology, "bottom") == 0 &&
              countBoundary(topology, "top") == 0 &&
              countBoundary(topology, "back") == 0 &&
              countBoundary(topology, "front") == 0,
          "Periodic Cartesian faces should use periodic boundary names.");

  const int n = reference.numNodes1D();
  for (const dgsem::PeriodicFacePair3D& pair : topology.periodicFacePairs) {
    require(pair.primaryElement >= 0 && pair.secondaryElement >= 0 &&
                pair.primaryFace >= 0 && pair.secondaryFace >= 0,
            "Periodic pair connectivity is incomplete.");
    const dgsem::FaceGeometry3D primary =
        mesh.faceGeometry(pair.primaryElement, pair.primaryLocalFace);
    const dgsem::FaceGeometry3D secondary =
        mesh.faceGeometry(pair.secondaryElement, pair.secondaryLocalFace);
    for (int v = 0; v < n; ++v) {
      for (int u = 0; u < n; ++u) {
        const int primaryNode = u + n * v;
        const int secondaryNode =
            pair.secondaryPermutation.matchedSecondaryNode(u, v, n);
        requireNear(secondary.x(secondaryNode),
                    primary.x(primaryNode) + pair.translation.x(), kTolerance,
                    "Periodic face x-coordinate mismatch.");
        requireNear(secondary.y(secondaryNode),
                    primary.y(primaryNode) + pair.translation.y(), kTolerance,
                    "Periodic face y-coordinate mismatch.");
        requireNear(secondary.z(secondaryNode),
                    primary.z(primaryNode) + pair.translation.z(), kTolerance,
                    "Periodic face z-coordinate mismatch.");
        requireNear(primary.nx(primaryNode) + secondary.nx(secondaryNode),
                    0.0, kTolerance, "Periodic face normals must oppose.");
        requireNear(primary.ny(primaryNode) + secondary.ny(secondaryNode),
                    0.0, kTolerance, "Periodic face normals must oppose.");
        requireNear(primary.nz(primaryNode) + secondary.nz(secondaryNode),
                    0.0, kTolerance, "Periodic face normals must oppose.");
      }
    }
  }
}

void testWarpedHexGeometry(const dgsem::OrthonormalLegendre3D& reference) {
  using dgsem::test::require;
  using dgsem::test::requireNear;

  dgsem::MeshTopology3D topology =
      dgsem::CartesianHexMeshGenerator3D::buildTopology(
          0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1, 1, 1,
          reference.numFaceNodes());
  const int warpedCorner = topology.elementToNode(6, 0);
  topology.nodeX(warpedCorner) += 0.15;
  topology.nodeY(warpedCorner) -= 0.05;
  topology.nodeZ(warpedCorner) += 0.20;

  const dgsem::ElementGeometryCache3D geometry =
      dgsem::buildStraightSidedHexGeometry3D(topology, reference);
  require(geometry.jacobian.minCoeff() > 0.0,
          "Warped trilinear hexahedron must retain positive Jacobians.");

  for (int node = 0; node < reference.numNodes(); ++node) {
    Eigen::Matrix3d mapping;
    mapping << geometry.xr(node, 0), geometry.xs(node, 0), geometry.xt(node, 0),
        geometry.yr(node, 0), geometry.ys(node, 0), geometry.yt(node, 0),
        geometry.zr(node, 0), geometry.zs(node, 0), geometry.zt(node, 0);
    Eigen::Matrix3d inverse;
    inverse << geometry.rx(node, 0), geometry.ry(node, 0), geometry.rz(node, 0),
        geometry.sx(node, 0), geometry.sy(node, 0), geometry.sz(node, 0),
        geometry.tx(node, 0), geometry.ty(node, 0), geometry.tz(node, 0);
    requireNear((mapping * inverse - Eigen::Matrix3d::Identity()).norm(),
                0.0, 3.0e-12,
                "Warped hexahedron mapping and inverse metrics disagree.");
  }

  const int n = reference.numNodes1D();
  const Eigen::MatrixXd& derivative = reference.differentiationMatrix1D();
  const std::array<const Eigen::MatrixXd*, 3> ja1 = {
      &geometry.ja1x, &geometry.ja1y, &geometry.ja1z};
  const std::array<const Eigen::MatrixXd*, 3> ja2 = {
      &geometry.ja2x, &geometry.ja2y, &geometry.ja2z};
  const std::array<const Eigen::MatrixXd*, 3> ja3 = {
      &geometry.ja3x, &geometry.ja3y, &geometry.ja3z};
  for (int component = 0; component < 3; ++component) {
    for (int k = 0; k < n; ++k) {
      for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
          double metricDivergence = 0.0;
          for (int q = 0; q < n; ++q) {
            metricDivergence +=
                derivative(i, q) *
                    (*ja1[component])(reference.volumeNodeIndex(q, j, k), 0) +
                derivative(j, q) *
                    (*ja2[component])(reference.volumeNodeIndex(i, q, k), 0) +
                derivative(k, q) *
                    (*ja3[component])(reference.volumeNodeIndex(i, j, q), 0);
          }
          requireNear(metricDivergence, 0.0, 3.0e-12,
                      "Warped hexahedron discrete metric identity failed.");
        }
      }
    }
  }

  Eigen::Vector3d integratedSurfaceVector = Eigen::Vector3d::Zero();
  for (int localFace = 0; localFace < 6; ++localFace) {
    const dgsem::FaceGeometry3D face = dgsem::extractHexFaceGeometry3D(
        geometry, 0, localFace, reference.numFaceNodes());
    for (int node = 0; node < reference.numFaceNodes(); ++node) {
      integratedSurfaceVector +=
          reference.faceWeights()(node) *
          Eigen::Vector3d(face.scaledNormalX(node),
                          face.scaledNormalY(node),
                          face.scaledNormalZ(node));
      requireNear(
          (Eigen::Vector3d(face.scaledNormalX(node),
                           face.scaledNormalY(node),
                           face.scaledNormalZ(node)) -
           face.sJ(node) *
               Eigen::Vector3d(face.nx(node), face.ny(node), face.nz(node)))
              .norm(),
          0.0, 2.0e-12,
          "Warped hexahedron scaled normal is inconsistent with n*sJ.");
      requireNear(face.nx(node) * face.nx(node) +
                      face.ny(node) * face.ny(node) +
                      face.nz(node) * face.nz(node),
                  1.0, 2.0e-12,
                  "Warped hexahedron face normal must be unit length.");
    }
  }
  requireNear(integratedSurfaceVector.norm(), 0.0, 4.0e-12,
              "Closed warped hexahedron surface-vector integral must vanish.");

  dgsem::MeshTopology3D reversed = topology;
  const Eigen::VectorXi originalNodes = reversed.elementToNode.col(0);
  const std::array<int, 8> reverseR = {1, 0, 3, 2, 5, 4, 7, 6};
  for (int corner = 0; corner < 8; ++corner) {
    reversed.elementToNode(corner, 0) = originalNodes(reverseR[corner]);
  }
  require(throws<std::invalid_argument>([&] {
            (void)dgsem::buildStraightSidedHexGeometry3D(reversed, reference);
          }),
          "Hex geometry should reject a reversed element.");

  dgsem::MeshTopology3D degenerate = topology;
  degenerate.nodeZ.setZero();
  require(throws<std::invalid_argument>([&] {
            (void)dgsem::buildStraightSidedHexGeometry3D(degenerate, reference);
          }),
          "Hex geometry should reject a degenerate element.");
}

void testDirectLocalCartesianMesh(
    const dgsem::OrthonormalLegendre3D& reference) {
  using dgsem::test::require;
  using dgsem::test::requireNear;

  constexpr int nx = 2;
  constexpr int ny = 3;
  constexpr int nz = 2;
  const dgsem::CartesianPeriodicFaces3D periodicFaces{true, false, true};
  const dgsem::CartesianHexMesh3D globalMesh(
      -1.0, 1.0, -0.5, 1.0, -2.0, 2.0, nx, ny, nz, reference,
      periodicFaces);
  const dgsem::StaticElementPartition3D partition(
      globalMesh.numElements(), 0, 1);
  const dgsem::StaticLocalMesh3D extracted =
      dgsem::buildStaticLocalMesh3D(globalMesh, partition, reference);
  const dgsem::StaticLocalMesh3D direct =
      dgsem::buildStaticLocalCartesianMesh3D(
          -1.0, 1.0, -0.5, 1.0, -2.0, 2.0, nx, ny, nz, reference,
          partition, periodicFaces);

  require(direct.localToGlobalElement() == extracted.localToGlobalElement() &&
              direct.localToGlobalNode() == extracted.localToGlobalNode() &&
              direct.localToGlobalFace() == extracted.localToGlobalFace(),
          "Direct local Cartesian global ids differ from extraction.");
  const dgsem::MeshTopology3D& actual = direct.mesh().topology();
  const dgsem::MeshTopology3D& expected = extracted.mesh().topology();
  require(actual.elementToNode == expected.elementToNode &&
              actual.elementToFace == expected.elementToFace &&
              actual.faceToNode == expected.faceToNode &&
              actual.faceToElement == expected.faceToElement &&
              actual.faceBoundaryNames == expected.faceBoundaryNames &&
              actual.periodicFacePairs.size() ==
                  expected.periodicFacePairs.size(),
          "Direct local Cartesian topology differs from extraction.");
  require(direct.mpiInterfaceFaces().empty(),
          "Single-rank direct Cartesian mesh must not create MPI faces.");
  requireNear((direct.mesh().x() - extracted.mesh().x()).norm(), 0.0,
              2.0e-14,
              "Direct local Cartesian x coordinates differ.");
  requireNear((direct.mesh().y() - extracted.mesh().y()).norm(), 0.0,
              2.0e-14,
              "Direct local Cartesian y coordinates differ.");
  requireNear((direct.mesh().z() - extracted.mesh().z()).norm(), 0.0,
              2.0e-14,
              "Direct local Cartesian z coordinates differ.");
  requireNear(
      (direct.mesh().jacobians() - extracted.mesh().jacobians()).norm(),
      0.0, 2.0e-14,
      "Direct local Cartesian Jacobians differ.");
}

}  // namespace

int main() {
  using dgsem::test::require;

  testFacePermutations();
  require(throws<std::invalid_argument>([] {
            (void)dgsem::CartesianHexMeshGenerator3D::buildTopology(
                0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0, 1, 1, 4);
          }),
          "CartesianHexMeshGenerator3D should reject zero element counts.");
  require(throws<std::invalid_argument>([] {
            (void)dgsem::CartesianHexMeshGenerator3D::buildTopology(
                1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1, 1, 1, 4);
          }),
          "CartesianHexMeshGenerator3D should reject reversed bounds.");
  require(throws<std::overflow_error>([] {
            (void)dgsem::CartesianHexMeshGenerator3D::buildTopology(
                0.0, 1.0, 0.0, 1.0, 0.0, 1.0,
                std::numeric_limits<int>::max(), 2, 2, 4);
          }),
          "CartesianHexMeshGenerator3D should reject overflowing counts.");

  const dgsem::OrthonormalLegendre3D reference(3);
  testCartesianTopologyAndGeometry(reference);
  testCartesianPeriodicity(reference);
  testWarpedHexGeometry(reference);
  testDirectLocalCartesianMesh(reference);
  return 0;
}
