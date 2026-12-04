#include "tests/common/3d/test_utils_3d.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
const Eigen::Vector3d kVelocity(0.7, -0.4, 0.2);

bool samePermutation(const dgsem::FacePermutation3D& first,
                     const dgsem::FacePermutation3D& second) {
  return first.swapUV == second.swapUV && first.flipU == second.flipU &&
         first.flipV == second.flipV;
}

int cornerIndex(int x, int y, int z) {
  if (z == 0) {
    if (y == 0) return x == 0 ? 0 : 1;
    return x == 0 ? 3 : 2;
  }
  if (y == 0) return x == 0 ? 4 : 5;
  return x == 0 ? 7 : 6;
}

std::array<int, 3> rotateLocalCorner(int x, int y, int z, int rotation) {
  const int s = 2 * y - 1;
  const int t = 2 * z - 1;
  switch (rotation % 4) {
    case 0:
      return {{x, y, z}};
    case 1:
      return {{x, (t + 1) / 2, (-s + 1) / 2}};
    case 2:
      return {{x, (-s + 1) / 2, (-t + 1) / 2}};
    default:
      return {{x, (-t + 1) / 2, (s + 1) / 2}};
  }
}

int gridNode(int i, int j, int k, int cells) {
  return i + (cells + 1) * (j + (cells + 1) * k);
}

std::shared_ptr<dgsem::UnstructuredHexMesh3D> makePeriodicMesh(
    int cells, const dgsem::OrthonormalLegendre3D& reference) {
  std::vector<dgsem::MeshPoint3D> points;
  points.reserve(static_cast<std::size_t>(cells + 1) * (cells + 1) *
                 (cells + 1));
  for (int k = 0; k <= cells; ++k) {
    for (int j = 0; j <= cells; ++j) {
      for (int i = 0; i <= cells; ++i) {
        const double xi = -1.0 + 2.0 * i / static_cast<double>(cells);
        const double eta = -1.0 + 2.0 * j / static_cast<double>(cells);
        const double zeta = -1.0 + 2.0 * k / static_cast<double>(cells);
        const double warp = 0.0;
        points.push_back({xi + warp, eta - 0.7 * warp,
                          zeta + 0.45 * warp});
      }
    }
  }

  std::vector<dgsem::HexElementNodes3D> elements;
  std::vector<dgsem::HexBoundaryFace3D> boundaries;
  for (int k = 0; k < cells; ++k) {
    for (int j = 0; j < cells; ++j) {
      for (int i = 0; i < cells; ++i) {
        dgsem::HexElementNodes3D element{};
        const int rotation = (i + 2 * j + 3 * k) % 4;
        for (int localZ = 0; localZ < 2; ++localZ) {
          for (int localY = 0; localY < 2; ++localY) {
            for (int localX = 0; localX < 2; ++localX) {
              const int localCorner =
                  cornerIndex(localX, localY, localZ);
              const auto physical = rotateLocalCorner(
                  localX, localY, localZ, rotation);
              element[static_cast<std::size_t>(localCorner)] = gridNode(
                  i + physical[0], j + physical[1], k + physical[2], cells);
            }
          }
        }
        elements.push_back(element);
        for (int localFace = 0; localFace < 6; ++localFace) {
          const auto faceNodes =
              dgsem::hexLocalFaceCornerNodes3D(element, localFace);
          bool xMinus = true;
          bool xPlus = true;
          bool yMinus = true;
          bool yPlus = true;
          bool zMinus = true;
          bool zPlus = true;
          for (int node : faceNodes) {
            const int nodeI = node % (cells + 1);
            const int plane = node / (cells + 1);
            const int nodeJ = plane % (cells + 1);
            const int nodeK = plane / (cells + 1);
            xMinus = xMinus && nodeI == 0;
            xPlus = xPlus && nodeI == cells;
            yMinus = yMinus && nodeJ == 0;
            yPlus = yPlus && nodeJ == cells;
            zMinus = zMinus && nodeK == 0;
            zPlus = zPlus && nodeK == cells;
          }
          std::string name;
          if (xMinus) name = "periodic_x_minus";
          if (xPlus) name = "periodic_x_plus";
          if (yMinus) name = "periodic_y_minus";
          if (yPlus) name = "periodic_y_plus";
          if (zMinus) name = "periodic_z_minus";
          if (zPlus) name = "periodic_z_plus";
          if (!name.empty()) boundaries.push_back({faceNodes, name});
        }
      }
    }
  }
  dgsem::MeshTopology3D topology =
      dgsem::UnstructuredHexTopologyBuilder3D::build(
          points, elements, boundaries, reference.numFaceNodes());
  dgsem::UnstructuredHexTopologyBuilder3D::addPeriodicFacePairsByTranslation(
      topology, "periodic_x_minus", "periodic_x_plus",
      Eigen::Vector3d(2.0, 0.0, 0.0));
  dgsem::UnstructuredHexTopologyBuilder3D::addPeriodicFacePairsByTranslation(
      topology, "periodic_y_minus", "periodic_y_plus",
      Eigen::Vector3d(0.0, 2.0, 0.0));
  dgsem::UnstructuredHexTopologyBuilder3D::addPeriodicFacePairsByTranslation(
      topology, "periodic_z_minus", "periodic_z_plus",
      Eigen::Vector3d(0.0, 0.0, 2.0));
  return std::make_shared<dgsem::UnstructuredHexMesh3D>(
      std::move(topology), reference);
}

double initialCondition(double x, double y, double z) {
  return 1.0 + 0.2 * std::sin(kPi * (x + y + z));
}

double exactSolution(double x, double y, double z, double time) {
  return initialCondition(x - kVelocity.x() * time,
                          y - kVelocity.y() * time,
                          z - kVelocity.z() * time);
}

void testAllFacePermutations() {
  const std::array<int, 4> primary{{10, 20, 30, 40}};
  const std::array<int, 4> uvU{{0, 1, 1, 0}};
  const std::array<int, 4> uvV{{0, 0, 1, 1}};
  for (int swap = 0; swap < 2; ++swap) {
    for (int flipU = 0; flipU < 2; ++flipU) {
      for (int flipV = 0; flipV < 2; ++flipV) {
        const dgsem::FacePermutation3D expected{
            swap != 0, flipU != 0, flipV != 0};
        std::array<int, 4> secondary{};
        for (int corner = 0; corner < 4; ++corner) {
          const auto [u, v] = expected.matchedSecondaryCoordinates(
              uvU[static_cast<std::size_t>(corner)],
              uvV[static_cast<std::size_t>(corner)], 2);
          const int secondaryCorner =
              u == 0 ? (v == 0 ? 0 : 3) : (v == 0 ? 1 : 2);
          secondary[static_cast<std::size_t>(secondaryCorner)] =
              primary[static_cast<std::size_t>(corner)];
        }
        const dgsem::FacePermutation3D actual =
            dgsem::inferFacePermutation3D(primary, secondary);
        dgsem::test::require(samePermutation(actual, expected),
                             "Failed to infer one of eight face permutations.");
      }
    }
  }
}

void testExternalReaderAndQuality() {
  const auto path = std::filesystem::path(DGSEM_SOURCE_DIR) /
                    "tests/data/3d/two_rotated_hexes.mesh";
  const dgsem::ExternalHexMeshData3D data =
      dgsem::readExternalHexMesh3D(path);
  dgsem::test::require(data.geometryDegree == 1,
                       "External geometry degree was not retained.");
  dgsem::test::require(data.topology.globalElementIds ==
                           std::vector<std::int64_t>({100, 200}),
                       "External persistent element ids were not retained.");
  const dgsem::OrthonormalLegendre3D reference(3);
  const auto mesh = data.buildMesh(reference);
  dgsem::test::require(mesh->numElements() == 2 && mesh->numFaces() == 11,
                       "External two-hexahedron topology counts are wrong.");
  const auto& permutation =
      mesh->topology().faceSecondaryPermutations[1];
  dgsem::test::require(permutation.swapUV && permutation.flipU &&
                           !permutation.flipV,
                       "Rotated external interface permutation is wrong.");
  const dgsem::HexMeshQualityReport3D quality =
      dgsem::analyzeHexMeshQuality3D(*mesh, reference);
  dgsem::test::require(quality.numNonPositiveJacobianNodes == 0,
                       "Valid external mesh reported a non-positive Jacobian.");
  dgsem::test::require(quality.maximumConformingFaceMismatch < 2.0e-14,
                       "External conforming face coordinates do not match.");
  dgsem::test::require(quality.metricIdentityResidual < 2.0e-13,
                       "External affine mesh violates metric identities.");

  // Reuse the imported topology with a fixed cubic geometry polynomial. This
  // exercises the external high-order-node path independently of the degree
  // used for the solution.
  const dgsem::OrthonormalLegendre3D geometryReference(3);
  Eigen::MatrixXd geometryX(geometryReference.numNodes(), 2);
  Eigen::MatrixXd geometryY(geometryReference.numNodes(), 2);
  Eigen::MatrixXd geometryZ(geometryReference.numNodes(), 2);
  constexpr std::array<double, 8> cornerR{{-1, 1, 1, -1, -1, 1, 1, -1}};
  constexpr std::array<double, 8> cornerS{{-1, -1, 1, 1, -1, -1, 1, 1}};
  constexpr std::array<double, 8> cornerT{{-1, -1, -1, -1, 1, 1, 1, 1}};
  for (int element = 0; element < 2; ++element) {
    for (int node = 0; node < geometryReference.numNodes(); ++node) {
      const double r = geometryReference.rNodes()(node);
      const double s = geometryReference.sNodes()(node);
      const double t = geometryReference.tNodes()(node);
      Eigen::Vector3d physical = Eigen::Vector3d::Zero();
      for (int corner = 0; corner < 8; ++corner) {
        const double shape = 0.125 * (1.0 + cornerR[corner] * r) *
                             (1.0 + cornerS[corner] * s) *
                             (1.0 + cornerT[corner] * t);
        const int point = data.topology.elementToNode(corner, element);
        physical += shape * Eigen::Vector3d(
            data.topology.nodeX(point), data.topology.nodeY(point),
            data.topology.nodeZ(point));
      }
      const double warp = 0.025 * std::sin(0.5 * kPi * physical.x()) *
                          std::sin(kPi * physical.y()) *
                          std::sin(kPi * physical.z());
      physical += warp * Eigen::Vector3d(1.0, 0.35, -0.2);
      geometryX(node, element) = physical.x();
      geometryY(node, element) = physical.y();
      geometryZ(node, element) = physical.z();
    }
  }
  const dgsem::OrthonormalLegendre3D mixedSolutionReference(2);
  const dgsem::UnstructuredHexMesh3D curvedMesh(
      data.topology, geometryX, geometryY, geometryZ, geometryReference,
      mixedSolutionReference);
  const auto curvedQuality = dgsem::analyzeHexMeshQuality3D(
      curvedMesh, mixedSolutionReference);
  dgsem::test::require(curvedMesh.geometryDegree() == 3 &&
                           curvedQuality.minimumJacobian > 0.0 &&
                           curvedQuality.maximumConformingFaceMismatch <
                               3.0e-13 &&
                           curvedQuality.metricIdentityResidual < 2.0e-12,
                       "External cubic geometry validation failed.");

  const int mismatchedNode = geometryReference.faceNodeIndices()(
      dgsem::OrthonormalLegendre3D::kLeftFace,
      geometryReference.faceLocalNodeIndex(1, 1));
  geometryX(mismatchedNode, 1) += 1.0e-3;
  bool mismatchRejected = false;
  try {
    const dgsem::UnstructuredHexMesh3D invalid(
        data.topology, geometryX, geometryY, geometryZ, geometryReference,
        mixedSolutionReference);
    (void)invalid;
  } catch (const std::invalid_argument&) {
    mismatchRejected = true;
  }
  dgsem::test::require(mismatchRejected,
                       "Mismatched high-order interface was accepted.");
}

void testInvertedHexIsRejected() {
  const std::vector<dgsem::MeshPoint3D> points = {
      {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
      {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
  const std::vector<dgsem::HexElementNodes3D> elements = {
      {{1, 0, 3, 2, 5, 4, 7, 6}}};
  const dgsem::OrthonormalLegendre3D reference(2);
  bool rejected = false;
  try {
    const dgsem::UnstructuredHexMesh3D invalid(points, elements, {},
                                                reference);
    (void)invalid;
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  dgsem::test::require(rejected,
                       "Inverted external hexahedron was not rejected.");
}

void testGraphPartition() {
  const dgsem::OrthonormalLegendre3D reference(2);
  const auto mesh = makePeriodicMesh(4, reference);
  const std::vector<int> owners =
      dgsem::buildBalancedGraphElementOwners3D(mesh->topology(), 5);
  const dgsem::GraphPartitionQuality3D quality =
      dgsem::analyzeGraphPartition3D(mesh->topology(), owners, 5);
  dgsem::test::require(
      quality.maximumElementsPerPart - quality.minimumElementsPerPart <= 1,
      "Graph partition is not element-count balanced.");
  dgsem::test::require(quality.cutInteriorFaces > 0 &&
                           quality.communicatingPartPairs > 0,
                       "Graph partition did not expose interface statistics.");
  for (int rank = 0; rank < 5; ++rank) {
    const dgsem::StaticElementPartition3D partition(owners, rank, 5);
    for (int local = 0; local < partition.localNumElements(); ++local) {
      const int global = partition.globalElement(local);
      dgsem::test::require(partition.localIndex(global) == local &&
                               partition.ownerOf(global) == rank,
                           "Graph partition local/global lookup is inconsistent.");
    }
  }
}

double runAdvection(int cells) {
  constexpr int degree = 2;
  constexpr double endTime = 2.0;
  const dgsem::OrthonormalLegendre3D reference(degree);
  const auto mesh = makePeriodicMesh(cells, reference);
  auto equation =
      std::make_shared<dgsem::LinearAdvectionEquation3D>(kVelocity);
  auto flux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  dgsem::DGSpatialOperator3D spatial(reference, mesh, equation, flux,
                                     boundary);
  dgsem::DGSolver3D solver(
      spatial, std::make_shared<dgsem::CarpenterKennedy2N54Integrator3D>());
  const dgsem::Field3D initial = spatial.sampleScalar(initialCondition);
  const dgsem::Field3D numerical =
      solver.solveHyperbolicWithCfl(initial, 0.0, endTime, 0.15);
  const dgsem::Field3D exact = spatial.sampleScalar(
      [](double x, double y, double z) {
        return exactSolution(x, y, z, endTime);
      });
  const dgsem::Field3D constant = spatial.sampleScalar(
      [](double, double, double) { return 1.25; });
  const double freeStreamResidual =
      spatial.computeHyperbolicRHS(constant, 0.0)
          .var(0)
          .cwiseAbs()
          .maxCoeff();
  dgsem::test::require(freeStreamResidual < 2.0e-10,
                       "Unstructured warped mesh does not preserve free stream.");
  return solver.variableL2Norm(numerical - exact, 0);
}

void testLinearAdvectionConvergence() {
  const std::array<int, 3> sizes{{2, 4, 8}};
  std::array<double, 3> errors{};
  for (int index = 0; index < 3; ++index) {
    errors[static_cast<std::size_t>(index)] =
        runAdvection(sizes[static_cast<std::size_t>(index)]);
    std::cout << "Unstructured 3D advection: K = "
              << sizes[static_cast<std::size_t>(index)]
              << "^3, error = " << errors[static_cast<std::size_t>(index)]
              << '\n';
  }
  dgsem::test::require(errors[0] > errors[1] && errors[1] > errors[2],
                       "Unstructured advection errors do not decrease.");
  const double firstOrder = std::log(errors[0] / errors[1]) / std::log(2.0);
  const double secondOrder = std::log(errors[1] / errors[2]) / std::log(2.0);
  std::cout << "Unstructured 3D advection orders: " << firstOrder << ", "
            << secondOrder << '\n';
  dgsem::test::require(firstOrder > 2.5 && secondOrder > 2.7,
                       "Unstructured degree-two advection lost third-order behavior.");
}

}  // namespace

int main() {
  testAllFacePermutations();
  testExternalReaderAndQuality();
  testInvertedHexIsRejected();
  testGraphPartition();
  testLinearAdvectionConvergence();
  return 0;
}
