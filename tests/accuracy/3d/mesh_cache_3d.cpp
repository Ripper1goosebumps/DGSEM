#include "tests/common/test_utils_3d.hpp"

#include "dgsem/cartesian_hex_mesh_3d.hpp"
#include "dgsem/mesh_cache_3d.hpp"

#include <array>
#include <stdexcept>

namespace {

template <typename Exception, typename Function>
bool throws(Function&& function) {
  try {
    function();
  } catch (const Exception&) {
    return true;
  }
  return false;
}

bool samePermutation(const dgsem::FacePermutation3D& first,
                     const dgsem::FacePermutation3D& second) {
  return first.swapUV == second.swapUV && first.flipU == second.flipU &&
         first.flipV == second.flipV;
}

int localFaceCorner(int localFace, int u, int v) {
  static constexpr std::array<std::array<int, 4>, 6> kCorners = {{
      {{0, 3, 4, 7}}, {{1, 2, 5, 6}}, {{0, 1, 4, 5}},
      {{3, 2, 7, 6}}, {{0, 1, 3, 2}}, {{4, 5, 7, 6}},
  }};
  return kCorners.at(static_cast<std::size_t>(localFace))
      .at(static_cast<std::size_t>(u + 2 * v));
}

dgsem::MeshTopology3D makePermutedTwoElementTopology(
    const dgsem::FacePermutation3D& permutation) {
  dgsem::MeshTopology3D topology;
  topology.numElements = 2;
  topology.numGlobalNodes = 16;
  topology.numFaces = 1;
  topology.numFacesPerElement = 6;
  topology.numFaceNodes = 16;
  topology.elementToNode.resize(8, 2);
  for (int corner = 0; corner < 8; ++corner) {
    topology.elementToNode(corner, 0) = corner;
    topology.elementToNode(corner, 1) = 8 + corner;
  }

  constexpr int kPrimaryFace = dgsem::OrthonormalLegendre3D::kRightFace;
  constexpr int kSecondaryFace = dgsem::OrthonormalLegendre3D::kLeftFace;
  for (int v = 0; v < 2; ++v) {
    for (int u = 0; u < 2; ++u) {
      const auto [secondaryU, secondaryV] =
          permutation.matchedSecondaryCoordinates(u, v, 2);
      topology.elementToNode(
          localFaceCorner(kSecondaryFace, secondaryU, secondaryV), 1) =
          topology.elementToNode(localFaceCorner(kPrimaryFace, u, v), 0);
    }
  }

  topology.faceToNode.resize(4, 1);
  for (int corner = 0; corner < 4; ++corner) {
    topology.faceToNode(corner, 0) =
        topology.elementToNode(localFaceCorner(kPrimaryFace, corner % 2,
                                               corner / 2),
                               0);
  }
  topology.faceToElement.resize(2, 1);
  topology.faceToElement.col(0) << 0, 1;
  topology.elementToFace = Eigen::MatrixXi::Constant(6, 2, -1);
  topology.elementToFace(kPrimaryFace, 0) = 0;
  topology.elementToFace(kSecondaryFace, 1) = 0;
  topology.faceBoundaryNames = {""};
  topology.faceSecondaryPermutations = {permutation};
  return topology;
}

void testCartesianCountsAndPeriodicity() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre3D reference(3);
  const dgsem::CartesianHexMesh3D physicalMesh(
      -1.0, 2.0, -2.0, 1.0, 0.0, 4.0, 2, 3, 4, reference);
  const dgsem::MeshComputationCache3D physicalCache =
      dgsem::buildMeshComputationCache3D(physicalMesh.topology());
  require(physicalCache.interfaces.size() == 46,
          "2x3x4 Cartesian cache interior-interface count mismatch.");
  require(physicalCache.boundaryFaces.size() == 52,
          "2x3x4 Cartesian cache boundary-face count mismatch.");
  for (const dgsem::InterfaceCache3D& interfaceCache :
       physicalCache.interfaces) {
    require(!interfaceCache.periodic,
            "Non-periodic Cartesian mesh created a periodic interface.");
    require(interfaceCache.translation.isZero(),
            "Interior Cartesian interface translation must be zero.");
    require(samePermutation(interfaceCache.secondaryPermutation, {}),
            "Cartesian interior faces should use identity permutations.");
  }

  const dgsem::CartesianHexMesh3D periodicMesh(
      -1.0, 2.0, -2.0, 1.0, 0.0, 4.0, 2, 3, 4, reference,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  const dgsem::MeshComputationCache3D periodicCache =
      dgsem::buildMeshComputationCache3D(periodicMesh.topology());
  require(periodicCache.interfaces.size() == 72,
          "Fully periodic Cartesian cache interface count mismatch.");
  require(periodicCache.boundaryFaces.empty(),
          "Fully periodic Cartesian cache should have no physical faces.");

  std::array<int, 3> periodicDirections{};
  for (const dgsem::InterfaceCache3D& interfaceCache :
       periodicCache.interfaces) {
    if (!interfaceCache.periodic) {
      continue;
    }
    if (interfaceCache.translation.x() != 0.0) {
      ++periodicDirections[0];
    } else if (interfaceCache.translation.y() != 0.0) {
      ++periodicDirections[1];
    } else if (interfaceCache.translation.z() != 0.0) {
      ++periodicDirections[2];
    }
  }
  require(periodicDirections == std::array<int, 3>{12, 8, 6},
          "Cartesian periodic pairs were not cached in all three directions.");
}

void testAllEightFacePermutations() {
  using dgsem::test::require;

  for (int swap = 0; swap < 2; ++swap) {
    for (int flipU = 0; flipU < 2; ++flipU) {
      for (int flipV = 0; flipV < 2; ++flipV) {
        const dgsem::FacePermutation3D expected{
            swap != 0, flipU != 0, flipV != 0};
        const dgsem::MeshTopology3D topology =
            makePermutedTwoElementTopology(expected);
        const dgsem::MeshComputationCache3D cache =
            dgsem::buildMeshComputationCache3D(topology);
        require(cache.interfaces.size() == 1 &&
                    cache.boundaryFaces.empty(),
                "Synthetic two-element topology cache shape mismatch.");
        const dgsem::InterfaceCache3D& interfaceCache =
            cache.interfaces.front();
        require(samePermutation(interfaceCache.secondaryPermutation,
                                expected),
                "Mesh cache inferred the wrong face permutation.");
        for (int v = 0; v < 4; ++v) {
          for (int u = 0; u < 4; ++u) {
            require(interfaceCache.matchedSecondaryNode(u, v, 4) ==
                        expected.matchedSecondaryNode(u, v, 4),
                    "Cached high-order face-node permutation mismatch.");
          }
        }
      }
    }
  }
}

void testStoredPermutationValidation() {
  using dgsem::test::require;

  dgsem::MeshTopology3D topology =
      makePermutedTwoElementTopology({});
  topology.faceSecondaryPermutations[0].flipU = true;
  require(throws<std::invalid_argument>([&] {
            (void)dgsem::buildMeshComputationCache3D(topology);
          }),
          "Mesh cache should reject a stored face permutation that disagrees "
          "with corner connectivity.");
}

}  // namespace

int main() {
  testCartesianCountsAndPeriodicity();
  testAllEightFacePermutations();
  testStoredPermutationValidation();
  return 0;
}
