#include "dgsem/core/3d/mesh_cache_3d.hpp"

#include "dgsem/core/3d/reference_element_3d.hpp"

#include <array>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace dgsem {
namespace {

void validateTopologyShape(const MeshTopology3D& topology) {
  if (topology.numElements < 1 || topology.numFaces < 1 ||
      topology.numGlobalNodes < 8 || topology.numFaceNodes < 1 ||
      topology.numFacesPerElement != OrthonormalLegendre3D::kNumFaces) {
    throw std::invalid_argument(
        "MeshComputationCache3D requires a non-empty hexahedral topology.");
  }
  if (topology.elementToNode.rows() != 8 ||
      topology.elementToNode.cols() != topology.numElements ||
      topology.faceToNode.rows() != 4 ||
      topology.faceToNode.cols() != topology.numFaces ||
      topology.faceToElement.rows() != 2 ||
      topology.faceToElement.cols() != topology.numFaces ||
      topology.elementToFace.rows() != topology.numFacesPerElement ||
      topology.elementToFace.cols() != topology.numElements ||
      static_cast<int>(topology.faceBoundaryNames.size()) !=
          topology.numFaces ||
      static_cast<int>(topology.faceSecondaryPermutations.size()) !=
          topology.numFaces) {
    throw std::invalid_argument(
        "MeshComputationCache3D topology storage is incomplete.");
  }
}

void validateFaceIndex(const MeshTopology3D& topology, int face,
                       const char* context) {
  if (face < 0 || face >= topology.numFaces) {
    throw std::out_of_range(std::string(context) +
                            ": face index out of range.");
  }
}

void validateElementIndex(const MeshTopology3D& topology, int element,
                          const char* context) {
  if (element < 0 || element >= topology.numElements) {
    throw std::out_of_range(std::string(context) +
                            ": element index out of range.");
  }
}

int findLocalFace(const MeshTopology3D& topology, int element, int face) {
  validateElementIndex(topology, element, "MeshComputationCache3D");
  int result = -1;
  for (int localFace = 0; localFace < topology.numFacesPerElement;
       ++localFace) {
    if (topology.elementToFace(localFace, element) == face) {
      if (result >= 0) {
        throw std::invalid_argument(
            "A hexahedron references the same face more than once.");
      }
      result = localFace;
    }
  }
  if (result < 0) {
    throw std::invalid_argument(
        "Mesh topology is missing an element-to-face entry.");
  }
  return result;
}

int localFaceCorner(int localFace, int u, int v) {
  static constexpr std::array<std::array<int, 4>, 6> kCorners = {{
      {{0, 3, 4, 7}},  // r-: (u, v) = (s, t)
      {{1, 2, 5, 6}},  // r+: (u, v) = (s, t)
      {{0, 1, 4, 5}},  // s-: (u, v) = (r, t)
      {{3, 2, 7, 6}},  // s+: (u, v) = (r, t)
      {{0, 1, 3, 2}},  // t-: (u, v) = (r, s)
      {{4, 5, 7, 6}},  // t+: (u, v) = (r, s)
  }};
  if (localFace < 0 || localFace >= OrthonormalLegendre3D::kNumFaces) {
    throw std::out_of_range("Unknown hexahedron local face.");
  }
  return kCorners[static_cast<std::size_t>(localFace)]
                 [static_cast<std::size_t>(u + 2 * v)];
}

int localFaceGlobalNode(const MeshTopology3D& topology, int element,
                        int localFace, int u, int v) {
  const int node = topology.elementToNode(
      localFaceCorner(localFace, u, v), element);
  if (node < 0 || node >= topology.numGlobalNodes) {
    throw std::invalid_argument(
        "A hexahedron face references an invalid global node.");
  }
  return node;
}

void validateFaceCorners(const MeshTopology3D& topology, int face,
                         int element, int localFace) {
  std::set<int> faceNodes;
  std::set<int> elementFaceNodes;
  for (int corner = 0; corner < 4; ++corner) {
    const int node = topology.faceToNode(corner, face);
    if (node < 0 || node >= topology.numGlobalNodes) {
      throw std::invalid_argument(
          "A topology face references an invalid global node.");
    }
    faceNodes.insert(node);
  }
  for (int v = 0; v < 2; ++v) {
    for (int u = 0; u < 2; ++u) {
      elementFaceNodes.insert(
          localFaceGlobalNode(topology, element, localFace, u, v));
    }
  }
  if (faceNodes.size() != 4 || elementFaceNodes != faceNodes) {
    throw std::invalid_argument(
        "Face corners are inconsistent with the adjacent hexahedron.");
  }
}

bool samePermutation(const FacePermutation3D& lhs,
                     const FacePermutation3D& rhs) {
  return lhs.swapUV == rhs.swapUV && lhs.flipU == rhs.flipU &&
         lhs.flipV == rhs.flipV;
}

FacePermutation3D inferSecondaryPermutation(
    const MeshTopology3D& topology, int primaryElement, int primaryLocalFace,
    int secondaryElement, int secondaryLocalFace) {
  int matches = 0;
  FacePermutation3D result;
  for (int swap = 0; swap < 2; ++swap) {
    for (int flipU = 0; flipU < 2; ++flipU) {
      for (int flipV = 0; flipV < 2; ++flipV) {
        const FacePermutation3D candidate{
            swap != 0, flipU != 0, flipV != 0};
        bool matchesCorners = true;
        for (int v = 0; v < 2; ++v) {
          for (int u = 0; u < 2; ++u) {
            const auto [secondaryU, secondaryV] =
                candidate.matchedSecondaryCoordinates(u, v, 2);
            matchesCorners = matchesCorners &&
                             localFaceGlobalNode(
                                 topology, primaryElement, primaryLocalFace,
                                 u, v) ==
                                 localFaceGlobalNode(
                                     topology, secondaryElement,
                                     secondaryLocalFace, secondaryU,
                                     secondaryV);
          }
        }
        if (matchesCorners) {
          result = candidate;
          ++matches;
        }
      }
    }
  }
  if (matches != 1) {
    throw std::invalid_argument(
        "Unable to infer a unique quadrilateral face permutation.");
  }
  return result;
}

int singleElementOnFace(const MeshTopology3D& topology, int face,
                        const char* context) {
  validateFaceIndex(topology, face, context);
  const int firstElement = topology.faceToElement(0, face);
  const int secondElement = topology.faceToElement(1, face);
  if ((firstElement >= 0) == (secondElement >= 0)) {
    throw std::invalid_argument(std::string(context) +
                                ": periodic faces must be physical boundary "
                                "faces.");
  }
  const int element = firstElement >= 0 ? firstElement : secondElement;
  validateElementIndex(topology, element, context);
  return element;
}

int resolvePeriodicElement(const MeshTopology3D& topology, int face,
                           int requestedElement, const char* context) {
  const int faceElement = singleElementOnFace(topology, face, context);
  if (requestedElement >= 0 && requestedElement != faceElement) {
    throw std::invalid_argument(std::string(context) +
                                ": requested element does not own the face.");
  }
  return faceElement;
}

int resolvePeriodicLocalFace(const MeshTopology3D& topology, int element,
                             int face, int requestedLocalFace,
                             const char* context) {
  const int localFace = findLocalFace(topology, element, face);
  if (requestedLocalFace >= 0 && requestedLocalFace != localFace) {
    throw std::invalid_argument(
        std::string(context) +
        ": requested local face does not match the topology.");
  }
  return localFace;
}

std::string boundaryNameForFace(const MeshTopology3D& topology, int face) {
  const auto faceIndex = static_cast<std::size_t>(face);
  if (!topology.faceBoundaryNames[faceIndex].empty()) {
    return topology.faceBoundaryNames[faceIndex];
  }
  throw std::invalid_argument(
      "Physical boundary face is missing a boundary name.");
}

}  // namespace

MeshComputationCache3D buildMeshComputationCache3D(
    const MeshTopology3D& topology) {
  validateTopologyShape(topology);

  MeshComputationCache3D cache;
  cache.interfaces.reserve(static_cast<std::size_t>(topology.numFaces) +
                           topology.periodicFacePairs.size());
  cache.boundaryFaces.reserve(
      static_cast<std::size_t>(topology.numFaces));
  std::unordered_set<int> periodicFaces;
  periodicFaces.reserve(2 * topology.periodicFacePairs.size());

  for (const PeriodicFacePair3D& pair : topology.periodicFacePairs) {
    if (!pair.translation.allFinite()) {
      throw std::invalid_argument(
          "PeriodicFacePair3D requires a finite translation.");
    }
    const int primaryElement = resolvePeriodicElement(
        topology, pair.primaryFace, pair.primaryElement,
        "PeriodicFacePair3D(primary)");
    const int secondaryElement = resolvePeriodicElement(
        topology, pair.secondaryFace, pair.secondaryElement,
        "PeriodicFacePair3D(secondary)");
    const int primaryLocalFace = resolvePeriodicLocalFace(
        topology, primaryElement, pair.primaryFace, pair.primaryLocalFace,
        "PeriodicFacePair3D(primary)");
    const int secondaryLocalFace = resolvePeriodicLocalFace(
        topology, secondaryElement, pair.secondaryFace,
        pair.secondaryLocalFace, "PeriodicFacePair3D(secondary)");
    validateFaceCorners(topology, pair.primaryFace, primaryElement,
                        primaryLocalFace);
    validateFaceCorners(topology, pair.secondaryFace, secondaryElement,
                        secondaryLocalFace);

    if (!periodicFaces.insert(pair.primaryFace).second ||
        !periodicFaces.insert(pair.secondaryFace).second) {
      throw std::invalid_argument(
          "A boundary face appears in more than one periodic pair.");
    }

    InterfaceCache3D interfaceCache;
    interfaceCache.face = pair.primaryFace;
    interfaceCache.secondaryFace = pair.secondaryFace;
    interfaceCache.primaryElement = primaryElement;
    interfaceCache.secondaryElement = secondaryElement;
    interfaceCache.primaryLocalFace = primaryLocalFace;
    interfaceCache.secondaryLocalFace = secondaryLocalFace;
    interfaceCache.secondaryPermutation = pair.secondaryPermutation;
    interfaceCache.translation = pair.translation;
    interfaceCache.periodic = true;
    cache.interfaces.push_back(interfaceCache);
  }

  for (int face = 0; face < topology.numFaces; ++face) {
    const int firstElement = topology.faceToElement(0, face);
    const int secondElement = topology.faceToElement(1, face);
    if (firstElement < -1 || firstElement >= topology.numElements ||
        secondElement < -1 || secondElement >= topology.numElements) {
      throw std::invalid_argument(
          "Mesh topology face-to-element index is out of range.");
    }

    if (firstElement >= 0 && secondElement >= 0) {
      if (firstElement == secondElement) {
        throw std::invalid_argument(
            "An interior face must connect two distinct elements.");
      }
      InterfaceCache3D interfaceCache;
      interfaceCache.face = face;
      interfaceCache.secondaryFace = face;
      interfaceCache.primaryElement = firstElement;
      interfaceCache.secondaryElement = secondElement;
      interfaceCache.primaryLocalFace =
          findLocalFace(topology, firstElement, face);
      interfaceCache.secondaryLocalFace =
          findLocalFace(topology, secondElement, face);
      validateFaceCorners(topology, face, firstElement,
                          interfaceCache.primaryLocalFace);
      validateFaceCorners(topology, face, secondElement,
                          interfaceCache.secondaryLocalFace);
      interfaceCache.secondaryPermutation = inferSecondaryPermutation(
          topology, firstElement, interfaceCache.primaryLocalFace,
          secondElement, interfaceCache.secondaryLocalFace);
      if (!samePermutation(interfaceCache.secondaryPermutation,
                           topology.faceSecondaryPermutations[
                               static_cast<std::size_t>(face)])) {
        throw std::invalid_argument(
            "Stored face permutation disagrees with face corner ordering.");
      }
      cache.interfaces.push_back(interfaceCache);
      continue;
    }

    if (periodicFaces.find(face) != periodicFaces.end()) {
      continue;
    }
    const int boundaryElement =
        firstElement >= 0 ? firstElement : secondElement;
    if (boundaryElement < 0) {
      throw std::invalid_argument(
          "A mesh face has no adjacent element.");
    }
    BoundaryFaceCache3D boundaryCache;
    boundaryCache.face = face;
    boundaryCache.element = boundaryElement;
    boundaryCache.localFace =
        findLocalFace(topology, boundaryElement, face);
    validateFaceCorners(topology, face, boundaryElement,
                        boundaryCache.localFace);
    boundaryCache.boundaryName = boundaryNameForFace(topology, face);
    cache.boundaryFaces.push_back(std::move(boundaryCache));
  }

  return cache;
}

}  // namespace dgsem
