#include "dgsem/core/3d/graph_element_partition_3d.hpp"

#include <algorithm>
#include <limits>
#include <queue>
#include <set>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace dgsem {
namespace {

void addUndirectedEdge(ElementAdjacencyGraph3D& graph, int first,
                       int second) {
  if (first < 0 || second < 0 || first == second ||
      first >= static_cast<int>(graph.size()) ||
      second >= static_cast<int>(graph.size())) {
    if (first == second && first >= 0 &&
        first < static_cast<int>(graph.size())) {
      return;
    }
    throw std::invalid_argument(
        "Hex topology contains an invalid element adjacency.");
  }
  graph[static_cast<std::size_t>(first)].push_back(second);
  graph[static_cast<std::size_t>(second)].push_back(first);
}

std::vector<int> breadthFirstOrder(
    const std::vector<int>& subset, const ElementAdjacencyGraph3D& graph) {
  std::vector<bool> inSubset(graph.size(), false);
  std::vector<bool> visited(graph.size(), false);
  for (int element : subset) {
    if (element < 0 || element >= static_cast<int>(graph.size())) {
      throw std::out_of_range("Graph partition subset element is invalid.");
    }
    inSubset[static_cast<std::size_t>(element)] = true;
  }
  std::vector<int> sorted = subset;
  std::sort(sorted.begin(), sorted.end());
  std::vector<int> order;
  order.reserve(subset.size());
  std::queue<int> frontier;
  for (int seed : sorted) {
    if (visited[static_cast<std::size_t>(seed)]) continue;
    visited[static_cast<std::size_t>(seed)] = true;
    frontier.push(seed);
    while (!frontier.empty()) {
      const int element = frontier.front();
      frontier.pop();
      order.push_back(element);
      for (int neighbor : graph[static_cast<std::size_t>(element)]) {
        if (inSubset[static_cast<std::size_t>(neighbor)] &&
            !visited[static_cast<std::size_t>(neighbor)]) {
          visited[static_cast<std::size_t>(neighbor)] = true;
          frontier.push(neighbor);
        }
      }
    }
  }
  return order;
}

void recursivePartition(const std::vector<int>& subset, int firstPart,
                        int numParts, const ElementAdjacencyGraph3D& graph,
                        std::vector<int>& owners) {
  if (subset.empty()) return;
  if (numParts == 1) {
    for (int element : subset) {
      owners[static_cast<std::size_t>(element)] = firstPart;
    }
    return;
  }
  const int leftParts = numParts / 2;
  const int rightParts = numParts - leftParts;
  const std::vector<int> order = breadthFirstOrder(subset, graph);
  std::size_t leftSize =
      (order.size() * static_cast<std::size_t>(leftParts) +
       static_cast<std::size_t>(numParts) - 1) /
      static_cast<std::size_t>(numParts);
  if (order.size() >= static_cast<std::size_t>(numParts)) {
    leftSize = std::max(leftSize, static_cast<std::size_t>(leftParts));
    leftSize = std::min(
        leftSize, order.size() - static_cast<std::size_t>(rightParts));
  }
  const std::vector<int> left(order.begin(), order.begin() + leftSize);
  const std::vector<int> right(order.begin() + leftSize, order.end());
  recursivePartition(left, firstPart, leftParts, graph, owners);
  recursivePartition(right, firstPart + leftParts, rightParts, graph,
                     owners);
}

void validateOwners(const MeshTopology3D& topology,
                    const std::vector<int>& owners, int numParts) {
  if (numParts < 1 ||
      static_cast<int>(owners.size()) != topology.numElements) {
    throw std::invalid_argument(
        "Graph partition owner count/part count is inconsistent.");
  }
  for (int owner : owners) {
    if (owner < 0 || owner >= numParts) {
      throw std::invalid_argument(
          "Graph partition owner is outside [0, numParts).");
    }
  }
}

}  // namespace

ElementAdjacencyGraph3D buildElementAdjacencyGraph3D(
    const MeshTopology3D& topology, bool includePeriodicFaces) {
  if (topology.numElements < 1 || topology.faceToElement.rows() != 2 ||
      topology.faceToElement.cols() != topology.numFaces) {
    throw std::invalid_argument(
        "Element adjacency requires a valid hexahedron topology.");
  }
  ElementAdjacencyGraph3D graph(
      static_cast<std::size_t>(topology.numElements));
  for (int face = 0; face < topology.numFaces; ++face) {
    const int first = topology.faceToElement(0, face);
    const int second = topology.faceToElement(1, face);
    if (first >= 0 && second >= 0) addUndirectedEdge(graph, first, second);
  }
  if (includePeriodicFaces) {
    for (const PeriodicFacePair3D& pair : topology.periodicFacePairs) {
      addUndirectedEdge(graph, pair.primaryElement, pair.secondaryElement);
    }
  }
  for (std::vector<int>& neighbors : graph) {
    std::sort(neighbors.begin(), neighbors.end());
    neighbors.erase(std::unique(neighbors.begin(), neighbors.end()),
                    neighbors.end());
  }
  return graph;
}

std::vector<int> buildBalancedGraphElementOwners3D(
    const MeshTopology3D& topology, int numParts,
    bool includePeriodicFaces) {
  if (numParts < 1) {
    throw std::invalid_argument("Graph partition requires numParts >= 1.");
  }
  const ElementAdjacencyGraph3D graph =
      buildElementAdjacencyGraph3D(topology, includePeriodicFaces);
  std::vector<int> elements(static_cast<std::size_t>(topology.numElements));
  for (int element = 0; element < topology.numElements; ++element) {
    elements[static_cast<std::size_t>(element)] = element;
  }
  std::vector<int> owners(static_cast<std::size_t>(topology.numElements), -1);
  recursivePartition(elements, 0, numParts, graph, owners);
  for (int& owner : owners) {
    if (owner < 0) owner = std::min(numParts - 1, 0);
  }
  return owners;
}

GraphPartitionQuality3D analyzeGraphPartition3D(
    const MeshTopology3D& topology, const std::vector<int>& elementOwners,
    int numParts) {
  validateOwners(topology, elementOwners, numParts);
  GraphPartitionQuality3D quality;
  quality.numParts = numParts;
  std::vector<int> counts(static_cast<std::size_t>(numParts), 0);
  for (int owner : elementOwners) {
    ++counts[static_cast<std::size_t>(owner)];
  }
  quality.minimumElementsPerPart =
      *std::min_element(counts.begin(), counts.end());
  quality.maximumElementsPerPart =
      *std::max_element(counts.begin(), counts.end());
  std::set<std::pair<int, int>> communicatingPairs;
  for (int face = 0; face < topology.numFaces; ++face) {
    const int first = topology.faceToElement(0, face);
    const int second = topology.faceToElement(1, face);
    if (first < 0 || second < 0) continue;
    const int firstOwner = elementOwners[static_cast<std::size_t>(first)];
    const int secondOwner = elementOwners[static_cast<std::size_t>(second)];
    if (firstOwner != secondOwner) {
      ++quality.cutInteriorFaces;
      communicatingPairs.emplace(std::min(firstOwner, secondOwner),
                                 std::max(firstOwner, secondOwner));
    }
  }
  for (const PeriodicFacePair3D& pair : topology.periodicFacePairs) {
    const int firstOwner =
        elementOwners[static_cast<std::size_t>(pair.primaryElement)];
    const int secondOwner =
        elementOwners[static_cast<std::size_t>(pair.secondaryElement)];
    if (firstOwner != secondOwner) {
      ++quality.cutPeriodicPairs;
      communicatingPairs.emplace(std::min(firstOwner, secondOwner),
                                 std::max(firstOwner, secondOwner));
    }
  }
  quality.communicatingPartPairs =
      static_cast<int>(communicatingPairs.size());
  return quality;
}

}  // namespace dgsem
