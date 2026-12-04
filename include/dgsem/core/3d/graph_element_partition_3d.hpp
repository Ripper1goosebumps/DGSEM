#pragma once

#include "dgsem/core/3d/mesh_topology_3d.hpp"

#include <vector>

namespace dgsem {

using ElementAdjacencyGraph3D = std::vector<std::vector<int>>;

ElementAdjacencyGraph3D buildElementAdjacencyGraph3D(
    const MeshTopology3D& topology, bool includePeriodicFaces = true);

// Deterministic recursive graph-BFS partitioning. It gives every part either
// floor(K/P) or ceil(K/P) cells and grows graph-local regions rather than
// relying on external file order. Persistent element ids remain untouched.
std::vector<int> buildBalancedGraphElementOwners3D(
    const MeshTopology3D& topology, int numParts,
    bool includePeriodicFaces = true);

struct GraphPartitionQuality3D {
  int numParts = 0;
  int minimumElementsPerPart = 0;
  int maximumElementsPerPart = 0;
  int cutInteriorFaces = 0;
  int cutPeriodicPairs = 0;
  int communicatingPartPairs = 0;
};

GraphPartitionQuality3D analyzeGraphPartition3D(
    const MeshTopology3D& topology, const std::vector<int>& elementOwners,
    int numParts);

}  // namespace dgsem
