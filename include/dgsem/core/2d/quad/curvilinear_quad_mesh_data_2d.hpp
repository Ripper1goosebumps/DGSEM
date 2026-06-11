#pragma once

#include "dgsem/core/2d/mesh_topology_2d.hpp"
#include "dgsem/core/2d/quad/quad_topology_builder_2d.hpp"

#include <string>
#include <vector>

namespace dgsem {

struct CurvedQuadFace2D {
  int element = -1;
  int localFace = -1;
  std::string boundaryName;
  std::vector<MeshPoint2D> interpolationPoints;
};

struct CurvilinearQuadMeshData2D {
  int geometryDegree = -1;
  MeshTopology2D topology;
  std::vector<MeshPoint2D> cornerPoints;
  std::vector<QuadElementNodes2D> elements;
  std::vector<QuadBoundaryEdge2D> boundaryEdges;
  std::vector<CurvedQuadFace2D> curvedFaces;
};

}  // namespace dgsem
