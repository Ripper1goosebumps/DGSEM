#pragma once

#include "dgsem/core/3d/mesh_topology_3d.hpp"
#include <vector>

namespace dgsem {

class CartesianHexMeshGenerator3D {
 public:
  static int numElements(int numElementsX, int numElementsY,
                         int numElementsZ);

  static MeshTopology3D buildTopology(double xMin, double xMax,
                                      double yMin, double yMax,
                                      double zMin, double zMax,
                                      int numElementsX, int numElementsY,
                                      int numElementsZ, int numFaceNodes);

  // Axis-aligned rectilinear boxes. Each interval is an affine root; the
  // coordinate arrays contain element EDGES, not solution LGL nodes.
  static MeshTopology3D buildTopology(const std::vector<double>& xEdges,
                                      const std::vector<double>& yEdges,
                                      const std::vector<double>& zEdges,
                                      int numFaceNodes);
};

// Uniform [minimum,maximum], followed by an increasing geometric extension.
// Its first interval equals the uniform spacing. The growth ratio is solved
// from the prescribed length and count, not applied then abruptly rescaled.
std::vector<double> geometricBufferAxis3D(double minimum,double maximum,
    int uniformElements,int bufferElements,double bufferLength);
// Same join/count/extent, but interval WIDTH increases arithmetically.
std::vector<double> linearWidthBufferAxis3D(double minimum,double maximum,
    int uniformElements,int bufferElements,double bufferLength);

}  // namespace dgsem
