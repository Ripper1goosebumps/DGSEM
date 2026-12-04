#pragma once

#include "dgsem/core/3d/mesh_3d.hpp"
#include "dgsem/core/3d/reference_element_3d.hpp"

#include <iosfwd>
#include <vector>

namespace dgsem {

struct HexMeshQualityReport3D {
  int numElements = 0;
  int numFaces = 0;
  int numInteriorFaces = 0;
  int numBoundaryFaces = 0;
  int numPeriodicPairs = 0;
  int numNonPositiveJacobianNodes = 0;
  std::vector<int> nonPositiveJacobianElements;
  double minimumJacobian = 0.0;
  double maximumJacobian = 0.0;
  double minimumScale = 0.0;
  double maximumAspectRatio = 0.0;
  double maximumConformingFaceMismatch = 0.0;
  double maximumPeriodicFaceMismatch = 0.0;
  double metricIdentityResidual = 0.0;

  bool valid() const noexcept {
    return numNonPositiveJacobianNodes == 0 &&
           maximumConformingFaceMismatch >= 0.0 &&
           maximumPeriodicFaceMismatch >= 0.0;
  }
};

HexMeshQualityReport3D analyzeHexMeshQuality3D(
    const Mesh3D& mesh, const OrthonormalLegendre3D& reference);

void writeHexMeshQualityReport3D(std::ostream& output,
                                 const HexMeshQualityReport3D& report);

}  // namespace dgsem
