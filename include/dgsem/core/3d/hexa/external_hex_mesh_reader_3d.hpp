#pragma once

#include "dgsem/core/3d/hexa/unstructured_hex_mesh_3d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

#include <Eigen/Dense>

#include <filesystem>
#include <memory>

namespace dgsem {

// Parsed DGSEM_HEX_MESH_V1 data. Geometry coordinates use tensor-product LGL
// order i + n * (j + n * k), one column per compact internal element index.
struct ExternalHexMeshData3D {
  int geometryDegree = 1;
  MeshTopology3D topology;
  Eigen::MatrixXd geometryX;
  Eigen::MatrixXd geometryY;
  Eigen::MatrixXd geometryZ;

  std::shared_ptr<UnstructuredHexMesh3D> buildMesh(
      const OrthonormalLegendre3D& solutionReference,
      double faceCoordinateTolerance = 2.0e-10) const;
};

ExternalHexMeshData3D readExternalHexMesh3D(
    const std::filesystem::path& path);

// Rank zero reads once and broadcasts the file text before every rank parses
// the same deterministic compact topology. Graph partitioning then extracts
// only the rank-owned solution/geometry columns.
ExternalHexMeshData3D readExternalHexMeshDistributed3D(
    const std::filesystem::path& path,
    MPI_Comm communicator = MPI_COMM_WORLD);

}  // namespace dgsem
