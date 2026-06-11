#pragma once

#include "dgsem/core/2d/quad/cartesian_quad_mesh_2d.hpp"
#include "dgsem/core/2d/quad/unstructured_quad_mesh_2d.hpp"
#include "dgsem/core/2d/field_2d.hpp"
#include "dgsem/core/2d/static_element_partition_2d.hpp"

#include <Eigen/Dense>

#include <memory>
#include <string>
#include <vector>

namespace dgsem {

struct StaticMeshMPIInterfaceFace2D {
  int localFace = -1;
  int globalFace = -1;
  int localElement = -1;
  int localFaceInElement = -1;
  int neighborRank = -1;
  int neighborGlobalElement = -1;
  int neighborLocalFaceInElement = -1;
  int neighborStartNode = 0;
  int neighborNodeIncrement = 1;
  bool periodic = false;
  Eigen::Vector2d ownedToNeighborTranslation = Eigen::Vector2d::Zero();
  std::string boundaryName;

  int matchedNeighborNode(int localNode) const noexcept {
    return neighborStartNode + localNode * neighborNodeIncrement;
  }
};

class StaticLocalMesh2D final {
 public:
  StaticLocalMesh2D(
      StaticElementPartition2D partition,
      std::unique_ptr<UnstructuredQuadMesh2D> mesh,
      std::vector<int> localToGlobalElement,
      std::vector<int> localToGlobalNode,
      std::vector<int> localToGlobalFace,
      std::vector<StaticMeshMPIInterfaceFace2D> mpiInterfaceFaces);

  const StaticElementPartition2D& partition() const noexcept {
    return partition_;
  }

  bool hasMesh() const noexcept { return static_cast<bool>(mesh_); }
  const UnstructuredQuadMesh2D& mesh() const;
  const std::vector<int>& localToGlobalElement() const noexcept {
    return localToGlobalElement_;
  }
  const std::vector<int>& localToGlobalNode() const noexcept {
    return localToGlobalNode_;
  }
  const std::vector<int>& localToGlobalFace() const noexcept {
    return localToGlobalFace_;
  }
  const std::vector<StaticMeshMPIInterfaceFace2D>& mpiInterfaceFaces()
      const noexcept {
    return mpiInterfaceFaces_;
  }

  int numLocalElements() const noexcept {
    return static_cast<int>(localToGlobalElement_.size());
  }
  int globalElement(int localElement) const;
  int localElement(int globalElement) const;
  int globalNode(int localNode) const;
  int globalFace(int localFace) const;

 private:
  StaticElementPartition2D partition_;
  std::unique_ptr<UnstructuredQuadMesh2D> mesh_;
  std::vector<int> localToGlobalElement_;
  std::vector<int> localToGlobalNode_;
  std::vector<int> localToGlobalFace_;
  std::vector<StaticMeshMPIInterfaceFace2D> mpiInterfaceFaces_;
};

StaticLocalMesh2D buildStaticLocalCartesianMesh2D(
    const CartesianQuadMesh2D& globalMesh,
    const StaticElementPartition2D& partition,
    const OrthonormalLegendre2D& reference);

Field2D extractLocalField2D(const Field2D& globalField,
                            const StaticLocalMesh2D& localMesh);
void scatterLocalField2D(const Field2D& localField,
                         const StaticLocalMesh2D& localMesh,
                         Field2D& globalField);

}  // namespace dgsem
