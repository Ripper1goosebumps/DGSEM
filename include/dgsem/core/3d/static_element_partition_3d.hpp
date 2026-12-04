#pragma once

#include <array>
#include <vector>

namespace dgsem {

// Static ownership of global hexahedra. The legacy constructor retains the
// contiguous one-dimensional partition used by the 2D implementation. The
// Cartesian constructor creates a genuine Px-by-Py-by-Pz block decomposition
// while preserving the x-fast global element numbering
//   element(i,j,k) = i + nx * (j + ny * k).
// Thus output ids remain deterministic even though a rank's global
// element ids are generally non-contiguous.
class StaticElementPartition3D final {
 public:
  StaticElementPartition3D(int numGlobalElements, int rank, int size);
  StaticElementPartition3D(int numElementsX, int numElementsY,
                           int numElementsZ, int rank, int size);
  StaticElementPartition3D(std::vector<int> elementOwners, int rank,
                           int size);

  int numGlobalElements() const noexcept { return numGlobalElements_; }
  int rank() const noexcept { return rank_; }
  int size() const noexcept { return size_; }
  bool isCartesianBlock() const noexcept { return cartesianBlock_; }
  bool isGraphPartition() const noexcept { return graphPartition_; }

  // These legacy scalar bounds describe the exact ownership interval only for
  // a contiguous partition. Cartesian clients should use globalElements() or
  // the per-direction element bounds below.
  int localBegin() const noexcept { return localBegin_; }
  int localEnd() const noexcept { return localEnd_; }
  int localNumElements() const noexcept { return localNumElements_; }

  const std::vector<int>& globalElements() const noexcept {
    return globalElements_;
  }
  const std::array<int, 3>& globalElementShape() const noexcept {
    return globalElementShape_;
  }
  const std::array<int, 3>& processGrid() const noexcept {
    return processGrid_;
  }
  const std::array<int, 3>& processCoordinates() const noexcept {
    return processCoordinates_;
  }
  const std::array<int, 3>& localElementBegin3D() const noexcept {
    return localElementBegin3D_;
  }
  const std::array<int, 3>& localElementEnd3D() const noexcept {
    return localElementEnd3D_;
  }
  const std::vector<int>& elementOwners() const noexcept {
    return ownerByElement_;
  }
  std::array<int, 3> localElementShape() const noexcept;

  bool ownsGlobalElement(int globalElement) const noexcept;
  int ownerOf(int globalElement) const;
  int localIndex(int globalElement) const;
  int globalElement(int localElement) const;

 private:
  int numGlobalElements_ = 0;
  int rank_ = 0;
  int size_ = 1;
  bool cartesianBlock_ = false;
  bool graphPartition_ = false;
  int localBegin_ = 0;
  int localEnd_ = 0;
  int localNumElements_ = 0;
  std::array<int, 3> globalElementShape_{{0, 0, 0}};
  std::array<int, 3> processGrid_{{1, 1, 1}};
  std::array<int, 3> processCoordinates_{{0, 0, 0}};
  std::array<int, 3> localElementBegin3D_{{0, 0, 0}};
  std::array<int, 3> localElementEnd3D_{{0, 0, 0}};
  std::vector<int> globalElements_;
  std::vector<int> ownerByElement_;
  std::vector<int> globalToLocalElement_;
};

}  // namespace dgsem
