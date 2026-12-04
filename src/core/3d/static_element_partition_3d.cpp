#include "dgsem/core/3d/static_element_partition_3d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace dgsem {
namespace {

int beginForRank(int numGlobalElements, int rank, int size) {
  const int base = numGlobalElements / size;
  const int remainder = numGlobalElements % size;
  return rank * base + std::min(rank, remainder);
}

int countForRank(int numGlobalElements, int rank, int size) {
  return numGlobalElements / size +
         (rank < numGlobalElements % size ? 1 : 0);
}

int checkedProduct3D(int first, int second, int third) {
  if (first < 1 || second < 1 || third < 1) {
    throw std::invalid_argument(
        "Cartesian StaticElementPartition3D requires positive element "
        "counts.");
  }
  const long long product = static_cast<long long>(first) * second * third;
  if (product > std::numeric_limits<int>::max()) {
    throw std::overflow_error(
        "Cartesian StaticElementPartition3D element count overflows int.");
  }
  return static_cast<int>(product);
}

std::array<int, 3> chooseProcessGrid(int nx, int ny, int nz, int size) {
  std::array<int, 3> best{{1, 1, size}};
  double bestScore = std::numeric_limits<double>::infinity();
  bool foundNonempty = false;

  for (int px = 1; px <= size; ++px) {
    if (size % px != 0) {
      continue;
    }
    const int remaining = size / px;
    for (int py = 1; py <= remaining; ++py) {
      if (remaining % py != 0) {
        continue;
      }
      const int pz = remaining / py;
      const bool nonempty = px <= nx && py <= ny && pz <= nz;
      if (foundNonempty && !nonempty) {
        continue;
      }
      if (!foundNonempty && nonempty) {
        foundNonempty = true;
        bestScore = std::numeric_limits<double>::infinity();
      }

      const double localX = static_cast<double>(nx) / px;
      const double localY = static_cast<double>(ny) / py;
      const double localZ = static_cast<double>(nz) / pz;
      const double maximum = std::max({localX, localY, localZ});
      const double minimum = std::min({localX, localY, localZ});
      const double aspectPenalty = std::log(maximum / minimum);
      const double cutFaces =
          static_cast<double>(px - 1) * ny * nz +
          static_cast<double>(py - 1) * nx * nz +
          static_cast<double>(pz - 1) * nx * ny;
      const double normalizedCuts =
          cutFaces / static_cast<double>(nx * ny * nz);
      const double emptyPenalty = nonempty ? 0.0 : 1.0e6;
      const double score = emptyPenalty + aspectPenalty +
                           1.0e-3 * normalizedCuts;
      if (score < bestScore) {
        bestScore = score;
        best = {{px, py, pz}};
      }
    }
  }
  return best;
}

int blockBegin(int count, int coordinate, int partitions) {
  const int base = count / partitions;
  const int remainder = count % partitions;
  return coordinate * base + std::min(coordinate, remainder);
}

int blockCount(int count, int coordinate, int partitions) {
  return count / partitions + (coordinate < count % partitions ? 1 : 0);
}

int blockOwnerCoordinate(int index, int count, int partitions) {
  const int base = count / partitions;
  const int remainder = count % partitions;
  const int firstUniformIndex = (base + 1) * remainder;
  if (index < firstUniformIndex) {
    return index / (base + 1);
  }
  return remainder + (index - firstUniformIndex) / base;
}

}  // namespace

StaticElementPartition3D::StaticElementPartition3D(
    int numGlobalElements, int rank, int size)
    : numGlobalElements_(numGlobalElements), rank_(rank), size_(size) {
  if (numGlobalElements_ < 0) {
    throw std::invalid_argument(
        "StaticElementPartition3D requires numGlobalElements >= 0.");
  }
  if (size_ <= 0 || rank_ < 0 || rank_ >= size_) {
    throw std::invalid_argument(
        "StaticElementPartition3D requires size > 0 and 0 <= rank < size.");
  }
  localBegin_ = beginForRank(numGlobalElements_, rank_, size_);
  localEnd_ = localBegin_ + countForRank(numGlobalElements_, rank_, size_);
  localNumElements_ = localEnd_ - localBegin_;
  globalElements_.reserve(localNumElements_);
  for (int element = localBegin_; element < localEnd_; ++element) {
    globalElements_.push_back(element);
  }
}

StaticElementPartition3D::StaticElementPartition3D(
    std::vector<int> elementOwners, int rank, int size)
    : numGlobalElements_(static_cast<int>(elementOwners.size())),
      rank_(rank),
      size_(size),
      graphPartition_(true),
      ownerByElement_(std::move(elementOwners)) {
  if (size_ <= 0 || rank_ < 0 || rank_ >= size_) {
    throw std::invalid_argument(
        "Graph StaticElementPartition3D requires size > 0 and valid rank.");
  }
  globalToLocalElement_.assign(numGlobalElements_, -1);
  for (int element = 0; element < numGlobalElements_; ++element) {
    const int owner = ownerByElement_[static_cast<std::size_t>(element)];
    if (owner < 0 || owner >= size_) {
      throw std::invalid_argument(
          "Graph StaticElementPartition3D owner is outside [0, size).");
    }
    if (owner == rank_) {
      globalToLocalElement_[static_cast<std::size_t>(element)] =
          static_cast<int>(globalElements_.size());
      globalElements_.push_back(element);
    }
  }
  localNumElements_ = static_cast<int>(globalElements_.size());
  localBegin_ = globalElements_.empty() ? 0 : globalElements_.front();
  localEnd_ = globalElements_.empty() ? 0 : globalElements_.back() + 1;
}

StaticElementPartition3D::StaticElementPartition3D(
    int numElementsX, int numElementsY, int numElementsZ, int rank, int size)
    : numGlobalElements_(
          checkedProduct3D(numElementsX, numElementsY, numElementsZ)),
      rank_(rank),
      size_(size),
      cartesianBlock_(true),
      globalElementShape_{{numElementsX, numElementsY, numElementsZ}} {
  if (size_ <= 0 || rank_ < 0 || rank_ >= size_) {
    throw std::invalid_argument(
        "StaticElementPartition3D requires size > 0 and 0 <= rank < size.");
  }
  processGrid_ =
      chooseProcessGrid(numElementsX, numElementsY, numElementsZ, size_);
  processCoordinates_[0] = rank_ % processGrid_[0];
  const int processPlane = rank_ / processGrid_[0];
  processCoordinates_[1] = processPlane % processGrid_[1];
  processCoordinates_[2] = processPlane / processGrid_[1];

  for (int direction = 0; direction < 3; ++direction) {
    localElementBegin3D_[direction] = blockBegin(
        globalElementShape_[direction], processCoordinates_[direction],
        processGrid_[direction]);
    localElementEnd3D_[direction] =
        localElementBegin3D_[direction] +
        blockCount(globalElementShape_[direction],
                   processCoordinates_[direction], processGrid_[direction]);
  }

  const auto localShape = localElementShape();
  localNumElements_ = localShape[0] * localShape[1] * localShape[2];
  globalElements_.reserve(localNumElements_);
  for (int k = localElementBegin3D_[2]; k < localElementEnd3D_[2]; ++k) {
    for (int j = localElementBegin3D_[1]; j < localElementEnd3D_[1]; ++j) {
      for (int i = localElementBegin3D_[0]; i < localElementEnd3D_[0]; ++i) {
        globalElements_.push_back(
            i + numElementsX * (j + numElementsY * k));
      }
    }
  }
  localBegin_ = globalElements_.empty() ? 0 : globalElements_.front();
  localEnd_ = globalElements_.empty() ? 0 : globalElements_.back() + 1;
}

std::array<int, 3> StaticElementPartition3D::localElementShape()
    const noexcept {
  return {{localElementEnd3D_[0] - localElementBegin3D_[0],
           localElementEnd3D_[1] - localElementBegin3D_[1],
           localElementEnd3D_[2] - localElementBegin3D_[2]}};
}

bool StaticElementPartition3D::ownsGlobalElement(
    int globalElement) const noexcept {
  if (graphPartition_) {
    return globalElement >= 0 && globalElement < numGlobalElements_ &&
           ownerByElement_[static_cast<std::size_t>(globalElement)] == rank_;
  }
  if (cartesianBlock_) {
    if (globalElement < 0 || globalElement >= numGlobalElements_) {
      return false;
    }
    const int i = globalElement % globalElementShape_[0];
    const int plane = globalElement / globalElementShape_[0];
    const int j = plane % globalElementShape_[1];
    const int k = plane / globalElementShape_[1];
    return i >= localElementBegin3D_[0] && i < localElementEnd3D_[0] &&
           j >= localElementBegin3D_[1] && j < localElementEnd3D_[1] &&
           k >= localElementBegin3D_[2] && k < localElementEnd3D_[2];
  }
  return globalElement >= localBegin_ && globalElement < localEnd_;
}

int StaticElementPartition3D::ownerOf(int globalElement) const {
  if (globalElement < 0 || globalElement >= numGlobalElements_) {
    throw std::out_of_range(
        "StaticElementPartition3D::ownerOf global element out of range.");
  }
  if (graphPartition_) {
    return ownerByElement_[static_cast<std::size_t>(globalElement)];
  }
  if (cartesianBlock_) {
    const int i = globalElement % globalElementShape_[0];
    const int plane = globalElement / globalElementShape_[0];
    const int j = plane % globalElementShape_[1];
    const int k = plane / globalElementShape_[1];
    const int processX = blockOwnerCoordinate(
        i, globalElementShape_[0], processGrid_[0]);
    const int processY = blockOwnerCoordinate(
        j, globalElementShape_[1], processGrid_[1]);
    const int processZ = blockOwnerCoordinate(
        k, globalElementShape_[2], processGrid_[2]);
    return processX + processGrid_[0] *
                          (processY + processGrid_[1] * processZ);
  }
  const int base = numGlobalElements_ / size_;
  const int remainder = numGlobalElements_ % size_;
  const int firstUniformElement = (base + 1) * remainder;
  if (globalElement < firstUniformElement) {
    return globalElement / (base + 1);
  }
  return remainder + (globalElement - firstUniformElement) / base;
}

int StaticElementPartition3D::localIndex(int globalElement) const {
  if (!ownsGlobalElement(globalElement)) {
    throw std::out_of_range(
        "StaticElementPartition3D::localIndex global element is not local.");
  }
  if (graphPartition_) {
    return globalToLocalElement_[static_cast<std::size_t>(globalElement)];
  }
  if (cartesianBlock_) {
    const int i = globalElement % globalElementShape_[0];
    const int plane = globalElement / globalElementShape_[0];
    const int j = plane % globalElementShape_[1];
    const int k = plane / globalElementShape_[1];
    const auto localShape = localElementShape();
    return (i - localElementBegin3D_[0]) +
           localShape[0] *
               ((j - localElementBegin3D_[1]) +
                localShape[1] * (k - localElementBegin3D_[2]));
  }
  return globalElement - localBegin_;
}

int StaticElementPartition3D::globalElement(int localElement) const {
  if (localElement < 0 || localElement >= localNumElements()) {
    throw std::out_of_range(
        "StaticElementPartition3D::globalElement local element out of range.");
  }
  if (graphPartition_) {
    return globalElements_[static_cast<std::size_t>(localElement)];
  }
  if (cartesianBlock_) {
    const auto localShape = localElementShape();
    const int localI = localElement % localShape[0];
    const int localPlane = localElement / localShape[0];
    const int localJ = localPlane % localShape[1];
    const int localK = localPlane / localShape[1];
    const int i = localElementBegin3D_[0] + localI;
    const int j = localElementBegin3D_[1] + localJ;
    const int k = localElementBegin3D_[2] + localK;
    return i + globalElementShape_[0] *
                   (j + globalElementShape_[1] * k);
  }
  return localBegin_ + localElement;
}

}  // namespace dgsem
