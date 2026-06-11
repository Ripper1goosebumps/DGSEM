#include "dgsem/core/2d/static_element_partition_2d.hpp"

#include <algorithm>
#include <stdexcept>

namespace dgsem {
namespace {

void validatePartitionInputs(int numGlobalElements, int rank, int size) {
  if (numGlobalElements < 0) {
    throw std::invalid_argument(
        "StaticElementPartition2D requires numGlobalElements >= 0.");
  }
  if (size <= 0) {
    throw std::invalid_argument("StaticElementPartition2D requires size > 0.");
  }
  if (rank < 0 || rank >= size) {
    throw std::invalid_argument(
        "StaticElementPartition2D requires 0 <= rank < size.");
  }
}

int localBeginForRank(int numGlobalElements, int rank, int size) {
  const int base = numGlobalElements / size;
  const int remainder = numGlobalElements % size;
  return rank * base + std::min(rank, remainder);
}

int localNumElementsForRank(int numGlobalElements, int rank, int size) {
  const int base = numGlobalElements / size;
  const int remainder = numGlobalElements % size;
  return base + (rank < remainder ? 1 : 0);
}

}  // namespace

StaticElementPartition2D::StaticElementPartition2D(int numGlobalElements,
                                                   int rank, int size)
    : numGlobalElements_(numGlobalElements), rank_(rank), size_(size) {
  validatePartitionInputs(numGlobalElements_, rank_, size_);
  localBegin_ = localBeginForRank(numGlobalElements_, rank_, size_);
  localEnd_ = localBegin_ +
              localNumElementsForRank(numGlobalElements_, rank_, size_);
}

bool StaticElementPartition2D::ownsGlobalElement(int globalElement) const noexcept {
  return globalElement >= localBegin_ && globalElement < localEnd_;
}

int StaticElementPartition2D::ownerOf(int globalElement) const {
  if (globalElement < 0 || globalElement >= numGlobalElements_) {
    throw std::out_of_range(
        "StaticElementPartition2D::ownerOf global element out of range.");
  }

  const int base = numGlobalElements_ / size_;
  const int remainder = numGlobalElements_ % size_;
  const int firstUniformElement = (base + 1) * remainder;
  if (globalElement < firstUniformElement) {
    return globalElement / (base + 1);
  }
  return remainder + (globalElement - firstUniformElement) / base;
}

int StaticElementPartition2D::localIndex(int globalElement) const {
  if (!ownsGlobalElement(globalElement)) {
    throw std::out_of_range(
        "StaticElementPartition2D::localIndex global element is not local.");
  }
  return globalElement - localBegin_;
}

int StaticElementPartition2D::globalElement(int localElement) const {
  if (localElement < 0 || localElement >= localNumElements()) {
    throw std::out_of_range(
        "StaticElementPartition2D::globalElement local element out of range.");
  }
  return localBegin_ + localElement;
}

}  // namespace dgsem
