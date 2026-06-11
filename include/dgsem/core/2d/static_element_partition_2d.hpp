#pragma once

namespace dgsem {

class StaticElementPartition2D final {
 public:
  StaticElementPartition2D(int numGlobalElements, int rank, int size);

  int numGlobalElements() const noexcept { return numGlobalElements_; }
  int rank() const noexcept { return rank_; }
  int size() const noexcept { return size_; }
  int localBegin() const noexcept { return localBegin_; }
  int localEnd() const noexcept { return localEnd_; }
  int localNumElements() const noexcept { return localEnd_ - localBegin_; }

  bool ownsGlobalElement(int globalElement) const noexcept;
  int ownerOf(int globalElement) const;
  int localIndex(int globalElement) const;
  int globalElement(int localElement) const;

 private:
  int numGlobalElements_ = 0;
  int rank_ = 0;
  int size_ = 1;
  int localBegin_ = 0;
  int localEnd_ = 0;
};

}  // namespace dgsem
