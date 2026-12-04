#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>

namespace dgsem {

// Morton child digit = x_bit + 2*y_bit + 4*z_bit, with x contiguous.
enum class OctChild3D : std::uint8_t {
  kBackLowerLeft = 0,
  kBackLowerRight = 1,
  kBackUpperLeft = 2,
  kBackUpperRight = 3,
  kFrontLowerLeft = 4,
  kFrontLowerRight = 5,
  kFrontUpperLeft = 6,
  kFrontUpperRight = 7,
};
constexpr bool isValidOctChild3D(OctChild3D child) noexcept {
  return static_cast<std::uint8_t>(child) < 8;
}

// Stable identity of a cell in a forest of octrees. The root ID identifies
// an element of the immutable coarse mesh. Every refinement appends three bits
// to mortonPath, using the OctChild3D value as the next base-8 digit.
//
// A CellId3D is independent of a leaf's current array index. This is required
// for conservative solution transfer and later MPI repartitioning.
class CellId3D final {
 public:
  using RootId = std::uint32_t;
  using MortonPath = std::uint64_t;

  static constexpr int kBitsPerLevel = 3;
  static constexpr int kMaxLevel =
      std::numeric_limits<MortonPath>::digits / kBitsPerLevel;
  static constexpr RootId kInvalidRootId = std::numeric_limits<RootId>::max();

  CellId3D() noexcept = default;

  CellId3D(RootId rootId, MortonPath mortonPath, int level)
      : rootId_(rootId), mortonPath_(mortonPath) {
    if (rootId == kInvalidRootId) {
      throw std::invalid_argument(
          "CellId3D reserves the maximum root ID as the invalid sentinel.");
    }
    if (level < 0 || level > kMaxLevel) {
      throw std::invalid_argument(
          "CellId3D level is outside its encodable range.");
    }
    if (!pathFitsLevel(mortonPath, level)) {
      throw std::invalid_argument(
          "CellId3D Morton path contains bits above the requested level.");
    }
    level_ = static_cast<std::uint8_t>(level);
  }

  static CellId3D root(RootId rootId) { return CellId3D(rootId, 0, 0); }

  bool valid() const noexcept { return rootId_ != kInvalidRootId; }
  bool isRoot() const noexcept { return valid() && level_ == 0; }

  RootId rootId() const noexcept { return rootId_; }
  MortonPath mortonPath() const noexcept { return mortonPath_; }
  int level() const noexcept { return static_cast<int>(level_); }

  CellId3D child(OctChild3D childPosition) const {
    requireValid("CellId3D::child");
    if (!isValidOctChild3D(childPosition)) {
      throw std::invalid_argument("CellId3D child position is invalid.");
    }
    if (level() >= kMaxLevel) {
      throw std::overflow_error(
          "CellId3D cannot represent another refinement level.");
    }

    const MortonPath childDigit = static_cast<MortonPath>(childPosition);
    return CellId3D(rootId_, (mortonPath_ << kBitsPerLevel) | childDigit,
                    level() + 1);
  }

  std::optional<CellId3D> parent() const {
    requireValid("CellId3D::parent");
    if (isRoot()) {
      return std::nullopt;
    }
    return CellId3D(rootId_, mortonPath_ >> kBitsPerLevel, level() - 1);
  }

  OctChild3D childPosition() const {
    requireValid("CellId3D::childPosition");
    if (isRoot()) {
      throw std::logic_error("A root CellId3D has no child position.");
    }
    return static_cast<OctChild3D>(mortonPath_ & MortonPath{7});
  }

  bool isAncestorOf(const CellId3D& other) const noexcept {
    if (!valid() || !other.valid() || rootId_ != other.rootId_ ||
        level() > other.level()) {
      return false;
    }
    if (isRoot()) {
      return true;
    }

    const int levelDifference = other.level() - level();
    return mortonPath_ ==
           (other.mortonPath_ >> (kBitsPerLevel * levelDifference));
  }

  friend bool operator==(const CellId3D& lhs, const CellId3D& rhs) noexcept {
    return lhs.rootId_ == rhs.rootId_ && lhs.mortonPath_ == rhs.mortonPath_ &&
           lhs.level_ == rhs.level_;
  }

  friend bool operator!=(const CellId3D& lhs, const CellId3D& rhs) noexcept {
    return !(lhs == rhs);
  }

  // Depth-first Morton ordering. Valid IDs sort before the invalid sentinel;
  // roots are ordered first, followed lexicographically by their child paths.
  friend bool operator<(const CellId3D& lhs, const CellId3D& rhs) noexcept {
    if (lhs.valid() != rhs.valid()) {
      return lhs.valid();
    }
    if (!lhs.valid()) {
      return false;
    }
    if (lhs.rootId_ != rhs.rootId_) {
      return lhs.rootId_ < rhs.rootId_;
    }

    const MortonPath lhsKey = lhs.leftAlignedMortonPath();
    const MortonPath rhsKey = rhs.leftAlignedMortonPath();
    if (lhsKey != rhsKey) {
      return lhsKey < rhsKey;
    }
    return lhs.level_ < rhs.level_;
  }

 private:
  static bool pathFitsLevel(MortonPath path, int level) noexcept {
    const int pathBits = kBitsPerLevel * level;
    const MortonPath upperBound = MortonPath{1} << pathBits;
    return path < upperBound;
  }

  void requireValid(const char* operation) const {
    if (!valid()) {
      throw std::logic_error(operation);
    }
  }

  MortonPath leftAlignedMortonPath() const noexcept {
    if (level_ == 0) {
      return 0;
    }
    const int shift =
        std::numeric_limits<MortonPath>::digits - kBitsPerLevel * level();
    return mortonPath_ << shift;
  }

  RootId rootId_ = kInvalidRootId;
  MortonPath mortonPath_ = 0;
  std::uint8_t level_ = 0;
};

// Integer coordinates of a cell in its root's level-local Cartesian grid.
// At level L, x, y and z lie in [0, 2^L). Keeping this representation
// independent of physical geometry lets the adaptive connectivity operate on
// curved and unstructured coarse hexahedra as long as their root faces
// are conforming.
struct CellLogicalLocation3D {
  std::uint64_t x = 0;
  std::uint64_t y = 0;
  std::uint64_t z = 0;
  int level = 0;
};

inline CellLogicalLocation3D logicalLocation3D(const CellId3D& cell) {
  if (!cell.valid()) {
    throw std::invalid_argument("logicalLocation3D requires a valid CellId3D.");
  }

  CellLogicalLocation3D location;
  location.level = cell.level();
  for (int depth = 0; depth < cell.level(); ++depth) {
    const int shift = CellId3D::kBitsPerLevel * (cell.level() - depth - 1);
    const std::uint64_t childDigit =
        (cell.mortonPath() >> shift) & std::uint64_t{7};
    location.x = (location.x << 1) | (childDigit & std::uint64_t{1});
    location.y = (location.y << 1) | ((childDigit >> 1) & std::uint64_t{1});
    location.z = (location.z << 1) | ((childDigit >> 2) & std::uint64_t{1});
  }
  return location;
}

struct CellId3DHash {
  std::size_t operator()(const CellId3D& id) const noexcept {
    std::uint64_t value = id.mortonPath();
    value ^= static_cast<std::uint64_t>(id.rootId()) << 32;
    value ^= static_cast<std::uint64_t>(id.level()) << 56;

    // SplitMix64 finalizer gives a deterministic, inexpensive hash without
    // assigning any semantic meaning to the current leaf array index.
    value ^= value >> 30;
    value *= 0xbf58476d1ce4e5b9ULL;
    value ^= value >> 27;
    value *= 0x94d049bb133111ebULL;
    value ^= value >> 31;
    return static_cast<std::size_t>(value);
  }
};

} // namespace dgsem

namespace std {

template <> struct hash<dgsem::CellId3D> : dgsem::CellId3DHash {};

} // namespace std
