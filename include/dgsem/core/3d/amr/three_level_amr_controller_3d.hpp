#pragma once
#include "dgsem/core/3d/amr/adaptive_leaf_data_3d.hpp"
#include <map>
#include <optional>
#include "dgsem/utils/mpi_compat.hpp"

namespace dgsem {
enum class AMRDecision3D : int { kCoarsen = -1, kKeep = 0, kRefine = 1 };
struct ThreeLevelAMRControllerConfig3D {
  int baseLevel = 0, mediumLevel = 0, maximumLevel = 0;
  double mediumThreshold = 0, maximumThreshold = 1;
  std::optional<double> mediumCoarseningThreshold, maximumCoarseningThreshold;
  void validate() const;
};
// Same strict-threshold target-level mapping as the native 2D controller and
// Trixi's ControllerThreeLevel; at most one level per accepted transaction.
class ThreeLevelAMRController3D final {
 public:
  explicit ThreeLevelAMRController3D(ThreeLevelAMRControllerConfig3D);
  AMRDecision3D decision(const CellId3D&, double indicator) const;
  std::vector<AMRDecision3D> decisions(const AdaptiveLeafLayout3D&,
                                       const Eigen::VectorXd&) const;

 private:
  ThreeLevelAMRControllerConfig3D config_;
};
// History belongs to stable IDs, independent of rank. After repartition the
// caller can reset it conservatively (delays coarsening, never forces it).
class ConsecutiveAMRCoarseningDelay3D final {
 public:
  explicit ConsecutiveAMRCoarseningDelay3D(unsigned cycles = 2);
  std::vector<AMRDecision3D> filter(const AdaptiveLeafLayout3D&,
                                    const std::vector<AMRDecision3D>&);
  void reset() noexcept { streaks_.clear(); }
  // Move surviving leaf-ID histories to the new owners; histories of parents
  // or children removed by adaptation are dropped. No global history catalog.
  void redistribute(const AdaptiveLeafLayout3D& newOwned, MPI_Comm,
                    std::size_t chunkEntries = 1u << 20);

 private:
  unsigned cycles_;
  std::map<CellId3D, unsigned> streaks_;
};
} // namespace dgsem
