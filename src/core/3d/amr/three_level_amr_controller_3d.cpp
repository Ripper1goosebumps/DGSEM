#include "dgsem/core/3d/amr/three_level_amr_controller_3d.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include "dgsem/core/3d/amr/distributed_oct_forest_3d.hpp"
#include "dgsem/core/3d/amr/adaptive_mpi_communication_3d.hpp"

namespace dgsem {
void ThreeLevelAMRControllerConfig3D::validate() const {
  const double lower = mediumCoarseningThreshold.value_or(mediumThreshold),
               upper = maximumCoarseningThreshold.value_or(maximumThreshold);
  if (baseLevel < 0 || maximumLevel < baseLevel ||
      maximumLevel > CellId3D::kMaxLevel ||
      (mediumLevel > 0 &&
       (mediumLevel < baseLevel || mediumLevel > maximumLevel)) ||
      !std::isfinite(mediumThreshold) || !std::isfinite(maximumThreshold) ||
      !std::isfinite(lower) || !std::isfinite(upper) || mediumThreshold < 0 ||
      maximumThreshold < mediumThreshold || lower < 0 || upper < lower ||
      lower > mediumThreshold || upper > maximumThreshold)
    throw std::invalid_argument(
        "Invalid three-level AMR3D controller/hysteresis.");
}
ThreeLevelAMRController3D::ThreeLevelAMRController3D(
    ThreeLevelAMRControllerConfig3D c)
    : config_(c) {
  config_.validate();
}
AMRDecision3D ThreeLevelAMRController3D::decision(const CellId3D& cell,
                                                  double a) const {
  if (!cell.valid() || !std::isfinite(a) || a < 0)
    throw std::invalid_argument(
        "AMR3D indicator must be finite and nonnegative.");
  int current = cell.level(), target = current;
  if (a > config_.maximumThreshold)
    target = config_.maximumLevel;
  else if (a > config_.mediumThreshold) {
    if (config_.mediumLevel > 0)
      target = config_.mediumLevel;
  } else
    target = config_.baseLevel;
  int medium = config_.mediumLevel > 0 ? config_.mediumLevel : current;
  if (current > medium &&
      a > config_.maximumCoarseningThreshold.value_or(config_.maximumThreshold))
    target = std::max(target, current);
  if (current > config_.baseLevel &&
      a > config_.mediumCoarseningThreshold.value_or(config_.mediumThreshold))
    target = std::max(target, std::min(current, medium));
  return current < target   ? AMRDecision3D::kRefine
         : current > target ? AMRDecision3D::kCoarsen
                            : AMRDecision3D::kKeep;
}
std::vector<AMRDecision3D>
ThreeLevelAMRController3D::decisions(const AdaptiveLeafLayout3D& layout,
                                     const Eigen::VectorXd& a) const {
  if (a.size() != layout.numElements())
    throw std::invalid_argument("AMR3D indicator size.");
  std::vector<AMRDecision3D> result(a.size());
  for (int e = 0; e < layout.numElements(); ++e)
    result[e] = decision(layout.cell(e), a(e));
  return result;
}
ConsecutiveAMRCoarseningDelay3D::ConsecutiveAMRCoarseningDelay3D(unsigned n)
    : cycles_(n) {
  if (!n)
    throw std::invalid_argument("AMR3D coarsening delay must be positive.");
}
std::vector<AMRDecision3D> ConsecutiveAMRCoarseningDelay3D::filter(
    const AdaptiveLeafLayout3D& layout,
    const std::vector<AMRDecision3D>& decisions) {
  if (decisions.size() != static_cast<std::size_t>(layout.numElements()))
    throw std::invalid_argument("AMR3D delayed decision size.");
  auto result = decisions;
  std::map<CellId3D, unsigned> next;
  for (int e = 0; e < layout.numElements(); ++e)
    if (decisions[e] == AMRDecision3D::kCoarsen) {
      const auto id = layout.cell(e);
      auto it = streaks_.find(id);
      unsigned n =
          it == streaks_.end()
              ? 1
              : std::min(cycles_, it->second + unsigned(it->second < cycles_));
      next[id] = n;
      if (n < cycles_)
        result[e] = AMRDecision3D::kKeep;
    }
  streaks_ = std::move(next);
  return result;
}
void ConsecutiveAMRCoarseningDelay3D::redistribute(
    const AdaptiveLeafLayout3D& layout, MPI_Comm comm, std::size_t chunk) {
  namespace mpi = amr_mpi3d;
  const auto settings = mpi::gatherWords({cycles_, chunk}, comm);
  for (int p = 0; p < mpi::size(comm); ++p)
    if (settings[2 * p] != cycles_ || settings[2 * p + 1] != chunk)
      throw std::invalid_argument(
          "AMR coarsening history settings differ across ranks.");
  const auto partition =
      distributedMortonPartition3D(layout.numRoots(), layout.leafCells(), comm);
  std::vector<std::vector<std::uint64_t>> send(mpi::size(comm));
  mpiCollectiveTry(comm, "AMR3D history packing", [&] {
    for (const auto& item : streaks_) {
      // A former parent may now straddle a cut between new descendants.
      // Such history is obsolete and must not be assigned by anchor alone.
      const auto& bounds = partition.boundaries();
      auto it = std::upper_bound(bounds.begin(), bounds.end(),
                                 mortonBegin3D(item.first));
      if (it == bounds.begin() || it == bounds.end() ||
          *it < mortonEnd3D(item.first))
        continue;
      int p = static_cast<int>(it - bounds.begin() - 1);
      send[p].insert(send[p].end(),
                     {item.first.rootId(), item.first.mortonPath(),
                      std::uint64_t(item.first.level()), item.second});
    }
  });
  const auto received = mpi::exchange(send, comm, 709, chunk);
  std::map<CellId3D, unsigned> next;
  mpiCollectiveTry(comm, "AMR3D history validation", [&] {
    for (const auto& bucket : received) {
      if (bucket.size() % 4)
        throw std::logic_error("Truncated coarsening history.");
      for (std::size_t a = 0; a < bucket.size(); a += 4) {
        if (bucket[a] >= CellId3D::kInvalidRootId ||
            bucket[a + 2] > CellId3D::kMaxLevel || !bucket[a + 3] ||
            bucket[a + 3] > cycles_)
          throw std::logic_error("Invalid coarsening history.");
        CellId3D c(static_cast<CellId3D::RootId>(bucket[a]), bucket[a + 1],
                   static_cast<int>(bucket[a + 2]));
        if (layout.contains(c) &&
            !next.emplace(c, static_cast<unsigned>(bucket[a + 3])).second)
          throw std::logic_error("Duplicate coarsening history.");
      }
    }
  });
  streaks_ = std::move(next);
}
} // namespace dgsem
