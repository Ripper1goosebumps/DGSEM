#include "dgsem/core/3d/amr/distributed_oct_forest_3d.hpp"
#include "dgsem/core/3d/amr/adaptive_mpi_communication_3d.hpp"
#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <tuple>

namespace dgsem {
namespace {
namespace mpi = amr_mpi3d;
using Word = std::uint64_t;
Word add(Word a, Word b) {
  if (b > std::numeric_limits<Word>::max() - a)
    throw std::overflow_error("AMR3D global count/weight overflow.");
  return a + b;
}
void put(std::vector<Word>& out, const CellId3D& c) {
  out.push_back(c.rootId());
  out.push_back(c.mortonPath());
  out.push_back(c.level());
}
CellId3D get(const std::vector<Word>& data, std::size_t i) {
  if (i + 3 > data.size() || data[i] >= CellId3D::kInvalidRootId ||
      data[i + 2] > CellId3D::kMaxLevel)
    throw std::invalid_argument("Invalid AMR3D cell wire record.");
  return {static_cast<CellId3D::RootId>(data[i]), data[i + 1],
          static_cast<int>(data[i + 2])};
}
struct Meta {
  Word count = 0;
  MortonBoundary3D first, last;
};
std::vector<Meta> metadata(std::size_t roots,
                           const std::vector<CellId3D>& owned, MPI_Comm comm) {
  mpiCollectiveTry(comm, "AMR3D local Morton intervals", [&] {
    if (roots == 0 || roots >= CellId3D::kInvalidRootId)
      throw std::invalid_argument("Invalid AMR3D root count.");
    for (std::size_t i = 0; i < owned.size(); ++i) {
      if (!owned[i].valid() || owned[i].rootId() >= roots ||
          (i && !(owned[i - 1] < owned[i])) ||
          (i && !(mortonEnd3D(owned[i - 1]) == mortonBegin3D(owned[i]))))
        throw std::invalid_argument(
            "Owned Morton cells must form an ordered contiguous interval.");
    }
  });
  const auto first =
      owned.empty() ? MortonBoundary3D{static_cast<CellId3D::RootId>(roots), 0}
                    : mortonBegin3D(owned.front());
  const auto last = owned.empty() ? first : mortonEnd3D(owned.back());
  const auto all = mpi::gatherWords(
      {roots, owned.size(), first.root, first.anchor, last.root, last.anchor},
      comm);
  std::vector<Meta> result(mpi::size(comm));
  mpiCollectiveTry(comm, "AMR3D global interval validation", [&] {
    MortonBoundary3D cursor{0, 0};
    Word total = 0;
    for (int p = 0; p < mpi::size(comm); ++p) {
      std::size_t a = 6u * p;
      if (all[a] != roots)
        throw std::invalid_argument("AMR3D root counts differ across ranks.");
      result[p] = {all[a + 1],
                   {static_cast<CellId3D::RootId>(all[a + 2]), all[a + 3]},
                   {static_cast<CellId3D::RootId>(all[a + 4]), all[a + 5]}};
      if (result[p].count) {
        if (!(result[p].first == cursor) || !(cursor < result[p].last))
          throw std::invalid_argument("AMR3D rank intervals have gaps/overlaps "
                                      "or are not rank-Morton ordered.");
        cursor = result[p].last;
      }
      total = add(total, result[p].count);
    }
    if (!(cursor ==
          MortonBoundary3D{static_cast<CellId3D::RootId>(roots), 0}) ||
        !total)
      throw std::invalid_argument(
          "AMR3D rank intervals do not cover all roots.");
  });
  return result;
}
int candidateOwner(const MortonPartition3D& partition, const CellId3D& id) {
  const auto& bounds = partition.boundaries();
  const auto begin = mortonBegin3D(id), end = mortonEnd3D(id);
  auto it = std::upper_bound(bounds.begin(), bounds.end(), begin);
  if (it == bounds.begin() || it == bounds.end())
    return -1;
  int p = static_cast<int>(it - bounds.begin() - 1);
  return bounds[p + 1] < end ? -1 : p;
}
} // namespace
MortonPartition3D distributedMortonPartition3D(
    std::size_t roots, const std::vector<CellId3D>& owned, MPI_Comm comm) {
  const auto m = metadata(roots, owned, comm);
  std::vector<MortonBoundary3D> boundaries(m.size() + 1);
  MortonBoundary3D cursor{0, 0};
  for (std::size_t p = 0; p < m.size(); ++p) {
    boundaries[p] = cursor;
    if (m[p].count)
      cursor = m[p].last;
  }
  boundaries.back() = cursor;
  return {roots, std::move(boundaries)};
}
std::vector<CellId3D> uniformDistributedLeaves3D(std::size_t roots, int level,
                                                 MPI_Comm comm) {
  std::vector<CellId3D> result;
  mpiCollectiveTry(comm, "AMR3D uniform local initialization", [&] {
    if (!roots || roots >= CellId3D::kInvalidRootId || level < 0 ||
        level > CellId3D::kMaxLevel)
      throw std::invalid_argument("Invalid uniform AMR3D initialization.");
    Word perRoot = Word{1} << (3 * level);
    if (roots > std::numeric_limits<Word>::max() / perRoot)
      throw std::overflow_error("Uniform AMR3D leaf count overflow.");
    Word total = perRoot * roots, n = mpi::size(comm), r = mpi::rank(comm),
         count = total / n + (r < total % n),
         first = (total / n) * r + std::min(r, total % n);
    if (count > result.max_size())
      throw std::overflow_error("Uniform AMR3D local allocation overflow.");
    result.reserve(static_cast<std::size_t>(count));
    for (Word i = 0; i < count; ++i) {
      Word ordinal = first + i;
      result.emplace_back(static_cast<CellId3D::RootId>(ordinal / perRoot),
                          ordinal % perRoot, level);
    }
  });
  return result;
}
DistributedLocalLeafForest3D
discoverDistributedOctForest3D(const MeshTopology3D& roots,
                               const std::vector<CellId3D>& owned,
                               MPI_Comm comm) {
  const auto partition =
      distributedMortonPartition3D(roots.numElements, owned, comm);
  const int me = mpi::rank(comm), n = mpi::size(comm);
  const auto counts = mpi::gatherWords({owned.size()}, comm);
  Word global = 0;
  for (auto x : counts)
    global = add(global, x);
  std::map<CellId3D, DistributedLocalLeaf3D> known;
  std::set<CellId3D> local(owned.begin(), owned.end());
  std::unique_ptr<OctForestConnectivityBuilder3D> builder;
  mpiCollectiveTry(comm, "AMR3D root topology setup", [&] {
    builder = std::make_unique<OctForestConnectivityBuilder3D>(roots);
    for (const auto& id : owned)
      known.emplace(id, DistributedLocalLeaf3D{
                            id, me, DistributedLocalLeafKind3D::kOwned});
  });
  auto query = [&](const std::set<AdaptiveFace3D>& faces) {
    std::vector<std::vector<Word>> outgoing(n);
    mpiCollectiveTry(comm, "AMR3D neighbor query packing", [&] {
      for (const auto& f : faces) {
        const int p = candidateOwner(partition, f.cell);
        if (p < 0)
          continue;
        put(outgoing[p], f.cell);
        outgoing[p].push_back(f.localFace);
      }
    });
    const auto incoming = mpi::exchange(outgoing, comm, 401);
    std::vector<std::vector<Word>> replies(n);
    mpiCollectiveTry(comm, "AMR3D neighbor query lookup", [&] {
      for (int p = 0; p < n; ++p) {
        if (incoming[p].size() % 4)
          throw std::invalid_argument("AMR3D truncated face query");
        for (std::size_t a = 0; a < incoming[p].size(); a += 4) {
          auto id = get(incoming[p], a);
          if (incoming[p][a + 3] >= 6)
            throw std::invalid_argument("AMR3D invalid queried face");
          if (local.count(id)) {
            put(replies[p], id);
            replies[p].push_back(incoming[p][a + 3]);
          }
        }
      }
    });
    const auto answers = mpi::exchange(replies, comm, 402);
    std::vector<std::pair<AdaptiveFace3D, int>> found;
    mpiCollectiveTry(comm, "AMR3D neighbor reply validation", [&] {
      for (int p = 0; p < n; ++p) {
        if (answers[p].size() % 4)
          throw std::invalid_argument("AMR3D truncated face reply");
        for (std::size_t a = 0; a < answers[p].size(); a += 4) {
          auto id = get(answers[p], a);
          AdaptiveFace3D f{id, static_cast<int>(answers[p][a + 3])};
          if (!faces.count(f) || partition.ownerOf(id) != p)
            throw std::invalid_argument("AMR3D unsolicited neighbor reply");
          found.push_back({f, p});
        }
      }
    });
    return found;
  };
  std::set<AdaptiveFace3D> candidates, coarseRequests;
  std::map<AdaptiveFace3D, int> requestedLevels;
  mpiCollectiveTry(comm, "AMR3D owned-face candidates", [&] {
    for (const auto& id : owned)
      for (int f = 0; f < 6; ++f)
        for (const auto& candidate : builder->candidateNeighbors({id, f})) {
          candidates.insert(candidate);
          requestedLevels[candidate] =
              std::max(requestedLevels[candidate], id.level());
        }
  });
  const auto found = query(candidates);
  mpiCollectiveTry(comm, "AMR3D face ghosts", [&] {
    for (const auto& item : found) {
      const auto& f = item.first;
      if (item.second != me)
        known.emplace(f.cell, DistributedLocalLeaf3D{
                                  f.cell, item.second,
                                  DistributedLocalLeafKind3D::kFaceGhost});
      if (f.cell.level() < requestedLevels[f])
        coarseRequests.insert(f);
    }
  });
  candidates.clear();
  mpiCollectiveTry(comm, "AMR3D mortar sibling candidates", [&] {
    for (const auto& coarse : coarseRequests)
      for (const auto& candidate : builder->candidateNeighbors(coarse))
        candidates.insert(candidate);
  });
  const auto siblings = query(candidates);
  std::vector<DistributedLocalLeaf3D> records;
  mpiCollectiveTry(comm, "AMR3D topology halo validation", [&] {
    for (const auto& item : siblings)
      if (item.second != me)
        known.emplace(
            item.first.cell,
            DistributedLocalLeaf3D{item.first.cell, item.second,
                                   DistributedLocalLeafKind3D::kTopologyHalo});
    for (const auto& item : known)
      records.push_back(item.second);
    DistributedLocalLeafForest3D forest(roots.numElements, global, me, n,
                                        records);
    builder->buildLocal(forest.knownLayout(),
                        [&](const CellId3D& id) { return forest.owns(id); });
  });
  return {static_cast<std::size_t>(roots.numElements), global, me, n,
          std::move(records)};
}
MortonPartition3D weightedMortonPartition3D(const AdaptiveLeafLayout3D& owned,
                                            const std::vector<Word>& weights,
                                            MPI_Comm comm) {
  (void)distributedMortonPartition3D(owned.numRoots(), owned.leafCells(), comm);
  Word local = 0;
  mpiCollectiveTry(comm, "AMR3D load weights", [&] {
    if (weights.size() != static_cast<std::size_t>(owned.numElements()))
      throw std::invalid_argument("AMR3D weight count mismatch");
    for (auto w : weights) {
      if (!w)
        throw std::invalid_argument("AMR3D weights must be positive");
      local = add(local, w);
    }
  });
  const auto all = mpi::gatherWords({local}, comm);
  Word total = 0, before = 0;
  int me = mpi::rank(comm), n = mpi::size(comm);
  for (int p = 0; p < n; ++p) {
    if (p < me)
      before = add(before, all[p]);
    total = add(total, all[p]);
  }
  std::vector<Word> localCuts(2 * (n + 1), std::numeric_limits<Word>::max()),
      globalCuts(localCuts.size());
  localCuts[0] = localCuts[1] = 0;
  localCuts[2 * n] = owned.numRoots();
  localCuts[2 * n + 1] = 0;
  mpiCollectiveTry(comm, "AMR3D weighted cut selection", [&] {
    for (int cut = 1; cut < n; ++cut) {
      Word target =
          (total / n) * cut + ((total % n) * static_cast<Word>(cut)) / n;
      if (target == 0) {
        localCuts[2 * cut] = localCuts[2 * cut + 1] = 0;
        continue;
      }
      if (!(before <= target && target < add(before, local)))
        continue;
      Word prefix = before;
      std::size_t e = 0;
      while (e + 1 < weights.size() && add(prefix, weights[e]) <= target) {
        prefix += weights[e];
        ++e;
      }
      const auto boundary = mortonBegin3D(owned.cell(static_cast<int>(e)));
      localCuts[2 * cut] = boundary.root;
      localCuts[2 * cut + 1] = boundary.anchor;
    }
  });
#if DGSEM_USE_MPI
  mpi::check(MPI_Allreduce(localCuts.data(), globalCuts.data(),
                           static_cast<int>(localCuts.size()), MPI_UINT64_T,
                           MPI_MIN, comm),
             "AMR3D weighted cut reduction");
#else
  globalCuts = localCuts;
#endif
  std::vector<MortonBoundary3D> cuts(n + 1);
  mpiCollectiveTry(comm, "AMR3D weighted partition", [&] {
    for (int i = 0; i <= n; ++i) {
      if (globalCuts[2 * i] > owned.numRoots())
        throw std::invalid_argument("Missing AMR3D weighted cut");
      cuts[i] = {static_cast<CellId3D::RootId>(globalCuts[2 * i]),
                 globalCuts[2 * i + 1]};
    }
    MortonPartition3D validate(owned.numRoots(), cuts);
  });
  return {owned.numRoots(), std::move(cuts)};
}

AdaptiveField3D
migrateAdaptiveField3D(const AdaptiveField3D& state,
                       const MortonPartition3D& target, MPI_Comm comm,
                       AdaptiveMigrationStatistics3D* statistics,
                       std::size_t chunk) {
  int me = mpi::rank(comm), n = mpi::size(comm);
  std::vector<Word> cuts;
  mpiCollectiveTry(comm, "AMR3D migration setup", [&] {
    if (target.numRanks() != n)
      throw std::invalid_argument("Migration partition communicator mismatch");
    for (const auto& b : target.boundaries()) {
      cuts.push_back(b.root);
      cuts.push_back(b.anchor);
    }
    for (int v = 0; v < state.numVars(); ++v)
      if (!state.var(v).allFinite())
        throw std::invalid_argument("Nonfinite migration state");
  });
  std::vector<Word> reference = cuts;
#if DGSEM_USE_MPI
  mpi::check(MPI_Bcast(reference.data(), static_cast<int>(reference.size()),
                       MPI_UINT64_T, 0, comm),
             "AMR3D migration partition broadcast");
#endif
  mpiCollectiveTry(comm, "AMR3D migration partition agreement", [&] {
    if (reference != cuts)
      throw std::invalid_argument(
          "Ranks supplied different migration partitions");
  });
  const auto signatures =
      mpi::gatherWords({static_cast<Word>(state.numVars()),
                        static_cast<Word>(state.numNodesPerElement()),
                        state.layout().numRoots(), chunk},
                       comm);
  mpiCollectiveTry(comm, "AMR3D migration field agreement", [&] {
    for (int p = 0; p < n; ++p)
      for (int a = 0; a < 4; ++a)
        if (signatures[4 * p + a] != signatures[a])
          throw std::invalid_argument(
              "Migration field shape differs across ranks");
  });
  (void)distributedMortonPartition3D(state.layout().numRoots(),
                                     state.layout().leafCells(), comm);
  std::vector<std::vector<Word>> ids(n);
  std::vector<std::vector<double>> values(n);
  AdaptiveMigrationStatistics3D report;
  mpiCollectiveTry(comm, "AMR3D migration packing", [&] {
    for (int e = 0; e < state.numElements(); ++e) {
      const int p = target.ownerOf(state.layout().cell(e));
      put(ids[p], state.layout().cell(e));
      if (p != me)
        ++report.sentCells;
      for (int v = 0; v < state.numVars(); ++v)
        for (int q = 0; q < state.numNodesPerElement(); ++q)
          values[p].push_back(state.var(v)(q, e));
    }
  });
  const auto newIds = mpi::exchange(ids, comm, 404, chunk);
  const auto newValues = mpi::exchange(values, comm, 405, chunk);
  std::vector<std::tuple<CellId3D, int, std::size_t>> records;
  mpiCollectiveTry(comm, "AMR3D migration decode", [&] {
    const auto width =
        static_cast<std::size_t>(state.numVars()) * state.numNodesPerElement();
    for (int p = 0; p < n; ++p) {
      if (newIds[p].size() % 3 ||
          newValues[p].size() != newIds[p].size() / 3 * width)
        throw std::invalid_argument("Truncated AMR3D migration payload");
      for (std::size_t a = 0; a < newIds[p].size(); a += 3) {
        auto id = get(newIds[p], a);
        if (target.ownerOf(id) != me)
          throw std::invalid_argument("Misrouted AMR3D migrated cell");
        records.emplace_back(id, p, a / 3);
        if (p != me)
          ++report.receivedCells;
      }
    }
    std::sort(records.begin(), records.end());
    for (std::size_t i = 1; i < records.size(); ++i)
      if (std::get<0>(records[i]) == std::get<0>(records[i - 1]))
        throw std::invalid_argument("Duplicate migrated AMR3D leaf");
  });
  std::unique_ptr<AdaptiveField3D> result;
  mpiCollectiveTry(comm, "AMR3D migration commit candidate", [&] {
    std::vector<CellId3D> cells;
    for (const auto& r : records)
      cells.push_back(std::get<0>(r));
    result = std::make_unique<AdaptiveField3D>(
        state.numVars(), state.numNodesPerElement(),
        AdaptiveLeafLayout3D(state.layout().numRoots(), std::move(cells)));
    for (int e = 0; e < result->numElements(); ++e) {
      const auto& r = records[e];
      std::size_t a =
          std::get<2>(r) * state.numVars() * state.numNodesPerElement();
      for (int v = 0; v < state.numVars(); ++v)
        for (int q = 0; q < state.numNodesPerElement(); ++q)
          result->var(v)(q, e) = newValues[std::get<1>(r)][a++];
    }
  });
  (void)distributedMortonPartition3D(state.layout().numRoots(),
                                     result->layout().leafCells(), comm);
  if (statistics)
    *statistics = report;
  return std::move(*result);
}
} // namespace dgsem
