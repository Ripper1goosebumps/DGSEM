#include "dgsem/core/3d/amr/distributed_amr_adaptation_3d.hpp"
#include "dgsem/core/3d/amr/adaptive_mpi_collective_guard_3d.hpp"
#include "dgsem/core/3d/mesh_3d.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>

namespace dgsem {
namespace {
namespace mpi = amr_mpi3d;
using Word = std::uint64_t;
using Buckets = std::vector<std::vector<Word>>;
void put(std::vector<Word>& b, const CellId3D& c) {
  b.insert(b.end(), {c.rootId(), c.mortonPath(), Word(c.level())});
}
CellId3D get(const std::vector<Word>& b, std::size_t a) {
  if (a + 3 > b.size() || b[a] >= CellId3D::kInvalidRootId ||
      b[a + 2] > CellId3D::kMaxLevel)
    throw std::invalid_argument("Invalid adaptation cell record.");
  return {static_cast<CellId3D::RootId>(b[a]), b[a + 1],
          static_cast<int>(b[a + 2])};
}
Word bits(double x) {
  Word w;
  static_assert(sizeof(w) == sizeof(x));
  std::memcpy(&w, &x, sizeof(w));
  return w;
}
Word sum(Word local, MPI_Comm comm) {
  const auto all = mpi::gatherWords({local}, comm);
  Word total = 0;
  for (auto x : all) {
    if (x > std::numeric_limits<Word>::max() - total)
      throw std::overflow_error("AMR leaf/count overflow.");
    total += x;
  }
  return total;
}
int anchorOwner(const MortonPartition3D& p, const CellId3D& parent) {
  const auto& b = p.boundaries();
  auto it = std::upper_bound(b.begin(), b.end(), mortonBegin3D(parent));
  if (it == b.begin() || it == b.end())
    throw std::logic_error("AMR family anchor outside partition.");
  return static_cast<int>(it - b.begin() - 1);
}
Eigen::VectorXd node(const AdaptiveField3D& u, int q, int e) {
  Eigen::VectorXd v(u.numVars());
  for (int k = 0; k < u.numVars(); ++k)
    v(k) = u.var(k)(q, e);
  return v;
}
Eigen::VectorXd mean(const OrthonormalLegendre3D& ref, const Eigen::MatrixXd& j,
                     const AdaptiveField3D& u, int e) {
  auto w = (ref.weights().array() * j.col(e).array()).eval();
  Eigen::VectorXd v(u.numVars());
  for (int k = 0; k < u.numVars(); ++k)
    v(k) = (w * u.var(k).col(e).array()).sum() / w.sum();
  return v;
}
struct Family {
  std::array<CellId3D, 8> children;
  bool complete = false, active = false;
};
} // namespace

DistributedAMRResult3D adaptDistributedField3D(
    const OrthonormalLegendre3D& ref, const Mesh3D& roots,
    const DistributedLocalLeafForest3D& forest, const AdaptiveField3D& old,
    const std::vector<AMRDecision3D>& decisions,
    DistributedAMROptions3D options,
    const PressureEquilibriumMulticomponentEulerEquation3D* pe, MPI_Comm comm) {
  const int n = mpi::size(comm), me = mpi::rank(comm);
  adaptiveMPICollectiveTry3D(comm, "AMR3D adaptation input", [&] {
    if (forest.rank() != me || forest.size() != n ||
        old.layout() != forest.ownedLayout() ||
        roots.numElements() != static_cast<int>(old.layout().numRoots()) ||
        old.numNodesPerElement() != ref.numNodes() ||
        decisions.size() != static_cast<std::size_t>(old.numElements()) ||
        options.minimumLevel < 0 ||
        options.maximumLevel < options.minimumLevel ||
        options.maximumLevel > CellId3D::kMaxLevel ||
        options.chunkEntries == 0 ||
        options.chunkEntries >
            static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        (pe && pe->numVars() != old.numVars()))
      throw std::invalid_argument(
          "Invalid distributed adaptation configuration/layout.");
    const AdaptivePressureEquilibriumPositivityHook3D validateFloors(
        options.floors);
    for (int e = 0; e < old.numElements(); ++e) {
      int d = static_cast<int>(decisions[e]);
      if (d < -1 || d > 1 ||
          old.layout().cell(e).level() > options.maximumLevel)
        throw std::invalid_argument(
            "Invalid AMR decision/current maximum level.");
      for (int q = 0; q < ref.numNodes(); ++q) {
        auto v = node(old, q, e);
        if (!v.allFinite())
          throw std::invalid_argument("Nonfinite old adaptation state.");
        if (pe && !pe->isAdmissible(
                      v, options.floors.partialDensity, options.floors.pressure,
                      options.floors.theta, options.floors.density))
          throw PressureEquilibriumPositivityFailure3D(
              "Inadmissible old adaptation node.");
      }
    }
  });
  const std::vector<Word> signature = {
      Word(options.minimumLevel),    Word(options.maximumLevel),
      Word(options.repartition),     options.maximumGlobalLeaves,
      options.maximumLocalLeaves,    options.chunkEntries,
      Word(ref.numNodes()),          Word(old.numVars()),
      Word(pe != nullptr),           bits(options.floors.partialDensity),
      bits(options.floors.pressure), bits(options.floors.theta),
      bits(options.floors.density)};
  const auto all = mpi::gatherWords(signature, comm);
  adaptiveMPICollectiveTry3D(comm, "AMR3D adaptation agreement", [&] {
    for (int p = 0; p < n; ++p)
      if (!std::equal(signature.begin(), signature.end(),
                      all.begin() + p * signature.size()))
        throw std::invalid_argument("Adaptation settings differ across ranks.");
  });
  const auto partition = distributedMortonPartition3D(
      old.layout().numRoots(), old.layout().leafCells(), comm);
  OctForestConnectivity3D connectivity;
  adaptiveMPICollectiveTry3D(comm, "AMR3D old balanced connectivity", [&] {
    connectivity =
        OctForestConnectivityBuilder3D(roots.topology())
            .buildLocal(forest.knownLayout(),
                        [&](const CellId3D& c) { return forest.owns(c); });
  });
  std::map<CellId3D, int> target;
  Buckets requests(n);
  adaptiveMPICollectiveTry3D(comm, "AMR3D initial targets/families", [&] {
    for (int e = 0; e < old.numElements(); ++e) {
      auto c = old.layout().cell(e);
      int level = c.level();
      if (decisions[e] == AMRDecision3D::kRefine &&
          level < options.maximumLevel)
        ++level;
      if (decisions[e] == AMRDecision3D::kCoarsen &&
          level > options.minimumLevel) {
        --level;
        put(requests[anchorOwner(partition, *c.parent())], c);
      }
      target[c] = level;
    }
  });
  const auto familyRequests =
      mpi::exchange(requests, comm, 701, options.chunkEntries);
  std::map<CellId3D, Family> families;
  adaptiveMPICollectiveTry3D(comm, "AMR3D complete family rendezvous", [&] {
    for (int p = 0; p < n; ++p) {
      if (familyRequests[p].size() % 3)
        throw std::logic_error("Truncated AMR family request.");
      for (std::size_t a = 0; a < familyRequests[p].size(); a += 3) {
        auto c = get(familyRequests[p], a);
        if (c.isRoot() || partition.ownerOf(c) != p ||
            anchorOwner(partition, *c.parent()) != me)
          throw std::logic_error("Invalid family ownership.");
        auto& f = families[*c.parent()];
        int digit = static_cast<int>(c.childPosition());
        if (f.children[digit].valid())
          throw std::logic_error("Duplicate AMR child request.");
        f.children[digit] = c;
      }
    }
    for (auto& item : families) {
      auto& f = item.second;
      f.complete = std::all_of(f.children.begin(), f.children.end(),
                               [](const CellId3D& c) { return c.valid(); });
      f.active = f.complete;
    }
  });
  std::vector<Word> familyIncoming(n), familyOutgoing(n);
  for (int p = 0; p < n; ++p) {
    familyIncoming[p] = familyRequests[p].size() / 3;
    familyOutgoing[p] = requests[p].size() / 3;
  }
  auto syncFamilies = [&] {
    Buckets status(n);
    adaptiveMPICollectiveTry3D(comm, "AMR3D family veto packing", [&] {
      for (int p = 0; p < n; ++p)
        for (std::size_t a = 0; a < requests[p].size(); a += 3) {
          auto c = get(requests[p], a);
          status[p].push_back(target.at(c) < c.level());
        }
    });
    auto values = mpi::exchangeKnown(status, familyIncoming, comm, 702,
                                     options.chunkEntries);
    Buckets reply(n);
    adaptiveMPICollectiveTry3D(comm, "AMR3D family veto reduction", [&] {
      for (int p = 0; p < n; ++p)
        for (std::size_t a = 0; a < values[p].size(); ++a) {
          auto c = get(familyRequests[p], 3 * a);
          if (!values[p][a])
            families.at(*c.parent()).active = false;
        }
      for (int p = 0; p < n; ++p)
        for (std::size_t a = 0; a < familyRequests[p].size(); a += 3)
          reply[p].push_back(
              families.at(*get(familyRequests[p], a).parent()).active);
    });
    auto flags = mpi::exchangeKnown(reply, familyOutgoing, comm, 703,
                                    options.chunkEntries);
    bool changed = false;
    adaptiveMPICollectiveTry3D(comm, "AMR3D family veto application", [&] {
      for (int p = 0; p < n; ++p)
        for (std::size_t a = 0; a < flags[p].size(); ++a) {
          auto c = get(requests[p], 3 * a);
          if (!flags[p][a] && target.at(c) < c.level()) {
            target[c] = c.level();
            changed = true;
          }
        }
    });
    return changed;
  };
  syncFamilies();
  // Cache requests for the OLD face ghosts. No unstable/unbalanced candidate
  // connectivity is needed during closure; only proposed levels are exchanged.
  Buckets neighborRequests(n);
  adaptiveMPICollectiveTry3D(comm, "AMR3D neighbor-level requests", [&] {
    for (const auto& c : forest.faceGhostCells())
      put(neighborRequests[forest.ownerOf(c)], c);
  });
  const auto requested =
      mpi::exchange(neighborRequests, comm, 704, options.chunkEntries);
  std::vector<Word> incoming(n);
  adaptiveMPICollectiveTry3D(comm, "AMR3D neighbor-level validation", [&] {
    for (int p = 0; p < n; ++p) {
      if (requested[p].size() % 3)
        throw std::logic_error("Truncated neighbor target request.");
      for (std::size_t a = 0; a < requested[p].size(); a += 3)
        if (!forest.owns(get(requested[p], a)))
          throw std::logic_error("Unowned neighbor target request.");
      incoming[p] = neighborRequests[p].size() / 3;
    }
  });
  std::vector<std::pair<CellId3D, CellId3D>> pairs;
  adaptiveMPICollectiveTry3D(comm, "AMR3D closure face pairs", [&] {
    auto add = [&](const CellId3D& a, const CellId3D& b) {
      if (forest.owns(a))
        pairs.emplace_back(a, b);
      if (forest.owns(b))
        pairs.emplace_back(b, a);
    };
    for (const auto& face : connectivity.interfaces)
      add(face.primary.cell, face.secondary.cell);
    for (const auto& mortar : connectivity.mortars)
      for (const auto& fine : mortar.fineFaces)
        add(mortar.coarse.cell, fine.cell);
  });
  DistributedAMRStatistics3D stats;
  stats.oldLeaves = sum(old.numElements(), comm);
  adaptiveMPICollectiveTry3D(comm, "AMR3D old global leaf count", [&] {
    if (stats.oldLeaves != forest.numGlobalLeaves())
      throw std::invalid_argument("Old forest global count mismatch.");
  });
  for (int iteration = 1;; ++iteration) {
    Buckets send(n);
    adaptiveMPICollectiveTry3D(comm, "AMR3D closure target packing", [&] {
      for (int p = 0; p < n; ++p)
        for (std::size_t a = 0; a < requested[p].size(); a += 3)
          send[p].push_back(target.at(get(requested[p], a)));
    });
    auto received =
        mpi::exchangeKnown(send, incoming, comm, 705, options.chunkEntries);
    bool changed = false;
    adaptiveMPICollectiveTry3D(comm, "AMR3D face balance closure", [&] {
      auto known = target;
      for (int p = 0; p < n; ++p)
        for (std::size_t a = 0; a < received[p].size(); ++a)
          known[get(neighborRequests[p], 3 * a)] =
              static_cast<int>(received[p][a]);
      for (const auto& pair : pairs) {
        int required = known.at(pair.second) - 1;
        if (target.at(pair.first) < required) {
          if (required > pair.first.level() + 1 ||
              required > options.maximumLevel)
            throw std::logic_error(
                "AMR balance cannot satisfy one-level/max-level constraints.");
          target[pair.first] = required;
          changed = true;
        }
      }
    });
    changed = syncFamilies() || changed;
    stats.balanceIterations = iteration;
    if (mpiAllReduceMax(changed ? 1. : 0., comm) == 0)
      break;
    if (iteration >= 4 * CellId3D::kMaxLevel + 8)
      throw std::logic_error("AMR3D balance closure did not terminate.");
  }
  std::vector<CellId3D> nextIds;
  Word count = 0, requestedRefined = 0, balanceRefined = 0, coarsened = 0,
       incomplete = 0, vetoed = 0;
  adaptiveMPICollectiveTry3D(comm, "AMR3D candidate count", [&] {
    for (int e = 0; e < old.numElements(); ++e) {
      auto c = old.layout().cell(e);
      int t = target.at(c);
      if (t > c.level()) {
        count += 8;
        if (decisions[e] == AMRDecision3D::kRefine)
          ++requestedRefined;
        else
          ++balanceRefined;
      } else if (t == c.level())
        ++count;
    }
    for (const auto& item : families) {
      if (item.second.active) {
        ++count;
        ++coarsened;
      } else if (!item.second.complete)
        ++incomplete;
      else
        ++vetoed;
    }
    if (count > static_cast<Word>(std::numeric_limits<int>::max()) ||
        (options.maximumLocalLeaves && count > options.maximumLocalLeaves))
      throw std::length_error(
          "AMR3D local leaf budget exceeded before transfer.");
  });
  stats.newLeaves = sum(count, comm);
  adaptiveMPICollectiveTry3D(comm, "AMR3D global leaf budget", [&] {
    if (options.maximumGlobalLeaves &&
        stats.newLeaves > options.maximumGlobalLeaves)
      throw std::length_error(
          "AMR3D global leaf budget exceeded before transfer.");
    nextIds.reserve(static_cast<std::size_t>(count));
    for (const auto& c : old.layout().leafCells()) {
      if (target.at(c) > c.level())
        for (int k = 0; k < 8; ++k)
          nextIds.push_back(c.child(static_cast<OctChild3D>(k)));
      else if (target.at(c) == c.level())
        nextIds.push_back(c);
    }
    for (const auto& item : families)
      if (item.second.active)
        nextIds.push_back(item.first);
    std::sort(nextIds.begin(), nextIds.end());
  });
  stats.requestedRefinedParents = sum(requestedRefined, comm);
  stats.balanceRefinedParents = sum(balanceRefined, comm);
  stats.coarsenedParents = sum(coarsened, comm);
  stats.incompleteCoarseningFamilies = sum(incomplete, comm);
  stats.balanceVetoedFamilies = sum(vetoed, comm);
  auto finish = [&](AdaptiveField3D candidate) -> DistributedAMRResult3D {
    if (options.repartition) {
      std::vector<Word> weights;
      adaptiveMPICollectiveTry3D(comm, "AMR3D weight allocation", [&] {
        weights.assign(candidate.numElements(), 1);
      });
      const auto balanced =
          weightedMortonPartition3D(candidate.layout(), weights, comm);
      AdaptiveMigrationStatistics3D migration;
      auto migrated = migrateAdaptiveField3D(candidate, balanced, comm,
                                             &migration, options.chunkEntries);
      stats.migratedCells = sum(migration.sentCells, comm);
      adaptiveMPICollectiveTry3D(comm, "AMR3D repartitioned local budget", [&] {
        if (options.maximumLocalLeaves &&
            Word(migrated.numElements()) > options.maximumLocalLeaves)
          throw std::length_error(
              "AMR local leaf budget exceeded after repartition.");
      });
      candidate = std::move(migrated);
    }
    std::optional<DistributedLocalLeafForest3D> nextForest;
    if (!stats.meshChanged() && !stats.migratedCells) {
      adaptiveMPICollectiveTry3D(comm, "AMR3D unchanged topology copy",
                                 [&] { nextForest.emplace(forest); });
    } else {
      auto discovered = discoverDistributedOctForest3D(
          roots.topology(), candidate.layout().leafCells(), comm);
      adaptiveMPICollectiveTry3D(comm, "AMR3D candidate topology move", [&] {
        nextForest.emplace(std::move(discovered));
      });
    }
    adaptiveMPICollectiveTry3D(comm, "AMR3D candidate global count", [&] {
      if (nextForest->numGlobalLeaves() != stats.newLeaves)
        throw std::logic_error("AMR candidate global count mismatch.");
    });
    return {std::move(candidate), std::move(*nextForest), stats};
  };
  // A controller keep-cycle needs no high-order geometry or projection.
  if (!stats.meshChanged()) {
    std::optional<AdaptiveField3D> copy;
    adaptiveMPICollectiveTry3D(comm, "AMR3D unchanged solution copy",
                               [&] { copy.emplace(old); });
    return finish(std::move(*copy));
  }
  // Crossing families collapse onto the rank owning their Morton anchor.
  // This preserves rank-contiguous intervals, including newly empty ranks.
  (void)distributedMortonPartition3D(old.layout().numRoots(), nextIds, comm);
  std::unique_ptr<AdaptiveField3D> candidate;
  Eigen::MatrixXd oldJacobians, newJacobians;
  adaptiveMPICollectiveTry3D(
      comm, "AMR3D transfer allocation/affine geometry", [&] {
        oldJacobians =
            buildAdaptiveCellJacobians3D(roots, old.layout().leafCells(), ref);
        newJacobians = buildAdaptiveCellJacobians3D(roots, nextIds, ref);
        candidate = std::make_unique<AdaptiveField3D>(
            old.numVars(), ref.numNodes(),
            AdaptiveLeafLayout3D(old.layout().numRoots(), nextIds));
      });
  // Send weighted child coefficients, not primitive variables or a reset theta.
  Buckets childIds(n);
  std::vector<std::vector<double>> childData(n);
  adaptiveMPICollectiveTry3D(comm, "AMR3D crossing family data packing", [&] {
    for (int e = 0; e < old.numElements(); ++e) {
      const auto c = old.layout().cell(e);
      if (target.at(c) >= c.level())
        continue;
      int owner = anchorOwner(partition, *c.parent());
      put(childIds[owner], c);
      for (int v = 0; v < old.numVars(); ++v)
        for (int q = 0; q < ref.numNodes(); ++q)
          childData[owner].push_back(
              std::ldexp(oldJacobians(q, e), 3 * c.level()) * old.var(v)(q, e));
    }
  });
  const auto ids = mpi::exchange(childIds, comm, 706, options.chunkEntries);
  const auto data = mpi::exchange(childData, comm, 707, options.chunkEntries);
  Word limitedRefined = 0, limitedCoarsened = 0;
  double betaMin = 1;
  adaptiveMPICollectiveTry3D(
      comm, "AMR3D conservative family transfer/positivity", [&] {
        const DGSEMAMRTransfer3D transfer(ref);
        using Values = std::vector<Eigen::VectorXd>;
        std::map<CellId3D, Values> children;
        const std::size_t stride =
            static_cast<std::size_t>(old.numVars()) * ref.numNodes();
        for (int p = 0; p < n; ++p) {
          if (ids[p].size() % 3 ||
              data[p].size() != (ids[p].size() / 3) * stride)
            throw std::logic_error("Truncated family coefficient packet.");
          for (std::size_t a = 0; a < ids[p].size() / 3; ++a) {
            const auto c = get(ids[p], 3 * a);
            if (partition.ownerOf(c) != p || !families.at(*c.parent()).active ||
                children.count(c))
              throw std::logic_error("Invalid transferred family child.");
            Values values(old.numVars());
            for (int v = 0; v < old.numVars(); ++v)
              values[v] = Eigen::Map<const Eigen::VectorXd>(
                  data[p].data() + a * stride + v * ref.numNodes(),
                  ref.numNodes());
            children.emplace(c, std::move(values));
          }
        }
        for (int e = 0; e < old.numElements(); ++e) {
          const auto c = old.layout().cell(e);
          if (target.at(c) == c.level()) {
            int k = candidate->elementIndex(c);
            for (int v = 0; v < old.numVars(); ++v)
              candidate->var(v).col(k) = old.var(v).col(e);
          } else if (target.at(c) > c.level()) {
            std::vector<int> group;
            for (int digit = 0; digit < 8; ++digit) {
              int k = candidate->elementIndex(
                  c.child(static_cast<OctChild3D>(digit)));
              group.push_back(k);
              for (int v = 0; v < old.numVars(); ++v) {
                const Eigen::VectorXd weighted =
                    (std::ldexp(1., 3 * c.level()) *
                     oldJacobians.col(e).array() * old.var(v).col(e).array())
                        .matrix();
                auto value = transfer.prolongToChild(
                    weighted, static_cast<OctChild3D>(digit));
                candidate->var(v).col(k) =
                    (value.array() / (std::ldexp(1., 3 * (c.level() + 1)) *
                                      newJacobians.col(k).array()))
                        .matrix();
              }
            }
            if (pe) {
              double beta = limitAdaptiveTransferGroup3D(
                  *pe, *candidate, group, mean(ref, oldJacobians, old, e),
                  options.floors, c);
              limitedRefined += beta < 1;
              betaMin = std::min(betaMin, beta);
            }
          }
        }
        for (const auto& item : families)
          if (item.second.active) {
            const auto c = item.first;
            int k = candidate->elementIndex(c);
            for (int v = 0; v < old.numVars(); ++v) {
              std::array<Eigen::VectorXd, 8> values;
              for (int digit = 0; digit < 8; ++digit)
                values[digit] = children.at(item.second.children[digit])[v];
              auto projected = transfer.restrictFromChildren(values);
              candidate->var(v).col(k) =
                  (projected.array() / (std::ldexp(1., 3 * c.level()) *
                                        newJacobians.col(k).array()))
                      .matrix();
            }
            if (pe) {
              double beta = limitAdaptiveTransferGroup3D(
                  *pe, *candidate, {k}, mean(ref, newJacobians, *candidate, k),
                  options.floors, c);
              limitedCoarsened += beta < 1;
              betaMin = std::min(betaMin, beta);
            }
          }
        for (int e = 0; e < candidate->numElements(); ++e)
          for (int q = 0; q < ref.numNodes(); ++q) {
            auto value = node(*candidate, q, e);
            if (!value.allFinite())
              throw std::runtime_error("Nonfinite AMR projection.");
            if (pe &&
                !pe->isAdmissible(value, options.floors.partialDensity,
                                  options.floors.pressure, options.floors.theta,
                                  options.floors.density))
              throw PressureEquilibriumPositivityFailure3D(
                  "Inadmissible AMR transfer candidate.");
          }
      });
  stats.limitedRefinedFamilies = sum(limitedRefined, comm);
  stats.limitedCoarsenedParents = sum(limitedCoarsened, comm);
  stats.minimumScaling = mpiAllReduceMin(betaMin, comm);
  return finish(std::move(*candidate));
}
} // namespace dgsem
