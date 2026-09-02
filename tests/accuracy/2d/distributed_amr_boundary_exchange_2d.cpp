#include "dgsem/core/2d/amr/distributed_amr_boundary_exchange_2d.hpp"
#include "dgsem/core/2d/quad/cartesian_quad_mesh_2d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void testRepeatedCollectiveBoundaryPublications(
    const dgsem::MPIEnvironment& mpi) {
  require(mpi.size() >= 3,
          "Distributed boundary publication regression requires at least "
          "three MPI ranks.");

  const dgsem::OrthonormalLegendre2D reference(2);
  const dgsem::CartesianQuadMesh2D rootMesh(
      0.0, 4.0, 0.0, 1.0, 4, 1, reference);
  dgsem::QuadForest2D forest(4);
  forest.refineUnbalanced(dgsem::CellId2D::root(0));
  const dgsem::AdaptiveLeafLayout2D layout(forest);
  const dgsem::QuadForestConnectivityBuilder2D builder(
      rootMesh.topology());
  const dgsem::QuadForestConnectivity2D globalConnectivity =
      builder.build(layout);
  require(!globalConnectivity.mortars.empty(),
          "Boundary publication fixture requires a coarse-to-fine mortar.");
  const dgsem::AdaptiveMortar2D& splitMortar =
      globalConnectivity.mortars.front();

  // Rebuild the same topology with changing owners many times. The coarse
  // cell and its two fine halves deliberately live on three different ranks,
  // while the other ranks can be empty. This reproduces the publication and
  // high-rank synchronization pattern used by dynamic AMR/load balancing.
  for (int revision = 0; revision < 32; ++revision) {
    const int baseRank = revision % mpi.size();
    const int coarseRank = baseRank;
    const int lowerFineRank = (baseRank + 1) % mpi.size();
    const int upperFineRank = (baseRank + 2) % mpi.size();
    std::vector<int> owners(
        static_cast<std::size_t>(layout.numElements()), coarseRank);
    for (int element = 0; element < layout.numElements(); ++element) {
      owners[static_cast<std::size_t>(element)] =
          (baseRank + element % 3) % mpi.size();
    }
    owners[static_cast<std::size_t>(
        layout.elementIndex(splitMortar.coarse.cell))] = coarseRank;
    owners[static_cast<std::size_t>(
        layout.elementIndex(splitMortar.fineFaces[0].cell))] =
        lowerFineRank;
    owners[static_cast<std::size_t>(
        layout.elementIndex(splitMortar.fineFaces[1].cell))] =
        upperFineRank;

    const dgsem::DistributedLeafCatalog2D catalog(
        layout, mpi.size(), std::move(owners));
    const dgsem::QuadForestConnectivity2D localConnectivity =
        builder.buildLocal(
            layout, [&](const dgsem::CellId2D& cell) {
              return catalog.ownerOf(cell) == mpi.rank();
            });
    const dgsem::DistributedLeafDirectory2D directory(
        catalog, localConnectivity, mpi.rank(), mpi.size());
    const dgsem::DistributedAMRBoundaryExchange2D exchange(
        directory, mpi.communicator());

    std::vector<int> proposedLevels(
        static_cast<std::size_t>(directory.numLocalLeaves()), 0);
    for (const dgsem::DistributedLeafRecord2D& leaf :
         directory.localRecords()) {
      proposedLevels[static_cast<std::size_t>(leaf.ownerLocalIndex)] =
          leaf.cell.level();
    }
    const std::vector<int> remoteLevels =
        exchange.exchangeProposedLevels(proposedLevels);
    require(remoteLevels.size() ==
                directory.remoteNeighbors().size(),
            "Boundary level exchange returned the wrong relation count.");
    for (std::size_t relation = 0; relation < remoteLevels.size();
         ++relation) {
      require(
          remoteLevels[relation] ==
              directory.remoteNeighbors()[relation].remoteFace.cell.level(),
          "Boundary level exchange paired different canonical relations.");
    }

    const dgsem::DistributedBoundaryBalanceResult2D balanced =
        exchange.completeRefinementRequests(
            localConnectivity, {}, 3);
    require(balanced.requestedRefinedParents.empty() &&
                balanced.balanceRefinedParents.empty() &&
                balanced.exchangeRounds == 1,
            "Balanced no-op publication must complete in one collective "
            "boundary round.");
  }
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  testRepeatedCollectiveBoundaryPublications(mpi);
  return 0;
}
