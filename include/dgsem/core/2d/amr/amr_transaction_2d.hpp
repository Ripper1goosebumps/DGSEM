#pragma once

#include "dgsem/core/2d/amr/adaptive_leaf_data_2d.hpp"
#include "dgsem/core/2d/amr/amr_types_2d.hpp"
#include "dgsem/core/2d/amr/dgsem_amr_transfer_2d.hpp"
#include "dgsem/core/2d/amr/quad_forest_connectivity_2d.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace dgsem {

class Mesh2D;
class OrthonormalLegendre2D;

// Read-only old snapshot plus writable staged solution passed immediately
// after conservative transfer and before an AMR transaction is published.
// refinedParents are leaves of oldSolution replaced by four children in
// newSolution; coarsenedParents are the inverse operation.
struct AMRTransferContext2D {
  const AdaptiveField2D& oldSolution;
  const AdaptiveLeafGeometry2D& oldGeometry;
  AdaptiveField2D& newSolution;
  const AdaptiveLeafGeometry2D& newGeometry;
  const QuadForestConnectivity2D& newConnectivity;
  const std::vector<CellId2D>& refinedParents;
  const std::vector<CellId2D>& coarsenedParents;
};

using AMRTransferPostprocessor2D =
    std::function<void(const AMRTransferContext2D& context)>;

// A self-consistent serial AMR snapshot. Topology and geometry are immutable
// outside AMRTransaction2D; the solution remains writable by time integrators.
class AdaptiveAMRState2D final {
 public:
  ~AdaptiveAMRState2D();
  AdaptiveAMRState2D(AdaptiveAMRState2D&&) noexcept;
  AdaptiveAMRState2D& operator=(AdaptiveAMRState2D&&) noexcept;

  AdaptiveAMRState2D(const AdaptiveAMRState2D&) = delete;
  AdaptiveAMRState2D& operator=(const AdaptiveAMRState2D&) = delete;

  const QuadForest2D& forest() const noexcept;
  AdaptiveField2D& solution() noexcept;
  const AdaptiveField2D& solution() const noexcept;
  const AdaptiveLeafGeometry2D& geometry() const noexcept;
  const QuadForestConnectivity2D& connectivity() const noexcept;
  std::uint64_t meshRevision() const noexcept;

 private:
  struct Storage;

  explicit AdaptiveAMRState2D(std::unique_ptr<Storage> storage) noexcept;

  std::unique_ptr<Storage> storage_;

  friend class AMRTransaction2D;
};

// Executes one Trixi-style AMR cycle on a staged forest:
//   1. refine requested leaves and enforce face-wise 2:1 balance;
//   2. coarsen only complete marked sibling families that preserve balance;
//   3. rebuild geometry/connectivity and conservatively transfer the solution;
//   4. run an optional post-transfer operation on staged data;
//   5. atomically publish the new snapshot.
//
// rootMesh and reference must outlive this object.
class AMRTransaction2D final {
 public:
  AMRTransaction2D(const Mesh2D& rootMesh,
                   const OrthonormalLegendre2D& reference,
                   AMRConfig2D config);

  const AMRConfig2D& config() const noexcept { return config_; }

  AdaptiveAMRState2D createInitialState(
      QuadForest2D forest, AdaptiveField2D solution,
      std::uint64_t meshRevision = 0) const;

  // decisions are ordered exactly like state.solution().layout().leafCells().
  // Level-bound decisions are ignored. Any exception before publication leaves
  // state unchanged.
  AMRStepResult2D adapt(
      AdaptiveAMRState2D& state,
      const std::vector<AMRDecision>& decisions,
      AMRExecutionMode2D mode =
          AMRExecutionMode2D::kRefineAndCoarsen,
      const AMRTransferPostprocessor2D& postprocessor = {}) const;

 private:
  void validateState(const AdaptiveAMRState2D& state) const;

  const Mesh2D* rootMesh_ = nullptr;
  const OrthonormalLegendre2D* reference_ = nullptr;
  AMRConfig2D config_;
  DGSEMAMRTransfer2D transfer_;
  QuadForestConnectivityBuilder2D connectivityBuilder_;
};

}  // namespace dgsem
