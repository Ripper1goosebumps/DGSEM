#pragma once

#include "dgsem/core/2d/amr/amr_transaction_2d.hpp"
#include "dgsem/core/2d/amr/three_level_amr_controller_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"

#include <Eigen/Dense>

#include <cstddef>
#include <string>
#include <vector>

namespace dgsem {

class DistributedAdaptiveAMRState2D;

// Trixi-style Löhner kernel applied to an already extracted scalar nodal
// variable. scalarValues has one element per column and reference.numNodes()
// rows. Keeping variable extraction separate allows density, pressure,
// entropy, vorticity, and user-defined variables to share one implementation.
Eigen::VectorXd computeLoehnerIndicator2D(
    const OrthonormalLegendre2D& reference,
    const Eigen::MatrixXd& scalarValues, double waveFilter = 0.2);

// Density specialization of Trixi.jl's IndicatorLoehner. For every leaf it
// evaluates the three-point estimate in each nodal coordinate direction and
// returns the largest value. It deliberately does not smooth across faces.
class LoehnerDensityIndicator2D final {
 public:
  explicit LoehnerDensityIndicator2D(double waveFilter = 0.2);

  std::string name() const;
  double waveFilter() const noexcept { return waveFilter_; }

  Eigen::VectorXd compute(const OrthonormalLegendre2D& reference,
                          const Field2D& state) const;
  Eigen::VectorXd computeAdaptive(
      const OrthonormalLegendre2D& reference,
      const AdaptiveField2D& state) const;

 private:
  double waveFilter_ = 0.2;
};

// Copyable callable matching AdaptiveAMRControllerFunction2D. This composes
// the Löhner density indicator with the Trixi-style three-level controller.
class LoehnerDensityAMRController2D final {
 public:
  LoehnerDensityAMRController2D(
      OrthonormalLegendre2D reference,
      ThreeLevelAMRControllerConfig2D levelConfig,
      double waveFilter = 0.2);

  const LoehnerDensityIndicator2D& indicator() const noexcept {
    return indicator_;
  }
  const ThreeLevelAMRController2D& levelController() const noexcept {
    return levelController_;
  }

  Eigen::VectorXd indicatorValues(
      const AdaptiveAMRState2D& state) const;
  std::vector<AMRDecision> decisions(
      const AdaptiveAMRState2D& state) const;
  std::vector<AMRDecision> operator()(
      const AdaptiveAMRState2D& state, double time,
      std::size_t acceptedSteps) const;

 private:
  OrthonormalLegendre2D reference_;
  LoehnerDensityIndicator2D indicator_;
  ThreeLevelAMRController2D levelController_;
};

// Owner-local MPI adapter. Löhner's nodal kernel is element local, so only
// owned columns are evaluated; stable CellId2D values feed the same
// ThreeLevelAMRController2D mapping used by the serial solver.
class DistributedLoehnerDensityAMRController2D final {
 public:
  DistributedLoehnerDensityAMRController2D(
      OrthonormalLegendre2D reference,
      ThreeLevelAMRControllerConfig2D levelConfig,
      double waveFilter = 0.2);

  Eigen::VectorXd indicatorValues(
      const DistributedAdaptiveAMRState2D& state) const;
  std::vector<AMRDecision> decisions(
      const DistributedAdaptiveAMRState2D& state) const;
  std::vector<AMRDecision> operator()(
      const DistributedAdaptiveAMRState2D& state, double time,
      std::size_t acceptedSteps) const;

 private:
  OrthonormalLegendre2D reference_;
  LoehnerDensityIndicator2D indicator_;
  ThreeLevelAMRController2D levelController_;
};

}  // namespace dgsem
