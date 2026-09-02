#pragma once

#include "dgsem/core/2d/amr/amr_transaction_2d.hpp"
#include "dgsem/core/2d/amr/three_level_amr_controller_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"
#include "dgsem/equations/2d/euler_2d.hpp"
#include "dgsem/indicators/2d/loehner_indicator_2d.hpp"
#include "dgsem/indicators/2d/shock_indicator_2d.hpp"

#include <Eigen/Dense>

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace dgsem {

class DistributedAdaptiveAMRState2D;

// The density-pressure variable follows Trixi's definition rho * p. Entropy
// is Trixi's mathematical entropy -rho * (log(p) - gamma log(rho)) /
// (gamma - 1). Velocity-x and velocity magnitude match the variables used
// by Trixi's Navier-Stokes shear-layer and Taylor-Green AMR examples.
// Vorticity is the magnitude of dv/dx - du/dy computed with the DG
// derivative matrices and the adaptive leaf's physical metric terms.
enum class EulerAMRIndicatorVariable2D {
  kDensity,
  kPressure,
  kDensityPressure,
  kEntropy,
  kVelocityX,
  kVelocityMagnitude,
  kVorticity,
};

std::string eulerAMRIndicatorVariableName(
    EulerAMRIndicatorVariable2D variable);

using AdaptiveAMRIndicatorFunction2D = std::function<Eigen::VectorXd(
    const AdaptiveAMRState2D& state, double time,
    std::size_t acceptedSteps)>;

// Trixi-style IndicatorLoehner with a selectable Euler scalar variable.
// Unlike the compatibility LoehnerDensityIndicator2D, this object owns its
// equation/reference context and directly matches the adaptive callback
// signature.
class LoehnerEulerAMRIndicator2D final {
 public:
  LoehnerEulerAMRIndicator2D(
      OrthonormalLegendre2D reference, EulerEquation2D equation,
      EulerAMRIndicatorVariable2D variable,
      double waveFilter = 0.2);

  std::string name() const;
  EulerAMRIndicatorVariable2D variable() const noexcept {
    return variable_;
  }
  double waveFilter() const noexcept { return waveFilter_; }

  Eigen::MatrixXd scalarNodalValues(
      const AdaptiveAMRState2D& state) const;
  Eigen::VectorXd indicatorValues(
      const AdaptiveAMRState2D& state) const;
  Eigen::VectorXd operator()(
      const AdaptiveAMRState2D& state, double time,
      std::size_t acceptedSteps) const;

 private:
  OrthonormalLegendre2D reference_;
  EulerEquation2D equation_;
  EulerAMRIndicatorVariable2D variable_ =
      EulerAMRIndicatorVariable2D::kDensity;
  double waveFilter_ = 0.2;
};

// Owner-local distributed counterpart supporting the same variables as the
// serial adapter.
class DistributedLoehnerEulerAMRController2D final {
 public:
  DistributedLoehnerEulerAMRController2D(
      OrthonormalLegendre2D reference, EulerEquation2D equation,
      EulerAMRIndicatorVariable2D variable,
      ThreeLevelAMRControllerConfig2D levelConfig,
      double waveFilter = 0.2);

  Eigen::MatrixXd scalarNodalValues(
      const DistributedAdaptiveAMRState2D& state) const;
  Eigen::VectorXd indicatorValues(
      const DistributedAdaptiveAMRState2D& state) const;
  std::vector<AMRDecision> decisions(
      const DistributedAdaptiveAMRState2D& state) const;
  std::vector<AMRDecision> operator()(
      const DistributedAdaptiveAMRState2D& state, double time,
      std::size_t acceptedSteps) const;

 private:
  OrthonormalLegendre2D reference_;
  EulerEquation2D equation_;
  EulerAMRIndicatorVariable2D variable_ =
      EulerAMRIndicatorVariable2D::kDensity;
  double waveFilter_ = 0.2;
  ThreeLevelAMRController2D levelController_;
};

// Adapter exposing the already implemented adaptive HG sensor as an AMR
// indicator. Values retain HG's native [0, alphaMax] scale.
class HennemannGassnerAMRIndicator2D final {
 public:
  HennemannGassnerAMRIndicator2D(
      OrthonormalLegendre2D reference, EulerEquation2D equation,
      HennemannGassnerShockIndicator2D indicator = {});

  const HennemannGassnerShockIndicator2D& indicator() const noexcept {
    return indicator_;
  }
  Eigen::VectorXd indicatorValues(
      const AdaptiveAMRState2D& state) const;
  Eigen::VectorXd operator()(
      const AdaptiveAMRState2D& state, double time,
      std::size_t acceptedSteps) const;

 private:
  OrthonormalLegendre2D reference_;
  EulerEquation2D equation_;
  HennemannGassnerShockIndicator2D indicator_;
};

enum class AdaptiveAMRIndicatorCombination2D {
  kMaximum,
  kWeightedAverage,
};

struct AdaptiveAMRIndicatorTerm2D {
  std::string name;
  AdaptiveAMRIndicatorFunction2D indicator;
  // Used only by kWeightedAverage. The result is normalized by the sum of
  // weights so indicators sharing a scale retain that scale.
  double weight = 1.0;
};

class CompositeAMRIndicator2D final {
 public:
  CompositeAMRIndicator2D(
      std::vector<AdaptiveAMRIndicatorTerm2D> terms,
      AdaptiveAMRIndicatorCombination2D combination);

  const std::vector<AdaptiveAMRIndicatorTerm2D>& terms() const noexcept {
    return terms_;
  }
  AdaptiveAMRIndicatorCombination2D combination() const noexcept {
    return combination_;
  }

  std::vector<Eigen::VectorXd> componentValues(
      const AdaptiveAMRState2D& state, double time,
      std::size_t acceptedSteps) const;
  Eigen::VectorXd operator()(
      const AdaptiveAMRState2D& state, double time,
      std::size_t acceptedSteps) const;

 private:
  std::vector<AdaptiveAMRIndicatorTerm2D> terms_;
  AdaptiveAMRIndicatorCombination2D combination_ =
      AdaptiveAMRIndicatorCombination2D::kMaximum;
};

// Generic indicator-to-three-level adapter. It makes Löhner variants, HG,
// composite indicators, and user-defined indicator functions interchangeable
// without changing the solver's AMR controller callback type.
class IndicatorAMRController2D final {
 public:
  IndicatorAMRController2D(
      AdaptiveAMRIndicatorFunction2D indicator,
      ThreeLevelAMRControllerConfig2D levelConfig);

  const ThreeLevelAMRController2D& levelController() const noexcept {
    return levelController_;
  }
  Eigen::VectorXd indicatorValues(
      const AdaptiveAMRState2D& state, double time = 0.0,
      std::size_t acceptedSteps = 0) const;
  std::vector<AMRDecision> decisions(
      const AdaptiveAMRState2D& state, double time = 0.0,
      std::size_t acceptedSteps = 0) const;
  std::vector<AMRDecision> operator()(
      const AdaptiveAMRState2D& state, double time,
      std::size_t acceptedSteps) const;

 private:
  AdaptiveAMRIndicatorFunction2D indicator_;
  ThreeLevelAMRController2D levelController_;
};

}  // namespace dgsem
