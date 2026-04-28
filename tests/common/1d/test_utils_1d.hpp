#pragma once

#include "dgsem1d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace dgsem::test {

inline double wrapPeriodic(double x, double left, double right) {
  const double length = right - left;
  double y = std::fmod(x - left, length);
  if (y < 0.0) {
    y += length;
  }
  return y + left;
}

inline double weightedL2Error(const DGSpatialOperator1D& spatial,
                              const Field1D& numerical,
                              const Field1D& exact,
                              int var = 0) {
  numerical.assertCompatible(exact, "weightedL2Error");

  const auto& weights = spatial.reference().weights();
  const auto& jacobians = spatial.mesh().jacobians();

  double accum = 0.0;
  for (int element = 0; element < numerical.numElements(); ++element) {
    const Eigen::ArrayXd diff2 =
        (numerical.var(var).col(element) - exact.var(var).col(element)).array().square();
    accum += (weights.array() * diff2).sum() * jacobians(element);
  }

  return std::sqrt(accum);
}

inline double weightedDensityL2Error(const DGSpatialOperator1D& spatial,
                                     const Field1D& numerical,
                                     const Field1D& exact) {
  return weightedL2Error(spatial, numerical, exact, EulerEquation1D::kDensityIndex);
}

struct EulerExtrema {
  double minDensity = std::numeric_limits<double>::infinity();
  double minPressure = std::numeric_limits<double>::infinity();
};

inline EulerExtrema computeEulerExtrema(const EulerEquation1D& equation,
                                        const Field1D& state) {
  EulerExtrema extrema;
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      Eigen::Vector3d conservativeState = Eigen::Vector3d::Zero();
      conservativeState(0) = state.var(EulerEquation1D::kDensityIndex)(node, element);
      conservativeState(1) = state.var(EulerEquation1D::kMomentumIndex)(node, element);
      conservativeState(2) = state.var(EulerEquation1D::kEnergyIndex)(node, element);
      extrema.minDensity = std::min(extrema.minDensity, equation.density(conservativeState));
      extrema.minPressure = std::min(extrema.minPressure, equation.pressure(conservativeState));
    }
  }
  return extrema;
}

inline std::shared_ptr<HyperbolicStageHook1D> makeEulerShockLimiterHook(
    double tvbConstant = 0.0, double densityFloor = 1.0e-12,
    double pressureFloor = 1.0e-12) {
  return std::make_shared<SequentialHyperbolicStageHook1D>(
      std::vector<std::shared_ptr<HyperbolicStageHook1D>>{
          std::make_shared<TVBMinmodLimiter1D>(tvbConstant),
          std::make_shared<EulerPositivityPreservingHook1D>(densityFloor,
                                                            pressureFloor)});
}

inline void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

}  // namespace dgsem::test
