#pragma once

#include <Eigen/Dense>

#include <string>

#include "dgsem/core/2d/field_2d.hpp"
#include "dgsem/core/2d/mesh_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"
#include "dgsem/equations/2d/equation_2d.hpp"

namespace dgsem {

enum class HennemannGassnerVariable2D {
  kDensity,
  kDensityPressure,
};

struct HennemannGassnerIndicatorStats2D {
  double minAlpha = 0.0;
  double maxAlpha = 0.0;
  double meanAlpha = 0.0;
  int activeElements = 0;
};

class HennemannGassnerShockIndicator2D {
 public:
  HennemannGassnerShockIndicator2D(
      double alphaMax = 0.5, double alphaMin = 0.001,
      bool alphaSmooth = true,
      HennemannGassnerVariable2D variable =
          HennemannGassnerVariable2D::kDensityPressure);

  std::string name() const;

  Eigen::VectorXd computeAlpha(const OrthonormalLegendre2D& reference,
                               const Mesh2D& mesh,
                               const HyperbolicEquation2D& equation,
                               const Field2D& state) const;

  HennemannGassnerIndicatorStats2D summarize(
      const Eigen::VectorXd& alpha) const;

  double alphaMax() const noexcept { return alphaMax_; }
  double alphaMin() const noexcept { return alphaMin_; }
  bool alphaSmooth() const noexcept { return alphaSmooth_; }
  HennemannGassnerVariable2D variable() const noexcept { return variable_; }

 private:
  double indicatorVariable(const HyperbolicEquation2D& equation,
                           const Eigen::VectorXd& state) const;
  Eigen::VectorXd applySmoothing(const Mesh2D& mesh,
                                 const Eigen::VectorXd& alpha) const;

  double alphaMax_ = 0.5;
  double alphaMin_ = 0.001;
  bool alphaSmooth_ = true;
  HennemannGassnerVariable2D variable_ =
      HennemannGassnerVariable2D::kDensityPressure;
};

}  // namespace dgsem
