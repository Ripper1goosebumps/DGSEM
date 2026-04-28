#pragma once

#include <Eigen/Dense>

#include <string>

namespace dgsem {

class HyperbolicEquation1D;

class HyperbolicNumericalFlux1D {
 public:
  virtual ~HyperbolicNumericalFlux1D() = default;

  virtual std::string name() const = 0;
  virtual Eigen::VectorXd evaluate(const HyperbolicEquation1D& equation,
                                   const Eigen::VectorXd& minusState,
                                   const Eigen::VectorXd& plusState,
                                   double normal) const = 0;
};

class RusanovFlux1D final : public HyperbolicNumericalFlux1D {
 public:
  std::string name() const override { return "Rusanov"; }
  Eigen::VectorXd evaluate(const HyperbolicEquation1D& equation,
                           const Eigen::VectorXd& minusState,
                           const Eigen::VectorXd& plusState,
                           double normal) const override;
};

class HLLFlux1D final : public HyperbolicNumericalFlux1D {
 public:
  std::string name() const override { return "HLL"; }
  Eigen::VectorXd evaluate(const HyperbolicEquation1D& equation,
                           const Eigen::VectorXd& minusState,
                           const Eigen::VectorXd& plusState,
                           double normal) const override;
};

class HLLCFlux1D final : public HyperbolicNumericalFlux1D {
 public:
  std::string name() const override { return "HLLC"; }
  Eigen::VectorXd evaluate(const HyperbolicEquation1D& equation,
                           const Eigen::VectorXd& minusState,
                           const Eigen::VectorXd& plusState,
                           double normal) const override;
};

}  // namespace dgsem
