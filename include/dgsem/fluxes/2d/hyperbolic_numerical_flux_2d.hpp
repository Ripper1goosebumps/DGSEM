#pragma once

#include <Eigen/Dense>

#include <string>

namespace dgsem {

class HyperbolicEquation2D;

class HyperbolicNumericalFlux2D {
 public:
  virtual ~HyperbolicNumericalFlux2D() = default;

  virtual std::string name() const = 0;
  virtual Eigen::VectorXd evaluate(const HyperbolicEquation2D& equation,
                                   const Eigen::VectorXd& minusState,
                                   const Eigen::VectorXd& plusState,
                                   const Eigen::Vector2d& normal) const = 0;
};

class RusanovFlux2D final : public HyperbolicNumericalFlux2D {
 public:
  std::string name() const override { return "Rusanov"; }
  Eigen::VectorXd evaluate(const HyperbolicEquation2D& equation,
                           const Eigen::VectorXd& minusState,
                           const Eigen::VectorXd& plusState,
                           const Eigen::Vector2d& normal) const override;
};

class HLLFlux2D final : public HyperbolicNumericalFlux2D {
 public:
  std::string name() const override { return "HLL"; }
  Eigen::VectorXd evaluate(const HyperbolicEquation2D& equation,
                           const Eigen::VectorXd& minusState,
                           const Eigen::VectorXd& plusState,
                           const Eigen::Vector2d& normal) const override;
};

class HLLCFlux2D final : public HyperbolicNumericalFlux2D {
 public:
  std::string name() const override { return "HLLC"; }
  Eigen::VectorXd evaluate(const HyperbolicEquation2D& equation,
                           const Eigen::VectorXd& minusState,
                           const Eigen::VectorXd& plusState,
                           const Eigen::Vector2d& normal) const override;
};

class RoeFlux2D final : public HyperbolicNumericalFlux2D {
 public:
  std::string name() const override { return "Roe"; }
  Eigen::VectorXd evaluate(const HyperbolicEquation2D& equation,
                           const Eigen::VectorXd& minusState,
                           const Eigen::VectorXd& plusState,
                           const Eigen::Vector2d& normal) const override;
};

}  // namespace dgsem
