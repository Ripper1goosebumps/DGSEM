#pragma once

#include <Eigen/Dense>

#include <string>

namespace dgsem {

class HyperbolicEquation2D;

enum class RusanovWaveSpeedEstimate2D {
  kEquationBounds,
  kEulerNaive,
};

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
  explicit RusanovFlux2D(
      RusanovWaveSpeedEstimate2D waveSpeedEstimate =
          RusanovWaveSpeedEstimate2D::kEquationBounds)
      : waveSpeedEstimate_(waveSpeedEstimate) {}

  std::string name() const override;
  RusanovWaveSpeedEstimate2D waveSpeedEstimate() const noexcept {
    return waveSpeedEstimate_;
  }
  Eigen::VectorXd evaluate(const HyperbolicEquation2D& equation,
                           const Eigen::VectorXd& minusState,
                           const Eigen::VectorXd& plusState,
                           const Eigen::Vector2d& normal) const override;

 private:
  RusanovWaveSpeedEstimate2D waveSpeedEstimate_ =
      RusanovWaveSpeedEstimate2D::kEquationBounds;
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
