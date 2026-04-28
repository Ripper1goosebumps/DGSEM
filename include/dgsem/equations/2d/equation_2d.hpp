#pragma once

#include <Eigen/Dense>

#include <string>
#include <utility>

namespace dgsem {

class HyperbolicEquation2D {
 public:
  virtual ~HyperbolicEquation2D() = default;

  virtual int numVars() const noexcept = 0;
  virtual std::string name() const = 0;

  virtual Eigen::VectorXd fluxX(const Eigen::VectorXd& state) const = 0;
  virtual Eigen::VectorXd fluxY(const Eigen::VectorXd& state) const = 0;
  virtual Eigen::VectorXd normalFlux(const Eigen::VectorXd& state,
                                     const Eigen::Vector2d& normal) const;
  virtual double maxWaveSpeed(const Eigen::VectorXd& minusState,
                              const Eigen::VectorXd& plusState,
                              const Eigen::Vector2d& normal) const = 0;
  virtual std::pair<double, double> waveSpeedBounds(const Eigen::VectorXd& minusState,
                                                    const Eigen::VectorXd& plusState,
                                                    const Eigen::Vector2d& normal) const;
};

class LinearAdvectionEquation2D final : public HyperbolicEquation2D {
 public:
  explicit LinearAdvectionEquation2D(Eigen::Vector2d velocity);

  int numVars() const noexcept override { return 1; }
  std::string name() const override { return "LinearAdvection2D"; }

  Eigen::VectorXd fluxX(const Eigen::VectorXd& state) const override;
  Eigen::VectorXd fluxY(const Eigen::VectorXd& state) const override;
  double maxWaveSpeed(const Eigen::VectorXd& minusState,
                      const Eigen::VectorXd& plusState,
                      const Eigen::Vector2d& normal) const override;
  std::pair<double, double> waveSpeedBounds(const Eigen::VectorXd& minusState,
                                            const Eigen::VectorXd& plusState,
                                            const Eigen::Vector2d& normal) const override;

  const Eigen::Vector2d& velocity() const noexcept { return velocity_; }

 private:
  Eigen::Vector2d velocity_ = Eigen::Vector2d::Zero();
};

}  // namespace dgsem
