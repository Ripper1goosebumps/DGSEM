#pragma once

#include <Eigen/Dense>

#include <string>
#include <utility>

namespace dgsem {

class HyperbolicEquation3D {
 public:
  virtual ~HyperbolicEquation3D() = default;

  virtual int numVars() const noexcept = 0;
  virtual std::string name() const = 0;

  virtual Eigen::VectorXd fluxX(const Eigen::VectorXd& state) const = 0;
  virtual Eigen::VectorXd fluxY(const Eigen::VectorXd& state) const = 0;
  virtual Eigen::VectorXd fluxZ(const Eigen::VectorXd& state) const = 0;
  virtual Eigen::VectorXd normalFlux(const Eigen::VectorXd& state,
                                     const Eigen::Vector3d& normal) const;
  virtual double maxWaveSpeed(const Eigen::VectorXd& minusState,
                              const Eigen::VectorXd& plusState,
                              const Eigen::Vector3d& normal) const = 0;
  virtual std::pair<double, double> waveSpeedBounds(
      const Eigen::VectorXd& minusState, const Eigen::VectorXd& plusState,
      const Eigen::Vector3d& normal) const;
};

class LinearAdvectionEquation3D final : public HyperbolicEquation3D {
 public:
  explicit LinearAdvectionEquation3D(Eigen::Vector3d velocity);

  int numVars() const noexcept override { return 1; }
  std::string name() const override { return "LinearAdvection3D"; }

  Eigen::VectorXd fluxX(const Eigen::VectorXd& state) const override;
  Eigen::VectorXd fluxY(const Eigen::VectorXd& state) const override;
  Eigen::VectorXd fluxZ(const Eigen::VectorXd& state) const override;
  double maxWaveSpeed(const Eigen::VectorXd& minusState,
                      const Eigen::VectorXd& plusState,
                      const Eigen::Vector3d& normal) const override;
  std::pair<double, double> waveSpeedBounds(
      const Eigen::VectorXd& minusState, const Eigen::VectorXd& plusState,
      const Eigen::Vector3d& normal) const override;

  const Eigen::Vector3d& velocity() const noexcept { return velocity_; }

 private:
  Eigen::Vector3d velocity_ = Eigen::Vector3d::Zero();
};

}  // namespace dgsem
