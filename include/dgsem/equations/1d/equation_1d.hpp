#pragma once

#include <Eigen/Dense>

#include <string>
#include <utility>

namespace dgsem {

class HyperbolicEquation1D {
 public:
  virtual ~HyperbolicEquation1D() = default;

  virtual int numVars() const noexcept = 0;
  virtual std::string name() const = 0;

  virtual Eigen::VectorXd flux(const Eigen::VectorXd& state) const = 0;
  virtual double maxWaveSpeed(const Eigen::VectorXd& left,
                              const Eigen::VectorXd& right) const = 0;
  virtual Eigen::VectorXd normalFlux(const Eigen::VectorXd& state,
                                     double normal) const;
  virtual double maxWaveSpeed(const Eigen::VectorXd& minusState,
                              const Eigen::VectorXd& plusState,
                              double normal) const;
  virtual std::pair<double, double> waveSpeedBounds(const Eigen::VectorXd& minusState,
                                                    const Eigen::VectorXd& plusState,
                                                    double normal) const;
};

class ParabolicEquation1D {
 public:
  virtual ~ParabolicEquation1D() = default;

  virtual int numVars() const noexcept = 0;
  virtual std::string name() const = 0;

  // Returns the diffusive flux q(u, grad_u) in 1D. For the heat equation,
  // q = -k * grad_u and the PDE is u_t = -d q / dx.
  virtual Eigen::VectorXd diffusiveFlux(const Eigen::VectorXd& state,
                                        const Eigen::VectorXd& gradient) const = 0;

  // A scalar diffusivity bound is useful later for timestep restrictions and
  // interface penalties in diffusion operators.
  virtual double maxDiffusivity(const Eigen::VectorXd& state) const = 0;
};

class LinearAdvectionEquation final : public HyperbolicEquation1D {
 public:
  explicit LinearAdvectionEquation(double speed);

  int numVars() const noexcept override { return 1; }
  std::string name() const override { return "LinearAdvection"; }

  Eigen::VectorXd flux(const Eigen::VectorXd& state) const override;
  double maxWaveSpeed(const Eigen::VectorXd& left,
                      const Eigen::VectorXd& right) const override;
  std::pair<double, double> waveSpeedBounds(const Eigen::VectorXd& minusState,
                                            const Eigen::VectorXd& plusState,
                                            double normal) const override;

  double speed() const noexcept { return speed_; }

 private:
  double speed_ = 0.0;
};

class HeatConductionEquation1D final : public ParabolicEquation1D {
 public:
  explicit HeatConductionEquation1D(double conductivity);

  int numVars() const noexcept override { return 1; }
  std::string name() const override { return "HeatConduction"; }

  Eigen::VectorXd diffusiveFlux(const Eigen::VectorXd& state,
                                const Eigen::VectorXd& gradient) const override;
  double maxDiffusivity(const Eigen::VectorXd& state) const override;

  double conductivity() const noexcept { return conductivity_; }

 private:
  double conductivity_ = 0.0;
};

}  // namespace dgsem
