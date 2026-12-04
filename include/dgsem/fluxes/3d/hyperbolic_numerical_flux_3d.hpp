#pragma once

#include <Eigen/Dense>

#include <string>

namespace dgsem {

class HyperbolicEquation3D;

enum class RusanovWaveSpeedEstimate3D {
  kEquationBounds,
  kEulerNaive,
};

class HyperbolicNumericalFlux3D {
 public:
  virtual ~HyperbolicNumericalFlux3D() = default;

  virtual std::string name() const = 0;
  // Opt in only when the conservative block is paired with the equation's
  // separate nonconservative interface fluctuation (e.g. zero theta flux).
  virtual bool supportsNonconservativeEquation(const HyperbolicEquation3D&) const { return false; }
  virtual Eigen::VectorXd nonconservativeFluctuation(const HyperbolicEquation3D&,
      const Eigen::VectorXd&,const Eigen::VectorXd&,const Eigen::Vector3d&) const;
  virtual Eigen::VectorXd evaluate(const HyperbolicEquation3D& equation,
                                   const Eigen::VectorXd& minusState,
                                   const Eigen::VectorXd& plusState,
                                   const Eigen::Vector3d& normal) const = 0;
};

class RusanovFlux3D final : public HyperbolicNumericalFlux3D {
 public:
  explicit RusanovFlux3D(
      RusanovWaveSpeedEstimate3D waveSpeedEstimate =
          RusanovWaveSpeedEstimate3D::kEquationBounds)
      : waveSpeedEstimate_(waveSpeedEstimate) {}

  std::string name() const override;
  RusanovWaveSpeedEstimate3D waveSpeedEstimate() const noexcept {
    return waveSpeedEstimate_;
  }
  Eigen::VectorXd evaluate(const HyperbolicEquation3D& equation,
                           const Eigen::VectorXd& minusState,
                           const Eigen::VectorXd& plusState,
                           const Eigen::Vector3d& normal) const override;

 private:
  RusanovWaveSpeedEstimate3D waveSpeedEstimate_ =
      RusanovWaveSpeedEstimate3D::kEquationBounds;
};

class HLLFlux3D final : public HyperbolicNumericalFlux3D {
 public:
  std::string name() const override { return "HLL"; }
  Eigen::VectorXd evaluate(const HyperbolicEquation3D& equation,
                           const Eigen::VectorXd& minusState,
                           const Eigen::VectorXd& plusState,
                           const Eigen::Vector3d& normal) const override;
};

// Three-dimensional HLLC solver for the Euler equations. Degenerate or
// non-admissible star states fall back to the positivity-robust HLL flux.
class HLLCFlux3D final : public HyperbolicNumericalFlux3D {
 public:
  std::string name() const override { return "HLLC"; }
  Eigen::VectorXd evaluate(const HyperbolicEquation3D& equation,
                           const Eigen::VectorXd& minusState,
                           const Eigen::VectorXd& plusState,
                           const Eigen::Vector3d& normal) const override;
};

// Ranocha entropy-conservative central flux with local Lax--Friedrichs
// dissipation. This is intended as the dissipative surface companion of the
// EulerRanochaFlux3D volume flux used by flux differencing.
class EulerRanochaRusanovFlux3D final : public HyperbolicNumericalFlux3D {
 public:
  std::string name() const override { return "EulerRanochaRusanov"; }
  Eigen::VectorXd evaluate(const HyperbolicEquation3D& equation,
                           const Eigen::VectorXd& minusState,
                           const Eigen::VectorXd& plusState,
                           const Eigen::Vector3d& normal) const override;
};

}  // namespace dgsem
