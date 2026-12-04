#pragma once

#include "dgsem/equations/3d/equation_3d.hpp"
#include "dgsem/equations/3d/nonconservative_equation_3d.hpp"

namespace dgsem {

enum class PressureEquilibriumThetaInterfaceSpeed3D {
  kArithmeticMean,
  kHLLCContact,
};

// Fixed-grid pressure-equilibrium model, following the existing 2D model and
// Zeng's thesis, Chapter 2, equations (2-10), (2-11), (2-30), (2-32)--(2-34).
// Q=(rho*u,rho*v,rho*w,rho*E,rho_1,...,rho_N,theta); rho=sum(rho_i).
// N+4 entries are conservative; theta_t + velocity.dot(grad(theta))=0.
// Conservative flux(theta)=0: theta MUST use paired volume/surface products.
// Pressure uses the independently transported theta; T and gamma_mix use the
// component caloric mixture. Never reset theta from composition after a stage.
// The same theta equation has zero viscous flux in the later NS extension.
// Any N>=1 is supported; the intended air/helium configuration has 7 entries.
class PressureEquilibriumMulticomponentEulerEquation3D final
    : public HyperbolicEquation3D, public NonconservativeEquation3D {
 public:
  static constexpr int kMomentumXIndex = 0;
  static constexpr int kMomentumYIndex = 1;
  static constexpr int kMomentumZIndex = 2;
  static constexpr int kEnergyIndex = 3;
  static constexpr int kFirstPartialDensityIndex = 4;

  PressureEquilibriumMulticomponentEulerEquation3D(
      Eigen::VectorXd gammas, Eigen::VectorXd gasConstants,
      PressureEquilibriumThetaInterfaceSpeed3D thetaInterfaceSpeed =
          PressureEquilibriumThetaInterfaceSpeed3D::kArithmeticMean);

  int numComponents() const noexcept { return static_cast<int>(gammas_.size()); }
  int numVars() const noexcept override { return numComponents()+5; }
  int numConservativeVars() const noexcept { return numComponents()+4; }
  int thetaIndex() const noexcept { return numComponents()+4; }
  int partialDensityIndex(int component) const;
  std::string name() const override { return "PressureEquilibriumMulticomponentEuler3D"; }

  const Eigen::VectorXd& gammas() const noexcept { return gammas_; }
  const Eigen::VectorXd& gasConstants() const noexcept { return gasConstants_; }
  const Eigen::VectorXd& heatCapacitiesCv() const noexcept { return cv_; }
  const Eigen::VectorXd& heatCapacitiesCp() const noexcept { return cp_; }
  PressureEquilibriumThetaInterfaceSpeed3D thetaInterfaceSpeed() const noexcept {
    return thetaInterfaceSpeed_;
  }

  double thermodynamicTheta(const Eigen::VectorXd& partialDensities) const;
  Eigen::VectorXd primitiveToConservative(double velocityX,double velocityY,
      double velocityZ,double pressure,const Eigen::VectorXd& partialDensities) const;
  Eigen::VectorXd primitiveToConservativeWithTheta(double velocityX,double velocityY,
      double velocityZ,double pressure,const Eigen::VectorXd& partialDensities,double theta) const;
  // (u,v,w,p_theta,rho_1,...,rho_N,theta), with theta preserved verbatim.
  Eigen::VectorXd conservativeToPrimitive(const Eigen::VectorXd& state) const;

  Eigen::VectorXd partialDensities(const Eigen::VectorXd& state) const;
  double partialDensity(const Eigen::VectorXd& state,int component) const;
  Eigen::VectorXd massFractions(const Eigen::VectorXd& state) const;
  double density(const Eigen::VectorXd& state) const;
  double momentumX(const Eigen::VectorXd& state) const;
  double momentumY(const Eigen::VectorXd& state) const;
  double momentumZ(const Eigen::VectorXd& state) const;
  double totalEnergy(const Eigen::VectorXd& state) const;
  double theta(const Eigen::VectorXd& state) const;
  double velocityX(const Eigen::VectorXd& state) const;
  double velocityY(const Eigen::VectorXd& state) const;
  double velocityZ(const Eigen::VectorXd& state) const;
  Eigen::Vector3d velocity(const Eigen::VectorXd& state) const;
  double internalEnergyDensity(const Eigen::VectorXd& state) const;
  double pressure(const Eigen::VectorXd& state) const;
  double temperature(const Eigen::VectorXd& state) const;
  double equationOfStatePressure(const Eigen::VectorXd& state) const;
  // Signed diagnostic: p_EOS - p_theta, as in the 2D pressure-equilibrium model.
  double pressureClosureMismatch(const Eigen::VectorXd& state) const;
  double mixtureGasConstant(const Eigen::VectorXd& state) const;
  double mixtureHeatCapacityCv(const Eigen::VectorXd& state) const;
  double mixtureHeatCapacityCp(const Eigen::VectorXd& state) const;
  double mixtureGamma(const Eigen::VectorXd& state) const;
  // Reference/2D wave-speed closure: sqrt(gamma_mix * p_theta / rho).
  double soundSpeed(const Eigen::VectorXd& state) const;
  double totalEnthalpy(const Eigen::VectorXd& state) const;
  double normalVelocity(const Eigen::VectorXd& state,const Eigen::Vector3d& normal) const;

  Eigen::VectorXd fluxX(const Eigen::VectorXd& state) const override;
  Eigen::VectorXd fluxY(const Eigen::VectorXd& state) const override;
  Eigen::VectorXd fluxZ(const Eigen::VectorXd& state) const override;
  Eigen::VectorXd normalFlux(const Eigen::VectorXd& state,const Eigen::Vector3d& normal) const override;
  std::pair<double,double> waveSpeedBounds(const Eigen::VectorXd& minusState,
      const Eigen::VectorXd& plusState,const Eigen::Vector3d& normal) const override;
  double maxWaveSpeed(const Eigen::VectorXd& minusState,const Eigen::VectorXd& plusState,
      const Eigen::Vector3d& normal) const override;

  Eigen::VectorXd nonconservativeVolumeProduct(const Eigen::VectorXd& state,
      const Eigen::VectorXd& derivativeX,const Eigen::VectorXd& derivativeY,
      const Eigen::VectorXd& derivativeZ) const override;
  Eigen::VectorXd nonconservativeInterfaceFluctuation(const Eigen::VectorXd& minusState,
      const Eigen::VectorXd& plusState,const Eigen::Vector3d& minusOutwardNormal) const override;
  // Returns the unit-normal contact speed; false means use the arithmetic
  // speed for theta. This is not the full conservative HLLC numerical flux.
  bool tryHLLCContactWaveSpeed(const Eigen::VectorXd& minusState,
      const Eigen::VectorXd& plusState,const Eigen::Vector3d& normal,double& contactSpeed) const;

  // Missing components are allowed exactly zero when partialDensityFloor=0.
  bool isAdmissible(const Eigen::VectorXd& state,double partialDensityFloor,
      double pressureFloor,double thetaFloor=1e-12,double densityFloor=0) const noexcept;

 private:
  void validateStateSize(const Eigen::VectorXd& state,const char* context) const;
  void validatePartialDensities(const Eigen::VectorXd& values,const char* context) const;
  Eigen::VectorXd gammas_,gasConstants_,cv_,cp_;
  PressureEquilibriumThetaInterfaceSpeed3D thetaInterfaceSpeed_;
};

}  // namespace dgsem
